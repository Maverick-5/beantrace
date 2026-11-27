import io
import random
import re
import sqlite3
import uuid
from contextlib import closing

import cv2
import numpy as np

from beantrace.dataset import read_labels
from beantrace.export import export
from beantrace.grade import LOT_GRADE_LIMITS
from beantrace.intake import create_app
from scripts.make_synthetic import make_photo


def encoded_photo():
    tray, _ = make_photo(["normal", "normal"], random.Random(17))
    ok, data = cv2.imencode(".png", tray)
    assert ok
    return data.tobytes()


def decode_qr(png):
    """OpenCV misses about 2% of small generated codes; upscaling plus a second detector makes the check stable."""
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    image = cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    decoded = cv2.QRCodeDetector().detectAndDecode(image)[0]
    return decoded or cv2.QRCodeDetectorAruco().detectAndDecode(image)[0]


def open_lot(client):
    home = client.get("/").text
    token = re.search(r'name="csrf" value="([^"]+)"', home)[1]
    lot = client.post("/lots", data={"csrf": token, "name": "Delivery 17"}).location
    return token, lot


def test_qr_intake_and_corrections_survive_restart(tmp_path):
    class Predictor:
        version = "test fixture"

        def __call__(self, beans):
            return ["normal"] * len(beans)

    path = tmp_path / "intake.db"
    client = create_app(path, Predictor()).test_client()
    csrf, lot = open_lot(client)
    qr_png = client.get(lot + "/qr.png").data
    assert decode_qr(qr_png) == "http://localhost" + lot
    upload = {"csrf": csrf, "upload_id": uuid.uuid4().hex, "area": "harvest"}
    photo = encoded_photo()
    draft = client.post(lot + "/photos", data={**upload, "photo": (io.BytesIO(photo), "tray.png")}).location
    assert client.post(lot + "/photos", data=upload).location == draft
    assert client.get(draft + "/image/original").data == photo
    assert client.get(draft + "/image/0").mimetype == "image/jpeg"
    assert client.post(draft, data={"csrf": csrf, "missed": 0}).status_code == 400  # no lot label
    assert (
        client.post(draft, data={"csrf": csrf, "quality": "good", "label_beans": "1", "missed": 0}).status_code == 400
    )
    form = {
        "csrf": csrf,
        "quality": "good",
        "label_beans": "1",
        "bean_0": "broken",
        "bean_1": "not_a_bean",
        "missed": 1,
        "note": "Check next delivery",
    }
    assert client.post(draft, data=form).status_code == 303
    client.post(draft, data={**form, "bean_0": "normal"})
    reopened = create_app(path).test_client()
    assert draft in reopened.get(lot + "?area=harvest").text
    saved = reopened.get(draft).text
    assert "1 of 1 classified bean flagged" in saved and "Check next delivery" in saved
    assert "1 rejected crop" in saved and "1 missed bean" in saved
    out = tmp_path / "dataset"
    export(path, out)
    [sample] = read_labels(out / "labels.csv")
    assert sample.path.is_file() and sample.label == "broken"
    assert ",2,1,1,test fixture,,harvest,good" in (out / "trays.csv").read_text()
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT suggested,reviewed FROM crops ORDER BY idx").fetchall() == [
            ("normal", "broken"),
            ("normal", "not_a_bean"),
        ]


def test_manual_intake_and_unreadable_upload(tmp_path):
    client = create_app(tmp_path / "intake.db").test_client()
    csrf, lot = open_lot(client)
    form = {"csrf": csrf, "upload_id": uuid.uuid4().hex, "area": "harvest"}
    bad = client.post(lot + "/photos", data={**form, "photo": (io.BytesIO(b"x"), "tray.jpg")})
    assert bad.status_code == 400
    draft = client.post(lot + "/photos", data={**form, "photo": (io.BytesIO(encoded_photo()), "tray.png")}).location
    assert "Manual labelling" in client.get(draft).text
    assert "Suggested normal" not in client.get(draft).text
    assert client.post("/lots", data={"name": "unrelated"}).status_code == 403


def test_private_roastery_access(tmp_path):
    client = create_app(tmp_path / "intake.db", password="fixture-pass").test_client()
    assert client.get("/").location == "/login"
    assert client.get("/", auth=("roaster", "fixture-pass")).status_code == 200
    assert client.get("/", auth=("roaster", "wrong")).location == "/login"


class Grader:
    version = "grade fixture"

    def __init__(self, calls=(("defect", 0.91), ("premium", 0.93))):
        self.calls = list(calls)

    def __call__(self, beans, area=None):
        self.area = area
        return self.calls[: len(beans)]


def selected(page, idx):
    select = re.search(rf'<select[^>]*name="bean_{idx}">(.*?)</select>', page, re.S)[1]
    choice = re.search(r'<option value="(\w+)" selected', select)
    return choice[1] if choice else None


def test_bean_model_calls_good_and_defect_and_marks_corrections(tmp_path):
    path = tmp_path / "intake.db"
    client = create_app(path, grader=Grader()).test_client()
    csrf, lot = open_lot(client)
    upload = {
        "csrf": csrf,
        "upload_id": uuid.uuid4().hex,
        "area": "harvest",
        "photo": (io.BytesIO(encoded_photo()), "tray.png"),
    }
    draft = client.post(lot + "/photos", data=upload).location
    page = client.get(draft).text
    assert "Manual labelling · Bean model grade fixture" in page
    assert "Model check (green beans): 1 of 2 look defective" in page
    assert "Model: <b>defect</b> · green · 91%" in page and "Model: <b>good</b> · green · premium · 93%" in page
    assert page.count("crop grade-defect") == 1 and page.count("crop grade-good") == 1
    assert selected(page, 0) is None  # the inspector picks the defect type
    assert selected(page, 1) == "normal"  # a confident good call is pre-selected
    form = {"csrf": csrf, "quality": "good", "label_beans": "1", "bean_0": "normal", "bean_1": "broken", "missed": 0}
    assert client.post(draft, data=form).status_code == 400  # changing the model's label needs an assessment
    assert client.post(draft, data={**form, "note": "Only one chipped bean"}).status_code == 303
    saved = client.get(draft).text
    assert saved.count("(corrected)") == 2
    out = tmp_path / "dataset"
    export(path, out)
    rows = (out / "labels.csv").read_text().splitlines()
    assert rows[0].endswith(",suggested,grade,grade_p,area")
    assert [r.split(",")[1] for r in rows[1:]] == ["normal", "broken"]
    assert rows[1].endswith(",,defect,0.91,harvest") and rows[2].endswith(",,premium,0.93,harvest")
    assert (out / "trays.csv").read_text().splitlines()[1].endswith(",,grade fixture,harvest,good,reject")


def test_low_confidence_calls_are_unsure_and_not_preselected(tmp_path):
    client = create_app(tmp_path / "intake.db", grader=Grader([("premium", 0.5), ("longberry", 0.7)])).test_client()
    csrf, lot = open_lot(client)
    upload = {
        "csrf": csrf,
        "upload_id": uuid.uuid4().hex,
        "area": "harvest",
        "photo": (io.BytesIO(encoded_photo()), "tray.png"),
    }
    page = client.get(client.post(lot + "/photos", data=upload).location).text
    assert "Model: <b>unsure</b> · green · premium · 50%" in page and "crop grade-unsure" in page
    assert "Model: <b>good</b> · green · longberry · 70%" in page
    assert selected(page, 0) is None and selected(page, 1) is None


def test_pilot_database_from_before_grades_still_opens(tmp_path):
    path = tmp_path / "old.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(SCHEMA_V1)
        db.execute("INSERT INTO lots VALUES ('L','Old lot','2026-01-01T00:00:00+00:00')")
        db.execute(
            "INSERT INTO inspections (id,lot,created,photo,overview,missed,saved) "
            "VALUES ('I','L','2026-01-01T00:00:00+00:00',x'00',x'00',0,'2026-01-01T00:01:00+00:00')"
        )
        crop = cv2.imencode(".jpg", np.full((20, 30, 3), 120, np.uint8))[1].tobytes()
        db.execute("INSERT INTO crops VALUES ('I',0,?,'[0,0,30,20]',NULL,'normal')", (crop,))
        db.commit()
    out = tmp_path / "before-migration"
    export(path, out)  # read-only export of a database intake has not migrated yet
    assert (out / "trays.csv").read_text().splitlines()[1] == "L,I,1,0,0,,,,,"
    page = create_app(path).test_client().get("/inspections/I").text
    assert "0 of 1 classified bean flagged" in page and "Grade model" not in page
    assert "No lot label" in page
    with closing(sqlite3.connect(path)) as db:
        assert {"grade", "grade_p"} <= {row[1] for row in db.execute("PRAGMA table_info(crops)")}


SCHEMA_V1 = """
CREATE TABLE lots (id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, created TEXT NOT NULL);
CREATE TABLE inspections (
    id TEXT PRIMARY KEY, lot TEXT NOT NULL REFERENCES lots(id), created TEXT NOT NULL,
    photo BLOB NOT NULL, overview BLOB NOT NULL, model TEXT, missed INTEGER,
    note TEXT NOT NULL DEFAULT '', saved TEXT
);
CREATE TABLE crops (
    inspection TEXT NOT NULL REFERENCES inspections(id), idx INTEGER NOT NULL,
    image BLOB NOT NULL, box TEXT NOT NULL, suggested TEXT, reviewed TEXT,
    PRIMARY KEY(inspection, idx)
);
"""


def test_roasted_calls_name_the_defect_and_preselect_known_types(tmp_path):
    calls = [("roasted_quaker", 0.92), ("roasted_normal", 0.97)]
    client = create_app(tmp_path / "intake.db", grader=Grader(calls)).test_client()
    csrf, lot = open_lot(client)
    upload = {
        "csrf": csrf,
        "upload_id": uuid.uuid4().hex,
        "area": "roast",
        "photo": (io.BytesIO(encoded_photo()), "tray.png"),
    }
    page = client.get(client.post(lot + "/photos", data=upload).location).text
    assert "Model check (roasted beans): 1 of 2 look defective" in page
    assert "Model: <b>defect</b> · roasted · quaker · 92%" in page
    assert selected(page, 0) == "quaker" and selected(page, 1) == "normal"


def test_admin_deletes_an_inspection_then_the_lot(tmp_path):
    path = tmp_path / "intake.db"
    client = create_app(path).test_client()
    csrf, lot = open_lot(client)
    upload = {
        "csrf": csrf,
        "upload_id": uuid.uuid4().hex,
        "area": "harvest",
        "photo": (io.BytesIO(encoded_photo()), "tray.png"),
    }
    review = client.post(lot + "/photos", data=upload).location
    assert "Delete this inspection" in client.get(review).text
    confirm = client.get(review + "/delete").text
    assert "permanently removes the inspection of lot <b>Delivery 17</b>" in confirm
    assert client.post(review + "/delete", data={"csrf": "wrong"}).status_code == 403
    assert client.post(review + "/delete", data={"csrf": csrf}).location == lot + "?notice=deleted"
    assert client.get(review).status_code == 404
    assert "and its" not in client.get(lot + "/delete").text  # the lot has no inspections left
    assert client.post(lot + "/delete", data={"csrf": csrf}).location == "/?notice=deleted"
    assert client.get(lot).status_code == 404 and "Lot deleted" in client.get("/?notice=deleted").text
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM crops").fetchone() == (0,)
        audit = [row[0] for row in db.execute("SELECT key FROM kv WHERE key LIKE 'deletions/%'")]
    assert len(audit) == 2


def test_tray_area_reaches_the_bean_model_and_shows_on_the_review(tmp_path):
    for area, name in (("harvest", "Harvesting"), ("roast", "Roasting")):
        grader = Grader()
        client = create_app(tmp_path / f"{area}.db", grader=grader).test_client()
        csrf, lot = open_lot(client)
        upload = {"csrf": csrf, "upload_id": uuid.uuid4().hex, "area": area}
        upload["photo"] = (io.BytesIO(encoded_photo()), "tray.png")
        page = client.get(client.post(lot + "/photos", data=upload).location).text
        assert grader.area == area and f"<p>{name} · " in page


def test_failed_photo_check_skips_the_models(tmp_path):
    grader = Grader()
    client = create_app(tmp_path / "intake.db", grader=grader).test_client()
    csrf, lot = open_lot(client)
    dark = np.full((300, 400, 3), (30, 40, 55), np.uint8)
    for c in [(100, 100), (300, 100), (200, 220)]:
        cv2.ellipse(dark, c, (24, 32), 0, 0, 360, (95, 150, 160), -1)
    photo = cv2.imencode(".png", dark)[1].tobytes()
    upload = {"csrf": csrf, "upload_id": uuid.uuid4().hex, "area": "harvest", "photo": (io.BytesIO(photo), "tray.png")}
    page = client.get(client.post(lot + "/photos", data=upload).location).text
    assert "Retake this photo" in page and "No plain, light sheet was found" in page
    assert "Model check" not in page and not hasattr(grader, "area")
    assert "got no model call" not in page  # the model never ran, so the area is not in question


def options(page, idx):
    select = re.search(rf'<select[^>]*name="bean_{idx}">(.*?)</select>', page, re.S)[1]
    return set(re.findall(r'<option value="(\w+)"', select))


def test_areas_keep_labels_history_and_suggestions_apart(tmp_path):
    class Predictor:
        version = "green defects"

        def __call__(self, beans):
            return ["immature", "quaker"][: len(beans)]

    path = tmp_path / "intake.db"
    client = create_app(path, Predictor()).test_client()
    csrf, lot = open_lot(client)
    chooser = client.get(lot).text
    assert "Harvesting" in chooser and "Roasting" in chooser and 'name="photo"' not in chooser
    assert "Picked cherries cannot be checked yet" in client.get(lot + "?area=harvest").text

    def upload(**area):
        form = {"csrf": csrf, "upload_id": uuid.uuid4().hex, "photo": (io.BytesIO(encoded_photo()), "tray.png"), **area}
        return client.post(lot + "/photos", data=form)

    assert upload().status_code == 400 and upload(area="cellar").status_code == 400
    green, roast = upload(area="harvest").location, upload(area="roast").location
    green_page, roast_page = client.get(green).text, client.get(roast).text
    assert "full_sour" in options(green_page, 0) and not {"quaker", "burnt"} & options(green_page, 0)
    assert "quaker" in options(roast_page, 0) and not {"full_sour", "immature"} & options(roast_page, 0)
    assert "Suggested immature" in green_page and "Suggested quaker" not in green_page
    assert "Suggested" not in roast_page and "green defects" not in roast_page
    wrong = {
        "csrf": csrf,
        "quality": "good",
        "label_beans": "1",
        "bean_0": "full_sour",
        "bean_1": "normal",
        "missed": 0,
    }
    assert client.post(roast, data=wrong).status_code == 400
    assert client.post(green, data=wrong).status_code == 303
    harvest_history, roast_history = client.get(lot + "?area=harvest").text, client.get(lot + "?area=roast").text
    assert green in harvest_history and roast not in harvest_history
    assert roast in roast_history and green not in roast_history


def test_inspection_from_before_areas_stays_reachable_with_every_label(tmp_path):
    path = tmp_path / "intake.db"
    client = create_app(path).test_client()
    csrf, lot = open_lot(client)
    form = {"csrf": csrf, "upload_id": uuid.uuid4().hex, "area": "roast"}
    draft = client.post(lot + "/photos", data={**form, "photo": (io.BytesIO(encoded_photo()), "t.png")}).location
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE inspections SET area=NULL")
        db.commit()
    assert draft in client.get(lot).text and draft not in client.get(lot + "?area=roast").text
    assert {"quaker", "full_sour"} <= options(client.get(draft).text, 0)
    labels = {
        "csrf": csrf,
        "quality": "good",
        "label_beans": "1",
        "bean_0": "quaker",
        "bean_1": "full_sour",
        "missed": 0,
    }
    assert client.post(draft, data=labels).status_code == 303


def test_crops_without_a_call_warn_about_the_other_area(tmp_path):
    grader = Grader([(None, None), ("premium", 0.9)])
    client = create_app(tmp_path / "intake.db", grader=grader).test_client()
    csrf, lot = open_lot(client)
    form = {"csrf": csrf, "upload_id": uuid.uuid4().hex, "area": "harvest"}
    draft = client.post(lot + "/photos", data={**form, "photo": (io.BytesIO(encoded_photo()), "t.png")}).location
    page = client.get(draft).text
    assert "1 of 2 crops got no model call" in page and "look more like roasted beans" in page
    assert selected(page, 0) is None and selected(page, 1) == "normal"


def test_reviewer_confirms_or_changes_the_models_lot_label(tmp_path):
    path = tmp_path / "intake.db"
    grader = Grader([("roasted_normal", 0.97), ("roasted_quaker", 0.92)])
    client = create_app(path, grader=grader).test_client()
    csrf, lot = open_lot(client)

    def draft():
        form = {"csrf": csrf, "upload_id": uuid.uuid4().hex, "area": "roast"}
        return client.post(lot + "/photos", data={**form, "photo": (io.BytesIO(encoded_photo()), "t.png")}).location

    first = draft()
    page = client.get(first).text
    # 1 of 2 confident calls is a quaker: the model labels the lot reject, with thin evidence.
    assert "Model’s assessment" in page and "1 of 2 beans it called with confidence look defective (50%)" in page
    assert "Low confidence" in page and "Even roast colour, no quakers" in page  # roasting guide
    assert re.search(r'value="reject" required checked', page) and page.count(" checked") == 1
    assert "Confirm reject and save" in page
    assert client.get(lot + "?area=roast").text.count("No label yet") == 2
    assert client.post(first, data={"csrf": csrf, "quality": "superb"}).status_code == 400
    # Confirming needs no note. Pre-selected bean labels are not saved unless the reviewer opts in.
    confirm = {"csrf": csrf, "quality": "reject", "bean_0": "normal", "bean_1": "quaker"}
    assert client.post(first, data=confirm).status_code == 303
    saved = client.get(first).text
    assert "grade-reject" in saved and "who confirmed the model’s label" in saved
    assert "Single beans were not labelled" in saved and "classified bean" not in saved
    # Changing the label needs the reviewer's own assessment.
    second = draft()
    assert client.post(second, data={"csrf": csrf, "quality": "poor"}).status_code == 400
    assert client.post(second, data={"csrf": csrf, "quality": "poor", "note": "Quakers are few"}).status_code == 303
    saved = client.get(second).text
    assert "The model assessed" in saved and "who changed it to poor" in saved and "Quakers are few" in saved
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("SELECT quality, model_quality, missed FROM inspections ORDER BY rowid").fetchall()
        assert rows == [("reject", "reject", None), ("poor", "reject", None)]
        assert db.execute("SELECT DISTINCT reviewed FROM crops").fetchall() == [(None,)]
    roast_page = client.get(lot + "?area=roast").text
    assert '<b class="grade-badge grade-poor">Poor</b><small>Lot quality' in roast_page
    assert "changed from model’s reject" in roast_page and "model confirmed" in roast_page
    assert 'grade-badge grade-none">No label yet' in roast_page  # harvesting has no label yet
    assert "Roasting: poor" in client.get("/").text and "Harvesting:" not in client.get("/").text
    out = tmp_path / "dataset"
    export(path, out)
    assert (out / "labels.csv").read_text().count("\n") == 1  # header only: no bean labels to train on
    assert (out / "trays.csv").read_text().splitlines()[2].endswith(",grade fixture,roast,poor,reject")


def test_without_a_model_assessment_the_reviewer_chooses(tmp_path):
    client = create_app(tmp_path / "intake.db").test_client()
    csrf, lot = open_lot(client)
    form = {"csrf": csrf, "upload_id": uuid.uuid4().hex, "area": "harvest"}
    draft = client.post(lot + "/photos", data={**form, "photo": (io.BytesIO(encoded_photo()), "t.png")}).location
    page = client.get(draft).text
    assert "because no bean model is running" in page and " checked" not in page
    assert client.post(draft, data={"csrf": csrf, "quality": "fair"}).status_code == 303
    assert "The model did not assess this tray" in client.get(draft).text


def test_model_lot_label_follows_its_tray_calls(tmp_path):
    tray, _ = make_photo(["normal"] * 14, random.Random(5))
    photo = cv2.imencode(".png", tray)[1].tobytes()
    grader = Grader([("defect", 0.9)] + [("premium", 0.95)] * 40)
    client = create_app(tmp_path / "intake.db", grader=grader).test_client()
    csrf, lot = open_lot(client)
    form = {"csrf": csrf, "upload_id": uuid.uuid4().hex, "area": "harvest"}
    page = client.get(client.post(lot + "/photos", data={**form, "photo": (io.BytesIO(photo), "t.png")}).location).text
    found = page.count('<select id="bean_')
    assert found >= 10
    expected = next(grade for grade, limit in LOT_GRADE_LIMITS if 1 / found <= limit)  # one defect in the tray
    assert f"1 of {found} beans it called with confidence look defective" in page and "Low confidence" not in page
    assert re.search(rf'value="{expected}" required checked', page)


def test_capture_files_a_phone_photo_under_a_new_or_recorded_lot(tmp_path):
    client = create_app(tmp_path / "intake.db").test_client()
    csrf, lot = open_lot(client)  # "Delivery 17" already exists
    page = client.get("/capture").text
    assert 'capture="environment"' in page and 'data-chunked="false"' in page
    assert '<option value="Delivery 17">' in page and "1 recorded lot." in page
    assert "Capture</a>" in client.get("/").text and "Capture a tray" in client.get("/").text
    existing = client.post("/capture/lot", data={"csrf": csrf, "name": "Delivery 17"}).json
    assert existing["photos"] == lot + "/photos"
    assert client.post("/capture/lot", data={"csrf": "wrong", "name": "Delivery 18"}).status_code == 403
    new = client.post("/capture/lot", data={"csrf": csrf, "name": "Delivery 18"}).json
    assert new["photos"] != existing["photos"] and "Delivery 18" in client.get("/").text
    form = {"csrf": csrf, "upload_id": uuid.uuid4().hex, "area": "harvest"}
    review = client.post(new["photos"], data={**form, "photo": (io.BytesIO(encoded_photo()), "IMG_0001.jpg")})
    assert review.status_code == 303 and "Label this lot" in client.get(review.location).text
    assert "Delivery 18 · Harvesting" in client.get(review.location).text
