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
from beantrace.intake import create_app
from scripts.make_synthetic import make_photo


def encoded_photo():
    tray, _ = make_photo(["normal", "normal"], random.Random(17))
    ok, data = cv2.imencode(".png", tray)
    assert ok
    return data.tobytes()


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
    qr = cv2.imdecode(np.frombuffer(qr_png, np.uint8), cv2.IMREAD_GRAYSCALE)
    decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(qr)
    assert decoded == "http://localhost" + lot
    upload = {"csrf": csrf, "upload_id": uuid.uuid4().hex}
    photo = encoded_photo()
    draft = client.post(lot + "/photos", data={**upload, "photo": (io.BytesIO(photo), "tray.png")}).location
    assert client.post(lot + "/photos", data=upload).location == draft
    assert client.get(draft + "/image/original").data == photo
    assert client.get(draft + "/image/0").mimetype == "image/jpeg"
    assert client.post(draft, data={"csrf": csrf, "missed": 0}).status_code == 400
    form = {"csrf": csrf, "bean_0": "broken", "bean_1": "not_a_bean", "missed": 1, "note": "Check next delivery"}
    assert client.post(draft, data=form).status_code == 303
    client.post(draft, data={**form, "bean_0": "normal"})
    reopened = create_app(path).test_client()
    assert draft in reopened.get(lot).text
    saved = reopened.get(draft).text
    assert "1 of 1 classified bean flagged" in saved and "Check next delivery" in saved
    assert "1 rejected crop" in saved and "1 missed bean" in saved
    out = tmp_path / "dataset"
    export(path, out)
    [sample] = read_labels(out / "labels.csv")
    assert sample.path.is_file() and sample.label == "broken"
    assert ",2,1,1,test fixture" in (out / "trays.csv").read_text()
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT suggested,reviewed FROM crops ORDER BY idx").fetchall() == [
            ("normal", "broken"),
            ("normal", "not_a_bean"),
        ]


def test_manual_intake_and_unreadable_upload(tmp_path):
    client = create_app(tmp_path / "intake.db").test_client()
    csrf, lot = open_lot(client)
    form = {"csrf": csrf, "upload_id": uuid.uuid4().hex}
    bad = client.post(lot + "/photos", data={**form, "photo": (io.BytesIO(b"x"), "tray.jpg")})
    assert bad.status_code == 400
    draft = client.post(lot + "/photos", data={**form, "photo": (io.BytesIO(encoded_photo()), "tray.png")}).location
    assert "Manual labelling" in client.get(draft).text
    assert "Suggested normal" not in client.get(draft).text
    assert client.post("/lots", data={"name": "unrelated"}).status_code == 403


def test_private_roastery_access(tmp_path):
    client = create_app(tmp_path / "intake.db", password="fixture-pass").test_client()
    assert client.get("/").status_code == 401
    assert client.get("/", auth=("roaster", "fixture-pass")).status_code == 200
