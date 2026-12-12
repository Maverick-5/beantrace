"""Single-roastery photo inspection and lot records."""

from __future__ import annotations

import argparse
import io
import json
import os
import secrets
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import qrcode
from flask import Flask, Response, abort, g, redirect, render_template, request, url_for
from PIL import Image, ImageOps, UnidentifiedImageError

from . import accounts
from .classes import AREAS, CLASS_NAMES, LOT_GRADES, area_labels, lot_grade_guide
from .demo import demo
from .grade import assess_lot, grade_sample, latest_lot_grades, model_summary, review_crops
from .register import FIELDS, details_for, grade_date, register_page, report_page, save_details
from .segment import RETAKE_REASONS, check_tray, find_background, find_beans

SCHEMA = """
CREATE TABLE IF NOT EXISTS lots (
    id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inspections (
    id TEXT PRIMARY KEY, lot TEXT NOT NULL REFERENCES lots(id), created TEXT NOT NULL,
    photo BLOB NOT NULL, overview BLOB NOT NULL, model TEXT, missed INTEGER,
    note TEXT NOT NULL DEFAULT '', saved TEXT
);
CREATE TABLE IF NOT EXISTS crops (
    inspection TEXT NOT NULL REFERENCES inspections(id), idx INTEGER NOT NULL,
    image BLOB NOT NULL, box TEXT NOT NULL, suggested TEXT, reviewed TEXT,
    PRIMARY KEY(inspection, idx)
);
CREATE INDEX IF NOT EXISTS inspections_lot ON inspections(lot, created);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value BLOB NOT NULL);
"""
# Columns added after the first pilot databases were created.
MIGRATIONS = (
    ("inspections", "grade_model", "TEXT"),
    ("crops", "grade", "TEXT"),
    ("crops", "grade_p", "REAL"),
    ("inspections", "reviewer", "TEXT"),
    ("inspections", "touching", "REAL"),
    ("inspections", "area", "TEXT"),
    ("inspections", "tray_check", "TEXT"),
    ("inspections", "quality", "TEXT"),
    ("inspections", "model_quality", "TEXT"),
)


def choices_for(area):
    """Labels a reviewer may save for an inspection in this area (None: from before areas existed)."""
    return (*area_labels(area), "uncertain", "not_a_bean")


def lot_name_field():
    name = request.form.get("name", "").strip()
    if not 1 <= len(name) <= 100:
        abort(400, "Enter a lot identifier of 1 to 100 characters.")
    return name


def capture_page(lots, cloud=False):
    """The phone capture page: camera first, then an existing or new lot and the area."""
    user = g.get("user")
    return render_template(
        "capture.html",
        lots=lots,
        areas=AREAS,
        upload_id=uuid.uuid4().hex,
        default_area=getattr(user, "default_area", "") or "",
        cloud=cloud,
    )


def uploaded_area():
    area = request.form.get("area")
    if area not in AREAS:
        abort(400, "Reopen the lot and choose Harvesting or Roasting.")
    return area


def area_view(records, area):
    """Lot page content: the latest lot label per area, and one area's inspections or the area choice
    with older unassigned inspections."""
    area = area if area in AREAS else None
    records = [dict(r) for r in records]
    counts = {key: sum(r["area"] == key for r in records) for key in AREAS}
    return {
        "area": area,
        "area_counts": counts,
        "drafts": [r for r in records if not r["saved"] and r["area"]],
        "latest": latest_lot_grades(reversed(records)),  # records come newest first
        "records": [r for r in records if r["area"] == area],
        "guide": lot_grade_guide(area),
    }


def review_form(indices, area, assessment):
    """The reviewer's decision on the model's lot label, their assessment and, when they chose to label
    single beans, a label per crop and the missed count.

    The reviewer confirms the model's label or picks another; changing it needs their own written
    assessment. Returns a dict with quality, model_quality, labels (None for unlabelled crops), missed, note.
    """
    quality = request.form.get("quality")
    note = request.form.get("note", "").strip()
    model_quality = assessment["grade"] if assessment else None
    if quality not in LOT_GRADES or len(note) > 2000:
        abort(400, "Confirm the model's lot label or choose another, and limit your assessment to 2,000 characters.")
    if model_quality and quality != model_quality and not note:
        abort(400, "You changed the model's lot label. Write your own assessment to say why.")
    decision = {"quality": quality, "model_quality": model_quality, "note": note}
    if not request.form.get("label_beans"):
        return {**decision, "labels": [None] * len(indices), "missed": None}
    labels = [request.form.get(f"bean_{i}") for i in indices]
    missed = request.form.get("missed", type=int)
    if any(label not in choices_for(area) for label in labels) or missed is None or not 0 <= missed <= 100_000:
        abort(400, "To save bean labels, label every crop and enter how many beans the cropper missed.")
    return {**decision, "labels": labels, "missed": missed}


def review_page(area, crops, labels):
    """Template fields shared by the local and hosted review pages."""
    grades = model_summary(crops)
    labelled = [x for x in labels if x]
    return {
        "retake_reasons": RETAKE_REASONS,
        "crops": crops,
        "choices": choices_for(area),
        "area_name": AREAS.get(area),
        "counts": grade_sample(x for x in labelled if x in CLASS_NAMES),
        "beans_labelled": bool(labelled),
        "grades": grades,
        "assessment": assess_lot(grades),
        "lot_grades": LOT_GRADES,
        "guide": lot_grade_guide(area),
        "uncertain": labelled.count("uncertain"),
        "rejected": labelled.count("not_a_bean"),
    }


def analyse_tray(image, area, predictor=None, grader=None):
    """Crop the beans, check the photo, and run the models only when the photo passes.

    Returns (beans, check, suggestions, grades). A failed check leaves every
    suggestion and model call empty: calls on bad crops look confident and mislead.
    Suggestions and calls stay within the area.
    """
    background = find_background(image)
    beans = find_beans(image, background=background)
    check = check_tray(image, beans, background)
    suggestions, grades = [None] * len(beans), [(None, None)] * len(beans)
    # The SCA defect model is trained on green beans, so it only advises in harvesting.
    if predictor and check.ok and area == "harvest":
        allowed = area_labels(area)
        suggestions = [s if s in allowed else None for s in predictor(beans)]
    if grader and check.ok:
        grades = grader(beans, area)
    return beans, check, suggestions, grades


def review_context(record):
    """Template fields for a stored inspection: the photo check as a dict and the retake reasons."""
    r = {"area": None, **record}
    check = r.pop("tray_check", None)
    r["check"] = json.loads(check) if isinstance(check, str) else check
    return r


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def jpeg(image):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise ValueError("Could not encode tray image")
    return data.tobytes()


def read_tray(file):
    try:
        with Image.open(file) as source:
            if source.format not in {"JPEG", "PNG", "WEBP"} or source.width * source.height > 32_000_000:
                abort(400, "Choose a JPEG, PNG or WebP photo up to 32 megapixels.")
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((1600, 1600))
            return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        abort(400, "This photo could not be read. Try a smaller JPEG or PNG.")


def migrate(conn):
    conn.executescript(SCHEMA)
    for table, column, kind in MIGRATIONS:
        if column not in {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
    conn.commit()


class SqliteKV:
    """Append-only key store in the intake database, used for user accounts."""

    def __init__(self, database):
        self.database = database

    def _connect(self):
        return closing(sqlite3.connect(self.database, timeout=15))

    def read(self, key):
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def put_once(self, key, value):
        with self._connect() as conn, conn:
            conn.execute("INSERT INTO kv VALUES (?,?) ON CONFLICT(key) DO NOTHING", (key, value))

    def keys(self, prefix):
        with self._connect() as conn:
            rows = conn.execute("SELECT key FROM kv WHERE substr(key, 1, ?) = ?", (len(prefix), prefix)).fetchall()
        return [r[0] for r in rows]


def create_app(database, predictor=None, password=None, grader=None):
    """Intake app. predictor suggests defect labels; grader adds advisory grades and never sets a label."""
    app = Flask(__name__)
    # A stable key keeps phone sessions across restarts; otherwise users sign in again.
    secret = os.environ.get("BEANTRACE_SESSION_KEY") or secrets.token_hex(32)
    app.config.update(
        SECRET_KEY=secret,
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,
        SESSION_COOKIE_SAMESITE="Lax",
        MAX_FORM_PARTS=1000,
    )
    database = Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as conn:
        migrate(conn)

    def db():
        if "db" not in g:
            g.db = sqlite3.connect(database, timeout=15)
            g.db.row_factory = sqlite3.Row
            g.db.execute("PRAGMA foreign_keys=ON")
        return g.db

    @app.teardown_appcontext
    def close_db(_error):
        if "db" in g:
            g.db.close()

    store = SqliteKV(database)
    app.add_template_filter(grade_date)
    app.config["BEAN_GRADING"] = grader is not None
    if password:
        app.register_blueprint(demo)
        accounts.install(app, store, password, secret)
    else:
        accounts.install_open(app)

    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(413)
    def show_error(error):
        return render_template("error.html", error=error), error.code

    def one(sql, args):
        row = db().execute(sql, args).fetchone()
        if row is None:
            abort(404)
        return row

    @app.get("/")
    def home():
        lots = db().execute("SELECT id, name FROM lots ORDER BY created DESC, rowid DESC")
        rows = db().execute(
            "SELECT id, lot, area, quality, model_quality, saved, saved AS graded FROM inspections ORDER BY rowid"
        )
        return register_page(lots, rows, store=store)

    def open_or_create_lot(name):
        with db():
            db().execute(
                "INSERT INTO lots VALUES (?,?,?) ON CONFLICT(name) DO NOTHING", (uuid.uuid4().hex, name, now())
            )
        return one("SELECT id FROM lots WHERE name=?", (name,))["id"]

    @app.post("/lots")
    def new_lot():
        return redirect(url_for("lot", lot_id=open_or_create_lot(lot_name_field())), code=303)

    @app.get("/capture")
    def capture():
        lots = db().execute("SELECT id, name FROM lots ORDER BY created DESC, rowid DESC").fetchall()
        return capture_page(lots)

    @app.post("/capture/lot")
    def capture_lot():
        """Open or create the lot a captured photo goes to; the page then uploads the photo there."""
        lot_id = open_or_create_lot(lot_name_field())
        return {"lot": lot_id, "photos": url_for("upload", lot_id=lot_id)}

    @app.post("/lots/<lot_id>/details")
    def edit_details(lot_id):
        one("SELECT id FROM lots WHERE id=?", (lot_id,))
        return save_details(store, lot_id)

    @app.get("/lots/<lot_id>/report")
    def report(lot_id):
        info = one("SELECT id, name FROM lots WHERE id=?", (lot_id,))
        rows = db().execute(
            "SELECT id, created, saved, area, quality, model_quality, saved AS graded, reviewer AS by, note "
            "FROM inspections WHERE lot=? ORDER BY rowid DESC",
            (lot_id,),
        )
        return report_page(info, rows, details_for(store, lot_id))

    @app.get("/lots/<lot_id>")
    def lot(lot_id):
        info = one("SELECT * FROM lots WHERE id=?", (lot_id,))
        records = (
            db()
            .execute(
                "SELECT id, created, saved, area, quality, model_quality, saved AS graded FROM inspections WHERE lot=? "
                "ORDER BY rowid DESC",
                (lot_id,),
            )
            .fetchall()
        )
        return render_template(
            "lot.html",
            lot=info,
            details=details_for(store, lot_id),
            fields=FIELDS,
            areas=AREAS,
            upload_id=uuid.uuid4().hex,
            **area_view(records, request.args.get("area")),
        )

    @app.get("/lots/<lot_id>/qr.png")
    def qr(lot_id):
        one("SELECT id FROM lots WHERE id=?", (lot_id,))
        stream = io.BytesIO()
        qrcode.make(url_for("lot", lot_id=lot_id, _external=True)).save(stream, format="PNG")
        return Response(stream.getvalue(), mimetype="image/png")

    @app.post("/lots/<lot_id>/photos")
    def upload(lot_id):
        one("SELECT id FROM lots WHERE id=?", (lot_id,))
        try:
            record_id = uuid.UUID(request.form.get("upload_id", "")).hex
        except ValueError:
            abort(400, "Reopen the lot and select a photo.")
        dest = url_for("review", record_id=record_id)
        existing = db().execute("SELECT lot FROM inspections WHERE id=?", (record_id,)).fetchone()
        if existing:
            if existing["lot"] != lot_id:
                abort(400)
            return redirect(dest, code=303)
        file = request.files.get("photo")
        if not file:
            abort(400, "Select a tray photo.")
        area = uploaded_area()
        original = file.read()
        image = read_tray(io.BytesIO(original))
        beans, check, suggestions, grades = analyse_tray(image, area, predictor, grader)
        rows = []
        overview = image.copy()
        for bean, suggestion, (grade, grade_p) in zip(beans, suggestions, grades, strict=True):
            x, y, w, h = bean.bbox
            cv2.rectangle(overview, (x, y), (x + w - 1, y + h - 1), (42, 118, 32), 2)
            cv2.putText(
                overview, str(bean.index + 1), (x, max(y + 13, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (14, 15, 12), 3
            )
            cv2.putText(
                overview, str(bean.index + 1), (x, max(y + 13, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1
            )
            rows.append((record_id, bean.index, jpeg(bean.image), json.dumps(bean.bbox), suggestion, grade, grade_p))
        with db():
            cursor = db().execute(
                "INSERT INTO inspections (id,lot,created,photo,overview,model,grade_model,touching,area,tray_check) "
                "VALUES (?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO NOTHING",
                (
                    record_id,
                    lot_id,
                    now(),
                    original,
                    jpeg(overview),
                    predictor.version if predictor and area == "harvest" else None,
                    grader.version if grader else None,
                    check.touching,
                    area,
                    json.dumps(check.as_dict()),
                ),
            )
            if cursor.rowcount:
                db().executemany(
                    "INSERT INTO crops (inspection,idx,image,box,suggested,grade,grade_p) VALUES (?,?,?,?,?,?,?)", rows
                )
            elif one("SELECT lot FROM inspections WHERE id=?", (record_id,))["lot"] != lot_id:
                abort(400)
        return redirect(dest, code=303)

    @app.route("/inspections/<record_id>", methods=["GET", "POST"])
    def review(record_id):
        record = one(
            "SELECT i.id,i.lot,i.created,i.saved,i.missed,i.note,i.model,i.grade_model,i.reviewer AS by,"
            "i.touching,i.area,i.tray_check,i.quality,i.model_quality,l.name FROM inspections i "
            "JOIN lots l ON l.id=i.lot WHERE i.id=?",
            (record_id,),
        )
        crops = (
            db()
            .execute(
                "SELECT idx, suggested, reviewed, grade, grade_p FROM crops WHERE inspection=? ORDER BY idx",
                (record_id,),
            )
            .fetchall()
        )
        if request.method == "POST" and not record["saved"]:
            assessment = assess_lot(model_summary(review_crops(crops)))
            d = review_form([crop["idx"] for crop in crops], record["area"], assessment)
            with db():
                locked = db().execute(
                    "UPDATE inspections SET saved=?, missed=?, note=?, reviewer=?, quality=?, model_quality=? "
                    "WHERE id=? AND saved IS NULL",
                    (now(), d["missed"], d["note"], g.user.username, d["quality"], d["model_quality"], record_id),
                )
                if locked.rowcount:
                    db().executemany(
                        "UPDATE crops SET reviewed=? WHERE inspection=? AND idx=?",
                        [(label, record_id, crop["idx"]) for label, crop in zip(d["labels"], crops, strict=True)],
                    )
        if request.method == "POST":
            return redirect(url_for("review", record_id=record_id), code=303)
        labels = [c["reviewed"] for c in crops]
        return render_template(
            "review.html", r=review_context(record), **review_page(record["area"], review_crops(crops), labels)
        )

    def record_deletion(kind, lot_id, name, records):
        event = {"kind": kind, "lot": lot_id, "name": name, "records": records, "by": g.user.username, "at": now()}
        SqliteKV(database).put_once(f"deletions/{accounts.stamp()}", json.dumps(event).encode())

    @app.route("/lots/<lot_id>/delete", methods=["GET", "POST"])
    def delete_lot(lot_id):
        info = one("SELECT * FROM lots WHERE id=?", (lot_id,))
        records = [r["id"] for r in db().execute("SELECT id FROM inspections WHERE lot=? ORDER BY rowid", (lot_id,))]
        if request.method == "GET":
            back = url_for("lot", lot_id=lot_id)
            return render_template("delete.html", kind="lot", name=info["name"], count=len(records), back=back)
        record_deletion("lot", lot_id, info["name"], records)
        with db():
            db().execute("DELETE FROM crops WHERE inspection IN (SELECT id FROM inspections WHERE lot=?)", (lot_id,))
            db().execute("DELETE FROM inspections WHERE lot=?", (lot_id,))
            prefix = f"details/{lot_id}/"
            db().execute("DELETE FROM kv WHERE substr(key, 1, ?) = ?", (len(prefix), prefix))
            db().execute("DELETE FROM lots WHERE id=?", (lot_id,))
        return redirect(url_for("home", notice="deleted"), 303)

    @app.route("/inspections/<record_id>/delete", methods=["GET", "POST"])
    def delete_inspection(record_id):
        row = one(
            "SELECT i.id,i.lot,i.created,l.name FROM inspections i JOIN lots l ON l.id=i.lot WHERE i.id=?", (record_id,)
        )
        if request.method == "GET":
            back = url_for("review", record_id=record_id)
            return render_template(
                "delete.html", kind="inspection", name=row["name"], created=row["created"], back=back
            )
        record_deletion("inspection", row["lot"], row["name"], [record_id])
        with db():
            db().execute("DELETE FROM crops WHERE inspection=?", (record_id,))
            db().execute("DELETE FROM inspections WHERE id=?", (record_id,))
        return redirect(url_for("lot", lot_id=row["lot"], notice="deleted"), 303)

    @app.get("/inspections/<record_id>/image/<kind>")
    def tray_image(record_id, kind):
        if kind == "original":
            blob = one("SELECT photo FROM inspections WHERE id=?", (record_id,))["photo"]
            with Image.open(io.BytesIO(blob)) as photo:
                mime = Image.MIME[photo.format]
            return Response(blob, mimetype=mime)
        if kind == "overview":
            blob = one("SELECT overview FROM inspections WHERE id=?", (record_id,))["overview"]
        elif kind.isascii() and kind.isdigit() and len(kind) < 8:
            blob = one("SELECT image FROM crops WHERE inspection=? AND idx=?", (record_id, int(kind)))["image"]
        else:
            abort(404)
        return Response(blob, mimetype="image/jpeg")

    return app


def main():
    from waitress import serve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("data/intake.sqlite3"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", type=Path, help="A trusted defect best.pt from beantrace-train")
    parser.add_argument(
        "--grade-checkpoint",
        type=Path,
        help="A trusted bean model: best.pt from beantrace-public, or an exported .onnx (default: models/bean.onnx)",
    )
    parser.add_argument("--no-grade-model", action="store_true", help="Do not show good/defect model calls")
    args = parser.parse_args()
    password = os.environ.get("BEANTRACE_PASSWORD")
    if args.host not in {"localhost", "127.0.0.1", "::1"} and not password:
        parser.error("Set BEANTRACE_PASSWORD for a shared-network intake server.")
    predictor = None
    if args.checkpoint:
        from .predict import DefectModel

        predictor = DefectModel(args.checkpoint)
    grader = None
    from .cloud import bundled_bean_model

    grade_path = args.grade_checkpoint or bundled_bean_model()
    if grade_path and not args.no_grade_model:
        from .predict import GradeModel, OnnxGradeModel

        grader = OnnxGradeModel(grade_path) if grade_path.suffix == ".onnx" else GradeModel(grade_path)
    serve(
        create_app(args.database, predictor, password, grader),
        host=args.host,
        port=args.port,
        max_request_body_size=16 * 1024 * 1024,
    )


if __name__ == "__main__":
    main()
