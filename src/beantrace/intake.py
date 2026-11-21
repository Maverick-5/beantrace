"""Single-roastery photo inspection and lot records."""

from __future__ import annotations

import argparse
import hmac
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
from flask import Flask, Response, abort, g, redirect, render_template, request, session, url_for
from PIL import Image, ImageOps, UnidentifiedImageError

from .classes import CLASS_NAMES
from .grade import grade_sample
from .segment import find_beans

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
"""
CHOICES = (*CLASS_NAMES, "uncertain", "not_a_bean")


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


def create_app(database, predictor=None, password=None):
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=secrets.token_bytes(32),
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,
        SESSION_COOKIE_SAMESITE="Lax",
        MAX_FORM_PARTS=1000,
    )
    database = Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as conn:
        conn.executescript(SCHEMA)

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

    @app.before_request
    def check_form():
        if password:
            auth = request.authorization
            if (
                not auth
                or auth.username != "roaster"
                or not hmac.compare_digest((auth.password or "").encode(), password.encode())
            ):
                return Response("Roastery sign-in required.", 401, {"WWW-Authenticate": 'Basic realm="BeanTrace"'})
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(32)
        if request.method == "POST" and not hmac.compare_digest(
            session["csrf"].encode(), request.form.get("csrf", "").encode()
        ):
            abort(403, "Reload the page and submit the form again.")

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
        lots = (
            db()
            .execute(
                "SELECT l.*, count(i.id) AS n FROM lots l LEFT JOIN inspections i ON i.lot=l.id "
                "GROUP BY l.id ORDER BY l.created DESC, l.rowid DESC"
            )
            .fetchall()
        )
        return render_template("home.html", lots=lots)

    @app.post("/lots")
    def new_lot():
        name = request.form.get("name", "").strip()
        if not 1 <= len(name) <= 100:
            abort(400, "Enter a lot identifier of 1 to 100 characters.")
        with db():
            db().execute(
                "INSERT INTO lots VALUES (?,?,?) ON CONFLICT(name) DO NOTHING", (uuid.uuid4().hex, name, now())
            )
        lot_id = one("SELECT id FROM lots WHERE name=?", (name,))["id"]
        return redirect(url_for("lot", lot_id=lot_id), code=303)

    @app.get("/lots/<lot_id>")
    def lot(lot_id):
        info = one("SELECT * FROM lots WHERE id=?", (lot_id,))
        records = (
            db()
            .execute("SELECT id, created, saved FROM inspections WHERE lot=? ORDER BY rowid DESC", (lot_id,))
            .fetchall()
        )
        return render_template("lot.html", lot=info, records=records, upload_id=uuid.uuid4().hex)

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
        original = file.read()
        image = read_tray(io.BytesIO(original))
        beans = find_beans(image)
        suggestions = predictor(beans) if predictor else [None] * len(beans)
        rows = []
        overview = image.copy()
        for bean, suggestion in zip(beans, suggestions, strict=True):
            x, y, w, h = bean.bbox
            cv2.rectangle(overview, (x, y), (x + w - 1, y + h - 1), (42, 118, 32), 2)
            cv2.putText(
                overview, str(bean.index + 1), (x, max(y + 13, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (14, 15, 12), 3
            )
            cv2.putText(
                overview, str(bean.index + 1), (x, max(y + 13, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1
            )
            rows.append((record_id, bean.index, jpeg(bean.image), json.dumps(bean.bbox), suggestion))
        with db():
            cursor = db().execute(
                "INSERT INTO inspections (id,lot,created,photo,overview,model) VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(id) DO NOTHING",
                (record_id, lot_id, now(), original, jpeg(overview), predictor.version if predictor else None),
            )
            if cursor.rowcount:
                db().executemany("INSERT INTO crops (inspection,idx,image,box,suggested) VALUES (?,?,?,?,?)", rows)
            elif one("SELECT lot FROM inspections WHERE id=?", (record_id,))["lot"] != lot_id:
                abort(400)
        return redirect(dest, code=303)

    @app.route("/inspections/<record_id>", methods=["GET", "POST"])
    def review(record_id):
        record = one(
            "SELECT i.id,i.lot,i.created,i.saved,i.missed,i.note,i.model,l.name FROM inspections i "
            "JOIN lots l ON l.id=i.lot WHERE i.id=?",
            (record_id,),
        )
        crops = (
            db()
            .execute("SELECT idx, suggested, reviewed FROM crops WHERE inspection=? ORDER BY idx", (record_id,))
            .fetchall()
        )
        if request.method == "POST" and not record["saved"]:
            labels = [request.form.get(f"bean_{crop['idx']}") for crop in crops]
            missed = request.form.get("missed", type=int)
            note = request.form.get("note", "").strip()
            if (
                any(label not in CHOICES for label in labels)
                or missed is None
                or not 0 <= missed <= 100_000
                or len(note) > 2000
            ):
                abort(400, "Review each crop, enter a valid missed count and limit notes to 2,000 characters.")
            with db():
                locked = db().execute(
                    "UPDATE inspections SET saved=?, missed=?, note=? WHERE id=? AND saved IS NULL",
                    (now(), missed, note, record_id),
                )
                if locked.rowcount:
                    db().executemany(
                        "UPDATE crops SET reviewed=? WHERE inspection=? AND idx=?",
                        [(label, record_id, crop["idx"]) for label, crop in zip(labels, crops, strict=True)],
                    )
        if request.method == "POST":
            return redirect(url_for("review", record_id=record_id), code=303)
        labels = [c["reviewed"] for c in crops]
        return render_template(
            "review.html",
            r=record,
            crops=crops,
            choices=CHOICES,
            counts=grade_sample(x for x in labels if x in CLASS_NAMES),
            uncertain=labels.count("uncertain"),
            rejected=labels.count("not_a_bean"),
        )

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
    args = parser.parse_args()
    password = os.environ.get("BEANTRACE_PASSWORD")
    if args.host not in {"localhost", "127.0.0.1", "::1"} and not password:
        parser.error("Set BEANTRACE_PASSWORD for a shared-network intake server.")
    predictor = None
    if args.checkpoint:
        from .predict import DefectModel

        predictor = DefectModel(args.checkpoint)
    serve(
        create_app(args.database, predictor, password),
        host=args.host,
        port=args.port,
        max_request_body_size=16 * 1024 * 1024,
    )


if __name__ == "__main__":
    main()
