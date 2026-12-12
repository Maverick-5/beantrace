"""Hosted intake (Cloud Run + R2, or Vercel + Blob). Lots, trays and reviews have immutable private keys."""

import hashlib
import io
import json
import os
import re
import uuid
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import cv2
import qrcode
from flask import Flask, Response, abort, g, redirect, render_template, request, url_for

try:
    from vercel.headers import set_headers as register_headers
except ImportError:  # tests and local tools run without the Vercel SDK

    def register_headers(headers):
        pass


from . import accounts
from .classes import AREAS, LOT_GRADES
from .demo import demo, preview_app
from .grade import assess_lot, model_summary, review_crops
from .intake import (
    analyse_tray,
    area_view,
    capture_page,
    jpeg,
    lot_name_field,
    now,
    read_tray,
    review_context,
    review_form,
    review_page,
    uploaded_area,
)
from .register import FIELDS, details_for, grade_date, register_page, report_page, save_details
from .segment import square_pad

ID = re.compile(r"[a-f0-9]{32}")
CHUNK = 1024 * 1024
MAX_PHOTO = 16 * CHUNK


def blob_credential_kind():
    """Which kind of credential the Blob SDK resolves ("oidc" or "read_write"). Never returns the credential."""
    try:
        from vercel.blob._internal.credentials import default_sync_credentials

        kind = getattr(default_sync_credentials().kind, "value", None)
    except Exception:  # a private SDK function; this log must never affect storage
        kind = None
    return kind if kind in {"oidc", "read_write"} else "unknown"


class PrivateBlobs:
    def __init__(self):
        from vercel.blob import sync

        self.sdk = sync
        self.logged_kind = None

    def log_credential_kind(self):
        kind = blob_credential_kind()
        if kind != self.logged_kind:
            self.logged_kind = kind
            print(f"Blob credential kind: {kind}", flush=True)

    def read(self, key):
        from vercel.blob import BlobNotFoundError

        self.log_credential_kind()
        try:
            self.sdk.head_blob(key)
            return self.sdk.get_blob(key, access="private").body
        except BlobNotFoundError:
            return None

    def put_once(self, key, body):
        from vercel.blob import BlobError

        self.log_credential_kind()
        try:
            self.sdk.put_blob(key, body, access="private", allow_overwrite=False, cache_control_max_age=60)
        except BlobError:
            # A concurrent writer or a retried completed upload may own this immutable key.
            if self.read(key) is None:
                raise

    def keys(self, prefix):
        self.log_credential_kind()
        return [blob.pathname for blob in self.sdk.query_blobs(prefix=prefix)]

    def delete(self, keys):
        self.log_credential_kind()
        keys = list(keys)
        for start in range(0, len(keys), 1000):
            self.sdk.delete_blob(keys[start : start + 1000])


class S3Blobs:
    """Private objects in an S3-compatible bucket (Cloudflare R2 on the container deployment).

    Same contract as PrivateBlobs: keys are immutable, put_once never overwrites.
    """

    def __init__(self, bucket, *, endpoint_url=None, region=None, client=None):
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "s3",
                endpoint_url=endpoint_url or None,
                region_name=region or "auto",
                config=Config(retries={"max_attempts": 4, "mode": "standard"}),
            )
        self.client = client
        self.bucket = bucket

    @staticmethod
    def _code(error):
        return str(getattr(error, "response", {}).get("Error", {}).get("Code", ""))

    def read(self, key):
        try:
            return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except self.client.exceptions.NoSuchKey:
            return None
        except Exception as error:
            if self._code(error) in {"404", "NoSuchKey", "NotFound"}:
                return None
            raise

    def put_once(self, key, body):
        try:
            # Conditional write: R2 and S3 refuse the put when the key already exists.
            self.client.put_object(Bucket=self.bucket, Key=key, Body=body, IfNoneMatch="*")
        except Exception as error:
            # A concurrent writer or a retried completed upload may own this immutable key.
            if self._code(error) not in {"412", "PreconditionFailed", "409", "ConditionalRequestConflict"}:
                raise
            if self.read(key) is None:
                raise

    def keys(self, prefix):
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix)
        return [item["Key"] for page in pages for item in page.get("Contents", [])]

    def delete(self, keys):
        keys = list(keys)
        for start in range(0, len(keys), 1000):
            batch = [{"Key": key} for key in keys[start : start + 1000]]
            self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": batch, "Quiet": True})


def photo_archive(raw, area, predictor=None, grader=None):
    image = read_tray(io.BytesIO(raw))
    beans, check, suggestions, grades = analyse_tray(image, area, predictor, grader)
    overview = image.copy()
    stream = io.BytesIO()
    manifest = {
        "created": now(),
        "area": area,
        "model": predictor.version if predictor and area == "harvest" else None,
        "grade_model": grader.version if grader else None,
        "touching": check.touching,
        "tray_check": check.as_dict(),
        "crops": [],
        "size": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    with ZipFile(stream, "w", ZIP_STORED) as z:
        for bean, suggestion, (grade, grade_p) in zip(beans, suggestions, grades, strict=True):
            x, y, w, h = bean.bbox
            cv2.rectangle(overview, (x, y), (x + w - 1, y + h - 1), (42, 118, 32), 2)
            for color, width in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
                cv2.putText(overview, str(bean.index + 1), (x, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, width)
            crop = cv2.resize(square_pad(bean.image), (224, 224), interpolation=cv2.INTER_AREA)
            z.writestr(f"crops/{bean.index}.jpg", jpeg(crop))
            manifest["crops"].append(
                {"idx": bean.index, "suggested": suggestion, "box": bean.bbox, "grade": grade, "grade_p": grade_p}
            )
        z.writestr("overview.jpg", jpeg(overview))
        z.writestr("manifest.json", json.dumps(manifest))
    return stream.getvalue()


def vercel_client():
    """The visitor's address. Vercel sets x-real-ip and overwrites x-forwarded-for at its edge."""
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return request.headers.get("x-real-ip") or forwarded or request.remote_addr or "unknown"


def create_cloud(store, password, secret, predictor=None, grader=None, *, proxy_hops=0):
    """The hosted app. proxy_hops > 0 trusts that many proxies' X-Forwarded-For/-Proto (Cloud Run: 1).

    With proxy_hops 0 the app trusts Vercel's edge headers, as on the original deployment.
    """
    if not password or not secret:
        raise ValueError("Hosted intake requires an operator password and a session key")
    app = Flask(__name__)
    if proxy_hops:
        from werkzeug.middleware.proxy_fix import ProxyFix

        # remote_addr becomes the address the trusted proxy saw; QR links keep https.
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=proxy_hops, x_proto=proxy_hops)
    app.register_blueprint(demo)
    app.add_template_filter(grade_date)
    app.config["BEAN_GRADING"] = grader is not None
    app.config.update(
        SECRET_KEY=secret,
        MAX_CONTENT_LENGTH=4_000_000,
        SESSION_COOKIE_SECURE=True,
        SESSION_COOKIE_SAMESITE="Lax",
        PERMANENT_SESSION_LIFETIME=timedelta(hours=12),
        SESSION_REFRESH_EACH_REQUEST=False,
    )

    @app.before_request
    def blob_credentials():
        # The Blob SDK reads Vercel's short-lived OIDC token from the request headers registered here.
        # Without BLOB_STORE_ID it keeps using BLOB_READ_WRITE_TOKEN.
        register_headers(dict(request.headers))

    # Rotating the operator password also invalidates previously issued operator login cookies.
    client = accounts.remote_address if proxy_hops else vercel_client
    accounts.install(app, store, password, secret, client_address=client)

    @app.after_request
    def private(response):
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def valid(value):
        if not ID.fullmatch(value):
            abort(404)
        return value

    def record_key(record_id):
        parts = record_id.split(".")
        if len(parts) != 2:
            abort(404)
        return f"trays/{valid(parts[0])}/{valid(parts[1])}"

    def require(key):
        value = store.read(key)
        if value is None:
            abort(404)
        return value

    def lot_name(lot_id):
        return require(f"lots/{valid(lot_id)}").decode()

    @lru_cache(maxsize=3)
    def archive(key):
        return require(key + "/tray.zip")

    def listing(lot_id=None):
        """Trays with whether they are saved and, from the empty label marker keys, their lot label.

        Markers (trays/<lot>/<tray>/quality/<area>/<label>/<saved digits>/<model's label or "none">) let the
        register show labels
        without reading every review.
        """
        prefix = "trays/" if lot_id is None else f"trays/{valid(lot_id)}/"
        files = set(store.keys(prefix))
        marks = {}
        for key in files:
            parts = key.split("/")
            if len(parts) == 8 and parts[3] == "quality" and parts[4] in AREAS and parts[5] in LOT_GRADES:
                model = parts[7] if parts[7] in LOT_GRADES else None
                marks[parts[1] + "." + parts[2]] = {
                    "area": parts[4],
                    "quality": parts[5],
                    "graded": parts[6],
                    "model_quality": model,
                }
        rows = []
        for key in sorted(files):
            if key.endswith("/tray.zip"):
                _, lot, tray, _ = key.split("/")
                rid = lot + "." + tray
                saved = f"trays/{lot}/{tray}/review.json" in files
                rows.append({"area": None, **marks.get(rid, {}), "id": rid, "lot": lot, "saved": saved})
        return rows

    @app.get("/")
    def home():
        ids = [key.split("/")[-1] for key in store.keys("lots/")]
        lots = [{"id": lot, "name": lot_name(lot)} for lot in ids]
        return register_page(sorted(lots, key=lambda item: item["name"]), listing(), store=store)

    def open_or_create_lot(name):
        lot_id = hashlib.sha256(name.encode()).hexdigest()[:32]
        store.put_once("lots/" + lot_id, name.encode())
        return lot_id

    @app.post("/lots")
    def new_lot():
        return redirect(url_for("lot", lot_id=open_or_create_lot(lot_name_field())), 303)

    @app.get("/capture")
    def capture():
        lots = [{"id": key.split("/")[-1], "name": lot_name(key.split("/")[-1])} for key in store.keys("lots/")]
        return capture_page(sorted(lots, key=lambda lot: lot["name"]), cloud=True)

    @app.post("/capture/lot")
    def capture_lot():
        """Open or create the lot a captured photo goes to; the page then uploads the photo there in parts."""
        lot_id = open_or_create_lot(lot_name_field())
        return {"lot": lot_id, "photos": url_for("upload", lot_id=lot_id)}

    @app.post("/lots/<lot_id>/details")
    def edit_details(lot_id):
        lot_name(lot_id)
        return save_details(store, lot_id)

    def history(lot_id, *, include_reviews=False):
        rows = listing(lot_id)
        for row in rows:
            key = record_key(row["id"])
            row["created"] = require(key + "/created").decode()
            row["area"] = row["area"] or (store.read(key + "/area") or b"").decode() or None
            if include_reviews and row["saved"]:
                decision = json.loads(require(key + "/review.json"))
                row.update({field: decision.get(field) for field in ("by", "note", "quality", "model_quality")})
                row["graded"] = decision.get("saved")
        return sorted(rows, key=lambda r: r["created"], reverse=True)

    @app.get("/lots/<lot_id>/report")
    def report(lot_id):
        info = {"id": lot_id, "name": lot_name(lot_id)}
        return report_page(info, history(lot_id, include_reviews=True), details_for(store, lot_id))

    @app.get("/lots/<lot_id>")
    def lot(lot_id):
        name = lot_name(lot_id)
        rows = history(lot_id)
        return render_template(
            "lot.html",
            details=details_for(store, lot_id),
            fields=FIELDS,
            lot={"id": lot_id, "name": name},
            areas=AREAS,
            **area_view(rows, request.args.get("area")),
            upload_id=uuid.uuid4().hex,
            cloud=True,
        )

    @app.get("/lots/<lot_id>/qr.png")
    def qr(lot_id):
        lot_name(lot_id)
        stream = io.BytesIO()
        qrcode.make(url_for("lot", lot_id=lot_id, _external=True)).save(stream, format="PNG")
        return Response(stream.getvalue(), mimetype="image/png")

    @app.post("/lots/<lot_id>/parts/<tray>/<int:index>")
    def part(lot_id, tray, index):
        lot_name(lot_id)
        valid(tray)
        data = request.get_data()
        if not 0 <= index < MAX_PHOTO // CHUNK or not 0 < len(data) <= CHUNK:
            abort(400)
        digest = hashlib.sha256(data).hexdigest()
        store.put_once(f"parts/{lot_id}/{tray}/{index}-{digest}", data)
        return {"digest": digest}

    @app.post("/lots/<lot_id>/photos")
    def upload(lot_id):
        lot_name(lot_id)
        tray = valid(request.form.get("upload_id", ""))
        rid = lot_id + "." + tray
        key = record_key(rid)
        if store.read(key + "/tray.zip") is None:
            area = uploaded_area()
            hashes = request.form.getlist("part")
            if not 1 <= len(hashes) <= MAX_PHOTO // CHUNK or any(not re.fullmatch(r"[a-f0-9]{64}", h) for h in hashes):
                abort(400, "Enable JavaScript and choose a JPEG, PNG or WebP photo up to 16 MiB.")
            raw = b"".join(require(f"parts/{lot_id}/{tray}/{i}-{h}") for i, h in enumerate(hashes))
            data = photo_archive(raw, area, predictor, grader)
            # Only publish the tray after its complete, content-addressed original and timestamp exist.
            # Concurrent submissions with the same form ID must refer to the first accepted original.
            spec = json.dumps(hashes).encode()
            store.put_once(key + "/parts.json", spec)
            if require(key + "/parts.json") != spec:
                abort(409, "A different photo already used this form. Reopen the lot.")
            store.put_once(key + "/area", area.encode())
            if require(key + "/area") != area.encode():
                abort(409, "This photo was already filed under the other area. Reopen the lot.")
            store.put_once(key + "/created", now().encode())
            store.put_once(key + "/tray.zip", data)
        return redirect(url_for("review", record_id=rid), 303)

    @app.route("/inspections/<record_id>", methods=["GET", "POST"])
    def review(record_id):
        key = record_key(record_id)
        with ZipFile(io.BytesIO(archive(key))) as z:
            m = json.loads(z.read("manifest.json"))
        saved = store.read(key + "/review.json")
        if request.method == "POST":
            if saved is None:
                calls = review_crops({**c, "reviewed": None} for c in m["crops"])
                d = review_form([c["idx"] for c in m["crops"]], m.get("area"), assess_lot(model_summary(calls)))
                decision = {"record": record_id, **d, "saved": now(), "by": g.user.username}
                store.put_once(key + "/review.json", json.dumps(decision).encode())
                # A concurrent save may have won; index the review that was actually stored.
                stored = json.loads(require(key + "/review.json"))
                if stored.get("quality") in LOT_GRADES and m.get("area") in AREAS:
                    stamp = re.sub(r"\D", "", stored["saved"])[:14]
                    model = stored.get("model_quality") or "none"
                    marker = f"{key}/quality/{m['area']}/{stored['quality']}/{stamp}/{model}"
                    store.put_once(marker, stored["quality"].encode())
            return redirect(url_for("review", record_id=record_id), 303)
        decision = json.loads(saved) if saved else {}
        labels = decision.get("labels", [])
        lot_id = record_id.split(".")[0]
        r = review_context({**m, **decision, "lot": lot_id, "name": lot_name(lot_id), "id": record_id})
        crops = review_crops({**c, "reviewed": labels[c["idx"]] if saved else None} for c in m["crops"])
        return render_template("review.html", r=r, **review_page(m.get("area"), crops, labels))

    @app.get("/inspections/<record_id>/image/<kind>")
    def tray_image(record_id, kind):
        key = record_key(record_id)
        if kind == "original":
            return render_template("original.html", record_id=record_id)
        entry = "overview.jpg" if kind == "overview" else f"crops/{kind}.jpg"
        if kind != "overview" and not re.fullmatch(r"[0-9]{1,5}", kind):
            abort(404)
        with ZipFile(io.BytesIO(archive(key))) as z:
            if entry not in z.namelist():
                abort(404)
            return Response(z.read(entry), mimetype="image/jpeg")

    def record_deletion(kind, lot_id, name, records):
        event = {"kind": kind, "lot": lot_id, "name": name, "records": records, "by": g.user.username, "at": now()}
        store.put_once(f"deletions/{accounts.stamp()}", json.dumps(event).encode())

    @app.route("/lots/<lot_id>/delete", methods=["GET", "POST"])
    def delete_lot(lot_id):
        name = lot_name(lot_id)
        records = sorted(r["id"] for r in listing(lot_id))
        if request.method == "GET":
            return render_template(
                "delete.html", kind="lot", name=name, count=len(records), back=url_for("lot", lot_id=lot_id)
            )
        record_deletion("lot", lot_id, name, records)
        store.delete(
            store.keys(f"trays/{lot_id}/")
            + store.keys(f"parts/{lot_id}/")
            + store.keys(f"details/{lot_id}/")
            + [f"lots/{lot_id}"]
        )
        archive.cache_clear()
        return redirect(url_for("home", notice="deleted"), 303)

    @app.route("/inspections/<record_id>/delete", methods=["GET", "POST"])
    def delete_inspection(record_id):
        key = record_key(record_id)
        require(key + "/tray.zip")
        lot_id, tray = record_id.split(".")
        name = lot_name(lot_id)
        if request.method == "GET":
            created = require(key + "/created").decode()
            back = url_for("review", record_id=record_id)
            return render_template("delete.html", kind="inspection", name=name, created=created, back=back)
        record_deletion("inspection", lot_id, name, [record_id])
        store.delete(store.keys(key + "/") + store.keys(f"parts/{lot_id}/{tray}/"))
        archive.cache_clear()
        return redirect(url_for("lot", lot_id=lot_id, notice="deleted"), 303)

    @app.get("/feed")
    def feed():
        return {"schema": 1, "records": sorted(r["id"] for r in listing() if r["saved"])}

    @app.get("/feed/<record_id>/<asset>")
    def asset(record_id, asset):
        key = record_key(record_id)
        if asset == "review.json":
            return Response(require(key + "/review.json"), mimetype="application/json")
        hashes = json.loads(require(key + "/parts.json"))
        lot_id, tray = record_id.split(".")
        if asset == "info":
            with ZipFile(io.BytesIO(archive(key))) as z:
                m = json.loads(z.read("manifest.json"))
            return {"parts": len(hashes), "size": m["size"], "sha256": m["sha256"], "archive_size": len(archive(key))}
        if re.fullmatch(r"part-[0-9]{1,2}", asset):
            i = int(asset[5:])
            if i < len(hashes):
                return Response(require(f"parts/{lot_id}/{tray}/{i}-{hashes[i]}"), mimetype="application/octet-stream")
        if re.fullmatch(r"archive-[0-9]{1,2}", asset):
            i = int(asset[8:])
            data = archive(key)[i * CHUNK : (i + 1) * CHUNK]
            if data:
                return Response(data, mimetype="application/octet-stream")
        abort(404)

    return app


MODELS = Path(__file__).resolve().parents[2] / "models"


def bundled_bean_model():
    """The green + roasted model if present, else the green-only one."""
    return next((p for p in (MODELS / "bean.onnx", MODELS / "grade.onnx") if p.is_file()), None)


def store_from_environment():
    """R2/S3 when BEANTRACE_S3_BUCKET is set (container hosting), else Vercel Blob."""
    bucket = os.environ.get("BEANTRACE_S3_BUCKET")
    if bucket:
        return S3Blobs(
            bucket,
            endpoint_url=os.environ.get("BEANTRACE_S3_ENDPOINT"),
            region=os.environ.get("BEANTRACE_S3_REGION"),
        )
    return PrivateBlobs()


def from_environment():
    # Credentials are production-only on the pilot. Never connect a demo to the shared Blob store.
    if os.environ.get("VERCEL_ENV") == "preview" and not (
        os.environ.get("BEANTRACE_PASSWORD") and os.environ.get("BEANTRACE_SESSION_KEY")
    ):
        return preview_app()
    grader = None
    # Leave stored model assessments intact. New trays can be reviewed manually.
    path = None if os.environ.get("BEANTRACE_MANUAL_ONLY") == "1" else bundled_bean_model()
    if path:
        from .predict import OnnxGradeModel

        grader = OnnxGradeModel(path)
    store = store_from_environment()
    # Behind Cloud Run's front end (or another single proxy) only the last forwarded hop is trusted.
    hops = int(os.environ.get("BEANTRACE_PROXY_HOPS", "1" if isinstance(store, S3Blobs) else "0"))
    return create_cloud(
        store, os.environ["BEANTRACE_PASSWORD"], os.environ["BEANTRACE_SESSION_KEY"], grader=grader, proxy_hops=hops
    )
