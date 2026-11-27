import hashlib
import io
import json
import re
from zipfile import ZipFile

import cv2
import numpy as np

from beantrace.cloud import create_cloud


class MemoryStore(dict):
    def read(self, key):
        return self.get(key)

    def put_once(self, key, data):
        self.setdefault(key, data)

    def keys(self, prefix):
        return [key for key in self if key.startswith(prefix)]

    def delete(self, keys):
        for key in keys:
            self.pop(key, None)


def test_private_hosted_upload_review_and_feed():
    store = MemoryStore()
    client = create_cloud(store, "test", "stable-secret").test_client()
    auth = ("roaster", "test")
    assert client.get("/feed").status_code == 401
    home = client.get("/", auth=auth)
    csrf = re.search('name="csrf" value="([^"]+)', home.text)[1]
    lot = client.post("/lots", data={"csrf": csrf, "name": "Lot 4"}, auth=auth).location
    tray = "b" * 32
    photo = cv2.imencode(".png", np.full((200, 200, 3), 235, np.uint8))[1].tobytes()
    digest = hashlib.sha256(photo).hexdigest()
    ans = client.post(f"{lot}/parts/{tray}/0", data=photo, headers={"X-CSRF-Token": csrf}, auth=auth)
    assert ans.json["digest"] == digest
    dest = client.post(
        lot + "/photos", data={"csrf": csrf, "upload_id": tray, "area": "harvest", "part": digest}, auth=auth
    ).location
    assert client.get("/feed", auth=auth).json["records"] == []
    assert (
        client.post(dest, data={"csrf": csrf, "quality": "fair", "note": "First assessment"}, auth=auth).status_code
        == 303
    )
    client.post(dest, data={"csrf": csrf, "quality": "reject", "note": "Retry"}, auth=auth)
    # A new app instance must be able to retrieve the completed review.
    client = create_cloud(store, "test", "stable-secret").test_client()
    (rid,) = client.get("/feed", auth=auth).json["records"]
    assert client.get(f"/feed/{rid}/part-0", auth=auth).data == photo
    review = client.get(f"/feed/{rid}/review.json", auth=auth).json
    assert (
        review["quality"] == "fair" and review["missed"] is None and review["labels"] == [None] * len(review["labels"])
    )
    assert "Harvesting: fair" in client.get("/", auth=auth).text
    assert "grade-fair" in client.get(lot, auth=auth).text and "reviewer only" in client.get(lot, auth=auth).text
    assert review["model_quality"] is None  # no bean model in this app
    assert client.get(dest, auth=auth).status_code == 200
    with ZipFile(io.BytesIO(client.get(f"/feed/{rid}/archive-0", auth=auth).data)) as z:
        assert "manifest.json" in z.namelist()


def test_operator_login_returns_to_lot_and_logout_protects_it():
    lot = "a" * 32
    app = create_cloud(MemoryStore({f"lots/{lot}": b"Test lot"}), "test", "session-key")
    client = app.test_client()
    response = client.get(f"/lots/{lot}")
    assert response.location == "/login" and "WWW-Authenticate" not in response.headers
    cached = client.get("/", auth=("roaster", "test"), headers={"Sec-Fetch-Mode": "navigate"})
    assert cached.location == "/login"
    form = client.get("/login")
    csrf = re.search('name="csrf" value="([^"]+)', form.text)[1]
    assert client.get("/static/login.css").status_code == 200
    assert client.post("/login", data={"username": "roaster", "password": "test"}).status_code == 403
    credentials = {"username": "roaster", "password": "wrong", "csrf": csrf}
    failure = client.post("/login", data=credentials)
    assert failure.status_code == 401 and "WWW-Authenticate" not in failure.headers
    credentials["password"] = "test"
    assert client.post("/login", data=credentials).location == f"/lots/{lot}"
    record = client.get(f"/lots/{lot}")
    assert record.status_code == 200 and "Sign out" in record.text
    current = re.search('name="csrf" value="([^"]+)', record.text)[1]
    assert current != csrf
    assert client.post("/logout", data={"csrf": csrf}).status_code == 403
    assert client.post("/logout", data={"csrf": current}).location == "/login"
    assert client.get(f"/lots/{lot}").location == "/login"


def test_hosted_review_shows_model_calls_and_touching_warning():
    import random

    from beantrace.segment import find_beans
    from scripts.make_synthetic import make_photo

    class Grader:
        version = "onnx fixture"

        def __call__(self, beans, area=None):
            return [("defect", 0.9)] + [("premium", 0.95)] * (len(beans) - 1)

    store = MemoryStore()
    client = create_cloud(store, "test", "stable-secret", grader=Grader()).test_client()
    auth = ("roaster", "test")
    csrf = re.search('name="csrf" value="([^"]+)', client.get("/", auth=auth).text)[1]
    lot = client.post("/lots", data={"csrf": csrf, "name": "Lot 5"}, auth=auth).location

    def upload(image, tray):
        photo = cv2.imencode(".png", image)[1].tobytes()
        digest = hashlib.sha256(photo).hexdigest()
        client.post(f"{lot}/parts/{tray}/0", data=photo, headers={"X-CSRF-Token": csrf}, auth=auth)
        form = {"csrf": csrf, "upload_id": tray, "area": "harvest", "part": digest}
        return client.post(lot + "/photos", data=form, auth=auth).location

    spread, _ = make_photo(["normal"] * 6, random.Random(9))
    page = client.get(upload(spread, "e" * 32), auth=auth).text
    n = len(find_beans(spread))
    assert f"Model check (green beans): 1 of {n} look defective" in page and "Bean model onnx fixture" in page
    assert "Many beans are touching" not in page
    pile = np.full((240, 270, 3), 230, np.uint8)
    yy, xx = np.ogrid[:240, :270]
    for x, y in [(58 + 29 * col, 65 + 23 * row) for row in range(5) for col in range(6)]:
        pile[((xx - x) / 18) ** 2 + ((yy - y) / 15) ** 2 <= 1] = (60, 80, 100)
    retake = client.get(upload(pile, "f" * 32), auth=auth).text
    # A pile fails the photo check: the inspector is asked to retake it and no model calls are shown.
    assert "Retake this photo" in retake and "Most beans touch or lie on top of each other." in retake
    assert "Model check" not in retake and "Model: <b>" not in retake


def test_blob_sdk_gets_oidc_credentials_from_the_request(monkeypatch):
    import base64
    import json
    import time

    import pytest

    credentials = pytest.importorskip("vercel.blob._internal.credentials")
    for name in ("BLOB_READ_WRITE_TOKEN", "VERCEL_BLOB_READ_WRITE_TOKEN", "VERCEL_OIDC_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BLOB_STORE_ID", "store_fixture")

    def part(data):
        return base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=")

    token = f"{part({'alg': 'none'})}.{part({'exp': int(time.time()) + 3600})}.x"
    kinds = []

    class Store(MemoryStore):
        def keys(self, prefix):
            kinds.append(credentials.default_sync_credentials().kind)
            return super().keys(prefix)

    client = create_cloud(Store(), "test", "stable-secret").test_client()
    assert client.get("/", auth=("roaster", "test"), headers={"x-vercel-oidc-token": token}).status_code == 200
    assert set(kinds) == {credentials.CredentialKind.OIDC}


def test_blob_credential_kind_is_logged_once_without_the_credential(monkeypatch, capsys):
    from types import SimpleNamespace

    import pytest

    credentials = pytest.importorskip("vercel.blob._internal.credentials")
    from beantrace.cloud import PrivateBlobs, blob_credential_kind

    def resolve(kind):
        creds = credentials.BlobCredentials("secretvalue", "fixture", kind)
        monkeypatch.setattr(credentials, "default_sync_credentials", lambda: creds)

    blobs = PrivateBlobs()
    blobs.sdk = SimpleNamespace(query_blobs=lambda prefix: [])
    resolve(credentials.CredentialKind.OIDC)
    blobs.keys("lots/")
    blobs.keys("lots/")  # unchanged, so not logged again
    resolve(credentials.CredentialKind.READ_WRITE)
    blobs.keys("lots/")
    assert capsys.readouterr().out == "Blob credential kind: oidc\nBlob credential kind: read_write\n"

    def broken():
        raise RuntimeError("secretvalue")

    monkeypatch.setattr(credentials, "default_sync_credentials", broken)
    assert blob_credential_kind() == "unknown"


def test_hosted_areas_are_recorded_and_kept_apart():
    import random

    from scripts.make_synthetic import make_photo

    class Grader:
        version = "areas"
        seen = []

        def __call__(self, beans, area=None):
            self.seen.append(area)
            return [("roasted_normal", 0.9)] * len(beans)

    store = MemoryStore()
    client = create_cloud(store, "test", "stable-secret", grader=Grader()).test_client()
    auth = ("roaster", "test")
    csrf = re.search('name="csrf" value="([^"]+)', client.get("/", auth=auth).text)[1]
    lot = client.post("/lots", data={"csrf": csrf, "name": "Lot 6"}, auth=auth).location
    tray_photo, _ = make_photo(["normal"] * 6, random.Random(9))
    photo = cv2.imencode(".png", tray_photo)[1].tobytes()
    digest = hashlib.sha256(photo).hexdigest()

    def upload(tray, **area):
        client.post(f"{lot}/parts/{tray}/0", data=photo, headers={"X-CSRF-Token": csrf}, auth=auth)
        form = {"csrf": csrf, "upload_id": tray, "part": digest, **area}
        return client.post(lot + "/photos", data=form, auth=auth)

    assert upload("a" * 32).status_code == 400
    record = upload("a" * 32, area="roast").location
    assert Grader.seen == ["roast"]
    assert record in client.get(lot + "?area=roast", auth=auth).text
    assert record not in client.get(lot + "?area=harvest", auth=auth).text
    assert "Roasting" in client.get(record, auth=auth).text
    # A form whose upload was cut short cannot be finished under the other area.
    key = next(k for k in store if k.endswith("/area")).removesuffix("/area")
    del store[key + "/tray.zip"]
    assert upload("a" * 32, area="harvest").status_code == 409
    # Trays saved before areas existed have no area record and stay on the lot page.
    upload("a" * 32, area="roast")
    del store[key + "/area"]
    assert record in client.get(lot, auth=auth).text
    # Real trays from before areas have no area in the manifest either.
    old = io.BytesIO()
    with ZipFile(io.BytesIO(store[key + "/tray.zip"])) as z, ZipFile(old, "w") as out:
        for name in z.namelist():
            data = z.read(name)
            if name == "manifest.json":
                manifest = json.loads(data)
                for field in ("area", "tray_check"):
                    del manifest[field]
                data = json.dumps(manifest).encode()
            out.writestr(name, data)
    store[key + "/tray.zip"] = old.getvalue()
    reopened = create_cloud(store, "test", "stable-secret").test_client()
    page = reopened.get(record, auth=auth)
    assert page.status_code == 200 and "Roasting" not in page.text and "got no model call" not in page.text
    assert f'href="{lot}"' in page.text


def test_hosted_capture_opens_or_creates_the_lot_then_takes_the_photo_in_parts():
    store = MemoryStore()
    client = create_cloud(store, "test", "stable-secret").test_client()
    auth = ("roaster", "test")
    page = client.get("/capture", auth=auth)
    assert 'data-chunked="true"' in page.text and "0 recorded lots" in page.text
    csrf = re.search('name="csrf" value="([^"]+)', page.text)[1]
    assert client.post("/capture/lot", data={"csrf": csrf, "name": " "}, auth=auth).status_code == 400
    created = client.post("/capture/lot", data={"csrf": csrf, "name": "Estate 3"}, auth=auth).json
    lot = created["lot"]
    assert created["photos"] == f"/lots/{lot}/photos" and store.read(f"lots/{lot}") == b"Estate 3"
    again = client.post("/capture/lot", data={"csrf": csrf, "name": "Estate 3"}, auth=auth).json
    assert again["lot"] == lot and len(store.keys("lots/")) == 1
    assert '<option value="Estate 3">' in client.get("/capture", auth=auth).text
    photo = cv2.imencode(".png", np.full((200, 200, 3), 235, np.uint8))[1].tobytes()
    tray = "e" * 32
    digest = client.post(f"/lots/{lot}/parts/{tray}/0", data=photo, headers={"X-CSRF-Token": csrf}, auth=auth).json
    form = {"csrf": csrf, "upload_id": tray, "area": "roast", "part": digest["digest"]}
    review = client.post(created["photos"], data=form, auth=auth).location
    assert review == f"/inspections/{lot}.{tray}" and store.read(f"trays/{lot}/{tray}/area") == b"roast"
