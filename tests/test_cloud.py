import hashlib
import io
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
    dest = client.post(lot + "/photos", data={"csrf": csrf, "upload_id": tray, "part": digest}, auth=auth).location
    assert client.get("/feed", auth=auth).json["records"] == []
    assert client.post(dest, data={"csrf": csrf, "missed": 2, "note": "First assessment"}, auth=auth).status_code == 303
    client.post(dest, data={"csrf": csrf, "missed": 0, "note": "Retry"}, auth=auth)
    # A new app instance must be able to retrieve the completed review.
    client = create_cloud(store, "test", "stable-secret").test_client()
    (rid,) = client.get("/feed", auth=auth).json["records"]
    assert client.get(f"/feed/{rid}/part-0", auth=auth).data == photo
    assert client.get(f"/feed/{rid}/review.json", auth=auth).json["missed"] == 2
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
