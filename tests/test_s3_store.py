import hashlib
import re

import cv2
import numpy as np
import pytest

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

from beantrace.cloud import S3Blobs, create_cloud  # noqa: E402


@pytest.fixture
def store():
    with moto.mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="beantrace")
        yield S3Blobs("beantrace", client=client)


def test_put_once_keeps_the_first_value(store):
    assert store.read("lots/a") is None
    store.put_once("lots/a", b"first")
    store.put_once("lots/a", b"second")  # an immutable key is never overwritten
    assert store.read("lots/a") == b"first"


def test_keys_page_through_large_prefixes_and_delete_in_batches(store):
    for i in range(1205):
        store.put_once(f"trays/x/{i:05d}", b"1")
    store.put_once("lots/x", b"lot")
    assert len(store.keys("trays/")) == 1205
    store.delete(store.keys("trays/"))
    assert store.keys("trays/") == [] and store.keys("") == ["lots/x"]


def test_hosted_app_runs_on_s3_behind_one_proxy(store):
    app = create_cloud(store, "test", "stable-secret", proxy_hops=1)
    client = app.test_client()
    # Cloud Run reaches the app over http and reports the visitor's https in X-Forwarded-Proto.
    req = {"auth": ("roaster", "test"), "base_url": "http://run.app", "headers": {"X-Forwarded-Proto": "https"}}
    home = client.get("/", **req)
    csrf = re.search('name="csrf" value="([^"]+)', home.text)[1]
    lot = client.post("/lots", data={"csrf": csrf, "name": "Lot 7"}, **req).location
    lot_id = lot.rsplit("/", 1)[1]
    assert store.read("lots/" + lot_id) == b"Lot 7"
    assert "Lot 7" in client.get("/", **req).text
    qr = client.get(f"/lots/{lot_id}/qr.png", **req)
    image = cv2.imdecode(np.frombuffer(qr.data, np.uint8), cv2.IMREAD_COLOR)
    # Printed labels must carry the https address, not the proxy's internal http hop.
    assert cv2.QRCodeDetector().detectAndDecode(image)[0] == f"https://run.app/lots/{lot_id}"


def test_failed_logins_are_throttled_by_the_proxy_reported_address(store):
    app = create_cloud(store, "test", "stable-secret", proxy_hops=1)
    client = app.test_client()
    csrf = re.search('name="csrf" value="([^"]+)', client.get("/login").text)[1]
    for _ in range(3):
        # A client-supplied first entry must not change the address the proxy appended.
        headers = {"X-Forwarded-For": f"10.0.0.{_}, 203.0.113.9"}
        client.post("/login", data={"username": "roaster", "password": "no", "csrf": csrf}, headers=headers)
    addresses = {key.split("/")[2] for key in store.keys("throttle/login-address/")}
    expected = hashlib.sha256(b"beantrace-throttle:login-address:203.0.113.9").hexdigest()[:32]
    assert addresses == {expected}


def test_migration_copies_only_missing_keys_and_is_rerunnable(store):
    from scripts.migrate_blob_to_r2 import copy, plan

    source = {"lots/a": b"Lot A", "users/roaster/1": b"{}", "trays/a/b/tray.zip": b"zip"}
    store.put_once("lots/a", b"Lot A")
    todo = plan(source, store.keys(""))
    assert todo == ["trays/a/b/tray.zip", "users/roaster/1"]
    copy(todo, source.__getitem__, store, log=lambda _: None)
    assert plan(source, store.keys("")) == []
    assert {key: store.read(key) for key in source} == source
