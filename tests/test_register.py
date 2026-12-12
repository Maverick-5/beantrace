"""Run the register and its role boundaries against local and hosted storage."""

import hashlib
import io
import uuid

import pytest

from beantrace import cloud
from beantrace.intake import SqliteKV, create_app
from tests.test_accounts import OPERATOR, approved, csrf, sign_in
from tests.test_cloud import MemoryStore
from tests.test_intake import decode_qr, encoded_photo


@pytest.fixture(params=["local", "cloud"])
def workspace(request, tmp_path):
    if request.param == "local":
        path = tmp_path / "roastery.db"
        app, store = create_app(path, password=OPERATOR["password"]), SqliteKV(path)
    else:
        store = MemoryStore()
        app = cloud.create_cloud(store, OPERATOR["password"], "test-key")
    app.testing = True
    admin = app.test_client()
    sign_in(admin, **OPERATOR)
    token = csrf(admin.get("/"))
    lot = admin.post("/lots", data={"csrf": token, "name": "Private delivery 50"}).location
    return app, store, admin, token, lot


def test_sample_does_not_read_or_modify_the_roastery(workspace, monkeypatch):
    app, store, admin, _, lot = workspace
    visitor = app.test_client()
    assert visitor.get(lot + "/report").location == "/login"
    assert visitor.post(lot + "/details").status_code == 401
    with monkeypatch.context() as patch:
        for method in ["read", "keys", "put_once"]:
            patch.setattr(type(store), method, lambda *_: pytest.fail("demo touched private storage"))
        for client in [visitor, admin]:
            page = client.get("/demo")
            assert page.status_code == 200 and "Private delivery" not in page.text
            assert "Sample data" in page.text and "Open or create lot" not in page.text
            assert "Hilltop Gardens" in client.get("/demo/lots/kandy").text
            code = client.get("/demo/lots/kandy/qr.png")
            assert decode_qr(code.data) == "http://localhost/demo/lots/kandy"
            assert client.get("/demo" + lot).status_code == 404
    assert visitor.post("/demo/lots/kandy").status_code in {401, 405}
    assert "Hilltop Gardens" not in admin.get("/").text


def test_delivery_revisions_and_permissions(workspace):
    app, store, admin, token, lot = workspace
    editor = approved(app, admin, "inspector2", "inspector")
    viewer = approved(app, admin, "viewer2")
    update = lot + "/details"
    assert viewer.post(update, data={"csrf": csrf(viewer.get("/"))}).status_code == 403
    assert editor.post(update, data={"origin": "Bad CSRF"}).status_code == 403
    form = {"csrf": csrf(editor.get("/")), "supplier": "Mill <One>", "origin": "Matale"}
    for bad in ({"weight": "-3"}, {"weight": "1.2001"}, {"received": "2026-02-31"}, {"variety": "x" * 101}):
        assert editor.post(update, data={**form, **bad}).status_code == 400
    assert editor.post(update, data=form).status_code == 303
    edited = {**form, "origin": "Kandy", "weight": "18.25", "received": "2026-12-01"}
    assert editor.post(update, data=edited).status_code == 303
    assert len(store.keys("details/")) == 2
    page = viewer.get(lot).text
    assert "Kandy" in page and "Mill &lt;One&gt;" in page and "Edit delivery details" not in page
    report = viewer.get(lot + "/report").text
    assert "18.25" in report and "Matale" not in report and "2026-12-01" in report
    assert "Kandy" in viewer.get("/").text
    admin.post(lot + "/delete", data={"csrf": token})
    assert not store.keys("details/")
    assert admin.get(lot + "/report").status_code == 404


def test_resume_draft_then_grade_and_print(workspace):
    app, store, admin, token, lot = workspace
    for area, grade in [("harvest", "poor"), ("roast", "fair")]:
        tray = uuid.uuid4().hex
        photo = encoded_photo()
        data = {"csrf": token, "area": area, "upload_id": tray}
        if isinstance(store, MemoryStore):
            result = admin.post(f"{lot}/parts/{tray}/0", data=photo, headers={"X-CSRF-Token": token})
            data["part"] = result.json["digest"]
            assert data["part"] == hashlib.sha256(photo).hexdigest()
        else:
            data["photo"] = (io.BytesIO(photo), "tray.png")
        review = admin.post(lot + "/photos", data=data).location
        register = admin.get("/").text
        assert 'data-pending="1"' in register and f'class="resume" href="{review}"' in register
        assert "Awaiting review" in admin.get(lot + "/report").text
        assert admin.post(review, data={"csrf": token, "quality": grade, "note": "Check <bag>"}).status_code == 303
    page = admin.get("/").text
    assert 'data-status="all flagged both"' in page and 'data-pending="0"' in page
    report = admin.get(lot + "/report").text
    assert "Poor" in report and "Fair" in report and report.count("Check &lt;bag&gt;") == 2
    assert "Reviewed by roaster" in report and f'src="{lot}/qr.png"' in report
    assert "Awaiting review" not in report


def test_manual_hosted_mode_skips_checkpoint(monkeypatch):
    monkeypatch.setenv("BEANTRACE_MANUAL_ONLY", "1")
    monkeypatch.setenv("BEANTRACE_PASSWORD", "test")
    monkeypatch.setenv("BEANTRACE_SESSION_KEY", "test-session")
    monkeypatch.setattr(cloud, "PrivateBlobs", MemoryStore)
    monkeypatch.setattr(cloud, "bundled_bean_model", lambda: pytest.fail("unexpected checkpoint lookup"))
    app = cloud.from_environment()
    assert app.config["BEAN_GRADING"] is False
    assert "grade the tray manually" in app.test_client().get("/capture", auth=("roaster", "test")).text


def test_unconfigured_preview_only_serves_examples(monkeypatch):
    monkeypatch.setenv("VERCEL_ENV", "preview")
    monkeypatch.delenv("BEANTRACE_PASSWORD", raising=False)
    monkeypatch.delenv("BEANTRACE_SESSION_KEY", raising=False)
    monkeypatch.setattr(cloud, "PrivateBlobs", lambda: pytest.fail("preview initialised private storage"))
    monkeypatch.setattr(cloud, "bundled_bean_model", lambda: pytest.fail("preview looked for model"))
    client = cloud.from_environment().test_client()
    assert "Open sample lots" in client.get("/").text
    assert 'type="password"' not in client.get("/login").text
    assert "Request access" not in client.get("/demo").text
    assert "Hilltop Gardens" in client.get("/demo/lots/kandy").text
    assert client.get("/demo/lots/kandy/qr.png").mimetype == "image/png"
    for path in ("/signup", "/admin/users", "/capture", "/lots/test", "/account", "/feed"):
        assert client.get(path).status_code == 404
    assert client.post("/login").status_code == 405
    assert client.post("/lots").status_code == 404


def test_missing_production_credentials_never_allow_open_access(monkeypatch):
    monkeypatch.setenv("VERCEL_ENV", "production")
    monkeypatch.delenv("BEANTRACE_PASSWORD", raising=False)
    monkeypatch.setattr(cloud, "PrivateBlobs", MemoryStore)
    monkeypatch.setattr(cloud, "bundled_bean_model", lambda: None)
    with pytest.raises(KeyError, match="BEANTRACE_PASSWORD"):
        cloud.from_environment()
