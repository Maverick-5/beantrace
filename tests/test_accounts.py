import hashlib
import io
import json
import random
import re
import uuid

import cv2
import pytest

from beantrace.accounts import Accounts, user_id
from beantrace.cloud import create_cloud
from beantrace.intake import SqliteKV, create_app
from scripts.make_synthetic import make_photo
from tests.test_cloud import MemoryStore

OPERATOR = {"username": "roaster", "password": "operator-pass"}


def csrf(page):
    return re.search(r'name="csrf" value="([^"]+)"', page.text)[1]


def sign_up(client, username, requested="viewer", password="long-enough-1", **extra):
    token = csrf(client.get("/signup"))
    form = {"csrf": token, "username": username, "name": username.title(), "password": password}
    form |= {"confirm": password, "requested": requested, **extra}
    return client.post("/signup", data=form)


def sign_in(client, username, password="long-enough-1"):
    token = csrf(client.get("/login"))
    return client.post("/login", data={"csrf": token, "username": username, "password": password})


def decide(admin, username, action, role="viewer"):
    page = admin.get("/admin/users")
    return admin.post(f"/admin/users/{user_id(username)}", data={"csrf": csrf(page), "action": action, "role": role})


@pytest.fixture
def cloud():
    store = MemoryStore()
    app = create_cloud(store, OPERATOR["password"], "session-secret")
    admin = app.test_client()
    sign_in(admin, **OPERATOR)
    return store, app, admin


def test_sign_up_waits_for_admin_approval(cloud):
    _, app, admin = cloud
    user = app.test_client()
    assert "Request an account" in user.get("/login").text
    assert sign_up(user, "Ana.Silva", "inspector").location == "/login?notice=requested"
    assert "waiting for an admin" in sign_in(user, "ana.silva").text
    users = admin.get("/admin/users").text
    assert "Waiting for approval" in users and "ana.silva · requested inspector" in users
    assert decide(admin, "ana.silva", "approve", "viewer").status_code == 303
    assert sign_in(user, "ana.silva", "wrong-password").status_code == 401
    assert sign_in(user, "ana.silva").location == "/"
    assert "Ana.Silva · viewer" in user.get("/").text
    assert "approved · viewer · by roaster" in admin.get("/admin/users").text


@pytest.mark.parametrize(
    ("username", "password", "confirm", "message"),
    [
        ("roaster", "long-enough-1", "long-enough-1", "Choose a username"),
        ("ab", "long-enough-1", "long-enough-1", "Choose a username"),
        ("kumar", "short", "short", "at least 10"),
        ("kumar", "long-enough-1", "long-enough-2", "do not match"),
    ],
)
def test_sign_up_validation(cloud, username, password, confirm, message):
    _, app, _ = cloud
    response = sign_up(app.test_client(), username, password=password, confirm=confirm)
    assert response.status_code == 400 and message in response.text


def test_username_is_unique(cloud):
    _, app, _ = cloud
    assert sign_up(app.test_client(), "kumar").status_code == 303
    taken = sign_up(app.test_client(), "Kumar", password="another-password")
    assert taken.status_code == 400 and "taken" in taken.text


def test_viewer_reads_but_cannot_change_anything(cloud):
    store, app, admin = cloud
    lot = admin.post("/lots", data={"csrf": csrf(admin.get("/")), "name": "Lot 9"}).location
    viewer = app.test_client()
    sign_up(viewer, "viewer1")
    decide(admin, "viewer1", "approve", "viewer")
    sign_in(viewer, "viewer1")
    home = viewer.get("/")
    assert "Lot 9" in home.text and "Open or create lot" not in home.text
    lot_page = viewer.get(lot)
    assert lot_page.status_code == 200 and "You have view access" in lot_page.text
    token = csrf(home)
    assert viewer.post("/lots", data={"csrf": token, "name": "Lot 10"}).status_code == 403
    assert (
        viewer.post(f"{lot}/photos", data={"csrf": token, "upload_id": "c" * 32, "area": "harvest"}).status_code == 403
    )
    assert viewer.get("/admin/users").status_code == 403
    assert "Users" not in home.text.split("</header>")[0]


def test_inspector_corrects_model_picks_and_is_recorded(cloud):
    store, app, admin = cloud

    class Predictor:
        version = "fixture"

        def __call__(self, beans, area=None):
            return ["normal"] * len(beans)

    app = create_cloud(store, OPERATOR["password"], "session-secret", predictor=Predictor())
    inspector = app.test_client()
    sign_up(inspector, "inspector1", "inspector")
    decide(admin, "inspector1", "approve", "inspector")
    sign_in(inspector, "inspector1")
    token = csrf(inspector.get("/"))
    lot = inspector.post("/lots", data={"csrf": token, "name": "Lot 11"}).location
    tray, _ = make_photo(["normal", "broken"], random.Random(17))
    photo = cv2.imencode(".png", tray)[1].tobytes()
    upload = "d" * 32
    inspector.post(f"{lot}/parts/{upload}/0", data=photo, headers={"X-CSRF-Token": token})
    form = {"csrf": token, "upload_id": upload, "area": "harvest", "part": hashlib.sha256(photo).hexdigest()}
    review = inspector.post(lot + "/photos", data=form).location
    page = inspector.get(review).text
    assert "Label this lot" in page and "Suggested normal" in page
    labels = {f"bean_{i}": "normal" for i in range(page.count("<select"))} | {"bean_1": "broken"}
    assert (
        inspector.post(
            review, data={"csrf": token, "quality": "good", "label_beans": "1", "missed": 0, **labels}
        ).status_code
        == 303
    )
    saved = admin.get(review).text
    assert "Reviewed by inspector1" in saved and "(corrected)" in saved


def test_role_changes_and_disabling_apply_to_open_sessions(cloud):
    _, app, admin = cloud
    user = app.test_client()
    sign_up(user, "promoted")
    decide(admin, "promoted", "approve", "viewer")
    sign_in(user, "promoted")
    token = csrf(user.get("/"))
    assert user.post("/lots", data={"csrf": token, "name": "Lot 12"}).status_code == 403
    decide(admin, "promoted", "approve", "inspector")
    assert user.post("/lots", data={"csrf": token, "name": "Lot 12"}).status_code == 303
    decide(admin, "promoted", "disable")
    assert user.get("/").location == "/login"
    assert "not active" in sign_in(user, "promoted").text


def test_admin_accounts_manage_users_but_not_themselves_or_the_feed(cloud):
    _, app, admin = cloud
    second = app.test_client()
    sign_up(second, "second.admin")
    decide(admin, "second.admin", "approve", "admin")
    sign_in(second, "second.admin")
    page = second.get("/admin/users")
    assert page.status_code == 200 and "Your own account" in page.text
    own = second.post(f"/admin/users/{user_id('second.admin')}", data={"csrf": csrf(page), "action": "disable"})
    assert own.status_code == 400
    sign_up(app.test_client(), "newcomer")
    assert decide(second, "newcomer", "reject").status_code == 303
    assert "rejected · by second.admin" in admin.get("/admin/users").text
    assert second.get("/feed").status_code == 401
    assert second.get("/feed", auth=("roaster", OPERATOR["password"])).status_code == 200
    bad = second.post(f"/admin/users/{user_id('newcomer')}", data={"csrf": csrf(page), "action": "approve"})
    assert bad.status_code == 400  # approving needs a role


def test_decisions_are_an_append_only_history():
    store = MemoryStore()
    accounts = Accounts(store)
    uid = accounts.sign_up("history", "History", "long-enough-1", "viewer")
    accounts.decide(uid, "approved", "viewer", "roaster")
    accounts.decide(uid, "approved", "inspector", "roaster")
    accounts.decide(uid, "disabled", None, "roaster")
    assert len(store.keys(f"users/{uid}/decisions/")) == 3
    assert accounts.get(uid).status == "disabled" and accounts.get(uid).role is None
    with pytest.raises(ValueError):
        accounts.decide(uid, "approved", "owner", "roaster")


def test_local_intake_accounts_survive_restart_and_record_reviewer(tmp_path):
    db = tmp_path / "intake.db"
    admin = create_app(db, password=OPERATOR["password"]).test_client()
    sign_in(admin, **OPERATOR)
    user = create_app(db, password=OPERATOR["password"]).test_client()
    sign_up(user, "local.inspector", "inspector")
    decide(admin, "local.inspector", "approve", "inspector")
    user = create_app(db, password=OPERATOR["password"]).test_client()  # restarted server
    sign_in(user, "local.inspector")
    token = csrf(user.get("/"))
    lot = user.post("/lots", data={"csrf": token, "name": "Local lot"}).location
    tray, _ = make_photo(["normal"], random.Random(4))
    photo = (io.BytesIO(cv2.imencode(".png", tray)[1].tobytes()), "tray.png")
    review = user.post(
        lot + "/photos", data={"csrf": token, "upload_id": uuid.uuid4().hex, "area": "harvest", "photo": photo}
    ).location
    n = user.get(review).text.count("<select")
    form = {
        "csrf": token,
        "quality": "excellent",
        "label_beans": "1",
        "missed": 0,
        **{f"bean_{i}": "normal" for i in range(n)},
    }
    assert user.post(review, data=form).status_code == 303
    assert "Reviewed by local.inspector" in admin.get(review).text
    assert SqliteKV(db).keys("users/") and not SqliteKV(db).keys("users_")


def test_local_open_mode_needs_no_accounts(tmp_path):
    client = create_app(tmp_path / "intake.db").test_client()
    home = client.get("/")
    assert home.status_code == 200 and "Open or create lot" in home.text and "Sign out" not in home.text
    assert client.get("/signup").status_code == 404


def approved(app, admin, username, role="viewer"):
    client = app.test_client()
    sign_up(client, username, role)
    decide(admin, username, "approve", role)
    assert sign_in(client, username).status_code == 303
    return client


def test_repeated_wrong_passwords_lock_the_username(cloud):
    _, app, admin = cloud
    approved(app, admin, "target")
    attacker = app.test_client()
    for _ in range(5):
        assert sign_in(attacker, "target", "wrong-password").status_code == 401
    locked = sign_in(attacker, "target")  # even the right password is refused while locked
    assert locked.status_code == 429 and "Too many attempts" in locked.text
    assert sign_in(attacker, "other-name", "wrong-password").status_code == 401  # other names still answer


def test_a_successful_sign_in_clears_earlier_failures(cloud):
    _, app, admin = cloud
    user = approved(app, admin, "forgetful")
    for _ in range(4):
        sign_in(app.test_client(), "forgetful", "wrong-password")
    assert sign_in(app.test_client(), "forgetful").status_code == 303
    for _ in range(4):
        assert sign_in(app.test_client(), "forgetful", "wrong-password").status_code == 401
    assert user.get("/").status_code == 200


def test_failures_from_one_address_are_limited_across_usernames(cloud):
    _, app, _ = cloud
    client = app.test_client()
    for i in range(30):
        sign_in(client, f"guess{i:02}", "wrong-password")
    assert sign_in(client, "fresh-name", "wrong-password").status_code == 429
    elsewhere = app.test_client()
    page = elsewhere.get("/login")
    other = elsewhere.post(
        "/login",
        data={"csrf": csrf(page), "username": "fresh-name", "password": "x"},
        environ_overrides={"REMOTE_ADDR": "10.0.0.9"},
    )
    assert other.status_code == 401


def test_vercel_client_address_comes_from_the_edge_headers(cloud):
    _, app, _ = cloud
    client = app.test_client()
    for i in range(30):
        page = client.get("/login")
        client.post(
            "/login",
            data={"csrf": csrf(page), "username": f"g{i:02}x", "password": "x"},
            headers={"X-Real-IP": "203.0.113.7"},
        )
    page = client.get("/login")
    blocked = client.post(
        "/login", data={"csrf": csrf(page), "username": "new1", "password": "x"}, headers={"X-Real-IP": "203.0.113.7"}
    )
    assert blocked.status_code == 429
    allowed = client.post(
        "/login", data={"csrf": csrf(page), "username": "new1", "password": "x"}, headers={"X-Real-IP": "203.0.113.8"}
    )
    assert allowed.status_code == 401


def test_sign_ups_per_address_are_limited(cloud):
    _, app, _ = cloud
    client = app.test_client()
    for i in range(5):
        assert sign_up(client, f"bulk{i}").status_code == 303
    limited = sign_up(client, "bulk5")
    assert limited.status_code == 429 and "Too many attempts" in limited.text


def test_admin_reset_forces_a_new_password_and_ends_old_sessions(cloud):
    _, app, admin = cloud
    old_device = approved(app, admin, "resetme", "inspector")
    page = admin.get("/admin/users")
    reset = admin.post(f"/admin/users/{user_id('resetme')}", data={"csrf": csrf(page), "action": "reset"})
    temporary = re.search(r'<p class="temporary"><code>([^<]+)</code>', reset.text)[1]
    assert reset.status_code == 200 and "shown only once" in reset.text
    assert "password reset pending" in admin.get("/admin/users").text
    assert temporary not in admin.get("/admin/users").text
    assert old_device.get("/").location == "/login"  # the old password's session has ended
    assert sign_in(app.test_client(), "resetme").status_code == 401  # old password no longer works
    user = app.test_client()
    assert sign_in(user, "resetme", temporary).status_code == 303
    assert user.get("/").location == "/account/password"
    token = csrf(user.get("/account/password"))
    assert user.post("/lots", data={"csrf": token, "name": "Blocked"}).status_code == 403
    form = {"csrf": token, "current": temporary, "password": "brand-new-pass", "confirm": "brand-new-pass"}
    assert user.post("/account/password", data=form).location == "/?notice=password"
    assert "Password changed" in user.get("/?notice=password").text
    assert user.post("/lots", data={"csrf": token, "name": "Allowed"}).status_code == 303
    assert sign_in(app.test_client(), "resetme", "brand-new-pass").status_code == 303


def test_users_change_their_own_password(cloud):
    _, app, admin = cloud
    phone = approved(app, admin, "changer")
    laptop = app.test_client()
    sign_in(laptop, "changer")
    token = csrf(laptop.get("/account/password"))
    wrong = {"csrf": token, "current": "not-it-at-all", "password": "another-pass-1", "confirm": "another-pass-1"}
    assert "not correct" in laptop.post("/account/password", data=wrong).text
    same = {**wrong, "current": "long-enough-1", "password": "long-enough-1", "confirm": "long-enough-1"}
    assert "different" in laptop.post("/account/password", data=same).text
    short = {**wrong, "current": "long-enough-1", "password": "short", "confirm": "short"}
    assert "at least 10" in laptop.post("/account/password", data=short).text
    good = {**wrong, "current": "long-enough-1"}
    assert laptop.post("/account/password", data=good).status_code == 303
    assert laptop.get("/").status_code == 200
    assert phone.get("/").location == "/login"
    assert admin.get("/account/password").status_code == 400  # the operator password lives in Vercel settings


def test_only_admins_can_delete_and_deletion_removes_all_blobs(cloud):
    store, app, admin = cloud
    lot = admin.post("/lots", data={"csrf": csrf(admin.get("/")), "name": "Test lot"}).location
    lot_id = lot.rsplit("/", 1)[1]
    tray = "a" * 32
    store.put_once(f"trays/{lot_id}/{tray}/tray.zip", b"zip")
    store.put_once(f"trays/{lot_id}/{tray}/created", b"2026-11-21T00:00:00+00:00")
    store.put_once(f"parts/{lot_id}/{tray}/0-abc", b"part")
    inspector = approved(app, admin, "inspector2", "inspector")
    assert inspector.get(lot + "/delete").status_code == 403
    assert "Delete this lot" not in inspector.get(lot).text
    assert inspector.post(lot + "/delete", data={"csrf": csrf(inspector.get("/"))}).status_code == 403
    page = admin.get(lot + "/delete")
    assert "and its 1 inspection" in page.text
    assert admin.post(lot + "/delete", data={"csrf": csrf(page)}).location == "/?notice=deleted"
    assert not [k for k in store if k.startswith(("lots/", "trays/", "parts/"))]
    (record,) = [json.loads(v) for k, v in store.items() if k.startswith("deletions/")]
    assert record["name"] == "Test lot" and record["by"] == "roaster" and record["records"] == [f"{lot_id}.{tray}"]


def test_people_keep_their_own_details_up_to_date(cloud):
    store, app, admin = cloud
    viewer = approved(app, admin, "kamala")
    page = viewer.get("/account")
    assert page.status_code == 200 and 'value="Kamala"' in page.text and "role <b>viewer</b>" in page.text
    assert 'href="/account"' in viewer.get("/").text.split("</header>")[0]
    token = csrf(page)
    details = {"csrf": token, "name": "Kamala Perera", "title": "Head roaster", "email": "Kamala@Example.com"}
    details |= {"phone": "+94 77 123 4567", "default_area": "roast"}
    for field, value, message in [
        ("name", "", "Enter your name"),
        ("email", "not-an-address", "email address"),
        ("phone", "call me", "phone number"),
        ("default_area", "cellar", "Choose an area"),
    ]:
        response = viewer.post("/account", data={**details, field: value})
        assert response.status_code == 400 and message in response.text
    assert viewer.post("/account", data=details).location == "/account?notice=saved"
    saved = viewer.get("/account?notice=saved").text
    assert "Your details are saved" in saved and 'value="kamala@example.com"' in saved
    assert "Kamala Perera · viewer" in viewer.get("/").text  # the header uses the new name
    users = admin.get("/admin/users").text
    assert (
        "Head roaster" in users and 'href="mailto:kamala@example.com"' in users and 'href="tel:+94771234567"' in users
    )
    assert viewer.post("/account", data={**details, "title": ""}).status_code == 303
    assert len(store.keys(f"users/{user_id('kamala')}/profile/")) == 2  # every edit is kept
    assert "Head roaster" not in admin.get("/admin/users").text
    assert viewer.get("/capture").status_code == 403  # editing your details needs no inspector role


def test_operator_details_and_preferred_area_reach_the_capture_page(cloud):
    _, app, admin = cloud
    page = admin.get("/account")
    assert "set in the deployment settings" in page.text and "Change your password" not in page.text
    form = {"csrf": csrf(page), "name": "Estate office", "title": "", "email": "", "phone": "", "default_area": "roast"}
    assert admin.post("/account", data=form).status_code == 303
    capture = admin.get("/capture").text
    assert "Estate office · admin" in capture
    assert re.search(r'value="roast" required checked', capture) and not re.search(
        r'value="harvest"[^>]*checked', capture
    )


def test_reset_password_comes_before_editing_details(cloud):
    _, app, admin = cloud
    approved(app, admin, "resetfirst")
    page = admin.get("/admin/users")
    reset = admin.post(f"/admin/users/{user_id('resetfirst')}", data={"csrf": csrf(page), "action": "reset"})
    temporary = re.search(r'<p class="temporary"><code>([^<]+)</code>', reset.text)[1]
    user = app.test_client()
    sign_in(user, "resetfirst", temporary)
    assert user.get("/account").location == "/account/password"


def test_phone_tab_bar_follows_role_and_page(cloud):
    _, app, admin = cloud

    def tabs(page):
        bar = page.text.split('<nav class="tabbar"', 1)[1].split("</nav>", 1)[0]
        names = re.findall(r"<span>(\w+)</span></a>", bar)
        current = re.search(r'aria-current="page">.*?<span>(\w+)</span></a>', bar, re.S)[1]
        return names, current

    viewer = approved(app, admin, "tabviewer")
    assert tabs(viewer.get("/")) == (["Lots", "Account"], "Lots")
    assert tabs(viewer.get("/account")) == (["Lots", "Account"], "Account")
    assert 'class="avatar" href="/account" aria-label="Your account: Tabviewer, viewer">T<' in viewer.get("/").text
    inspector = approved(app, admin, "tabinspector", "inspector")
    assert tabs(inspector.get("/capture")) == (["Lots", "Capture", "Account"], "Capture")
    assert tabs(admin.get("/admin/users")) == (["Lots", "Capture", "Users", "Account"], "Users")
    assert "Sign out" in viewer.get("/account").text  # phones hide the header's sign-out button
