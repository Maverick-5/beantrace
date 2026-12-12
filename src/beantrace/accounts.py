"""Sign-up, admin approval and role-based access for both intake apps.

Roles, lowest to highest:

* viewer: read the lot register, inspections and tray images.
* inspector: also create lots, upload trays and save reviews, including
  corrections to model suggestions.
* admin: also approve sign-ups, change roles and reset passwords.

The operator account (`roaster` with BEANTRACE_PASSWORD) is a built-in admin,
so a new deployment can approve its first users. Accounts live in an
append-only key store (`read`, `put_once`, `keys`): one immutable record per
sign-up, admin decision, password change and profile edit. The newest record
wins, and the earlier ones form the audit trail. People edit their own details
(display name, job title, email, phone, preferred area) at /account. Failed sign-ins and sign-ups are counted
per username and per client address in 15-minute windows.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from flask import Response, abort, g, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from .classes import AREAS

ROLES = ("viewer", "inspector", "admin")
REQUESTABLE = ("viewer", "inspector")
OPERATOR = "roaster"
USERNAME = re.compile(r"[a-z0-9][a-z0-9._-]{2,39}")
MIN_PASSWORD = 10
MAX_PASSWORD = 200

# Attempt limits per 15-minute window (the current and previous windows both count).
WINDOW_SECONDS = 15 * 60
LOGIN_FAILURES_PER_USER = 5
LOGIN_FAILURES_PER_ADDRESS = 30
SIGNUPS_PER_ADDRESS = 5
TOO_MANY = "Too many attempts. Wait 15 minutes and try again."

# Details people keep up to date themselves. The username and role are not among them.
PROFILE_FIELDS = ("name", "title", "email", "phone", "default_area")
EMAIL = re.compile(r"[^@\s]{1,64}@[^@\s]+\.[^@\s]+")
PHONE = re.compile(r"\+?[0-9][0-9 ()\-.]{4,29}")


def profile_error(profile):
    """Why a submitted profile cannot be saved, or None."""
    if not 1 <= len(profile["name"]) <= 80:
        return "Enter your name (up to 80 characters)."
    if len(profile["title"]) > 80:
        return "Keep your job title to 80 characters."
    if profile["email"] and (len(profile["email"]) > 254 or not EMAIL.fullmatch(profile["email"])):
        return "Enter an email address like name@example.com, or leave it empty."
    if profile["phone"] and not PHONE.fullmatch(profile["phone"]):
        return "Enter a phone number of digits, spaces and + ( ) - . only, or leave it empty."
    if profile["default_area"] not in {"", *AREAS}:
        return "Choose an area."
    return None


# Minimum role per endpoint and method. Anything not listed needs an admin.
PUBLIC = {"static", "login", "signup"}
SIGNED_IN = {"logout", "account_password"}
SELF = {"account"}  # any active account, once it has a password of its own
VIEW = {"home", "report", "lot", "qr", "tray_image", "review"}
INSPECT = {"new_lot", "edit_details", "part", "upload", "review", "capture", "capture_lot"}
OPERATOR_ONLY = {"feed", "asset"}  # Drive sync uses the operator's Basic credentials


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def stamp():
    """A sortable, unique key component."""
    return f"{now()}-{secrets.token_hex(4)}"


def rank(role):
    return ROLES.index(role) if role in ROLES else -1


@dataclass(frozen=True)
class User:
    uid: str
    username: str
    name: str
    role: str | None  # None until approved
    status: str  # pending, approved, rejected or disabled
    requested: str
    created: str
    decided_by: str | None = None
    decided_at: str | None = None
    must_change: bool = False  # set by an admin password reset
    credential: str = "initial"  # identifies the current password; changing it ends other sessions
    title: str = ""
    email: str = ""
    phone: str = ""
    default_area: str = ""  # preselected on the camera capture page

    @property
    def active(self):
        return self.status == "approved" and self.role in ROLES

    @property
    def is_operator(self):
        return self.uid == "operator"

    def can(self, role):
        return self.active and rank(self.role) >= rank(role)


OPERATOR_USER = User("operator", OPERATOR, "Roastery operator", "admin", "approved", "admin", "")


def user_id(username):
    return hashlib.sha256(("beantrace-user:" + username).encode()).hexdigest()[:32]


def check_new_password(password, confirm):
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        return f"Use a password of at least {MIN_PASSWORD} characters."
    if password != confirm:
        return "The two passwords do not match."
    return None


class Throttle:
    """Counts attempts in fixed windows. A recorded success clears earlier failures for that key."""

    def __init__(self, store, clock=time.time):
        self.store, self.clock = store, clock

    def _prefixes(self, scope, ident):
        digest = hashlib.sha256(f"beantrace-throttle:{scope}:{ident}".encode()).hexdigest()[:32]
        window = int(self.clock() // WINDOW_SECONDS)
        return [f"throttle/{scope}/{digest}/{w}/" for w in (window - 1, window)]

    def count(self, scope, ident):
        names = sorted(k.rsplit("/", 1)[1] for p in self._prefixes(scope, ident) for k in self.store.keys(p))
        n = 0
        for name in names:
            n = 0 if name.endswith("-ok") else n + 1
        return n

    def record(self, scope, ident, ok=False):
        self.store.put_once(
            self._prefixes(scope, ident)[1] + f"{time.time_ns():020d}-{secrets.token_hex(3)}" + ("-ok" if ok else "-x"),
            b"1",
        )


class Accounts:
    def __init__(self, store):
        self.store = store

    def sign_up(self, username, name, password, requested):
        """Create a pending account. Returns None when the username is taken."""
        uid = user_id(username)
        record = json.dumps(
            {
                "username": username,
                "name": name,
                "password": generate_password_hash(password),
                "requested": requested,
                "created": now(),
                "nonce": secrets.token_hex(8),
            }
        ).encode()
        key = f"users/{uid}/account"
        self.store.put_once(key, record)
        return uid if self.store.read(key) == record else None

    def _account(self, uid):
        raw = self.store.read(f"users/{uid}/account")
        return json.loads(raw) if raw else None

    def _latest(self, prefix):
        keys = sorted(self.store.keys(prefix))
        return (keys[-1].rsplit("/", 1)[1], json.loads(self.store.read(keys[-1]))) if keys else (None, {})

    def _credential(self, uid, account):
        key, record = self._latest(f"users/{uid}/passwords/")
        if key is None:
            return account["password"], False, "initial"
        return record["password"], record["must_change"], key

    def profile(self, uid):
        """The latest details a person saved for themselves ({} before their first edit)."""
        _, record = self._latest(f"users/{uid}/profile/")
        return {k: record[k] for k in PROFILE_FIELDS if isinstance(record.get(k), str)}

    def set_profile(self, uid, profile, *, by):
        record = {**{k: profile[k] for k in PROFILE_FIELDS}, "by": by, "at": now()}
        self.store.put_once(f"users/{uid}/profile/{stamp()}", json.dumps(record).encode())

    def with_profile(self, user):
        """The user with their saved details applied; an empty saved name keeps the original."""
        profile = self.profile(user.uid)
        if not profile.get("name"):
            profile.pop("name", None)
        return replace(user, **profile)

    def get(self, uid):
        account = self._account(uid)
        if account is None:
            return None
        _, state = self._latest(f"users/{uid}/decisions/")
        _, must_change, credential = self._credential(uid, account)
        return self.with_profile(
            User(
                uid=uid,
                username=account["username"],
                name=account["name"],
                role=state.get("role"),
                status=state.get("status", "pending"),
                requested=account["requested"],
                created=account["created"],
                decided_by=state.get("by"),
                decided_at=state.get("at"),
                must_change=must_change,
                credential=credential,
            )
        )

    def verify(self, uid, password):
        """Check a password. Runs a hash comparison even for unknown accounts."""
        account = self._account(uid) if uid else None
        stored = self._credential(uid, account)[0] if account else _DUMMY_HASH
        return check_password_hash(stored, password) and account is not None

    def authenticate(self, username, password):
        """Return (user, None) or (None, reason)."""
        uid = user_id(username) if USERNAME.fullmatch(username) else None
        if not self.verify(uid, password):
            return None, "Check your username and password."
        user = self.get(uid)
        if user.status == "pending":
            return None, "Your account is waiting for an admin to approve it."
        if not user.active:
            return None, "This account is not active. Ask an admin."
        return user, None

    def set_password(self, uid, password, *, must_change, by):
        record = {"password": generate_password_hash(password), "must_change": must_change, "by": by, "at": now()}
        self.store.put_once(f"users/{uid}/passwords/{stamp()}", json.dumps(record).encode())

    def decide(self, uid, status, role, by):
        if status not in {"approved", "rejected", "disabled"} or (status == "approved" and role not in ROLES):
            raise ValueError("Choose a valid decision")
        event = {"status": status, "role": role if status == "approved" else None, "by": by, "at": now()}
        self.store.put_once(f"users/{uid}/decisions/{stamp()}", json.dumps(event).encode())

    def all(self):
        uids = {key.split("/")[1] for key in self.store.keys("users/") if key.endswith("/account")}
        order = {"pending": 0, "approved": 1, "disabled": 2, "rejected": 3}
        return sorted((u for u in map(self.get, uids) if u), key=lambda u: (order[u.status], u.username))


_DUMMY_HASH = generate_password_hash(secrets.token_hex(16))


def remote_address():
    return request.remote_addr or "unknown"


def install(app, store, password, secret, *, client_address=remote_address, basic_for_browsers=True):
    """Add sign-up, sign-in, password and admin pages and the role check to an intake Flask app."""
    accounts = Accounts(store)
    throttle = Throttle(store)
    operator_token = hmac.new(secret.encode(), b"operator-session:" + password.encode(), hashlib.sha256).hexdigest()

    def operator_login(username, candidate):
        return username == OPERATOR and hmac.compare_digest(candidate.encode(), password.encode())

    def signed_in_user():
        if session.get("operator") == operator_token:
            return accounts.with_profile(OPERATOR_USER)
        uid = session.get("user")
        user = accounts.get(uid) if isinstance(uid, str) else None
        if user and user.active and session.get("credential") == user.credential:
            return user
        return None

    def required_role():
        endpoint = request.endpoint
        if endpoint in VIEW and request.method in {"GET", "HEAD"}:
            return "viewer"
        if endpoint in INSPECT:
            return "inspector"
        return "admin"

    @app.before_request
    def protect():
        endpoint = request.endpoint
        if endpoint == "static" or request.blueprint == "demo":
            return None
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(24)
        g.user = signed_in_user()
        auth = request.authorization
        if auth and auth.type == "basic" and operator_login(auth.username, auth.password or ""):
            # Scripts and the Drive sync send Basic credentials. Browsers replay cached ones after sign-out.
            script = g.user is None and basic_for_browsers and not request.headers.get("Sec-Fetch-Mode")
            if endpoint in OPERATOR_ONLY or script:
                g.user = OPERATOR_USER
        if endpoint in OPERATOR_ONLY:
            if g.user is None or not g.user.is_operator:
                return Response("Sign-in required.", 401, {"WWW-Authenticate": 'Basic realm="BeanTrace"'})
        elif endpoint not in PUBLIC:
            if g.user is None:
                if request.method != "GET":
                    return Response("Sign in again before submitting.", 401)
                if endpoint in {"lot", "review", "tray_image", "report"}:
                    session["return_to"] = request.full_path.rstrip("?")
                return redirect(url_for("login"))
            if g.user.must_change and endpoint not in SIGNED_IN:
                if request.method != "GET":
                    abort(403, "Set a new password first.")
                return redirect(url_for("account_password"))
            if endpoint not in SIGNED_IN | SELF and not g.user.can(required_role()):
                abort(403, "Your role does not allow this. Ask an admin for access.")
        if request.method == "POST":
            token = request.headers.get("X-CSRF-Token") or request.form.get("csrf", "")
            if not hmac.compare_digest(session["csrf"].encode(), token.encode()):
                abort(403, "Reload the page and try again.")
        return None

    @app.context_processor
    def roles():
        user = g.get("user")
        return {
            "current": user,
            "accounts_enabled": True,
            "can_inspect": bool(user and user.can("inspector")),
            "is_admin": bool(user and user.can("admin")),
            "can_delete": bool(user and user.can("admin")),
        }

    def start_session(**values):
        destination = session.get("return_to", url_for("home"))
        if not destination.startswith("/") or destination.startswith("//"):
            destination = url_for("home")
        session.clear()
        session.permanent = True
        session.update(values, csrf=secrets.token_urlsafe(24))
        return redirect(destination, 303)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if g.user:
            return redirect(url_for("home"))
        if request.method == "GET":
            return render_template("login.html", notice=request.args.get("notice"))
        username = request.form.get("username", "").strip().lower()[:64]
        candidate = request.form.get("password", "")[:MAX_PASSWORD]
        address = client_address()
        if (
            throttle.count("login-user", username) >= LOGIN_FAILURES_PER_USER
            or throttle.count("login-address", address) >= LOGIN_FAILURES_PER_ADDRESS
        ):
            return render_template("login.html", username=username, error=TOO_MANY), 429
        if operator_login(username, candidate):
            throttle.record("login-user", username, ok=True)
            return start_session(operator=operator_token)
        user, error = accounts.authenticate(username, candidate)
        if user is None:
            if error.startswith("Check"):
                throttle.record("login-user", username)
                throttle.record("login-address", address)
            return render_template("login.html", username=username, error=error), 401
        throttle.record("login-user", username, ok=True)
        return start_session(user=user.uid, credential=user.credential)

    @app.route("/signup", methods=["GET", "POST"])
    def signup():
        if g.user:
            return redirect(url_for("home"))
        if request.method == "GET":
            return render_template("signup.html", form={})
        form = {k: request.form.get(k, "").strip() for k in ("username", "name", "requested")}
        form["username"] = form["username"].lower()
        password, confirm = request.form.get("password", ""), request.form.get("confirm", "")
        address = client_address()
        error = None
        if throttle.count("signup-address", address) >= SIGNUPS_PER_ADDRESS:
            return render_template("signup.html", form=form, error=TOO_MANY), 429
        if not USERNAME.fullmatch(form["username"]) or form["username"] == OPERATOR:
            error = "Choose a username of 3 to 40 lowercase letters, digits, dots, dashes or underscores."
        elif not 1 <= len(form["name"]) <= 80:
            error = "Enter your name (up to 80 characters)."
        elif error := check_new_password(password, confirm):
            pass
        elif form["requested"] not in REQUESTABLE:
            error = "Choose the access you need."
        else:
            throttle.record("signup-address", address)
            if accounts.sign_up(form["username"], form["name"], password, form["requested"]) is None:
                error = "That username is taken. Choose another."
        if error:
            return render_template("signup.html", form=form, error=error), 400
        return redirect(url_for("login", notice="requested"), 303)

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"), 303)

    @app.route("/account/password", methods=["GET", "POST"])
    def account_password():
        user = g.user
        if user.is_operator:
            abort(400, "The operator password is set in the deployment settings.")
        if request.method == "GET":
            return render_template("password.html")
        current = request.form.get("current", "")[:MAX_PASSWORD]
        new, confirm = request.form.get("password", ""), request.form.get("confirm", "")
        if throttle.count("login-user", user.username) >= LOGIN_FAILURES_PER_USER:
            return render_template("password.html", error=TOO_MANY), 429
        if not accounts.verify(user.uid, current):
            throttle.record("login-user", user.username)
            return render_template("password.html", error="Your current password is not correct."), 400
        error = check_new_password(new, confirm) or (
            "Choose a password different from the current one." if new == current else None
        )
        if error:
            return render_template("password.html", error=error), 400
        accounts.set_password(user.uid, new, must_change=False, by=user.username)
        session["credential"] = accounts.get(user.uid).credential  # keep this session, end the others
        return redirect(url_for("home", notice="password"), 303)

    @app.route("/account", methods=["GET", "POST"])
    def account():
        user = g.user
        if request.method == "GET":
            return render_template("account.html", form=user, areas=AREAS, saved=request.args.get("notice") == "saved")
        form = {k: request.form.get(k, "").strip() for k in PROFILE_FIELDS}
        form["email"] = form["email"].lower()
        if error := profile_error(form):
            return render_template("account.html", form=form, areas=AREAS, error=error), 400
        accounts.set_profile(user.uid, form, by=user.username)
        return redirect(url_for("account", notice="saved"), 303)

    @app.get("/admin/users")
    def admin_users():
        return render_template("users.html", users=accounts.all(), roles=ROLES)

    @app.post("/admin/users/<uid>")
    def admin_decide(uid):
        user = accounts.get(uid) if re.fullmatch(r"[0-9a-f]{32}", uid) else None
        if user is None:
            abort(404)
        if user.uid == g.user.uid:
            abort(400, "Ask another admin to change your own account.")
        action = request.form.get("action")
        role = request.form.get("role")
        if action == "reset":
            temporary = secrets.token_urlsafe(9)
            accounts.set_password(uid, temporary, must_change=True, by=g.user.username)
            # Shown once in this response only; never stored in plain text or in the session cookie.
            return render_template("users.html", users=accounts.all(), roles=ROLES, reset=(user, temporary))
        statuses = {"approve": "approved", "reject": "rejected", "disable": "disabled"}
        if action not in statuses or (action == "approve" and role not in ROLES):
            abort(400, "Choose a role and an action.")
        accounts.decide(uid, statuses[action], role, g.user.username)
        return redirect(url_for("admin_users"), 303)

    return accounts


def install_open(app):
    """Local single-operator mode (no password, localhost only): every request is the operator."""

    @app.before_request
    def open_access():
        g.user = OPERATOR_USER
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(24)
        if request.method == "POST" and not hmac.compare_digest(
            session["csrf"].encode(), request.form.get("csrf", "").encode()
        ):
            abort(403, "Reload the page and submit the form again.")

    @app.context_processor
    def roles():
        return {"current": None, "accounts_enabled": False, "can_inspect": True, "is_admin": False, "can_delete": True}
