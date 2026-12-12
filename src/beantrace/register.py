"""The same lot register, delivery information and printable report for both stores."""

import json
import re
from collections import defaultdict
from datetime import date

from flask import abort, g, redirect, render_template, request, url_for

from . import accounts
from .classes import AREAS, LOT_GRADES
from .grade import latest_lot_grades

FIELDS = {
    "origin": "Origin",
    "supplier": "Supplier",
    "variety": "Variety",
    "process": "Process",
    "weight": "Weight (kg)",
    "received": "Received",
}


def details_for(store, lot_id):
    """Edits are append-only, like account profiles. Older lots need no migration."""
    key = max(store.keys(f"details/{lot_id}/"), default=None)
    record = store.read(key) if key else None
    return json.loads(record)["fields"] if record else {}


def save_details(store, lot_id):
    fields = {key: request.form.get(key, "").strip() for key in FIELDS}
    if any(len(value) > 100 or not value.isprintable() for value in fields.values()):
        abort(400, "Use up to 100 printable characters per field.")
    weight = fields["weight"]
    if weight and (not re.fullmatch(r"[0-9]{1,7}(\.[0-9]{1,3})?", weight) or float(weight) <= 0):
        abort(400, "Enter a positive weight below 10,000,000 kg with up to three decimal places.")
    received = fields["received"]
    if received:
        try:
            if date.fromisoformat(received).isoformat() != received:
                raise ValueError
        except ValueError:
            abort(400, "Enter a valid delivery date.")
    record = {"fields": fields, "by": g.user.username, "at": accounts.now()}
    store.put_once(f"details/{lot_id}/{accounts.stamp()}", json.dumps(record).encode())
    return redirect(url_for("lot", lot_id=lot_id, notice="details"), 303)


def grade_date(stamp):
    """SQLite stores ISO timestamps, Blob markers store sortable digits in UTC."""
    return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}" if stamp.isdigit() else stamp[:10]


def register_page(lots, rows, *, store=None, sample=False):
    # Group once. Never open the photo archives or read each review for the register.
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["lot"]].append(dict(row))
    # A single prefix listing rather than one listing per lot. Read only the latest revision.
    revisions = {}
    if store is not None:
        for key in sorted(store.keys("details/")):
            revisions[key.split("/")[1]] = key
    items = []
    for lot in lots:
        records = grouped[lot["id"]]
        drafts = [r["id"] for r in records if not r["saved"]]
        latest = latest_lot_grades(records)
        details = dict(lot).get("details", {})
        if lot["id"] in revisions:
            revision = store.read(revisions[lot["id"]])
            if revision:
                details = json.loads(revision)["fields"]
        items.append(
            {
                "details": details,
                **dict(lot),
                "n": len(records),
                "latest": latest,
                "pending": len(drafts),
                "resume": drafts[0] if len(drafts) == 1 else None,
                "flagged": any(v["grade"] in {"poor", "reject"} for v in latest.values()),
                "both": all(key in latest for key in AREAS),
                "last": max((grade_date(v["graded"]) for v in latest.values()), default=""),
            }
        )
    return render_template(
        "home.html",
        lots=items,
        areas=AREAS,
        grades=LOT_GRADES,
        sample=sample,
    )


def report_page(lot, rows, details, *, sample=False):
    records = [dict(row) for row in rows]
    return render_template(
        "report.html",
        lot=lot,
        records=records,
        latest=latest_lot_grades(reversed(records)),
        details=details,
        fields=FIELDS,
        areas=AREAS,
        sample=sample,
    )
