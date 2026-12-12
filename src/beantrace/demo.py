"""Read-only example workspace. No credentials, store or inspection uploads."""

import io

import qrcode
from flask import Blueprint, Flask, Response, abort, render_template, url_for

from .register import grade_date, register_page, report_page

demo = Blueprint("demo", __name__, url_prefix="/demo")

# Fictional deliveries and reviewer decisions. An empty grade denotes a draft.
EXAMPLES = {
    "kandy": ("KD-026", "Kandy", "Hilltop Gardens", "Typica", "Washed", "120", "good", ""),
    "ella": ("EL-025", "Ella", "Fern Hill", "Bourbon", "Honey", "85", "excellent", "good"),
    "matale": ("MT-024", "Matale", "North Ridge", "Catimor", "Natural", "150", "poor", None),
    "badulla": ("BD-023", "Badulla", "Cloudbank Estate", "Typica", "Washed", "90", "fair", "good"),
    "nuwara": ("NE-022", "Nuwara Eliya", "Highland Co-op", "Bourbon", "Natural", "62", "", None),
    "haputale": ("HP-021", "Haputale", "Valley Mill", "Catimor", "Washed", "200", "good", "excellent"),
    "knuckles": ("KN-020", "Knuckles", "Juniper Farm", "Typica", "Honey", "75", "reject", None),
    "dimbula": ("DM-019", "Dimbula", "Sunrise Gardens", "Bourbon", "Washed", "100", "excellent", "excellent"),
}


def delivery(key):
    if key not in EXAMPLES:
        abort(404)
    name, origin, supplier, variety, process, weight, harvest, roast = EXAMPLES[key]
    day = int(name[-2:])
    details = {
        "received": f"2026-11-{day:02d}",
        "supplier": supplier,
        "origin": origin,
        "weight": weight,
        "process": process,
        "variety": variety,
    }
    rows = []
    for area, grade, offset in [("harvest", harvest, 0), ("roast", roast, 1)]:
        if grade is None:
            continue
        stamp = f"2026-11-{day + offset:02d}T09:30:00+00:00"
        rows.append(
            {
                "id": key + area,
                "lot": key,
                "area": area,
                "created": stamp,
                "saved": bool(grade),
                "graded": stamp if grade else None,
                "quality": grade,
                "model_quality": grade,
                "by": "Sample inspector" if grade else "",
                "note": {
                    "poor": "Several broken beans. Sort again before roasting.",
                    "reject": "Multiple visible defects. Hold for supplier review.",
                    "fair": "Some broken beans. Hand-sort before roasting.",
                    "good": "Even roast with a few lighter beans." if offset else "Uniform colour with minor defects.",
                    "excellent": "Even colour across the tray." if offset else "Clean, evenly sized green beans.",
                }.get(grade, ""),
            }
        )
    return {"id": key, "name": name, "details": details}, rows


@demo.get("")
def index():
    lots, rows = [], []
    for key in EXAMPLES:
        lot, trays = delivery(key)
        lots.append(lot)
        rows.extend(trays)
    return register_page(lots, rows, sample=True)


@demo.get("/lots/<key>")
def report(key):
    lot, rows = delivery(key)
    return report_page(lot, reversed(rows), lot["details"], sample=True)


@demo.get("/lots/<key>/qr.png")
def qr(key):
    if key not in EXAMPLES:
        abort(404)
    stream = io.BytesIO()
    qrcode.make(url_for("demo.report", key=key, _external=True)).save(stream, format="PNG")
    return Response(stream.getvalue(), mimetype="image/png")


def preview_app():
    """Serve only fixed examples on a Vercel preview without account configuration."""
    app = Flask(__name__)
    app.config["SAMPLE_ONLY"] = True
    app.register_blueprint(demo)
    app.add_template_filter(grade_date)

    @app.get("/")
    @app.get("/login")
    def login():
        return render_template("preview.html")

    return app
