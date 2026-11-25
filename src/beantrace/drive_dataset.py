"""Copy reviewed tray evidence to a mounted Drive and build a lot-safe local training set."""

import csv
import hashlib
import io
import json
import re
import uuid
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from PIL import Image

from .classes import CLASS_NAMES

RID = re.compile(r"[0-9a-f]{32}\.[0-9a-f]{32}")
CHUNK = 1024 * 1024
DEMO_LOT = hashlib.sha256("Demo · synthetic tray".encode()).hexdigest()[:32]


def sync_reviews(url, password, folder):
    import requests

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with requests.Session() as http:
        http.auth = ("roaster", password)

        def get(path):
            r = http.get(url.rstrip("/") + "/feed" + path, timeout=80, allow_redirects=False)
            if r.status_code != 200:
                raise ValueError(f"Intake returned HTTP {r.status_code}. Check the deployment and operator password.")
            return r.content

        records = json.loads(get(""))["records"]
        for rid in records:
            if not RID.fullmatch(rid):
                raise ValueError("Invalid inspection identifier")
            out = folder / (rid + ".zip")
            if out.exists():
                continue
            prefix = "/" + rid + "/"
            info = json.loads(get(prefix + "info"))
            raw = b"".join(get(prefix + f"part-{i}") for i in range(info["parts"]))
            if len(raw) != info["size"] or hashlib.sha256(raw).hexdigest() != info["sha256"]:
                raise ValueError("Original photo checksum mismatch")
            archive = b"".join(get(prefix + f"archive-{i}") for i in range((info["archive_size"] + CHUNK - 1) // CHUNK))
            review = get(prefix + "review.json")
            temp = folder / f".{rid}.{uuid.uuid4().hex}.partial"
            try:
                with ZipFile(io.BytesIO(archive)) as source, ZipFile(temp, "w", ZIP_STORED) as dest:
                    manifest = json.loads(source.read("manifest.json"))
                    if manifest["sha256"] != info["sha256"] or len(json.loads(review)["labels"]) != len(
                        manifest["crops"]
                    ):
                        raise ValueError("Evidence does not match its review")
                    with Image.open(io.BytesIO(raw)) as photo:
                        suffix = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}[photo.format]
                    dest.writestr("original." + suffix, raw)
                    dest.writestr("review.json", review)
                    for name in source.namelist():
                        dest.writestr(name, source.read(name))
                temp.replace(out)
            finally:
                temp.unlink(missing_ok=True)
    return len(records)


def training_set(folder, out, *, include_demo=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in sorted(Path(folder).glob("*.zip")):
        if not RID.fullmatch(path.stem):
            continue
        lot, _ = path.stem.split(".")
        if lot == DEMO_LOT and not include_demo:
            continue
        with ZipFile(path) as z:
            manifest = json.loads(z.read("manifest.json"))
            review = json.loads(z.read("review.json"))
            if review["record"] != path.stem:
                raise ValueError(f"Review identifier mismatch in {path.name}")
            for crop, label in zip(manifest["crops"], review["labels"], strict=True):
                if label in CLASS_NAMES:
                    idx = int(crop["idx"])
                    rel = Path("crops") / lot / f"{path.stem}-{idx}.jpg"
                    target = out / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(f"crops/{idx}.jpg"))
                    rows.append((rel.as_posix(), label, "", lot, path.stem, crop["suggested"], manifest.get("area")))
    with (out / "labels.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "species", "lot_id", "inspection_id", "suggested", "area"])
        writer.writerows(rows)
    return len(rows), len({r[3] for r in rows})
