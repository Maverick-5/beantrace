"""Copy every object from the Vercel Blob store to the R2 (S3-compatible) bucket.

    pip install -r requirements.txt boto3
    export BLOB_READ_WRITE_TOKEN=...        # the Blob store's read-write token (Vercel → Storage → store → .env.local)
    export BEANTRACE_S3_BUCKET=beantrace BEANTRACE_S3_ENDPOINT=https://<account>.r2.cloudflarestorage.com
    export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...   # an R2 API token with Object Read & Write
    python scripts/migrate_blob_to_r2.py --dry-run
    python scripts/migrate_blob_to_r2.py

Keys keep their names, so lots, trays, reviews, users, throttles, details and deletion
records stay valid. Every key is immutable, so the copy is safe to rerun: keys already
in the bucket are skipped and an interrupted run continues where it stopped.
Values and credentials are never printed.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from beantrace.cloud import PrivateBlobs, S3Blobs  # noqa: E402


def plan(source_keys, target_keys):
    """Keys still to copy, in a stable order."""
    return sorted(set(source_keys) - set(target_keys))


def copy(keys, fetch, target, *, log=print):
    for done, key in enumerate(keys, 1):
        target.put_once(key, fetch(key))
        if done % 100 == 0 or done == len(keys):
            log(f"copied {done}/{len(keys)}")


def summary(keys):
    return ", ".join(f"{prefix}: {n}" for prefix, n in sorted(Counter(k.split("/")[0] for k in keys).items()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="count what would be copied and stop")
    parser.add_argument("--prefix", default="", help="copy only keys under this prefix")
    args = parser.parse_args(argv)

    bucket = os.environ.get("BEANTRACE_S3_BUCKET")
    if not bucket or not os.environ.get("BLOB_READ_WRITE_TOKEN"):
        parser.error("set BLOB_READ_WRITE_TOKEN and BEANTRACE_S3_BUCKET (plus the R2 endpoint and keys)")
    source = PrivateBlobs()
    target = S3Blobs(
        bucket, endpoint_url=os.environ.get("BEANTRACE_S3_ENDPOINT"), region=os.environ.get("BEANTRACE_S3_REGION")
    )

    source_keys = source.keys(args.prefix)
    todo = plan(source_keys, target.keys(args.prefix))
    print(f"Blob store: {len(source_keys)} objects ({summary(source_keys) or 'none'})")
    print(f"To copy: {len(todo)}; already in the bucket: {len(source_keys) - len(todo)}")
    if args.dry_run or not todo:
        return 0

    # get_blob only: a head per key would double the Blob operations the copy uses.
    copy(todo, lambda key: source.sdk.get_blob(key, access="private").body, target)

    missing = plan(source_keys, target.keys(args.prefix))
    if missing:
        print(f"{len(missing)} objects are still missing; rerun to retry them.", file=sys.stderr)
        return 1
    print("All objects are in the bucket.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
