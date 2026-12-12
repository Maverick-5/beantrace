"""Deploy this folder to the Vercel project that serves a given domain, without the Node CLI.

    python scripts/deploy_vercel.py --dry-run
    python scripts/deploy_vercel.py --domain beantrace-eight.vercel.app --prod
    python scripts/deploy_vercel.py --prod --redirect-to https://beantrace-xxxx.a.run.app

--redirect-to replaces the app on Vercel with a redirect of every path to the new
host, so QR labels printed with the Vercel hostname keep opening their lots. The
redirect runs no function and reads no Blob storage.

The token comes from VERCEL_TOKEN or ~/.config/beantrace/vercel-token and is
never printed. Files follow .vercelignore. Environment variables stay as set
on the Vercel project.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.vercel.com"
TOKEN_FILE = Path.home() / ".config" / "beantrace" / "vercel-token"


def ignored(rel: str, patterns: list[str]) -> bool:
    parts = rel.split("/")
    for pattern in patterns:
        if pattern.endswith("/"):
            if any(fnmatch.fnmatch(part, pattern[:-1]) for part in parts[:-1]):
                return True
        elif fnmatch.fnmatch(parts[-1], pattern) or fnmatch.fnmatch(rel, pattern):
            return True
    return False


def collect(root: Path = ROOT) -> list[tuple[str, bytes]]:
    patterns = [
        line.strip()
        for line in (root / ".vercelignore").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    files = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_file() and not ignored(rel, patterns + [".DS_Store", ".vercel/"]):
            files.append((rel, path.read_bytes()))
    return files


def redirect_files(origin: str) -> list[tuple[str, bytes]]:
    """A static deployment that sends every path, query included, to the same path on origin."""
    origin = origin.rstrip("/")
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+(:[0-9]+)?", origin):
        sys.exit("--redirect-to takes an https origin such as https://beantrace-xxxx.a.run.app")
    config = {
        "$schema": "https://openapi.vercel.sh/vercel.json",
        "framework": None,
        "buildCommand": "",
        "redirects": [{"source": "/(.*)", "destination": origin + "/$1", "permanent": False}],
    }
    page = f'<!doctype html><meta http-equiv="refresh" content="0;url={origin}/"><a href="{origin}/">BeanTrace</a>'
    return [("vercel.json", json.dumps(config, indent=2).encode()), ("index.html", page.encode())]


def token() -> str:
    value = os.environ.get("VERCEL_TOKEN") or (TOKEN_FILE.read_text().strip() if TOKEN_FILE.is_file() else "")
    if not value:
        sys.exit(f"Set VERCEL_TOKEN or save a token to {TOKEN_FILE}")
    return value


def find_project(http, domain: str):
    """Return (team_id or None, project) for the project that serves domain."""
    scopes = [None] + [t["id"] for t in http.get(f"{API}/v2/teams").json().get("teams", [])]
    matches = []
    for team in scopes:
        params = {"teamId": team} if team else {}
        projects = http.get(f"{API}/v9/projects", params={**params, "limit": 100}).json().get("projects", [])
        for project in projects:
            domains = http.get(f"{API}/v9/projects/{project['id']}/domains", params=params).json().get("domains", [])
            aliases = project.get("targets", {}).get("production", {}).get("alias", []) or []
            if domain in {d["name"] for d in domains} | set(aliases):
                matches.append((team, project))
    if len(matches) != 1:
        found = ", ".join(p["name"] for _, p in matches) or "none"
        sys.exit(f"Expected exactly one project serving {domain}; found {found}")
    return matches[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", default="beantrace-eight.vercel.app")
    p.add_argument("--prod", action="store_true", help="Deploy to production (default: preview)")
    p.add_argument("--dry-run", action="store_true", help="List the files that would be uploaded")
    p.add_argument("--redirect-to", metavar="ORIGIN", help="Deploy only a redirect of every path to this https origin")
    a = p.parse_args()

    files = redirect_files(a.redirect_to) if a.redirect_to else collect()
    if a.dry_run:
        for rel, data in files:
            print(f"{len(data):>9}  {rel}")
        print(f"{len(files)} files, {sum(len(d) for _, d in files) / 1e6:.2f} MB")
        return

    import requests

    http = requests.Session()
    http.headers["Authorization"] = f"Bearer {token()}"
    team, project = find_project(http, a.domain)
    params = {"teamId": team} if team else {}
    print(f"Project {project['name']} ({'team' if team else 'personal account'})")

    manifest = []
    for rel, data in files:
        sha = hashlib.sha1(data).hexdigest()
        r = http.post(
            f"{API}/v2/files",
            params=params,
            data=data,
            headers={"x-vercel-digest": sha, "Content-Type": "application/octet-stream"},
        )
        r.raise_for_status()
        manifest.append({"file": rel, "sha": sha, "size": len(data)})
    print(f"Uploaded {len(manifest)} files")

    body = {"name": project["name"], "project": project["id"], "files": manifest}
    if a.prod:
        body["target"] = "production"
    r = http.post(f"{API}/v13/deployments", params=params, json=body)
    if r.status_code >= 400:
        sys.exit(f"Deployment request failed: HTTP {r.status_code} {r.text[:500]}")
    deployment = r.json()
    print(f"Deployment {deployment['id']} building at https://{deployment['url']}")
    for _ in range(120):
        state = http.get(f"{API}/v13/deployments/{deployment['id']}", params=params).json()
        if state.get("readyState") in {"READY", "ERROR", "CANCELED"}:
            break
        time.sleep(5)
    print("State:", state.get("readyState"), "| aliases:", ", ".join(state.get("alias", [])) or "none")
    if state.get("readyState") != "READY":
        sys.exit(1)


if __name__ == "__main__":
    main()
