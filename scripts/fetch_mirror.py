#!/usr/bin/env python3
"""Download a HuggingFace repo tree through hf-mirror.com, preserving paths.
Uses curl for the transfer (handles keep-alive and resume correctly).
Usage: fetch_mirror.py <repo> <destdir> [skip-substrings...]"""
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request

BASE = "https://hf-mirror.com"


def tree(repo):
    url = f"{BASE}/api/models/{repo}/tree/main?recursive=true"
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def download(repo, path, dest):
    out = os.path.join(dest, path)
    os.makedirs(os.path.dirname(out) or dest, exist_ok=True)
    url = f"{BASE}/{repo}/resolve/main/{urllib.parse.quote(path)}"
    r = subprocess.run(
        ["curl", "-fL", "-sS", "-C", "-", "--retry", "3", "--retry-delay", "2",
         "-m", "600", "-o", out, url],
        capture_output=True, text=True,
    )
    if r.returncode == 0 or (r.returncode == 33 and os.path.exists(out)):
        return True, os.path.getsize(out) if os.path.exists(out) else 0
    return False, (r.stderr or f"curl rc={r.returncode}").strip()[:120]


def main():
    repo, dest = sys.argv[1], sys.argv[2]
    skips = [a for a in sys.argv[3:] if a]
    os.makedirs(dest, exist_ok=True)

    files = [x for x in tree(repo) if x["type"] == "file"]
    wanted = [f for f in files if not any(s in f["path"] for s in skips)]
    total = sum(f.get("size", 0) for f in wanted)
    print(f"{repo}: {len(wanted)} files, {total/1048576:.1f} MB", flush=True)

    failed = []
    for i, f in enumerate(wanted, 1):
        out = os.path.join(dest, f["path"])
        if os.path.exists(out) and os.path.getsize(out) == f.get("size", -1):
            continue
        ok, info = download(repo, f["path"], dest)
        if not ok:
            failed.append(f["path"])
            print(f"  [{i}/{len(wanted)}] FAILED {f['path']}: {info}", flush=True)
        elif f.get("size", 0) > 1048576:
            print(f"  [{i}/{len(wanted)}] {f['path']} ({info/1048576:.1f} MB)", flush=True)

    print(f"done: {len(wanted)-len(failed)} ok, {len(failed)} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
