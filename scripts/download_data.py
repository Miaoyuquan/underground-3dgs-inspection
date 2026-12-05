#!/usr/bin/env python3
"""
download_data.py — Reproducible Downloader & Verifier for Hangzhou 4-Site Benchmark
==================================================================================
Downloads dataset release assets from GitHub Releases, verifies SHA256 against
`data/SHA256SUMS.txt` / `data/manifest.json`, and optionally extracts them into `data/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_OWNER = "Miaoyuquan"
DEFAULT_REPO = "underground-3dgs-inspection"
DEFAULT_TAG = "v1.0.0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[GET] {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)


def main() -> int:
    ap = argparse.ArgumentParser(description="Download Hangzhou 4-Site Underground Garage Benchmark assets.")
    ap.add_argument("--owner", default=DEFAULT_OWNER)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--manifest", default=str(Path(__file__).resolve().parents[1] / "data" / "manifest.json"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "data" / "downloads"))
    ap.add_argument("--all", action="store_true", help="Download all release assets (default when --only is omitted).")
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of asset names or substrings (e.g. 3dgs space4).")
    ap.add_argument("--verify-only", action="store_true", help="Verify SHA256 checksums of already-downloaded archives in --out-dir without downloading.")
    ap.add_argument("--extract", action="store_true", help="Extract downloaded ZIPs into --out-dir/extracted.")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    assets = manifest.get("assets", [])

    selected = []
    for a in assets:
        if args.only and not args.all:
            if not any(tok.lower() in a["asset_name"].lower() for tok in args.only):
                continue
        selected.append(a)

    if not selected:
        print("[WARN] No matching assets found in manifest.", file=sys.stderr)
        return 1

    if args.verify_only:
        missing = 0
        mismatched = 0
        for a in selected:
            name = a["asset_name"]
            expected_sha = a.get("sha256")
            dest = out_dir / name
            if not dest.exists():
                print(f"[MISSING] {name}")
                missing += 1
                continue
            actual_sha = sha256_file(dest)
            if expected_sha and actual_sha != expected_sha:
                print(f"[MISMATCH] {name}: expected {expected_sha}, got {actual_sha}", file=sys.stderr)
                mismatched += 1
            else:
                print(f"[OK] {name} ({actual_sha[:12]}...)")
        print(f"[SUMMARY] verified={len(selected) - missing - mismatched}/{len(selected)} missing={missing} mismatched={mismatched}")
        return 0 if (missing == 0 and mismatched == 0) else 2

    for a in selected:
        name = a["asset_name"]
        expected_sha = a.get("sha256")
        url = f"https://github.com/{args.owner}/{args.repo}/releases/download/{args.tag}/{name}"
        dest = out_dir / name
        if dest.exists() and expected_sha and sha256_file(dest) == expected_sha:
            print(f"[SKIP] {name} (verified SHA256)")
        else:
            download_file(url, dest)
            actual_sha = sha256_file(dest)
            if expected_sha and actual_sha != expected_sha:
                print(f"[ERROR] SHA256 mismatch for {name}: expected {expected_sha}, got {actual_sha}", file=sys.stderr)
                return 2
            print(f"[OK] Verified {name} ({actual_sha[:12]}...)")

        if args.extract:
            ext_dir = out_dir / "extracted" / name.removesuffix(".zip")
            ext_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest, "r") as zf:
                zf.extractall(ext_dir)
            print(f"[UNZIP] Extracted -> {ext_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
