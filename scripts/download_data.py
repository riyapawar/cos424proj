"""Download the collusion.wiki export into data/raw/ and verify checksums.

Usage:  python scripts/download_data.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
URL = "https://collusion.wiki/explorer/download/full-wiki-logs.zip"

# Published on https://collusion.wiki/explorer/download (checksums of the expanded files)
SHA256 = {
    "pages.jsonl": "92b296170b496b836cdf5ef783bed9465d2d75db7e1a0becec1c36c8b7c42cfd",
    "revisions.jsonl": "60df4a515178230aa952d9f64f6215aea4bd95ab2f05e31e484cf9b887e3f793",
    "events.jsonl": "588584295f1c4a7c3d90b04075ab151504f165ff069534d935cda08853ec28b1",
    "labels.jsonl": "d94aecd84baecda46344f5b8726a95a9c81e7e41a1c0969fc89a90c8906f0388",
    "manifest.json": "b6d53e16b5d9a6a0a98d4577238835ee7a574d7d10a8f1312330b4e626c6ba2b",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    zip_path = RAW / "full-wiki-logs.zip"
    if not zip_path.exists():
        print(f"downloading {URL} ...")
        req = urllib.request.Request(URL, headers={"User-Agent": "cos424-dsewiki-project/0.1"})
        with urllib.request.urlopen(req, timeout=120) as r, open(zip_path, "wb") as out:
            out.write(r.read())
        print(f"saved {zip_path} ({zip_path.stat().st_size/1e6:.1f} MB)")
    else:
        print(f"{zip_path} already present")

    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name in SHA256 or name.endswith((".jsonl", ".json")):
                target = RAW / name
                if not target.exists():
                    with zf.open(member) as src, open(target, "wb") as dst:
                        dst.write(src.read())
                print(f"extracted {name}")

    ok = True
    for name, expected in SHA256.items():
        p = RAW / name
        if not p.exists():
            print(f"  MISSING   {name}")
            ok = False
            continue
        got = sha256(p)
        status = "ok" if got == expected else "CHECKSUM MISMATCH (export may have been updated upstream)"
        print(f"  {status:>8}  {name}")
        ok &= got == expected
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
