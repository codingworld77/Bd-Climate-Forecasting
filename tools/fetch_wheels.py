"""Download manylinux/win wheels for packages missing from the local environment."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

OUT = Path(r"D:\Brac_montly_data_Project\.venv\_wheels")
OUT.mkdir(parents=True, exist_ok=True)

PACKAGES = ["patsy", "formulaic", "interface-meta", "wrapt"]


def curl_json(url: str) -> bytes:
    res = subprocess.run(
        ["curl.exe", "-s", "--noproxy", "*", "--max-time", "60", url],
        capture_output=True,
        check=True,
    )
    return res.stdout


def pick_wheel(files: list[dict]) -> dict | None:
    def score(fn: str) -> int:
        fn = fn.lower()
        if fn.endswith(".whl"):
            if "cp310" in fn and "win_amd64" in fn:
                return 0
            if "py3-none-any" in fn or "py2.py3-none-any" in fn:
                return 1
        return 99

    ranked = sorted(files, key=lambda f: score(f["filename"]))
    if not ranked or score(ranked[0]["filename"]) == 99:
        return None
    return ranked[0]


def main() -> int:
    for pkg in PACKAGES:
        meta = json.loads(curl_json(f"https://pypi.org/pypi/{pkg}/json"))
        version = meta["info"]["version"]
        wheel = pick_wheel(meta["releases"][version])
        if wheel is None:
            print(f"FAIL  {pkg}: no compatible wheel for {version}")
            return 1
        dest = OUT / wheel["filename"]
        if dest.exists() and dest.stat().st_size == wheel["size"]:
            print(f"SKIP  {pkg} {version} (cached)")
            continue
        subprocess.run(
            [
                "curl.exe", "-L", "--noproxy", "*", "--max-time", "300",
                "--retry", "3", "-C", "-", "-o", str(dest), wheel["url"],
            ],
            check=True,
            capture_output=True,
        )
        ok = dest.stat().st_size == wheel["size"]
        print(f"{'OK  ' if ok else 'BAD '}{pkg} {version} {dest.stat().st_size/1e6:.2f} MB")
        if not ok:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
