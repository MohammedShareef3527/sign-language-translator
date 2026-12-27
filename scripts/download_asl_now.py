"""Download the ASL-NOW fingerspelling dataset (MIT license) at a pinned revision.

Source: https://huggingface.co/datasets/sid220/asl-now-fingerspelling
Files are saved as data/external/asl_now/<LETTER>/<uuid>.json (one recording per file).
"""
import json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "sid220/asl-now-fingerspelling"
REVISION = "9b3c96ae0adb7744a2c9fc72692842e6b3e25e33"
OUT = Path(__file__).resolve().parents[1] / "data" / "external" / "asl_now"

def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()

def main():
    meta = json.loads(fetch(f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}"))
    files = [s["rfilename"] for s in meta["siblings"] if s["rfilename"].endswith(".json")]
    print(f"{len(files)} files listed at revision {REVISION[:8]}")

    def get(name):
        dest = OUT / name
        if dest.exists():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(fetch(f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"))

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(get, files))
    (OUT / "SOURCE.txt").write_text(f"{REPO} @ {REVISION}\nLicense: MIT\n")
    print("done:", sum(1 for _ in OUT.rglob("*.json")), "json files in", OUT)

if __name__ == "__main__":
    sys.exit(main())
