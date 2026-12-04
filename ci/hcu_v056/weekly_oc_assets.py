"""Stage the two release-pinned archives from the read-only ARC mount; no network."""
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path("/ci_public/lmcache-v056-offline/oc-0.5.5-r1")
NAMES = ("weekly-oc-env.tgz", "weekly-oc-score-image.tar.gz")


def stage(root, out, lock):
    if set(lock["sha256"]) != set(NAMES) or not re.fullmatch(r"sha256:[0-9a-f]{64}", lock["score_image_id"]):
        raise ValueError("Invalid offline release lock")
    out.mkdir(exist_ok=False)
    with TemporaryDirectory(dir=out) as tmp:
        for name in NAMES:
            expected = lock["sha256"][name]
            if not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError(f"Invalid SHA256 for {name}")
            digest = hashlib.sha256()
            with (root / name).open("rb") as src, (Path(tmp) / name).open("xb") as dst:
                for chunk in iter(lambda: src.read(4 << 20), b""):
                    digest.update(chunk)
                    dst.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"SHA256 mismatch for {name}; refusing to use or download a replacement")
        for name in NAMES:
            (Path(tmp) / name).rename(out / name)
    print(f"Verified OpenCompass archives from {root}", flush=True)


if __name__ == "__main__":
    stage(ROOT, Path(sys.argv[1]), json.loads(Path(__file__).with_name("weekly-oc-lock.json").read_text()))
