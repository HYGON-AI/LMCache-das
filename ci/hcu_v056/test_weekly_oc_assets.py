import hashlib
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

assets = runpy.run_path(str(Path(__file__).with_name("weekly_oc_assets.py")))


class OfflineAssets(unittest.TestCase):
    def test_only_verified_archives_are_handed_off(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, image = assets["NAMES"]
            for name in (env, image):
                (root / name).write_bytes(name.encode())
            lock = dict(sha256={n: hashlib.sha256(n.encode()).hexdigest() for n in (env, image)},
                        score_image_id="sha256:" + "a" * 64)
            assets["stage"](root, root / "valid", lock)
            self.assertEqual((root / "valid" / image).read_bytes(), image.encode())
            (root / image).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                assets["stage"](root, root / "invalid", lock)
            self.assertEqual(list((root / "invalid").iterdir()), [])
            (root / env).unlink()
            with self.assertRaises(FileNotFoundError):
                assets["stage"](root, root / "missing", lock)


if __name__ == "__main__":
    unittest.main()
