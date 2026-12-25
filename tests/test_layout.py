import tempfile
from pathlib import Path
import unittest

from research.run import digest, inventory, stage


class LayoutTests(unittest.TestCase):
    def test_staging_preserves_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace, entries = stage(Path(tmp) / "workspace")
            self.assertEqual(entries, inventory())
            for name, entry in entries.items():
                self.assertEqual(digest(workspace / name), entry["sha256_lf"])
            self.assertTrue((workspace / "nasab" / "core.py").is_file())

    def test_staging_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            sentinel = workspace / "serve91.py"
            sentinel.write_text("existing work", encoding="utf-8")
            with self.assertRaises(ValueError):
                stage(workspace)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "existing work")


if __name__ == "__main__":
    unittest.main()
