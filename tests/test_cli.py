import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CliTests(unittest.TestCase):
    def test_json_input(self):
        problem = dict(ids=["a", "b"], durations=[60],
                       worlds=[[[0, 0, 5, 30], [1, 0, 10, 15]]], k=1)
        run = subprocess.run([sys.executable, "-m", "nasab"], input=json.dumps(problem),
                             capture_output=True, text=True, check=True)
        result = json.loads(run.stdout)
        self.assertEqual(result["status"], "OPTIMAL")
        self.assertEqual(result["drop"], ["a"])
        self.assertEqual(result["ticks"], [5])

    def test_unknown_snapshot_does_not_create_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "workspace"
            run = subprocess.run([sys.executable, "-m", "research.run", "run",
                                  str(workspace), "missing.py"], capture_output=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertFalse(workspace.exists())


if __name__ == "__main__":
    unittest.main()
