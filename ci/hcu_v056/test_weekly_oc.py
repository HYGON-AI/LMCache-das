import json
from pathlib import Path
import runpy
import tempfile
import unittest

oc = runpy.run_path(str(Path(__file__).with_name("weekly_oc.py")))


class Weekly(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.result = self.root / "results/deepseek-weekly"
        self.pred = self.root / "predictions/deepseek-weekly"
        self.result.mkdir(parents=True)
        self.pred.mkdir(parents=True)
        for name, size in oc["COUNTS"].items():
            (self.pred / (name + ".json")).write_text(json.dumps({i: {"prediction": "ok"} for i in range(size)}))
            self.set_score(name, 70)

    def set_score(self, name, score):
        (self.result / (name + ".json")).write_text(json.dumps({oc["METRICS"][name]: score}))

    def gate(self):
        oc["scores"](self.root, self.root / "report.json")

    def test_exact_threshold(self):
        self.gate()

    def test_single_low_score(self):
        for name in ("openai_humaneval", "gsm8k"):
            self.set_score(name, 69.99)
            with self.assertRaises(ValueError):
                self.gate()
            self.set_score(name, 99)

    def test_missing_metric(self):
        self.set_score("cmmlu-computer_science", None)
        with self.assertRaises(ValueError):
            self.gate()

    def test_no_partial_predictions(self):
        (self.pred / "gsm8k.json").write_text("{}")
        with self.assertRaises(ValueError):
            self.gate()

    def test_config_syntax(self):
        (self.root / "prefix.txt").write_text("long prompt\n")
        compile(oc["config"](self.root, "/offline/model"), "weekly.py", "exec")


if __name__ == "__main__":
    unittest.main()
