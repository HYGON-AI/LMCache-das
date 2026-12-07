import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import Mock, patch

oc = runpy.run_path(str(Path(__file__).with_name("weekly_oc.py")))


class DeepSeekMP(unittest.TestCase):
    def test_service_contract(self):
        job = runpy.run_path(str(Path(__file__).with_name("deepseek_accuracy.py")))
        cmd = job["serve"]("/model")
        def option(key):
            return cmd[cmd.index(key) + 1]
        self.assertEqual(option("--kv-cache-dtype"), "fp8_e4m3")
        self.assertEqual(option("--tensor-parallel-size"), "8")
        self.assertEqual(option("--max-model-len"), "131072")
        self.assertIn("--no-enable-prefix-caching", cmd)
        connector = json.loads(option("--kv-transfer-config"))
        self.assertEqual(connector["kv_connector"], "LMCacheMPConnector")
        self.assertEqual(connector["kv_connector_extra_config"]["lmcache.mp.port"], 5555)
        mp = job["mp_server"]()
        self.assertEqual(mp[mp.index("--port") + 1], "5555")

    def test_warm_hit_required(self):
        job = runpy.run_path(str(Path(__file__).with_name("deepseek_accuracy.py")))
        def sample(_procs, probe, _seconds, reason):
            value = probe()
            if value is None:
                raise TimeoutError(reason)
            return value
        for baseline, final in [(0, 1280), (0, 0), (None, 1280)]:
            with self.subTest(baseline=baseline, final=final), tempfile.TemporaryDirectory() as tmp:
                request = Mock(return_value='{"usage":{"prompt_tokens":1534,"completion_tokens":8}}')
                hits = Mock(side_effect=[0, 0, baseline, final, final])
                with patch.dict(job["shared"], request=request, external_hits=hits, wait_until=sample):
                    if baseline is None or final == 0:
                        with self.assertRaises((RuntimeError, TimeoutError)):
                            job["check_reuse"](None, None, Path(tmp))
                    else:
                        job["check_reuse"](None, None, Path(tmp))
                        evidence = json.loads((Path(tmp) / "mp-reuse.json").read_text())
                        self.assertEqual(evidence["warm"]["after"], 1280)
                    self.assertEqual(request.call_count, 2)
                    self.assertEqual(request.call_args_list[0], request.call_args_list[1])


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
