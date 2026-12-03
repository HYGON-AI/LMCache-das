"""Run the developer's 0.5.6 business tests against the installed wheel, not the checkout."""
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import pytest


def run(candidate, controller, temporary, reports):
    suite = temporary / "business-suite"
    shutil.copytree(candidate / "tests", suite / "tests")
    sys.path.insert(0, str(suite))  # only the tests/ package lives here
    root = suite / "tests"
    expected_files = {p.relative_to(controller / "tests").as_posix()
                      for p in (controller / "tests").rglob("test_*.py")}
    if not expected_files:
        raise RuntimeError("empty 0.5.6 test tree")

    class Inventory:
        selected = []
        problems = []

        @pytest.hookimpl(trylast=True)
        def pytest_collection_modifyitems(self, config, items):
            ids = [item.nodeid for item in items]
            (reports / "business-inventory.json").write_text(json.dumps(ids, indent=2))
            files = {i.split("::", 1)[0] for i in ids}
            self.problems = sorted(expected_files - files)
            if not ids or len(set(ids)) != len(ids):
                self.problems.append("empty or duplicate inventory")
            self.selected = [i.name for i in items]
            (reports / "business-selection.json").write_text(json.dumps({
                "selected": ids, "missing_files": self.problems}, indent=2))

    plugin = Inventory()
    xml = reports / "business.xml"
    rc = pytest.main(["-q", "-c", str(root / "pytest.ini"), "--rootdir", str(root),
                      "--import-mode=importlib", "--continue-on-collection-errors",
                      str(root), f"--junitxml={xml}"], plugins=[plugin])
    if rc:
        return int(rc)
    cases = list(ET.parse(xml).getroot().iter("testcase"))
    if (plugin.problems or not cases or Counter(c.get("name") for c in cases) != Counter(plugin.selected)
            or any(any(c.find(t) is not None for t in ("skipped", "error", "failure")) for c in cases)):
        print("Business inventory/JUnit mismatch:", plugin.problems, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run(*(Path(p).resolve() for p in sys.argv[1:])))
