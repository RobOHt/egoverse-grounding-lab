"""Run the full pytest suite and embed the real pytest results into web/public/data/patch.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_LOCAL_PYDEPS = Path(__file__).resolve().parents[1] / ".pydeps_py313"
if _LOCAL_PYDEPS.is_dir() and str(_LOCAL_PYDEPS) not in sys.path:
    sys.path.insert(0, str(_LOCAL_PYDEPS))

import pytest

from .paths import DATA_OUT_DIR, PIPELINE_ROOT


class ResultCollector:
    def __init__(self) -> None:
        self.cases: list[dict[str, str]] = []
        self.passed = 0
        self.failed = 0

    def pytest_runtest_logreport(self, report) -> None:
        if report.when != "call":
            return
        name = report.nodeid.split("::")[-1]
        if report.passed:
            self.passed += 1
            self.cases.append(
                {
                    "name": name,
                    "status": "passed",
                    "detail": f"{report.nodeid} ({report.duration:.2f}s)",
                }
            )
        elif report.failed:
            self.failed += 1


def main() -> int:
    collector = ResultCollector()
    tests_dir = str(PIPELINE_ROOT / "tests")
    rc = pytest.main(["-v", tests_dir], plugins=[collector])

    patch_json = DATA_OUT_DIR / "patch.json"
    if patch_json.is_file():
        data = json.loads(patch_json.read_text(encoding="utf-8"))
        data["pytestSummary"] = {
            "passed": collector.passed,
            "failed": collector.failed,
            "cases": collector.cases,
        }
        patch_json.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[run_pytest_embed] Embedded pytest summary into {patch_json}: "
            f"{collector.passed} passed, {collector.failed} failed",
            flush=True,
        )
    return int(rc)


if __name__ == "__main__":
    sys.exit(main())
