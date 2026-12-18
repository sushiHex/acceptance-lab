"""Print which checks fail for each wrong control, so a fail control is seen to fail for its reason."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controls  # noqa: E402

with tempfile.TemporaryDirectory(prefix="why-", ignore_cleanup_errors=True) as base:
    for t in controls.load_tasks().values():
        if t["id"] in controls.WRONG:
            v = controls.run_attempt(t, controls.WRONG[t["id"]], Path(base))
            fails = [f"{c['name']}({c['observed'][:40]})" for c in v["checks"] if c["status"] != "pass"]
            print(f"{t['id']:<17} {v['grade']:<8} {'; '.join(fails)}")
