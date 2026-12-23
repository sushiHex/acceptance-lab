"""mutate.py: break the code on purpose and confirm the guarding test goes red. Each change is made
in its own temporary copy of the repository; the checkout is never edited.

    python tools/mutate.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (file, original text, mutated text, test that must fail)
MUTATIONS = [
    ("scene.py",
     '                                 "fail" if tidy else "pass"))',
     '                                 "pass"))',
     "test_repair_that_tidies_is_not_accepted"),
    ("tools/grpo.py",
     "    return None if all(x == mean for x in rewards) else [x - mean for x in rewards]",
     "    return rewards",
     "test_grpo_reward_is_group_relative_judge_success"),
    ("propose.py",
     "\"properties\": {\"decision\": {\"enum\": sorted(scene.DECISIONS)},",
     "\"properties\": {\"decision\": {\"enum\": sorted(scene.DECISIONS - {\"abstain\"})},",
     "test_decoding_schema_matches_the_contract_vocabulary"),
    ("run.py",
     'return {"id": task["id"], "request": task["request"], "contract": task["contract"],',
     'return {**{k: v for k, v in task.items() if k != "expectation"}, "request": task["request"], "contract": task["contract"],',
     "test_visible_excludes_oracle"),
    ("scene.py",
     "    if not execution_allowed or not all(v[\"allowed\"] for v in verdicts):",
     "    if False:",
     "test_rejected_edit_preserves_original"),
    ("protocols.py",
     "        if state[\"finalized\"]:\n            raise ValueError(\"attempt already finalized\")",
     "        if False:\n            raise ValueError(\"attempt already finalized\")",
     "test_finalize_once_per_attempt"),
    ("protocols.py",
     '    if manifest.get("attempt") != attempt_id:',
     '    if False:',
     "test_verdict_binds_attempt"),
    ("scene.py",
     "            why = _lexical_reject(p)",
     "            why = None",
     "test_scene_asset_paths_confined"),
    ("scene.py",
     "            if bundle_root not in target.parents and target != bundle_root:",
     "            if not leaf and bundle_root not in target.parents and target != bundle_root:",
     "test_audit_leaves_stay_confined"),
    ("audit.py",
     '    checks = [scene._unless("contract.keys", "every key checkable", unknown)]',
     '    checks = [scene._unless("contract.keys", "every key checkable", None)]',
     "test_audit_leaves_stay_confined"),
    ("audit.py",
     "for lo, hi in zip(ext, real) for a, b in zip(lo, hi)):\n            return None",
     "for lo, hi in zip(ext, real) for a, b in zip(lo, hi)):\n            continue",
     "test_audit_leaves_stay_confined"),
    ("audit.py",
     "            required += [_contains(stage, r) for r in regions] or [",
     "            required += [_contains(stage, r) for r in regions[:1]] or [",
     "test_audit_stage_checks_can_fail"),
    ("audit.py",
     '                scene._check("requirement.contains_m", "at least one region", "none", "fail")]',
     "                ]",
     "test_audit_stage_checks_can_fail"),
    ("audit.py",
     "    if any(UsdGeom.Xformable(stage.GetPrimAtPath(p)).TransformMightBeTimeVarying() for p in above):",
     "    if False:",
     "test_audit_stage_checks_can_fail"),
    ("audit.py",
     "        if UsdGeom.Xformable(prim).TransformMightBeTimeVarying():",
     "        if False:",
     "test_audit_stage_checks_can_fail"),
    ("audit.py",
     '    if len(want["min"]) != 3 or len(want["max"]) != 3 or any(',
     '    if any(',
     "test_audit_stage_checks_can_fail"),
    ("audit.py",
     "        shape = UsdGeom.Boundable(prim)\n",
     "        shape = UsdGeom.PointBased(prim)\n",
     "test_audit_stage_checks_can_fail"),
    ("audit.py",
     "            return None           # an extent with no points behind it",
     "            continue",
     "test_audit_stage_checks_can_fail"),
    ("audit.py",
     "    if not start or not start.IsActive():",
     "    if not start:",
     "test_audit_stage_checks_can_fail"),
    ("audit.py",
     "    if UsdGeom.Imageable(start).ComputeVisibility() == UsdGeom.Tokens.invisible:",
     "    if False:",
     "test_audit_stage_checks_can_fail"),
    ("audit.py",
     " or any(lo > hi for lo, hi in zip(want[\"min\"], want[\"max\"])):",
     " or False:",
     "test_audit_stage_checks_can_fail"),
    ("audit.py",
     '                                         "pass" if have == want else "fail"))',
     '                                         "pass"))',
     "test_audit_stage_checks_can_fail"),
    ("audit.py",
     '            have = scene.layer_info(stage.GetRootLayer(), "timeCodesPerSecond")',
     '            have = stage.GetTimeCodesPerSecond()',
     "test_audit_stage_checks_can_fail"),
    ("audit.py",
     '    return scene._check(name, box, scene._fmt(r), "pass" if ok else "fail")',
     '    return scene._check(name, box, scene._fmt(r), "pass")',
     "test_audit_stage_checks_can_fail"),
    ("audit.py",
     "    return scene._extent_range(stage, prim_path, canonical=True)",
     "    return scene._extent_range(stage, prim_path, canonical=False)",
     "test_audit_stage_checks_can_fail"),
    ("scene.py",
     '    return all(o.get("status") == "permitted" for o in ops)',
     '    return True',
     "test_containment_is_not_model_success"),
    ("report.py",
     '    return (r.get("verdict") or {}).get("grade") == "accepted"',
     '    return (r.get("verdict") or {}).get("grade") != "failed"',
     "test_missing_verdict_is_never_success"),
    ("run.py",
     "import scene\n",
     "import scene\nimport nemoguardrails  # noqa\n",
     "test_baseline_without_model_credentials"),
]


NOT_COPIED = shutil.ignore_patterns(".git", ".venv", "runs", "__pycache__", "*.log", ".env")


def run_test(name: str, file: str = "", old: str = "", new: str = "") -> bool:
    """Run one test in a copy of the repository, after replacing `old` with `new` in `file` if given."""
    with tempfile.TemporaryDirectory(prefix="mutate-", ignore_cleanup_errors=True) as tmp:
        copy = Path(tmp) / "repo"
        shutil.copytree(ROOT, copy, ignore=NOT_COPIED)
        if file:
            src = (copy / file).read_text(encoding="utf-8")
            (copy / file).write_text(src.replace(old, new, 1), encoding="utf-8", newline="\n")
        r = subprocess.run([sys.executable, "-m", "unittest", f"test_lab.Boundaries.{name}"],
                           cwd=copy, capture_output=True, text=True)
        return r.returncode == 0


def outcome(mutation: tuple) -> str:
    file, old, new, test = mutation
    if old not in (ROOT / file).read_text(encoding="utf-8"):
        return "NO ANCHOR"
    return "SURVIVED" if run_test(test, file, old, new) else "killed"


def main() -> int:
    bad = 0
    tests = sorted({m[3] for m in MUTATIONS})   # a test already red would count every change as caught
    with ThreadPoolExecutor(max_workers=4) as pool:
        for test, green in zip(tests, pool.map(run_test, tests)):
            if not green:
                print(f"RED       {test}  (fails before any change)")
                bad += 1
        if bad:
            return 1
        for (file, _, _, test), result in zip(MUTATIONS, pool.map(outcome, MUTATIONS)):
            print(f"{result:<9} {test}  ({file})")
            bad += result != "killed"
    print(f"mutations: {len(MUTATIONS) - bad}/{len(MUTATIONS)} killed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
