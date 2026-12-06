"""09-5 재사용 점검: 눈썹(03~08장)용으로 만든 코드를 입술·헤어·조화·전이에 옮길 때 무엇을 그대로 쓰고 무엇을 새로 썼는가.

- 09장 코드(src/aesthetic_intel/domain*.py, experiments/ch09_transfer/*.py)의 import를 AST로 읽어
  기존 모듈에서 가져다 쓴 이름을 센다
- 기준 커밋(08장 커밋) 이후 기존 추적 파일의 변경 줄 수를 git으로 센다
- 새로 쓴 코드의 줄 수(빈 줄·주석·문서 문자열 제외 아님, 물리적 줄)
- 09-1~09-3 실행 기록의 호출 수·비용, 렌더 수를 모은다

    uv run python experiments/ch09_transfer/09_5_reuse_audit.py [--base <커밋>]
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from aesthetic_intel.config import REPO_ROOT
from aesthetic_intel.engine import latest
from aesthetic_intel.records import finish_run, start_run

BASE = "810232e"  # 08장 커밋
NEW_SRC = ["src/aesthetic_intel/domains.py", "src/aesthetic_intel/domain_measure.py",
           "src/aesthetic_intel/domain_eval.py"]
# 파이프라인 단계 → 09장에서 그 단계를 맡은 파일 (분류 기준표)
STAGES = {
    "후보 설계": ["src/aesthetic_intel/domains.py"],
    "플랫폼 렌더·게이트": ["experiments/ch09_transfer/09_render_batch.py"],
    "렌더 측정": ["src/aesthetic_intel/domain_measure.py"],
    "VLM 평가": ["src/aesthetic_intel/domain_eval.py"],
    "분석(신뢰도·타당도)": ["experiments/ch09_transfer/09_1_lip.py", "experiments/ch09_transfer/09_2_hair.py"],
    "조합(조화)": ["experiments/ch09_transfer/09_3_harmony.py"],
    "개인 취향(전이)": ["experiments/ch09_transfer/09_4_transfer.py"],
}


def ch09_files() -> list[Path]:
    return [REPO_ROOT / p for p in NEW_SRC] + sorted((REPO_ROOT / "experiments" / "ch09_transfer").glob("09_*.py"))


def imports(path: Path) -> dict[str, set[str]]:
    """aesthetic_intel 하위 모듈 → 가져다 쓴 이름 (모듈을 통째로 가져오면 속성 접근으로 센다)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    alias, out = {}, defaultdict(set)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            mod = node.module if node.level == 0 else f"aesthetic_intel.{node.module}" if node.module else ""
            if node.level and path.parts[-2] == "features":
                mod = f"aesthetic_intel.features.{node.module}"
            if not mod.startswith("aesthetic_intel"):
                continue
            for a in node.names:
                sub = f"{mod}.{a.name}"
                if (REPO_ROOT / "src" / Path(*sub.split("."))).with_suffix(".py").exists():
                    alias[a.asname or a.name] = sub
                else:
                    out[mod].add(a.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in alias:
            out[alias[node.value.id]].add(node.attr)
    return out


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO_ROOT), *args], text=True, encoding="utf-8")


def run_summary(pattern: str) -> dict:
    s = json.loads((latest(pattern) / "run.json").read_text(encoding="utf-8"))["summary"]
    return {"calls": s.get("calls", s.get("n_ratings")), "failed": s.get("failed_calls"),
            "usd": round(sum(v["usd_total"] for v in s["cost"].values()), 2)}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    a = ap.parse_args()
    run_dir = start_run("09_5_reuse_audit", models={}, data={"base_commit": a.base})
    files = ch09_files()
    new_mods = {"aesthetic_intel." + Path(p).stem for p in NEW_SRC}
    used = defaultdict(set)
    per_file = {}
    for f in files:
        imp = imports(f)
        per_file[f.relative_to(REPO_ROOT).as_posix()] = {m: sorted(n) for m, n in imp.items()}
        for m, n in imp.items():
            used[m] |= n
    reused = {m: sorted(n) for m, n in sorted(used.items()) if m not in new_mods}
    newly = {m: sorted(n) for m, n in sorted(used.items()) if m in new_mods}
    lines = {f.relative_to(REPO_ROOT).as_posix(): len(f.read_text(encoding="utf-8").splitlines()) for f in files}
    reused_lines = {}
    for m in reused:
        p = (REPO_ROOT / "src" / Path(*m.split("."))).with_suffix(".py")
        reused_lines[m] = len(p.read_text(encoding="utf-8").splitlines()) if p.exists() else None
    tracked = git("ls-tree", "-r", "--name-only", a.base).split()
    diff = git("diff", "--numstat", a.base, "--", *[t for t in tracked if t.endswith(".py")]).strip()
    changed = [ln.split("\t") for ln in diff.splitlines() if ln]
    stages = {}
    for st, fs in STAGES.items():
        mods = set()
        for f in fs:
            mods |= {m for m in per_file.get(f, {}) if m not in new_mods}
        stages[st] = {"files": fs, "lines": sum(lines.get(f, 0) for f in fs), "reused_modules": sorted(mods)}
    runs = {"09_1": run_summary("*_09_1_lip_*"), "09_2": run_summary("*_09_2_hair_*"),
            "09_3": run_summary("*_09_3_harmony_*")}
    summary = {"base_commit": a.base,
               "existing_py_changed": [{"file": c[2], "added": int(c[0]), "deleted": int(c[1])} for c in changed],
               "new_lines_total": sum(lines.values()), "new_lines": lines,
               "reused_modules": reused, "reused_module_lines": reused_lines,
               "reused_names": sum(len(v) for v in reused.values()), "new_modules": newly, "stages": stages,
               "vlm_runs": runs, "vlm_calls_total": sum(r["calls"] for r in runs.values()),
               "vlm_usd_total": round(sum(r["usd"] for r in runs.values()), 2)}
    (run_dir / "imports.json").write_text(json.dumps(per_file, ensure_ascii=False, indent=1), encoding="utf-8")
    finish_run(run_dir, summary=summary)
    print(json.dumps({k: summary[k] for k in ["existing_py_changed", "new_lines_total", "reused_modules",
                                              "reused_names", "stages", "vlm_runs", "vlm_calls_total",
                                              "vlm_usd_total"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
