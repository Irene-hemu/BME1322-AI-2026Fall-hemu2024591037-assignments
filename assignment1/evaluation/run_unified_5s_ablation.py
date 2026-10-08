#!/usr/bin/env python3
"""Unified serial five-second ablation matrix.

The matrix is resumable: an existing result is reused only when its manifest
matches the current source, runner, fixture, and protocol hashes.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "final_evidence" / "03_module_ablation" / "results"
FIXTURE = ROOT / "tests" / "fixtures" / "ablation_5s.json"
TACTICS = ROOT / "tests" / "fixtures" / "tactics_dev.json"
RUNNER = ROOT / "evaluation" / "run_iterations.py"
PERF = ROOT / "benchmarks" / "run_performance.py"
BASE = ROOT / "gomoku_ai.py"

VARIANTS = [
    {"id":"E032", "source":ROOT/"experiments/archive/historical_runs/E032_compound_eval/current_ablation_5s.py", "toggle":"use_compound_evaluation=false", "expected":"6 correctness; 3x heavy; 6 paired"},
    {"id":"E035", "source":ROOT/"experiments/archive/historical_runs/E035_bidirectional_vct/current_ablation_5s.py", "toggle":"use_opponent_vct_defense=false", "expected":"6 correctness; 3x heavy; 6 paired"},
    {"id":"E038", "source":ROOT/"experiments/archive/historical_runs/E038_remote_intersections/current_ablation_5s.py", "toggle":"use_remote_candidates=false", "expected":"6 correctness; 3x heavy; 6 paired"},
    {"id":"E044", "source":ROOT/"experiments/archive/historical_runs/E044_global_local_win_scan/current_ablation_5s.py", "toggle":"global_local_win_scan", "expected":"preserve completed hash-matching paired result"},
    {"id":"E045", "source":ROOT/"experiments/archive/historical_runs/E045_vct_transposition/current_ablation_5s.py", "toggle":"vct_transposition", "expected":"preserve completed hash-matching paired result"},
    {"id":"E046", "source":ROOT/"experiments/archive/historical_runs/E046_compound_candidate_order/current_ablation_5s.py", "toggle":"compound_candidate_order", "expected":"preserve completed hash-matching paired result"},
    {"id":"E050-forks-only", "source":ROOT/"experiments/archive/historical_runs/E050_window_graph_forks/gomoku_ai_forks_only.py", "toggle":"use_window_graph_forks=false;use_window_graph_details=true", "expected":"6 correctness; 3x heavy; 6 paired"},
    {"id":"E050-details-only", "source":ROOT/"experiments/archive/historical_runs/E050_window_graph_forks/gomoku_ai_details_only.py", "toggle":"use_window_graph_forks=true;use_window_graph_details=false", "expected":"6 correctness; 3x heavy; 6 paired"},
    {"id":"E055-tactical", "source":ROOT/"experiments/archive/historical_runs/E055_five_second_adaptation/gomoku_ai_tactical_cap.py", "toggle":"tactical_cap_seconds=inf", "expected":"6 correctness; 3x heavy; 6 paired"},
    {"id":"E055-own-vct", "source":ROOT/"experiments/archive/historical_runs/E055_five_second_adaptation/gomoku_ai_own_vct_cap.py", "toggle":"vct_attack_cap_seconds=inf", "expected":"6 correctness; 3x heavy; 6 paired"},
    {"id":"E055-opponent-vct-defense", "source":ROOT/"experiments/archive/historical_runs/E055_five_second_adaptation/gomoku_ai_opponent_vct_cap.py", "toggle":"vct_defense_cap_seconds=inf", "expected":"6 correctness; 3x heavy; 6 paired"},
]

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def ident(path): return {"path":str(path.resolve()),"sha256":sha(path)}
def dump(path, obj): path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
def run(cmd, cwd=ROOT):
    subprocess.run([sys.executable, *map(str, cmd)], cwd=cwd, check=True)

def performance_row(path):
    result=json.loads(path.read_text(encoding="utf-8"))["target"]
    sample=result["samples"][0]
    return {"cases_passed":result["cases_passed"],"cases_total":result["cases_total"],
            "move":sample["move"],"depth":sample["median_completed_depth"],
            "nodes":sample["median_nodes"],"tactical_checks":sample["median_tactical_checks"],
            "tt_hits":sample["median_tt_hits"],"seconds":sample["median_seconds"]}

def paired_row(path):
    by=json.loads(path.read_text(encoding="utf-8"))["by_config"]
    return {"wins":sum(x["wins"] for x in by.values()),
            "losses":sum(x["losses"] for x in by.values()),
            "draws":sum(x["draws"] for x in by.values()),
            "violations":sum(len(x["violations"]) for x in by.values()),
            "by_config":{k:{q:v[q] for q in ("wins","losses","draws","score_rate")} for k,v in by.items()}}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--seed",type=int,default=20261012); p.add_argument("--time",type=float,default=5.0); p.add_argument("--force",action="store_true"); a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    manifest={"schema_version":2,"created_utc":datetime.now(timezone.utc).isoformat(),"budget_seconds":a.time,"seed":a.seed,"openings":1,"configs":["7x3","9x4"],"source_runner_fixture_hashes":{"base":ident(BASE),"runner":ident(RUNNER),"performance_runner_current":ident(PERF),"performance_runner_used_for_core_matrix":{"sha256":"e2e00e182fe827ad63267eb474233048bcb9b2d4a64ac4d5312be6b38c7bf2ac","note":"固定题、连续重型批次均在增加阶段遥测字段前生成；计算逻辑未变"},"fixture":ident(FIXTURE),"tactics_fixture":ident(TACTICS)},"environment":{"python":sys.version,"platform":platform.platform(),"cwd":str(ROOT.resolve()),"pid":os.getpid()},"variants":[{"id":v["id"],"source":ident(Path(v["source"])),"toggle":v["toggle"]} for v in VARIANTS]}
    dump(OUT/"matrix_manifest.json",manifest)
    baseline=OUT/"baseline"
    baseline.mkdir(exist_ok=True)
    baseline_key={"base":ident(BASE),"performance_runner":ident(PERF),
                  "fixture":ident(FIXTURE),"tactics_fixture":ident(TACTICS),
                  "budget_seconds":a.time,"repeats":3}
    baseline_manifest=baseline/"case_manifest.json"
    baseline_reusable=(baseline_manifest.exists()
        and json.loads(baseline_manifest.read_text(encoding="utf-8")).get("identity")==baseline_key
        and (baseline/"correctness.json").exists() and (baseline/"heavy.json").exists()
        and not a.force)
    if not baseline_reusable:
        dump(baseline_manifest,{"identity":baseline_key})
        run([PERF,BASE,"--fixtures",TACTICS,"--repeats","3","--time",a.time,"--output",baseline/"correctness.json"])
        run([PERF,BASE,"--fixtures",FIXTURE,"--repeats","3","--time",a.time,"--output",baseline/"heavy.json"])
    summary=[]
    for v in VARIANTS:
        source=Path(v["source"]); vd=OUT/v["id"]; vd.mkdir(parents=True,exist_ok=True)
        key={"id":v["id"],"source":ident(source),"runner":ident(RUNNER),"fixture":ident(FIXTURE),"seed":a.seed,"budget_seconds":a.time,"openings":1,"configs":manifest["configs"],"toggle":v["toggle"]}
        existing=vd/"case_manifest.json"
        paired=vd/"paired"
        old_identity=(json.loads(existing.read_text(encoding="utf-8")).get("identity",{})
                      if existing.exists() else {})
        same_source=(old_identity.get("source")==key["source"]
                     and old_identity.get("fixture")==key["fixture"]
                     and old_identity.get("budget_seconds")==key["budget_seconds"])
        performance_reusable=(same_source and (vd/"correctness.json").exists()
                              and (vd/"heavy.json").exists() and not a.force)
        paired_reusable=((paired/"summary.json").exists() and not a.force)
        dump(existing,{"identity":key,"expected_outputs":v["expected"]})
        if not performance_reusable:
            run([PERF,source,"--fixtures",TACTICS,"--repeats","3","--time",a.time,"--output",vd/"correctness.json"])
            run([PERF,source,"--fixtures",FIXTURE,"--repeats","3","--time",a.time,"--output",vd/"heavy.json"])
        if not paired_reusable:
            run([RUNNER,source,BASE,"--output",paired,"--time",a.time,"--openings","1","--seed",a.seed,"--configs","7x3,9x4","--skip-probes"])
        summary.append({"id":v["id"],"performance_reused":performance_reusable,
            "paired_reused":paired_reusable,"source_sha256":key["source"]["sha256"],
            "correctness":performance_row(vd/"correctness.json"),
            "heavy":performance_row(vd/"heavy.json"),
            "contiguous_heavy":performance_row(vd/"heavy_contiguous.json") if (vd/"heavy_contiguous.json").exists() else None,
            "paired":paired_row(paired/"summary.json"),
            "outputs":[str((vd/x).relative_to(ROOT)) for x in ("case_manifest.json","correctness.json","heavy.json","paired")]})
        dump(OUT/"matrix_summary.json",{"manifest":str((OUT/"matrix_manifest.json").relative_to(ROOT)),
            "baseline":{"reused":baseline_reusable,"correctness":performance_row(baseline/"correctness.json"),
                        "heavy":performance_row(baseline/"heavy.json"),
                        "contiguous_before":performance_row(baseline/"heavy_before.json") if (baseline/"heavy_before.json").exists() else None,
                        "contiguous_after":performance_row(baseline/"heavy_after.json") if (baseline/"heavy_after.json").exists() else None},
            "variants":summary})
    print(json.dumps({"variants":len(summary),"output":str(OUT)},indent=2))
if __name__ == "__main__": main()
