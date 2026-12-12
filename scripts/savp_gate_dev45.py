"""Training-free mount ablation. Read only the two existing development splits."""
import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from vreason.config import load_experiment_config
from vreason.diagnostics.integrity import audit_results
from vreason.savp.evidence import QuestionEvidenceParser
from vreason.savp.evidence_gate import apply_evidence_gate
from vreason.savp.phase1_analysis import _compare
from vreason.savp.retrieval import Proposal
from vreason.savp.static_pool import CropPlan

ROOT = Path("results/savp_phase15")
PHASE1 = Path("results/savp_phase1")
CONFIG = "configs/savp/phase15_dev45.json"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def keyed(records):
    result = {r["id"]: r for r in records}
    if len(result) != len(records):
        raise ValueError("Duplicate input IDs")
    return result


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    groups = {}
    samples = {}
    for name, size in [("pilot24", 24), ("dev_extra21", 21)]:
        rows = read(Path("results/savp_plan") / (name + ".jsonl"))
        ids = ["VStarBench_" + str(r["question_id"]) for r in rows]
        if len(ids) != size or len(set(ids)) != size or set(ids).intersection(samples):
            raise ValueError("Expected disjoint pilot24 and dev_extra21")
        groups[name] = ids
        samples.update(zip(ids, rows))
    path = ROOT / "dev45.jsonl"
    if path.exists() and read(path) != list(samples.values()):
        raise ValueError("Existing dev45 differs from the original splits")
    if not path.exists():
        path.write_text("".join(json.dumps(r) + "\n" for r in samples.values()))
    return samples, groups


def load_generations(fresh=False):
    def records(folder):
        path = PHASE1 / folder
        meta = json.loads((path / "run_meta.json").read_text())
        gen = meta["config"]["generation"]
        if (meta["model_name"] != "Qwen3-VL-8B-Thinking" or gen["temperature"] != 0
                or gen["max_new_tokens"] != 2048 or gen["max_pixels"] != 4194304
                or gen["min_pixels"] != 65536):
            raise ValueError(f"Incompatible generations at {path}")
        return audit_results(path)[0]

    if fresh:
        both = records((ROOT / "fresh_qa").resolve())
        return tuple(keyed([r for r in both if r["condition"] == arm]) for arm in ("baseline", "savp_static"))
    dev = PHASE1 / "dev21"
    ref = {k: records("dev21/" + k) for k in ("original_qa", "full_qa", "plain_qa", "local_qa")
           if (dev / k / "records.jsonl").is_file()}
    base = keyed([r for r in records("pilot24") + ref["original_qa"] if r["condition"] == "baseline"])
    full = records("revisit24/full_qa")
    for link in read(dev / "lineage.jsonl"):
        if link["arm"] == "full":
            rec, = [r for r in ref[link["source"]] if r["id"] == link["id"]
                    and r["condition"] == link["condition"]]
            full.append(rec)
    return base, keyed(full)


def reconstruct(samples, base, full):
    raw = keyed(read(ROOT / "full/crop_plans.jsonl"))
    if not (samples.keys() == raw.keys() == base.keys() == full.keys()):
        raise ValueError("Incomplete development set")
    plans = {}
    for i, sample in samples.items():
        data = raw[i]["static"]
        plan = CropPlan(**{**data, "selected": tuple(Proposal(**p) for p in data["selected"])})
        b, f = base[i], full[i]
        if any(r["question"] != sample["question"] or r["gold"] != sample["answer"] for r in (b, f)):
            raise ValueError(f"Question or gold mismatch for {i}")
        if b["visual_token_counts"] != [plan.global_tokens] or f["visual_token_counts"] != (
                [plan.global_tokens] + ([plan.crop_tokens] if plan.box else [])):
            raise ValueError(f"Visual token mismatch for {i}")
        if any(f["crop_plan"][k] != data[k] for k in ("box", "output_size", "image_size", "reason")):
            raise ValueError(f"Full changed for {i}, regenerate before replay")
        if not plan.box and f["output"] != b["output"]:
            raise ValueError(f"Non-deterministic fallback for {i}")
        plans[i] = plan
    return plans


def gpu_check(base, full, dropped, filename):
    rows = read(ROOT / filename)
    metrics = {}
    for arm, source in [("full", full), ("combined", base)]:
        fresh = keyed([r for r in rows if r["condition"] == arm])
        if fresh.keys() != set(dropped):
            raise ValueError(f"Expected exactly the changed inputs in GPU check for {arm}")
        for i, r in fresh.items():
            if any(r[k] != source[i][k] for k in ("visual_token_counts", "output", "score")):
                raise ValueError(f"Replay mismatch {arm}/{i}")
        metrics[arm] = fresh
    return metrics


def evaluate(samples, groups, verify, fresh):
    conservative = load_experiment_config(CONFIG).savp
    cfg = replace(conservative, gate_detector_min=.50)
    base, full = load_generations(fresh)
    plans = reconstruct(samples, base, full)
    parser = QuestionEvidenceParser()
    specs = {i: parser.parse(r["question"]) for i, r in samples.items()}
    modes = ("detector", "semantic", "mean_joint", "reliability", "utility", "combined")
    policies = {k: replace(cfg, evidence_gate=k) for k in modes}
    policies["conservative"] = conservative
    decisions = {name: {i: apply_evidence_gate(plan, specs[i], policy) for i, plan in plans.items()}
                 for name, policy in policies.items()}
    for mode in ("combined", "conservative"):
        live = keyed(read(ROOT / mode / "crop_plans.jsonl"))
        for i, plan in decisions[mode].items():
            if any(live[i]["static"][k] != getattr(plan, k) for k in ("box", "crop_tokens", "reason")):
                raise ValueError(f"Offline and live policy differ on {mode}/{i}")
    arms = {"baseline": base, "full": full}
    for name, selected in decisions.items():
        arms[name] = {i: full[i] if plan.box else base[i] for i, plan in selected.items()}
    ids = sorted(samples)
    results = {}
    for name, rows in arms.items():
        costs = [sum(r["visual_token_counts"][1:]) for r in rows.values()]
        results[name] = {
            "correct": sum(r["score"] for r in rows.values()),
            "by_split": {k: sum(rows[i]["score"] for i in subset) for k, subset in groups.items()},
            "mounted": sum(bool(c) for c in costs), "extra_visual": sum(costs),
            "total_visual": sum(sum(r["visual_token_counts"]) for r in rows.values()),
            "generated": sum(r["generated_tokens"] for r in rows.values()),
            "vs_baseline": _compare(arms, ids, name, "baseline"),
            "vs_full": _compare(arms, ids, name, "full"),
        }
        if name in decisions:
            rejected = {i: p.reason for i, p in decisions[name].items() if plans[i].box and not p.box}
            results[name].update(rejected=rejected, reasons=dict(Counter(rejected.values())))
    sensitivity = []
    for det in (.30, .35, .40, .45, .50):
        for sem in (.06, .07, .08, .09, .10, .12):
            policy = replace(cfg, gate_detector_min=det, gate_similarity_min=sem)
            kept = {i for i in ids if apply_evidence_gate(plans[i], specs[i], policy).box}
            chosen = [full[i] if i in kept else base[i] for i in ids]
            sensitivity.append(dict(detector=det, semantic=sem, mounted=len(kept),
                                    correct=sum(r["score"] for r in chosen),
                                    harm=sum(r["score"] < base[r["id"]]["score"] for r in chosen),
                                    generated=sum(r["generated_tokens"] for r in chosen)))
    # Uniformly keep k of Full's mounts. This is a count-matched reference, not
    # a pixel-matched control or a test for significance after threshold tuning.
    n = results["full"]["mounted"]
    k = results["conservative"]["mounted"]
    rescued = len(results["full"]["vs_baseline"]["rescued"])
    hurt = len(results["full"]["vs_baseline"]["hurt"])
    reference = dict(kept=k, expected_correct=results["baseline"]["correct"] + (rescued-hurt)*k/n,
                     expected_harm=hurt*k/n, expected_extra_visual=results["full"]["extra_visual"]*k/n,
                     probability_all_rescues_no_harm=(math.comb(n-rescued-hurt, k-rescued) / math.comb(n, k)
                                                       if k >= rescued else 0.))
    report = {"arms": results, "sensitivity": sensitivity, "uniform_reference": reference}
    if verify:
        timed = gpu_check(base, full, results["combined"]["rejected"], "paired_gpu.jsonl")
        subset = results["conservative"]["rejected"]
        reverse = gpu_check(base, full, subset, "paired_conservative.jsonl")
        report["reverse_order"] = {
            arm: {field: round(mean(rows[i][field] for i in subset), 3)
                  for field in ("elapsed_s", "prefill_ms", "vision_ms", "generated_tokens")}
            for arm, rows in reverse.items()}
        report["both_orders"] = {
            arm: {field: round(mean(trial[arm][i][field] for i in subset for trial in (timed, reverse)), 3)
                  for field in ("elapsed_s", "prefill_ms", "vision_ms", "generated_tokens")}
            for arm in reverse}
        report["timing"] = {}
        for mode, v in results.items():
            if "rejected" not in v or not v["rejected"].keys() <= timed["full"].keys():
                continue
            subset = v["rejected"]
            report["timing"][mode] = {
                arm: {field: round(mean(rows[i][field] for i in subset), 3)
                      for field in ("elapsed_s", "prefill_ms", "vision_ms", "generated_tokens")}
                for arm, rows in timed.items()}
    (ROOT / "ablation.json").write_text(json.dumps(report, indent=2) + "\n")
    with (ROOT / "decisions.jsonl").open("w") as f:
        for i in ids:
            print(json.dumps({"id": i, "gate": asdict(decisions["conservative"][i].gate)
                              if decisions["conservative"][i].gate else None,
                              "reasons": {k: p[i].reason for k, p in decisions.items()},
                              "scores": {k: v[i]["score"] for k, v in arms.items()}}), file=f)
    for k, v in results.items():
        print(k, v["correct"], v["mounted"], v["extra_visual"], v["generated"], v.get("reasons", {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--verify-gpu", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Use paired Full/original-image runs in fresh_qa")
    args = parser.parse_args()
    samples, groups = prepare()
    if not args.prepare_only:
        evaluate(samples, groups, args.verify_gpu, args.fresh)
