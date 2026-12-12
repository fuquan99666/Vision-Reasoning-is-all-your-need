"""Validate old/new pilot runs and replay measured policies only on identical inputs."""
import argparse
import json
from pathlib import Path

from vreason.diagnostics.integrity import audit_results
from vreason.savp.phase1_analysis import _compare


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def signature(plan):
    if not plan or not plan["box"]:
        return None
    return tuple(plan["box"]), tuple(plan["output_size"]), plan["global_tokens"], plan["crop_tokens"]


def records(root, condition):
    meta = json.loads((root / "run_meta.json").read_text())
    gen = meta["config"]["generation"]
    if (meta["model_name"] != "Qwen3-VL-8B-Thinking" or gen["max_new_tokens"] != 2048
            or gen["temperature"] != 0):
        raise ValueError(f"Unexpected model or decoding settings in {root}")
    return {r["id"]: r for r in audit_results(root)[0] if r["condition"] == condition}


def compare(root, original, prepare):
    source = Path("results/savp_plan/pilot24.jsonl")
    samples = {"VStarBench_" + str(r["question_id"]): r for r in read(source)}
    plans = {r["id"]: r for r in read(root / "full/crop_plans.jsonl")}
    random = records(original, "random_crop")
    if len(samples) != 24 or samples.keys() != plans.keys() or samples.keys() != random.keys():
        raise ValueError("Incomplete pilot")
    changed = [i for i in samples if signature(random[i]["crop_plan"]) != signature(plans[i]["random"])]
    if prepare:
        (root / "random_changed.jsonl").write_text("".join(json.dumps(samples[i]) + "\n" for i in changed))
        print("Random crops requiring new generation", changed)
        return
    if changed:
        new = records(root / "matched_random", "random_crop")
        if set(new) != set(changed):
            raise ValueError("Incomplete matched random rerun")
        random.update(new)
    baseline = records(original, "baseline")
    old = records(original, "savp_static")
    full = records(root / "full_qa", "savp_static")
    arms = dict(baseline=baseline, original=old, random=random, full=full)
    relation = []
    attribute = []
    for i in samples:
        a, b = old[i], full[i]
        if any(rows[i]["question"] != samples[i]["question"] for rows in arms.values()):
            raise ValueError(f"Question changed for {i}")
        if (signature(b["crop_plan"]) != signature(plans[i]["static"])
                or signature(random[i]["crop_plan"]) != signature(plans[i]["random"])
                or random[i]["visual_token_counts"] != b["visual_token_counts"]
                or baseline[i]["visual_token_counts"] != b["visual_token_counts"][:1]):
            raise ValueError(f"Unmatched plan or budget for {i}")
        if b["evidence_type"] == "relation":
            relation.append(i)
            if (signature(a["crop_plan"]) != signature(b["crop_plan"])
                    or any(a[k] != b[k] for k in ("output", "pred", "score", "visual_token_counts"))):
                raise ValueError(f"Relation changed for {i}")
        else:
            attribute.append(i)
    profiles = {}
    for row in read(root / "profiles.jsonl"):
        key = row["policy"], row["id"]
        if key in profiles and signature(profiles[key]) != signature(row["plan"]):
            raise ValueError(f"Inconsistent replicate for {key}")
        profiles[key] = row["plan"]
    sources = {}
    for policy in ("full", "adaptive", "top2", "off"):
        sources[policy] = {}
        replay = {}
        for i in samples:
            p = profiles["full" if i in relation else policy, i]
            match = next((name for name in ("full", "original", "baseline")
                          if signature(arms[name][i].get("crop_plan")) == signature(p)), None)
            if not match or (policy == "full" and match != "full"):
                raise ValueError(f"{policy}/{i} needs a new generation")
            replay[i] = arms[match][i]
            sources[policy][i] = match
        arms[policy] = replay
    result = {"changed_random": changed, "relation_identical": len(relation), "sources": sources,
              "correct": {k: {name: sum(v[i]["score"] for i in ids)
                              for name, ids in [("attribute", attribute), ("relation", relation)]}
                          for k, v in arms.items()},
              "full_minus": {k: _compare(arms, sorted(samples), "full", k) for k in arms if k != "full"}}
    (root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["correct"])
    print(result["full_minus"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--original", type=Path, default=Path("results/savp_phase1/pilot24"))
    p.add_argument("--prepare-random", action="store_true")
    args = p.parse_args()
    compare(args.root, args.original, args.prepare_random)
