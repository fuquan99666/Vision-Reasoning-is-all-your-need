"""Run the paired attribute ablation. The only dataset read is dev_extra21.jsonl."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from vreason.diagnostics.integrity import audit_results
from vreason.savp.phase1_analysis import _compare

SOURCE = Path("results/savp_plan/dev_extra21.jsonl")
MODEL = "Qwen3-VL-8B-Thinking"
CONFIG = "configs/savp/phase1_static.json"
# refined attribute policy, semantic ranking, local search
ARMS = {"original": (False, True, True), "full": (True, True, True),
        "plain": (True, False, False), "rank": (True, True, False), "local": (True, False, True)}


def inputs(sid, plan):
    """All arms share original image, question, processor and greedy decoding."""
    if not plan or not plan["box"]:
        return (sid, None)
    return sid, tuple(plan["box"]), tuple(plan["output_size"]), plan["global_tokens"], plan["crop_tokens"]


def run(root, arm, data, gpu, *, generate=False):
    out = root / (arm + "_qa" if generate else arm)
    method = "savp_cot" if generate else "savp_calib"
    flags = ("refine_attributes", "semantic_rerank", "local_search")
    args = [sys.executable, "-m", "vreason", "run", method, "--config", CONFIG,
            "--model", MODEL, "--gpu", str(gpu), "--output", str(out), "--set",
            f"diag.data_path={data}", f"savp.retrieval_dir={root}"]
    args.extend(f"savp.{k}={json.dumps(v)}" for k, v in zip(flags, ARMS[arm]))
    if generate:
        conditions = ["baseline", "savp_static"] if arm == "original" else ["savp_static"]
        args.append("savp.conditions=" + json.dumps(conditions))
    subprocess.run(args, check=True)


def main(root, gpu, reuse):
    if root.exists() and any(root.iterdir()) and not reuse:
        raise ValueError("Choose an empty output directory or pass --reuse for the same experiment")
    root.mkdir(exist_ok=True, parents=True)
    samples = {"VStarBench_" + str(r["question_id"]): r for r in map(json.loads, SOURCE.read_text().splitlines())}
    if len(samples) != 21 or any(s["category"] != "direct_attributes" for s in samples.values()):
        raise ValueError("Expected exactly 21 dev attribute questions")
    rows = {"baseline": {}}
    cache = {}
    lineage = []
    proposals = {}
    for arm in ARMS:
        path = root / arm / "crop_plans.jsonl"
        if not reuse or not path.exists():
            run(root, arm, SOURCE, gpu)
        plans = {r["id"]: r["static"] for r in map(json.loads, path.read_text().splitlines())}
        if samples.keys() != plans.keys():
            raise ValueError(f"Wrong sample set for {arm}")
        candidates = path.with_name("candidates.jsonl")
        proposals[arm] = {
            r["id"]: [(c["box"], c["source"], c["score"]) for c in r["candidates"]]
            for r in map(json.loads, candidates.read_text().splitlines())
        }
        if proposals[arm].keys() != samples.keys():
            raise ValueError(f"Incomplete candidates for {arm}")
        pending = [i for i in samples if inputs(i, plans[i]) not in cache]
        if pending:
            out = root / (arm + "_qa")
            data = SOURCE
            if arm != "original":
                data = root / (arm + "_unique.jsonl")
                data.write_text("".join(json.dumps(samples[i]) + "\n" for i in pending))
            if not reuse or not (out / "records.jsonl").exists():
                run(root, arm, data, gpu, generate=True)
            meta = json.loads((out / "run_meta.json").read_text())
            gen = meta["config"]["generation"]
            if meta["model_name"] != MODEL or gen["temperature"] != 0 or gen["max_new_tokens"] != 2048:
                raise ValueError("Cannot reuse generations from a different decoding protocol")
            for r in audit_results(out)[0]:
                i = r["id"]
                plan = r.get("crop_plan")
                if i not in pending or r["question"] != samples[i]["question"]:
                    raise ValueError(f"Wrong record in {out}: {i}")
                if r["condition"] == "baseline":
                    rows["baseline"][i] = r
                elif r["condition"] != "savp_static" or inputs(i, plan) != inputs(i, plans[i]):
                    raise ValueError(f"Unexpected crop in {out}: {i}")
                cache[inputs(i, plan)] = (arm, r)
        rows[arm] = {}
        for i in samples:
            p = plans[i]
            source, r = cache[inputs(i, p)]
            expected = [p["global_tokens"]] + ([p["crop_tokens"]] if p["box"] else [])
            if expected != r["visual_token_counts"]:
                raise ValueError(f"Unexpected processor budget for {arm}/{i}")
            rows[arm][i] = r
            lineage.append(dict(arm=arm, id=i, source=source + "_qa", condition=r["condition"],
                                score=r["score"], pred=r["pred"], box=p["box"], tokens=p["crop_tokens"]))
        print(arm, len(pending), "unique questions", flush=True)

    for a, b in [("plain", "rank"), ("local", "full")]:
        if proposals[a] != proposals[b]:
            raise ValueError(f"Ranking ablation also changed candidate sets for {a} and {b}")
    (root / "lineage.jsonl").write_text("".join(json.dumps(row) + "\n" for row in lineage))
    comparisons = [("full", "original"), ("full", "baseline"), ("full", "local"), ("full", "rank"),
                   ("rank", "plain"), ("local", "plain"), ("full", "plain")]
    result = {"n": len(samples), "correct": {k: sum(r["score"] for r in v.values()) for k, v in rows.items()},
              "comparisons": {f"{a}-{b}": _compare(rows, sorted(samples), a, b) for a, b in comparisons}}
    result["crop_budget"] = {
        arm: {"admitted": sum(bool(r["box"]) for r in lineage if r["arm"] == arm),
              "mean_tokens": round(sum(r["tokens"] for r in lineage if r["arm"] == arm) / len(samples), 2)}
        for arm in ARMS
    }
    (root / "ablation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--reuse", action="store_true", help="Continue a run with unchanged code and data")
    args = parser.parse_args()
    main(args.root, args.gpu, args.reuse)
