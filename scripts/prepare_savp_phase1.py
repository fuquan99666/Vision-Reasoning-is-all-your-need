"""Materialize the frozen VStar development and confirmation lists in their original order."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare(source: Path, output: Path):
    parts = json.loads((ROOT / "configs/savp/vstar_phase1_split.json").read_text())
    raw = source.read_text().splitlines()
    samples = {int(json.loads(row)["question_id"]): row for row in raw}
    ids = [i for group in parts.values() for i in group]
    if (len(raw) != 191 or len(ids) != 191 or len(set(ids)) != 191 or set(ids) != samples.keys()
            or {k: len(v) for k, v in parts.items()} != {"pilot24": 24, "dev_extra21": 21, "confirm146": 146}):
        raise ValueError("Expected a disjoint partition of the 191 unique VStar question IDs")
    digests = set()
    for row in raw:
        path = source.parent / json.loads(row)["image"]
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in digests:
            raise ValueError(f"Repeated image content at {path}")
        digests.add(digest)
    output.mkdir(parents=True, exist_ok=True)
    for split, group in parts.items():
        path = output / f"{split}.jsonl"
        content = "".join(samples[i] + "\n" for i in group)
        if path.exists() and path.read_text() != content:
            raise ValueError(f"Refusing to overwrite a different split at {path}")
        if not path.exists():
            path.write_text(content)
        print(f"{path} ({len(group)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/vstar/test_questions.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "results/savp_plan")
    args = parser.parse_args()
    prepare(args.source, args.output)
