"""Build disjoint HRBench splits from the local four-permutation TSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from ..paths import DATA_DIR


def build_splits(source: Path, dest: Path, dev_size: int = 40, seed: int = 0) -> None:
    with source.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    groups = defaultdict(dict)
    for row in rows:
        path = source.parent / row["image"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        key = digest, row["question"]
        label = row["answer"]
        if label in groups[key]:
            raise ValueError(f"Duplicate answer permutation at {row['index']}")
        groups[key][label] = dict(row, image=os.path.relpath(path, dest), image_sha256=digest)

    by_image = defaultdict(list)
    for (digest, question), variants in groups.items():
        if set(variants) != set("ABCD") or len({r[a] for a, r in variants.items()}) != 1:
            raise ValueError(f"Inconsistent or missing permutations for {question}")
        by_image[digest].append(variants)
    if not 0 < dev_size < len(groups):
        raise ValueError("dev_size must leave nonempty dev and eval splits")

    rng = random.Random(seed)
    images = sorted(by_image)
    rng.shuffle(images)
    # Subset sum keeps every question about the same image on one side.
    subsets = {0: set()}
    for digest in images:
        for n, subset in list(subsets.items()):
            size = n + len(by_image[digest])
            if size <= dev_size:
                subsets.setdefault(size, subset | {digest})
    if dev_size not in subsets:
        raise ValueError("Cannot reach dev_size without splitting an image group")
    dest.mkdir(parents=True, exist_ok=True)

    def write(name, selected):
        with (dest / f"{name}.tsv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(selected[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(selected)
        print(name, len(selected), dict(Counter(r["answer"] for r in selected)))

    parts = {}
    for name in ("dev", "eval"):
        questions = [q for d in images if (d in subsets[dev_size]) == (name == "dev")
                     for q in by_image[d]]
        rng.shuffle(questions)
        selected = []
        for idx, question in enumerate(questions):
            if idx % 4 == 0:
                labels = rng.sample("ABCD", 4)
            selected.append(question[labels[idx % 4]])
        parts[name] = selected
        write(name, selected)
    for n in (10, 30):
        if n <= dev_size:
            write(f"pilot{n}", parts["dev"][:n])
    write("full", parts["eval"] + parts["dev"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA_DIR / "hrbench/hr_bench_8k.tsv")
    parser.add_argument("--dest", type=Path, default=DATA_DIR / "hrbench_splits")
    parser.add_argument("--dev-size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build_splits(args.source, args.dest, args.dev_size, args.seed)
