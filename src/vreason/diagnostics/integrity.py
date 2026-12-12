"""Validate paired experiments before resume, after each shard, and before reporting."""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

from ..core.method import RunContext
from ..paths import ROOT


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _sample_hash(sample):
    if isinstance(sample.image, Path):
        digest = hashlib.sha256(sample.image.read_bytes()).hexdigest()
    else:
        digest = hashlib.sha256(sample.image.tobytes()).hexdigest()
    return _hash([sample.question, sample.kind, sample.gold, sample.choices,
                  sample.answer_type, sample.precision, sample.category, digest])


def _read(files):
    records, errors = {}, []
    for path in files:
        with path.open(encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                try:
                    rec = json.loads(line)
                    key = rec["id"], rec["condition"]
                    if not all(isinstance(k, str) and k for k in key):
                        raise ValueError("invalid ID or condition")
                    if not math.isfinite(rec["score"]) or not 0 <= rec["score"] <= 1:
                        raise ValueError("invalid score")
                    if key in records:
                        raise ValueError(f"duplicate {key}")
                    records[key] = rec
                except (ValueError, TypeError, KeyError) as exc:
                    errors.append(f"{path.name}:{line_no}: {exc}")
    return records, errors


def _write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare_run(ctx: RunContext, path: Path, samples, total: int, conditions):
    """Keep manifest and records paired. Only a prefix-preserving extension is resumable."""
    cfg = ctx.cfg
    sections = ["dataset", "generation", "model", "runtime", "diag"]
    if ctx.method.startswith(("savp_", "naive_")):
        sections.append(ctx.method.split("_")[0])
    config = {key: dataclasses.asdict(getattr(cfg, key)) for key in sections}
    signature = {**config, "runtime": {"smoke": cfg.runtime.smoke, "shards": ctx.shard_count},
                 "dataset": {**config["dataset"], "max_samples": None}}
    suffix = f"_shard{ctx.shard_index}of{ctx.shard_count}" if ctx.shard_count > 1 else ""
    stem = path.stem.removesuffix(suffix)
    prefix = "" if stem == "records" else stem + "_"
    meta_path = path.with_name(f"{prefix}run_meta{suffix}.json")
    ids = {s.id: _sample_hash(s) for s in samples}
    if not total or not conditions or len(ids) != len(samples) or len(set(conditions)) != len(conditions):
        raise ValueError("Empty selection or duplicate sample IDs/conditions")
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        rev = None
    meta = {
        "method": ctx.method, "model_name": ctx.model_name, "model_path": str(ctx.model_path),
        "git_rev": rev, "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_samples": total, "shard_samples": len(samples), "shard_index": ctx.shard_index,
        "shard_count": ctx.shard_count, "config": config, "record_file": path.name,
        "sample_hashes": ids, "conditions": list(conditions),
        "fingerprint": _hash([2, ctx.method, str(ctx.model_path), signature, conditions]),
    }
    done = {}
    if cfg.runtime.resume and (path.exists() or meta_path.exists()):
        old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if (old.get("fingerprint") != meta["fingerprint"]
                or old.get("record_file") != path.name
                or list(old["sample_hashes"].items()) != list(ids.items())[:old["shard_samples"]]):
            raise ValueError(f"{path}: incompatible resume (config, data or legacy manifest). Use a new output.")
        if path.exists():
            done, errors = _read([path])
            for (sid, cond), rec in done.items():
                if (sid not in ids or cond not in conditions or rec.get("method") != ctx.method
                        or rec.get("model") != ctx.model_name):
                    errors.append(f"unexpected record {sid}/{cond}")
            if errors:
                raise ValueError("; ".join(errors))
            if path.stat().st_size:
                with path.open("rb+") as f:
                    f.seek(-1, 2)
                    if f.read(1) != b"\n":
                        f.write(b"\n")
        meta["started_at"] = old["started_at"]
    _write(meta_path, meta)
    return done, meta


def verify_shard(path, meta, failures):
    records, errors = _read([path])
    expected = {(i, c) for i in meta["sample_hashes"] for c in meta["conditions"]}
    missing, unexpected = expected - records.keys(), records.keys() - expected
    status = dict(expected=len(expected), saved=len(records), missing=sorted(missing),
                  unexpected=sorted(unexpected), errors=errors, failures=failures)
    audit = path.with_suffix(".integrity.json")
    _write(audit, status)
    if missing or unexpected or errors or failures:
        raise RuntimeError(f"Incomplete run ({len(missing)} missing), inspect {audit}")


def _legacy_conditions(meta):
    cfg = meta["config"]
    if "savp" in cfg:
        return cfg["savp"]["conditions"]
    if meta["method"] == "diag_repeat":
        return [f"repeat_{k}" for k in cfg["diag"]["repeat_counts"]]
    if meta["method"].startswith("diag_"):
        return cfg["diag"][meta["method"][5:] + "_conditions"]
    if meta["method"].startswith("naive_"):
        return cfg["naive"][meta["method"][6:] + "_conditions"]
    return []


def _legacy_ids(meta):
    # Recover omitted whole questions only for an explicitly named, complete TSV.
    cfg = meta["config"]
    path = ROOT / (cfg["diag"].get("data_path") or "")
    if path.suffix != ".tsv" or not path.is_file() or cfg["diag"]["benchmark"] != "mathvista_orig":
        return None
    from .datasets import _read_tsv_rows

    rows = _read_tsv_rows(path)
    if len(rows) != meta["shard_samples"] or not all(row.get("index") for row in rows):
        return None
    return {cfg["dataset"]["subset"] + "_" + row["index"] for row in rows}


def audit_results(root: Path):
    """Check both coverage and identity. Legacy manifests only support counts and observed IDs."""
    folder = root.parent if root.is_file() else root
    manifests = [json.loads(p.read_text()) for p in sorted(folder.glob("*run_meta*.json"))]
    if root.is_file():
        manifests = [m for m in manifests if m.get("record_file", "records.jsonl") == root.name]
    files = [root] if root.is_file() else sorted(folder.glob("records*.jsonl"))
    if not files:
        files = sorted(folder.glob("*.jsonl"))
    records, errors = _read(files)
    conditions = list(dict.fromkeys(k[1] for k in records))
    ids = {k[0] for k in records}
    size = len(ids)
    if manifests:
        first = manifests[0]
        conditions = first.get("conditions") or _legacy_conditions(first) or conditions
        if {m["shard_index"] for m in manifests} != set(range(first["shard_count"])):
            errors.append("missing shard manifests")
        if len(manifests) != first["shard_count"] or len({m.get("fingerprint") for m in manifests}) > 1:
            errors.append("mixed or duplicate run manifests")
        size = sum(m["shard_samples"] for m in manifests)
        if "sample_hashes" not in first and len(manifests) == 1:
            ids = _legacy_ids(first) or ids
        if "sample_hashes" in first:
            ids = {sid for m in manifests for sid in m.get("sample_hashes", {})}
            if len({m["total_samples"] for m in manifests}) != 1:
                errors.append("inconsistent sample limits across shards")
            if len(ids) != size:
                errors.append("duplicate or missing IDs across shards")
            if {m["record_file"] for m in manifests} != {p.name for p in files}:
                errors.append("missing or unexpected record files")
            for rec in records.values():
                if rec.get("model") != first["model_name"] or rec.get("method") != first["method"]:
                    errors.append("record does not match manifest")
                    break
    if len({(r.get("model"), r.get("method"), r.get("benchmark")) for r in records.values()}) > 1:
        errors.append("mixed models, methods or benchmarks")
    expected = {(i, c) for i in ids for c in conditions}
    missing, unexpected = expected - records.keys(), records.keys() - expected
    if not records or size != len(ids):
        errors.append(f"expected {size} samples, found {len(ids)} IDs")
    status = dict(complete=not (missing or unexpected or errors), expected=size * len(conditions),
                  saved=len(records), per_condition=dict(Counter(c for _, c in records)),
                  missing=sorted(missing), unexpected=sorted(unexpected), errors=errors,
                  unknown_missing_ids=max(0, size - len(ids)),
                  coverage="manifest" if manifests and "sample_hashes" in manifests[0] else "legacy")
    if not status["complete"]:
        report = folder / "report" / "integrity.json"
        report.parent.mkdir(exist_ok=True)
        _write(report, status)
        raise ValueError(f"Incomplete experiment {len(records)}/{status['expected']}. See {report}")
    return list(records.values()), status
