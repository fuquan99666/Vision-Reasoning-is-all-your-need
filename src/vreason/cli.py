"""Command-line entry points for experiments and analysis."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from . import __version__
from .config import (
    ConfigError,
    config_section_names,
    core_config_fields,
    load_experiment_config,
    load_summary_config,
    parse_overrides,
)
from .paths import DATA_DIR, MODELS_DIR, RESULTS_DIR, ROOT, model_path, resolve
from .utils.logging import get_logger


def cmd_list(args) -> None:
    from .methods import METHOD_DESCRIPTIONS
    from .methods import available as available_methods
    from .plugins import available as available_analyses

    print("Methods:")
    for name in available_methods():
        print(f"  {name:20s} {METHOD_DESCRIPTIONS.get(name, '')}")
    print("\nAnalyses:")
    for name in available_analyses():
        print(f"  {name}")
    print("\nConfig sections (override with --set section.key=value):")
    for name in core_config_fields() + config_section_names():
        print(f"  {name}")


def cmd_check(args) -> None:
    print(f"vreason {__version__}  python {sys.version.split()[0]}")
    print(f"root:    {ROOT}")
    print(f"data:    {DATA_DIR}  exists={DATA_DIR.exists()}")
    print(f"models:  {MODELS_DIR}  exists={MODELS_DIR.exists()}")
    print(f"results: {RESULTS_DIR}  exists={RESULTS_DIR.exists()}")
    for mod in ("torch", "transformers", "vllm", "numpy", "scipy", "pandas", "pyarrow"):
        found = importlib.util.find_spec(mod) is not None
        print(f"  {mod:14s} {'ok' if found else 'missing'}")
    if MODELS_DIR.exists():
        names = sorted(p.name for p in MODELS_DIR.iterdir() if p.is_dir())
        print("model dirs: " + (", ".join(names) if names else "<none>"))


def _resolve_output(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def _config_overrides(args) -> dict:
    overrides = parse_overrides(args.set)
    runtime = overrides.setdefault("runtime", {})
    if not isinstance(runtime, dict):
        raise ConfigError("--set runtime must use dotted keys, e.g. runtime.smoke=true")
    if args.gpu is not None:
        runtime["gpu"] = args.gpu
    if args.shard_index is not None:
        runtime["shard_index"] = args.shard_index
    if args.shard_count is not None:
        runtime["shard_count"] = args.shard_count
    return overrides


def cmd_run(args) -> None:
    from .methods import get_method

    try:
        cfg = load_experiment_config(args.config, _config_overrides(args))
    except ConfigError as exc:
        raise SystemExit(str(exc)) from exc
    if args.model is None:
        raise SystemExit("--model is required")
    mp = model_path(args.model)
    if not mp.exists():
        raise SystemExit(f"model not found: {mp}")
    if args.output is None:
        raise SystemExit("--output is required")

    from .core.method import RunContext

    ctx = RunContext(
        method=args.method, cfg=cfg, model_path=mp,
        output=_resolve_output(args.output), logger=get_logger(args.method),
    )
    get_method(args.method).run(ctx)


def cmd_summarize(args) -> None:
    from .plugins import get_analysis

    try:
        root = str(_resolve_output(args.root)) if args.root else None
        overrides = parse_overrides(args.set)
        if getattr(args, "plots", False):
            overrides["plots"] = True
        cfg = load_summary_config(args.config, overrides, root=root)
    except ConfigError as exc:
        raise SystemExit(str(exc)) from exc
    fn = get_analysis(args.kind)
    summary = fn(cfg)
    if args.json:
        out = _resolve_output(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, default=str)
        print(f"\nSaved {out}")


def cmd_rescore(args) -> None:
    from .plugins.visualswap.rescore import default_paths, rescore_visualswap

    raw_default, out_default = default_paths()
    raw = resolve(args.raw) if args.raw else raw_default
    out = resolve(args.out) if args.out else out_default
    rescore_visualswap(raw, out, args.subsets)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vreason", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="list methods, analyses and config sections")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("check", help="check paths and optional dependencies")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("run", help="run one experiment method")
    p.add_argument("method")
    p.add_argument("--model", help="model directory name under models/ or absolute path")
    p.add_argument("--output", help="output file or directory (method dependent)")
    p.add_argument("--config", help="JSON config file")
    p.add_argument("--set", nargs="*", default=[],
                   help="dotted key=value overrides, e.g. generation.chunk_size=8")
    p.add_argument("--gpu", default=None)
    p.add_argument("--shard-index", type=int, default=None, dest="shard_index")
    p.add_argument("--shard-count", type=int, default=None, dest="shard_count")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("summarize", help="summarize saved results")
    p.add_argument("kind")
    p.add_argument("--root", help="results directory (default depends on kind)")
    p.add_argument("--json", help="write the summary dict to this JSON file")
    p.add_argument("--plots", action="store_true",
                   help="also generate visualization PNGs and Hub upload bundle (supported by diag)")
    p.add_argument("--config", help="JSON summary config file")
    p.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("rescore", help="re-score VisualSwap outputs")
    p.add_argument("--raw", help="raw results dir (default results/visualswap)")
    p.add_argument("--out", help="output dir (default results/visualswap_rescored)")
    p.add_argument("--subsets", nargs="*", default=None)
    p.set_defaults(func=cmd_rescore)
    return parser


def main(argv: list[str] | None = None) -> None:
    out = getattr(sys.stdout, "reconfigure", None)
    if out is not None:
        out(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
