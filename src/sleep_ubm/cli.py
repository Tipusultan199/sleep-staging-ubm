"""Command line: ``sleep-ubm {info,check-ubm,prepare,run,report}``.

Equivalent: ``python -m sleep_ubm ...``.
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

from sleep_ubm import __version__
from sleep_ubm.config import STAGES, UBMConfig, load_config
from sleep_ubm.utils import environment_info, resolve_n_jobs, setup_logging


def _shard(text: str) -> tuple[int, int]:
    try:
        index, count = (int(v) for v in text.split("/"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use INDEX/COUNT, e.g. 0/8") from exc
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError("INDEX must be between 0 and COUNT - 1")
    return index, count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sleep-ubm",
        description="Independent clinical validation of Meta's Universal Brain Model for EEG "
                    "sleep staging (HMC, Sleep-EDF).")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="print Python, package versions and the GPU PyTorch sees")

    check = sub.add_parser("check-ubm", help="load the model and embed synthetic EEG")
    check.add_argument("--model", default="tiny", help="xtiny, tiny, small, base or a path")
    check.add_argument("--backend", default="universal_brain",
                       choices=["universal_brain", "stub"])
    check.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])

    set_help = "override a config value, e.g. --set ubm.model=small (repeatable)"
    prepare = sub.add_parser("prepare", help="download the data and model weights (internet)")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                         help=set_help)
    prepare.add_argument("--only", nargs="+", choices=["hmc", "sleepedf", "weights"],
                         default=None, help="download only these parts")
    prepare.add_argument("--workers", type=int, default=4, help="parallel downloads")

    readme_help = "write the headline results into README.md between the RESULTS markers"
    run = sub.add_parser("run", help="run the analysis (all stages by default)")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=set_help)
    run.add_argument("--stages", nargs="+", choices=STAGES, default=None,
                     help="run only these stages (outputs of earlier stages are reused)")
    run.add_argument("--n-jobs", type=int, default=None,
                     help="CPUs to use (default: from the config; -1 = all allocated)")
    run.add_argument("--shard", type=_shard, default=None, metavar="INDEX/COUNT",
                     help="process only part of the nights (features, embed, yasa stages), "
                          "e.g. in a Slurm array job")
    run.add_argument("--update-readme", type=Path, nargs="?", const=Path("README.md"),
                     default=None, help=readme_help)

    report = sub.add_parser("report", help="rebuild figures and tables from saved results")
    report.add_argument("--config", type=Path, required=True)
    report.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help=set_help)
    report.add_argument("--update-readme", type=Path, nargs="?", const=Path("README.md"),
                        default=None, help=readme_help)
    return parser


def _prepare(args: argparse.Namespace) -> int:
    from sleep_ubm.download import download, download_lock

    cfg = load_config(args.config, args.set)
    logger = setup_logging()
    parts = args.only or ["hmc", "sleepedf", "weights"]
    root = Path(cfg.data.root)
    # While data are downloaded, analyses refuse to start (download.check_no_download).
    lock = download_lock(root) if {"hmc", "sleepedf"} & set(parts) else nullcontext()
    with lock:
        if "hmc" in parts:
            if cfg.data.source == "hmc":
                counts = download("hmc", root / "hmc", cfg.data.max_nights, args.workers)
                logger.info("HMC: %s", counts)
            else:
                logger.info("data.source is synthetic: no HMC download needed")
        if "sleepedf" in parts:
            if cfg.external.enabled and cfg.external.source == "sleepedf":
                counts = download("sleepedf", root / "sleepedf", cfg.external.max_nights,
                                  args.workers)
                logger.info("Sleep-EDF: %s", counts)
            else:
                logger.info("No Sleep-EDF download needed for this config")
    if "weights" in parts and cfg.ubm.enabled and cfg.ubm.backend == "universal_brain":
        from sleep_ubm.embed import check_ubm

        # Embedding two short synthetic recordings caches the weights, and anything else the
        # model fetches on first use, while this node has internet.
        if check_ubm(cfg.ubm, n_threads=1) != 0:
            logger.error("The model check failed: see the output above")
            return 1
        logger.info("Model weights for '%s' are cached", cfg.ubm.model)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "info":
        print(json.dumps(environment_info(check_gpu=True), indent=2))
        return 0
    if args.command == "check-ubm":
        from sleep_ubm.embed import check_ubm

        setup_logging()
        return check_ubm(UBMConfig(backend=args.backend, model=args.model, device=args.device),
                         n_threads=resolve_n_jobs(None))
    if args.command == "prepare":
        return _prepare(args)

    from sleep_ubm.pipeline import run_pipeline

    cfg = load_config(args.config, args.set)
    if args.command == "report":
        run_pipeline(cfg, stages=["report"], readme=args.update_readme)
        return 0
    run_pipeline(cfg, stages=args.stages, n_jobs=args.n_jobs, shard=args.shard,
                 readme=args.update_readme)
    return 0
