"""Run the stages of the analysis in order, reusing everything that is already computed.

Per-night work (features, embeddings, YASA) is cached under ``data/cache/`` and can be split
across jobs with ``--shard i --n-shards n``; the evaluation stages read those caches.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sleep_ubm.config import STAGES, RunConfig
from sleep_ubm.datasets import (
    HMC_CHANNELS,
    SLEEPEDF_CHANNELS,
    ChannelSpec,
    Night,
    Scoring,
    list_hmc,
    list_sleepedf,
    load_scoring,
    save_scoring,
    score_night,
)
from sleep_ubm.download import check_no_download
from sleep_ubm.features import impute_dropped_channel, night_features
from sleep_ubm.models import NightData
from sleep_ubm.signals import apply_fault, fault_channel, read_channels
from sleep_ubm.specs import MODEL_SPECS, YASA
from sleep_ubm.utils import (
    environment_info,
    get_logger,
    read_json,
    resolve_n_jobs,
    save_npz,
    setup_logging,
    stable_seed,
    timed,
    write_json,
)


@dataclass
class DatasetInfo:
    key: str  # "hmc" or "sleepedf"
    cache_id: str
    root: Path
    channels: tuple[ChannelSpec, ...]
    nights: list[Night]
    margin_min: float = 30.0


def _shard(items: list, shard: tuple[int, int] | None) -> list:
    if not shard:
        return items
    index, count = shard
    return items[index::count]


class Context:
    """Paths, datasets and caches of one run."""

    def __init__(self, cfg: RunConfig, n_jobs: int) -> None:
        self.cfg = cfg
        self.n_jobs = n_jobs
        self.data_root = Path(cfg.data.root)
        self.cache_root = self.data_root / "cache"
        self.run_dir = cfg.run_dir
        self.raw = self.run_dir / "raw"
        self.tables = self.run_dir / "tables"
        self.figures = self.run_dir / "figures"

    @cached_property
    def primary(self) -> DatasetInfo:
        cfg = self.cfg
        if cfg.data.source == "synthetic":
            from sleep_ubm.synthetic import write_hmc_like

            root, cache_id = self.data_root / "synthetic" / "hmc", "synthetic_hmc"
            syn = cfg.data.synthetic
            write_hmc_like(root, syn.n_nights, syn.epochs_per_night, syn.sfreq, syn.seed)
        else:
            check_no_download(self.data_root)
            root, cache_id = self.data_root / "hmc", "hmc"
        nights = list_hmc(root, cfg.data.max_nights)
        if len(nights) < 4:
            raise FileNotFoundError(
                f"Found {len(nights)} HMC nights in {root / 'recordings'} (need >= 4). "
                "Download them first: sleep-ubm prepare --config <config>")
        return DatasetInfo("hmc", cache_id, root, HMC_CHANNELS, nights)

    @cached_property
    def external(self) -> DatasetInfo | None:
        cfg = self.cfg
        if not cfg.external.enabled:
            return None
        if cfg.external.source == "synthetic":
            from sleep_ubm.synthetic import write_sleepedf_like

            root, cache_id = self.data_root / "synthetic" / "sleepedf", "synthetic_sleepedf"
            syn = cfg.external.synthetic
            write_sleepedf_like(root, syn.n_nights, syn.epochs_per_night, syn.sfreq, syn.seed)
        else:
            check_no_download(self.data_root)
            root, cache_id = self.data_root / "sleepedf", "sleepedf"
        nights = list_sleepedf(root, cfg.external.max_nights)
        if len(nights) < 4:
            get_logger().warning("External validation skipped: %d Sleep-EDF nights in %s "
                                 "(run 'sleep-ubm prepare' to download them)", len(nights), root)
            return None
        return DatasetInfo("sleepedf", cache_id, root, SLEEPEDF_CHANNELS, nights,
                           cfg.external.margin_min)

    @cached_property
    def robustness_ids(self) -> list[str]:
        cfg = self.cfg
        if not cfg.robustness.enabled or not cfg.robustness.faults:
            return []
        ids = [n.night_id for n in self.primary.nights]
        rng = np.random.default_rng(stable_seed(cfg.seed, "robustness"))
        count = min(cfg.robustness.n_nights, len(ids))
        return sorted(str(i) for i in rng.choice(ids, count, replace=False))

    @property
    def ubm_tag(self) -> str:
        ubm = self.cfg.ubm
        return "ubm-stub" if ubm.backend == "stub" else f"ubm-{Path(ubm.model).name}"

    def cache(self, ds: DatasetInfo, kind: str, night_id: str, condition: str = "") -> Path:
        name = f"{night_id}__{condition}.npz" if condition else f"{night_id}.npz"
        folder = self.ubm_tag if kind == "ubm" else kind
        return self.cache_root / ds.cache_id / folder / name

    def datasets(self) -> list[DatasetInfo]:
        return [ds for ds in (self.primary, self.external) if ds is not None]


def scoring_for(path: Path, night: Night, margin_min: float) -> Scoring:
    if path.exists():
        return load_scoring(path)
    scoring = score_night(night, margin_min)
    save_scoring(path, scoring)
    return scoring


def _features_job(cfg: RunConfig, ctx_paths: dict[str, Path], ds: DatasetInfo, night: Night,
                  conditions: list[str]) -> dict:
    row = {"dataset": ds.key, "night": night.night_id, "status": "ok", "error": ""}
    try:
        scoring = scoring_for(ctx_paths["labels"], night, ds.margin_min)
        row["n_epochs"] = scoring.n_window
        todo = [c for c in conditions if not ctx_paths[c].exists()]
        if not todo:
            row["status"] = "cached"
            return row
        specs = ds.channels if ds.key == "hmc" else tuple(s for s in ds.channels
                                                          if s.kind == "eeg")
        data, sfreq, found = read_channels(night.psg, specs)
        kinds = [s.kind for s in found]
        eeg_rows = [i for i, s in enumerate(found) if s.kind == "eeg"]
        for condition in todo:
            signals, channel, faulted = data, -1, ""
            if condition != "clean":
                channel = fault_channel(night.night_id, len(eeg_rows), cfg.seed)
                eeg, _ = apply_fault(data[eeg_rows], condition, channel, night.night_id,
                                     cfg.seed, cfg.robustness.noise_scale)
                signals = data.copy()
                signals[eeg_rows] = eeg
                faulted = found[eeg_rows[channel]].name
            feats = night_features(signals, sfreq, kinds, scoring.start, scoring.stop,
                                   cfg.features.sfreq)
            if condition == "drop":
                feats["eeg"] = impute_dropped_channel(feats["eeg"], channel)
            save_npz(ctx_paths[condition], faulted=faulted, **feats)
    except Exception as exc:  # recorded in the QC table; the night is left out downstream
        row.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:400])
    return row


def stage_features(ctx: Context, shard: tuple[int, int] | None) -> None:
    cfg, logger = ctx.cfg, get_logger()
    jobs = []
    for ds in ctx.datasets():
        for night in ds.nights:
            conditions = ["clean"]
            if ds is ctx.primary and night.night_id in ctx.robustness_ids:
                conditions += list(cfg.robustness.faults)
            paths = {"labels": ctx.cache(ds, "labels", night.night_id)}
            paths.update({c: ctx.cache(ds, "features", night.night_id, c) for c in conditions})
            jobs.append((ds, night, conditions, paths))
    jobs = _shard(jobs, shard)
    with timed(f"Features: {len(jobs)} nights"):
        rows = Parallel(n_jobs=min(ctx.n_jobs, max(1, len(jobs))))(
            delayed(_features_job)(cfg, paths, ds, night, conditions)
            for ds, night, conditions, paths in jobs)
    qc = pd.DataFrame(rows)
    suffix = f"_shard{shard[0]}" if shard else ""
    out = ctx.raw / "qc" / f"features{suffix}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    qc.to_csv(out, index=False)
    failed = qc[qc.status == "failed"]
    for _, r in failed.iterrows():
        logger.warning("Features failed for %s %s: %s", r.dataset, r.night, r.error)
    logger.info("Features: %d ok, %d cached, %d failed", (qc.status == "ok").sum(),
                (qc.status == "cached").sum(), len(failed))


def stage_embed(ctx: Context, shard: tuple[int, int] | None) -> None:
    from sleep_ubm.embed import embed_night, load_embedder

    cfg, logger = ctx.cfg, get_logger()
    if not cfg.ubm.enabled:
        logger.info("Embeddings: ubm.enabled is false, nothing to do")
        return
    jobs = []
    for ds in ctx.datasets():
        for night in ds.nights:
            conditions = ["clean"]
            if ds is ctx.primary and night.night_id in ctx.robustness_ids:
                conditions += list(cfg.robustness.faults)
            jobs += [(ds, night, c) for c in conditions]
    jobs = [j for j in _shard(jobs, shard)
            if not ctx.cache(j[0], "ubm", j[1].night_id, j[2]).exists()]
    if not jobs:
        logger.info("Embeddings: all cached")
        return
    embedder = load_embedder(cfg.ubm, ctx.n_jobs)
    failures = 0
    started = time.perf_counter()
    for k, (ds, night, condition) in enumerate(jobs, 1):
        try:
            scoring = scoring_for(ctx.cache(ds, "labels", night.night_id), night, ds.margin_min)
            emb, faulted = embed_night(embedder, night, scoring, ds.channels, cfg.ubm,
                                       condition, cfg.seed, cfg.robustness.noise_scale)
            save_npz(ctx.cache(ds, "ubm", night.night_id, condition),
                     emb=emb.astype(np.float16), faulted=faulted)
        except Exception as exc:
            failures += 1
            logger.error("Embedding failed for %s %s (%s): %s: %s", ds.key, night.night_id,
                         condition, type(exc).__name__, exc)
            if failures >= 3 and failures == k:
                raise RuntimeError("The first embeddings all failed; stopping. Run "
                                   "'sleep-ubm check-ubm' and paste its output.") from exc
        elapsed = time.perf_counter() - started
        if k % 5 == 0 or k == len(jobs):
            logger.info("Embeddings: %d/%d nights (%.0f s per night, about %.0f min left)",
                        k, len(jobs), elapsed / k, elapsed / k * (len(jobs) - k) / 60)
    if failures:
        logger.warning("Embeddings: %d of %d failed (those nights are left out)", failures,
                       len(jobs))


def _yasa_job(path: Path, ds: DatasetInfo, night: Night, labels_path: Path) -> str:
    from sleep_ubm.yasa_baseline import yasa_night

    try:
        scoring = scoring_for(labels_path, night, ds.margin_min)
        proba = yasa_night(night, scoring, ds.channels)
        save_npz(path, proba=proba)
        return ""
    except Exception as exc:
        return f"{night.night_id}: {type(exc).__name__}: {exc}"[:300]


def stage_yasa(ctx: Context, shard: tuple[int, int] | None) -> None:
    from sleep_ubm.yasa_baseline import yasa_available

    cfg, logger = ctx.cfg, get_logger()
    if YASA not in cfg.models or not cfg.yasa.enabled:
        return
    if not yasa_available():
        logger.warning("YASA is not installed: the YASA reference is skipped "
                       "(pip install -e '.[yasa]')")
        return
    ds = ctx.primary
    jobs = [n for n in _shard(ds.nights, shard)
            if not ctx.cache(ds, "yasa", n.night_id).exists()]
    with timed(f"YASA: {len(jobs)} nights"):
        errors = Parallel(n_jobs=min(ctx.n_jobs, max(1, len(jobs))))(
            delayed(_yasa_job)(ctx.cache(ds, "yasa", n.night_id), ds, n,
                               ctx.cache(ds, "labels", n.night_id)) for n in jobs)
    for error in filter(None, errors):
        logger.warning("YASA failed for %s", error)


def needed_blocks(models: list[str]) -> set[str]:
    blocks = set()
    for name in models:
        if name in MODEL_SPECS:
            blocks.update(MODEL_SPECS[name].blocks)
    if "eeg_avg" in blocks:
        blocks.add("eeg")
    return blocks


def load_nights(ctx: Context, ds: DatasetInfo, models: list[str], condition: str = "clean",
                ids: list[str] | None = None) -> tuple[list[NightData], list[dict]]:
    """Nights with every cache the models need; the others are listed with the reason."""
    blocks = needed_blocks(models)
    feature_blocks = blocks & {"eeg", "eog", "emg"}
    nights, excluded = [], []
    for night in ds.nights:
        if ids is not None and night.night_id not in ids:
            continue
        labels = ctx.cache(ds, "labels", night.night_id)
        feats = ctx.cache(ds, "features", night.night_id, condition)
        ubm = ctx.cache(ds, "ubm", night.night_id, condition)
        missing = [name for name, path, need in (("labels", labels, True),
                                                  ("features", feats, bool(feature_blocks)),
                                                  ("embeddings", ubm, "ubm" in blocks))
                   if need and not path.exists()]
        if missing:
            excluded.append({"night": night.night_id, "reason": "missing " + ", ".join(missing)})
            continue
        scoring = load_scoring(labels)
        data = NightData(night.night_id, night.subject, scoring.window.astype(np.int8),
                         meta={"age": night.age, "sex": night.sex})
        if feature_blocks:
            with np.load(feats) as f:
                for name in feature_blocks:
                    if name in f.files:
                        data.blocks[name] = f[name].astype(np.float32)
                data.meta["faulted"] = str(f["faulted"])
        if "ubm" in blocks:
            with np.load(ubm) as f:
                data.blocks["ubm"] = f["emb"].astype(np.float32).mean(axis=1)
                data.meta["faulted"] = str(f["faulted"])
        sizes = {name: len(x) for name, x in data.blocks.items()}
        absent = sorted(feature_blocks - set(data.blocks))
        if absent or any(n != data.n for n in sizes.values()):
            excluded.append({"night": night.night_id,
                             "reason": f"absent {absent} or epoch mismatch {sizes} vs {data.n}"})
            continue
        if (data.y >= 0).sum() < 20:
            excluded.append({"night": night.night_id, "reason": "fewer than 20 scored epochs"})
            continue
        nights.append(data)
    return nights, excluded


def _yasa_probas(ctx: Context, nights: list[NightData]) -> dict[str, np.ndarray] | None:
    from sleep_ubm.yasa_baseline import yasa_available

    if YASA not in ctx.cfg.models or not ctx.cfg.yasa.enabled or not yasa_available():
        return None
    out = {}
    for n in nights:
        path = ctx.cache(ctx.primary, "yasa", n.night_id)
        if not path.exists():
            get_logger().warning("YASA predictions missing for %s: YASA is left out of the "
                                 "benchmark", n.night_id)
            return None
        with np.load(path) as f:
            out[n.night_id] = f["proba"]
        if len(out[n.night_id]) != n.n:
            get_logger().warning("YASA epochs do not match for %s: YASA left out", n.night_id)
            return None
    return out


def stage_benchmark(ctx: Context) -> None:
    from sleep_ubm.evaluation import run_benchmark

    cfg = ctx.cfg
    nights, excluded = load_nights(ctx, ctx.primary, cfg.models)
    pd.DataFrame(excluded, columns=["night", "reason"]).to_csv(
        _ensure(ctx.tables) / "excluded_nights.csv", index=False)
    if excluded:
        get_logger().warning("%d nights left out (see tables/excluded_nights.csv)", len(excluded))
    if len(nights) < cfg.cv.n_splits:
        raise RuntimeError(f"Only {len(nights)} complete nights: run the features and embed "
                           "stages first.")
    get_logger().info("Benchmark on %d nights, %d scored epochs", len(nights),
                      sum(int((n.y >= 0).sum()) for n in nights))
    run_benchmark(cfg, nights, ctx.tables, ctx.raw, ctx.n_jobs, _yasa_probas(ctx, nights))


def stage_replication(ctx: Context) -> None:
    from sleep_ubm.datasets import HMC_IDS, neuralbench_split
    from sleep_ubm.evaluation import run_replication

    cfg = ctx.cfg
    if not cfg.replication.enabled:
        return
    nights, _ = load_nights(ctx, ctx.primary, cfg.models)
    # NeuralBench splits all 151 HMC participants, whichever of their nights are present here
    # (synthetic runs: the participants there, so the stage is exercised).
    ids = HMC_IDS if cfg.data.source == "hmc" else [n.subject for n in nights]
    rep = cfg.replication
    split = neuralbench_split(ids, rep.test_ratio, rep.valid_ratio, rep.seed)
    run_replication(cfg, nights, split, ctx.tables, ctx.n_jobs, _yasa_probas(ctx, nights))


def _benchmark_record(ctx: Context) -> dict:
    path = ctx.run_dir / "benchmark.json"
    if not path.exists():
        raise RuntimeError("Run the benchmark stage first.")
    return read_json(path)


def stage_label_efficiency(ctx: Context) -> None:
    from sleep_ubm.evaluation import run_label_efficiency

    cfg = ctx.cfg
    if not cfg.label_efficiency.enabled or not cfg.label_efficiency.models:
        return
    record = _benchmark_record(ctx)
    nights, _ = load_nights(ctx, ctx.primary, cfg.models)
    run_label_efficiency(cfg, nights, record["selection"], ctx.tables, ctx.n_jobs)


def stage_robustness(ctx: Context) -> None:
    from sleep_ubm.evaluation import run_robustness

    cfg, logger = ctx.cfg, get_logger()
    if not ctx.robustness_ids or not cfg.robustness.models:
        return
    record = _benchmark_record(ctx)
    fold_of = {nid: k for k, ids in enumerate(record["folds"]) for nid in ids}
    ids = [i for i in ctx.robustness_ids if i in fold_of]
    models = cfg.robustness.models
    clean, _ = load_nights(ctx, ctx.primary, models, "clean", ids)
    clean_by_id = {n.night_id: n for n in clean}
    faulty, channels = {}, {}
    for fault in cfg.robustness.faults:
        nights, excluded = load_nights(ctx, ctx.primary, models, fault, ids)
        for n in nights:
            if n.night_id in clean_by_id:
                faulty[(fault, n.night_id)] = n
                channels[(fault, n.night_id)] = n.meta.get("faulted", "")
        for e in excluded:
            logger.warning("Robustness (%s): %s left out (%s)", fault, e["night"], e["reason"])
    complete = [i for i in clean_by_id
                if all((f, i) in faulty for f in cfg.robustness.faults)]
    faulty = {key: n for key, n in faulty.items() if key[1] in complete}
    if not complete:
        logger.warning("Robustness: no night has all fault conditions; skipped")
        return
    logger.info("Robustness on %d nights x %d faults", len(complete), len(cfg.robustness.faults))
    run_robustness(cfg, clean_by_id, faulty, channels, fold_of, ctx.raw, ctx.tables)


def stage_external(ctx: Context) -> None:
    from sleep_ubm.evaluation import run_external, run_label_efficiency

    cfg = ctx.cfg
    if not cfg.external.enabled or not cfg.external.models or ctx.external is None:
        return
    record = _benchmark_record(ctx)
    hmc, _ = load_nights(ctx, ctx.primary, cfg.external.models)
    ext, excluded = load_nights(ctx, ctx.external, cfg.external.models)
    for e in excluded:
        get_logger().warning("External: %s left out (%s)", e["night"], e["reason"])
    if len({n.subject for n in ext}) < 2:
        get_logger().warning("External validation skipped: fewer than 2 complete participants")
        return
    run_external(cfg, hmc, ext, record["selection"], ctx.tables, ctx.n_jobs)
    if cfg.label_efficiency.enabled and cfg.external.label_efficiency_models:
        run_label_efficiency(cfg, ext, record["selection"], ctx.tables, ctx.n_jobs,
                             external=True)


def stage_report(ctx: Context, readme: Path | None) -> None:
    from sleep_ubm.reporting import write_report

    write_report(ctx, readme)


def _ensure(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_pipeline(cfg: RunConfig, stages: list[str] | None = None, n_jobs: int | None = None,
                 shard: tuple[int, int] | None = None, readme: Path | None = None) -> None:
    """Run the requested stages (all by default) and record timings in ``run.json``."""
    n_jobs = resolve_n_jobs(n_jobs if n_jobs is not None else cfg.n_jobs)
    ctx = Context(cfg, n_jobs)
    setup_logging(ctx.raw / "run.log")
    logger = get_logger()
    stages = list(stages or STAGES)
    logger.info("Run '%s': stages %s, %d CPU(s)%s", cfg.name, ", ".join(stages), n_jobs,
                f", shard {shard[0] + 1} of {shard[1]}" if shard else "")
    record_path = ctx.run_dir / "run.json"
    record = read_json(record_path) if record_path.exists() else {"timings_s": {}}
    record.update(config=cfg.to_dict(), environment=environment_info(check_gpu=False))
    handlers = {
        "features": lambda: stage_features(ctx, shard),
        "embed": lambda: stage_embed(ctx, shard),
        "yasa": lambda: stage_yasa(ctx, shard),
        "benchmark": lambda: stage_benchmark(ctx),
        "replication": lambda: stage_replication(ctx),
        "label_efficiency": lambda: stage_label_efficiency(ctx),
        "robustness": lambda: stage_robustness(ctx),
        "external": lambda: stage_external(ctx),
        "report": lambda: stage_report(ctx, readme),
    }
    for stage in stages:
        started = time.perf_counter()
        with timed(f"Stage '{stage}'"):
            handlers[stage]()
        if not shard:
            record["timings_s"][stage] = round(time.perf_counter() - started, 1)
            write_json(record_path, record)
