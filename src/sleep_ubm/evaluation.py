"""Cross-validated benchmark, label efficiency, electrode-fault robustness, external validation.

All splits are by participant: a night is only ever predicted by a model that never saw that
participant. Hyper-parameters (the logistic-regression C) are chosen on an inner hold-out of
training participants. Metrics pool all evaluated epochs; confidence intervals resample whole
nights.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from threadpoolctl import threadpool_limits

from sleep_ubm.config import RunConfig
from sleep_ubm.constants import STAGES
from sleep_ubm.metrics import (
    CLINICAL,
    HEADLINE,
    agreement,
    bootstrap_ci,
    calibration,
    clinical_summary,
    confusion,
    from_confusion,
    holm,
    paired_comparison,
)
from sleep_ubm.models import NightData, SleepModel
from sleep_ubm.specs import (
    COMPARISONS,
    EXTERNAL_COMPARISONS,
    MODEL_SPECS,
    YASA,
    model_family,
    model_inputs,
    model_label,
    selection_source,
)
from sleep_ubm.utils import get_logger, save_npz, stable_seed, timed, write_json

AGE_GROUPS = ((0, 40, "< 40"), (40, 60, "40-59"), (60, 80, "60-79"), (80, 200, ">= 80"))
ROBUSTNESS_PAIRS = (("ubm_lr", "bp_lr"), ("ubm_seq", "bp_seq"))


def fold_indices(nights: list[NightData], n_splits: int,
                 seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, test) night indices for K-fold cross-validation over participants."""
    subjects = np.array(sorted({n.subject for n in nights}))
    n_splits = min(n_splits, len(subjects))
    order = np.random.default_rng(seed).permutation(len(subjects))
    folds = []
    for part in np.array_split(order, n_splits):
        test_subjects = set(subjects[part])
        test = np.array([i for i, n in enumerate(nights) if n.subject in test_subjects])
        train = np.array([i for i, n in enumerate(nights) if n.subject not in test_subjects])
        folds.append((train, test))
    return folds


def make_model(cfg: RunConfig, name: str, C: float | None) -> SleepModel:
    return SleepModel(MODEL_SPECS[name], context=cfg.features.context,
                      per_night_norm=cfg.features.per_night_norm,
                      pca_components=cfg.cv.pca_components, C=C if C else 0.1,
                      hgb_max_iter=cfg.cv.hgb_max_iter, seed=cfg.seed)


def _pooled_cm(model: SleepModel, nights: list[NightData]) -> np.ndarray:
    return sum(confusion(n.y, model.predict_proba(n).argmax(axis=1)) for n in nights)


def _fit_fold(cfg: RunConfig, name: str, nights: list[NightData], train: np.ndarray,
              test: np.ndarray, fold: int, threads: int) -> dict:
    spec = MODEL_SPECS[name]
    with threadpool_limits(limits=threads):
        grid = list(cfg.cv.logistic_C) if spec.classifier == "lr" else [None]
        chosen, scores = grid[0], {}
        if len(grid) > 1:
            subjects = sorted({nights[i].subject for i in train})
            rng = np.random.default_rng(stable_seed(cfg.seed, name, fold, "inner"))
            n_val = min(len(subjects) - 1, max(1, round(cfg.cv.inner_holdout * len(subjects))))
            val = set(rng.choice(subjects, n_val, replace=False))
            inner_train = [nights[i] for i in train if nights[i].subject not in val]
            inner_val = [nights[i] for i in train if nights[i].subject in val]
            for C in grid:
                model = make_model(cfg, name, C).fit(inner_train)
                scores[C] = from_confusion(_pooled_cm(model, inner_val))["kappa"]
            chosen = max(grid, key=lambda c: np.nan_to_num(scores[c], nan=-1.0))
        model = make_model(cfg, name, chosen).fit([nights[i] for i in train])
        preds = {}
        for i in test:
            smooth = model.predict_proba(nights[i]).astype(np.float32)
            plain = (model.predict_proba(nights[i], smooth=False).astype(np.float32)
                     if spec.hmm else None)
            preds[int(i)] = (smooth, plain)
    return {"fold": fold, "C": chosen, "inner_kappa": scores, "model": model, "preds": preds}


def _parallel_plan(n_jobs: int, n_tasks: int) -> tuple[int, int]:
    workers = max(1, min(n_jobs, n_tasks))
    return workers, max(1, n_jobs // workers)


def save_predictions(path: Path, nights: list[NightData], probas: list[np.ndarray],
                     fold_of: np.ndarray) -> None:
    offsets = np.concatenate([[0], np.cumsum([len(p) for p in probas])])
    save_npz(path, compressed=True, night_ids=np.array([n.night_id for n in nights]),
             offsets=offsets, fold=fold_of,
             y=np.concatenate([n.y for n in nights]).astype(np.int8),
             proba=np.concatenate(probas).astype(np.float16))


def load_predictions(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``{night_id: (y, proba)}`` from :func:`save_predictions`."""
    with np.load(path) as data:
        off = data["offsets"]
        return {str(nid): (data["y"][off[i]:off[i + 1]], data["proba"][off[i]:off[i + 1]])
                for i, nid in enumerate(data["night_ids"])}


def run_benchmark(cfg: RunConfig, nights: list[NightData], tables: Path, raw: Path,
                  n_jobs: int, yasa: dict[str, np.ndarray] | None = None) -> dict:
    """Train and evaluate every model with K-fold CV over participants."""
    folds = fold_indices(nights, cfg.cv.n_splits, cfg.seed)
    fold_of = np.empty(len(nights), dtype=int)
    for k, (_, test) in enumerate(folds):
        fold_of[test] = k
    results: dict[str, list[np.ndarray]] = {}
    selection = {}
    workers, threads = _parallel_plan(n_jobs, len(folds))
    for name in cfg.trained_models:
        with timed(f"Benchmark: {name} ({len(folds)} folds, {workers} in parallel)"):
            outs = Parallel(n_jobs=workers)(
                delayed(_fit_fold)(cfg, name, nights, train, test, k, threads)
                for k, (train, test) in enumerate(folds))
        smooth: list = [None] * len(nights)
        plain: list = [None] * len(nights)
        for out in outs:
            path = raw / "models" / f"{name}__fold{out['fold']}.joblib"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            joblib.dump(out["model"], tmp)
            os.replace(tmp, path)  # complete or absent, as the robustness stage reloads it
            for i, (p_smooth, p_plain) in out["preds"].items():
                smooth[i], plain[i] = p_smooth, p_plain
        selection[name] = [{"fold": o["fold"], "C": o["C"],
                            "inner_kappa": {str(c): v for c, v in o["inner_kappa"].items()}}
                           for o in sorted(outs, key=lambda o: o["fold"])]
        results[name] = smooth
        if MODEL_SPECS[name].hmm:
            results[f"{name}_nohmm"] = plain
    if yasa:
        results[YASA] = [yasa[n.night_id] for n in nights]
    for name, probas in results.items():
        save_predictions(raw / "predictions" / f"{name}.npz", nights, probas, fold_of)
    summary = summarize(cfg, nights, results, fold_of, tables, raw)
    write_json(raw.parent / "benchmark.json", {
        "n_nights": len(nights), "n_epochs": int(sum((n.y >= 0).sum() for n in nights)),
        "folds": [[nights[i].night_id for i in test] for _, test in folds],
        "selection": selection})
    return summary


def summarize(cfg: RunConfig, nights: list[NightData], results: dict[str, list[np.ndarray]],
              fold_of: np.ndarray, tables: Path, raw: Path) -> dict[str, pd.DataFrame]:
    """Headline metrics with CIs, per-night kappa, comparisons, clinical agreement, calibration."""
    rows, night_rows, clinical_rows, calib_rows, curves = [], [], [], [], {}
    truth = {n.night_id: clinical_summary(n.y) for n in nights}
    for name, probas in results.items():
        preds = [p.argmax(axis=1) for p in probas]
        cms = np.stack([confusion(n.y, p) for n, p in zip(nights, preds, strict=True)])
        pooled = from_confusion(cms.sum(axis=0))
        ci = bootstrap_ci(cms, cfg.cv.n_bootstrap, stable_seed(cfg.seed, name, "bootstrap"))
        per_night = [from_confusion(cm) for cm in cms]
        kappas = np.array([m["kappa"] for m in per_night])
        row = {"model": name, "label": model_label(name), "inputs": model_inputs(name),
               "family": model_family(name), "n_nights": len(nights),
               "n_epochs": int(cms.sum())}
        for metric in HEADLINE:
            row[metric] = pooled[metric]
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = ci[metric]
        row["kappa_night_median"] = float(np.nanmedian(kappas))
        row["kappa_night_q25"], row["kappa_night_q75"] = np.nanpercentile(kappas, [25, 75])
        for stage in STAGES:
            row[f"f1_{stage}"] = pooled[f"f1_{stage}"]
            row[f"recall_{stage}"] = pooled[f"recall_{stage}"]
        rows.append(row)
        pd.DataFrame(cms.sum(axis=0), index=STAGES, columns=STAGES).to_csv(
            _mkdir(tables / "confusion") / f"{name}.csv", index_label="technician")
        for n, metrics, fold in zip(nights, per_night, fold_of, strict=True):
            night_rows.append({"model": name, "night": n.night_id, "fold": int(fold),
                               "kappa": metrics["kappa"], "accuracy": metrics["accuracy"],
                               "balanced_accuracy": metrics["balanced_accuracy"]})
        for n, p in zip(nights, preds, strict=True):
            predicted = clinical_summary(p)
            for key in CLINICAL:
                clinical_rows.append({"model": name, "night": n.night_id, "measure": key,
                                      "technician": truth[n.night_id][key],
                                      "model_value": predicted[key]})
        cal = calibration(np.concatenate(probas), np.concatenate([n.y for n in nights]))
        curves[name] = cal["curve"]
        calib_rows.append({"model": name, "label": model_label(name), "ece": cal["ece"],
                           "brier": cal["brier"]})
    bench = pd.DataFrame(rows)
    per_night = pd.DataFrame(night_rows)
    clinical_nights = pd.DataFrame(clinical_rows)

    comp_rows = []
    for a, b in COMPARISONS:
        if a in results and b in results:
            ka = per_night[per_night.model == a].set_index("night")["kappa"]
            kb = per_night[per_night.model == b].set_index("night")["kappa"].reindex(ka.index)
            comp_rows.append({"model_a": a, "model_b": b, "label_a": model_label(a),
                              "label_b": model_label(b),
                              **paired_comparison(ka.to_numpy(), kb.to_numpy())})
    comparisons = pd.DataFrame(comp_rows)
    if len(comparisons):
        comparisons["p_holm"] = holm(comparisons["p_value"].tolist())

    agree_rows = []
    for (name, key), group in clinical_nights.groupby(["model", "measure"], sort=False):
        agree_rows.append({"model": name, "label": model_label(name), "measure": key,
                           "measure_label": CLINICAL[key],
                           **agreement(group["technician"].to_numpy(),
                                       group["model_value"].to_numpy())})
    clinical = pd.DataFrame(agree_rows)
    calib = pd.DataFrame(calib_rows)

    tables.mkdir(parents=True, exist_ok=True)
    bench.to_csv(tables / "benchmark.csv", index=False)
    per_night.to_csv(tables / "per_night.csv", index=False)
    comparisons.to_csv(tables / "comparisons.csv", index=False)
    clinical.to_csv(tables / "clinical_agreement.csv", index=False)
    clinical_nights.to_csv(tables / "clinical_nights.csv", index=False)
    calib.to_csv(tables / "calibration.csv", index=False)
    write_json(raw / "calibration_curves.json", curves)
    return {"benchmark": bench, "per_night": per_night, "comparisons": comparisons,
            "clinical": clinical, "calibration": calib}


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _replication_task(cfg: RunConfig, name: str, groups: dict[str, list[NightData]],
                      threads: int) -> dict:
    spec = MODEL_SPECS[name]
    with threadpool_limits(limits=threads):
        grid = list(cfg.cv.logistic_C) if spec.classifier == "lr" else [None]
        chosen, scores = grid[0], {}
        if len(grid) > 1:
            for C in grid:
                model = make_model(cfg, name, C).fit(groups["train"])
                scores[C] = from_confusion(_pooled_cm(model, groups["val"]))["kappa"]
            chosen = max(grid, key=lambda c: np.nan_to_num(scores[c], nan=-1.0))
        model = make_model(cfg, name, chosen).fit(groups["train"] + groups["val"])
        cms = [confusion(n.y, model.predict_proba(n).argmax(axis=1)) for n in groups["test"]]
    return {"model": name, "C": chosen, "cms": np.stack(cms)}


def run_replication(cfg: RunConfig, nights: list[NightData], split: dict[str, str],
                    tables: Path, n_jobs: int,
                    yasa: dict[str, np.ndarray] | None = None) -> pd.DataFrame | None:
    """Every model trained on the train + validation nights of NeuralBench's split (C chosen
    on the validation nights) and tested on its test nights, the nights of the published
    comparison."""
    logger = get_logger()
    groups = {g: [n for n in nights if split.get(n.subject) == g]
              for g in ("train", "val", "test")}
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"night": [n.night_id for n in nights],
                  "split": [split.get(n.subject, "") for n in nights]}).to_csv(
        tables / "neuralbench_split.csv", index=False)
    if not groups["test"] or not groups["val"] or len(groups["train"]) < 2:
        logger.warning("Replication skipped: the NeuralBench split leaves %d training, %d "
                       "validation and %d test nights here", len(groups["train"]),
                       len(groups["val"]), len(groups["test"]))
        return None
    names = cfg.trained_models
    workers, threads = _parallel_plan(n_jobs, len(names))
    with timed(f"Replication: {len(names)} models, {len(groups['test'])} test nights"):
        outs = Parallel(n_jobs=workers)(
            delayed(_replication_task)(cfg, name, groups, threads) for name in names)
    if yasa and all(n.night_id in yasa for n in groups["test"]):
        outs.append({"model": YASA, "C": None, "cms": np.stack(
            [confusion(n.y, yasa[n.night_id].argmax(axis=1)) for n in groups["test"]])})
    rows = []
    for out in outs:
        pooled = from_confusion(out["cms"].sum(axis=0))
        ci = bootstrap_ci(out["cms"], cfg.cv.n_bootstrap,
                          stable_seed(cfg.seed, out["model"], "replication"))
        row = {"model": out["model"], "label": model_label(out["model"]),
               "inputs": model_inputs(out["model"]), "family": model_family(out["model"]),
               "C": out["C"], "n_train_nights": len(groups["train"]) + len(groups["val"]),
               "n_test_nights": len(groups["test"]), "n_test_epochs": int(out["cms"].sum())}
        for metric in HEADLINE:
            row[metric] = pooled[metric]
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = ci[metric]
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(tables / "replication.csv", index=False)
    return table


def chosen_C(selection: dict, name: str) -> float | None:
    """The most frequently selected C of a model across benchmark folds (None for boosting)."""
    values = [s["C"] for s in selection.get(name, []) if s["C"] is not None]
    if not values:
        return None
    return Counter(values).most_common(1)[0][0]


def external_C(selection: dict, name: str) -> float | None:
    """The C an external (Sleep-EDF) model uses: the one chosen most often on HMC for the same
    model, or for its per-channel counterpart (see :func:`selection_source`)."""
    return chosen_C(selection, name) or chosen_C(selection, selection_source(name))


def fold_C(selection: dict, name: str, fold: int) -> float | None:
    """The C chosen inside benchmark fold ``fold``, so that a fold's test nights never
    influence its own hyperparameter (falls back to :func:`chosen_C`)."""
    for s in selection.get(name, []):
        if s["fold"] == fold and s["C"] is not None:
            return s["C"]
    return chosen_C(selection, name)


def _efficiency_task(cfg: RunConfig, nights: list[NightData], train: np.ndarray,
                     test: np.ndarray, name: str, C: float | None, fold: int, size: int,
                     repeat: int, threads: int) -> dict:
    rng = np.random.default_rng(stable_seed(cfg.seed, name, fold, size, repeat, "efficiency"))
    chosen = train if size >= len(train) else rng.choice(train, size, replace=False)
    with threadpool_limits(limits=threads):
        model = make_model(cfg, name, C).fit([nights[i] for i in chosen])
        metrics = from_confusion(_pooled_cm(model, [nights[i] for i in test]))
    return {"model": name, "fold": fold, "size": "all" if size >= len(train) else str(size),
            "n_train": len(chosen), "repeat": repeat, "kappa": metrics["kappa"],
            "balanced_accuracy": metrics["balanced_accuracy"]}


def run_label_efficiency(cfg: RunConfig, nights: list[NightData], selection: dict,
                         tables: Path, n_jobs: int, *, external: bool = False) -> pd.DataFrame:
    """Kappa on the held-out fold when training on 1, 2, 5, ... randomly drawn nights.

    With ``external`` the nights are Sleep-EDF's: its own folds (as in :func:`run_external`)
    and models, the C chosen on HMC (:func:`external_C`), and ``external_label_efficiency``
    tables."""
    if external:
        models, n_splits = cfg.external.label_efficiency_models, cfg.external.n_splits
    else:
        models, n_splits = cfg.label_efficiency.models, cfg.cv.n_splits
    prefix = "external_" if external else ""
    folds = fold_indices(nights, n_splits, cfg.seed)
    tasks = []
    for name in models:
        for k, (train, test) in enumerate(folds):
            C = external_C(selection, name) if external else fold_C(selection, name, k)
            for size in [s for s in cfg.label_efficiency.sizes if s < len(train)] + [len(train)]:
                repeats = cfg.label_efficiency.repeats if size < len(train) else 1
                tasks += [(train, test, name, C, k, size, r) for r in range(repeats)]
    workers, threads = _parallel_plan(n_jobs, len(tasks))
    where = " on Sleep-EDF" if external else ""
    with timed(f"Label efficiency{where}: {len(tasks)} fits, {workers} in parallel"):
        runs = Parallel(n_jobs=workers)(
            delayed(_efficiency_task)(cfg, nights, *task, threads) for task in tasks)
    runs = pd.DataFrame(runs)
    summary = (runs.groupby(["model", "size"], sort=False)
               .agg(n_train=("n_train", "mean"), kappa_mean=("kappa", "mean"),
                    kappa_sd=("kappa", "std"), ba_mean=("balanced_accuracy", "mean"),
                    ba_sd=("balanced_accuracy", "std"), n_fits=("kappa", "size"))
               .reset_index())
    summary["label"] = summary["model"].map(model_label)
    summary = summary.sort_values(["model", "n_train"]).reset_index(drop=True)
    summary.to_csv(tables / f"{prefix}label_efficiency.csv", index=False)
    runs.to_csv(tables / f"{prefix}label_efficiency_runs.csv", index=False)
    return summary


def run_robustness(cfg: RunConfig, clean: dict[str, NightData],
                   faulty: dict[tuple[str, str], NightData], fault_channels: dict,
                   fold_of: dict[str, int], raw: Path, tables: Path) -> dict[str, pd.DataFrame]:
    """Kappa of the benchmark's fold models on nights with one corrupted EEG channel."""
    rows = []
    for name in cfg.robustness.models:
        models: dict[int, SleepModel] = {}
        for night_id in sorted({nid for _, nid in faulty}):
            fold = fold_of[night_id]
            if fold not in models:
                models[fold] = joblib.load(raw / "models" / f"{name}__fold{fold}.joblib")
            model = models[fold]
            base = clean[night_id]
            k_clean = from_confusion(confusion(base.y, model.predict_proba(base).argmax(1)))
            for fault in cfg.robustness.faults:
                night = faulty[(fault, night_id)]
                k_fault = from_confusion(confusion(night.y, model.predict_proba(night).argmax(1)))
                rows.append({"model": name, "label": model_label(name), "night": night_id,
                             "fault": fault, "channel": fault_channels.get((fault, night_id), ""),
                             "kappa_clean": k_clean["kappa"], "kappa_fault": k_fault["kappa"],
                             "delta": k_fault["kappa"] - k_clean["kappa"]})
    nights = pd.DataFrame(rows)
    summary_rows = []
    for (name, fault), group in nights.groupby(["model", "fault"], sort=False):
        delta = group["delta"].to_numpy()
        rng = np.random.default_rng(stable_seed(cfg.seed, name, fault, "robust"))
        boot = [rng.choice(delta, len(delta)).mean() for _ in range(cfg.cv.n_bootstrap)]
        summary_rows.append({
            "model": name, "label": model_label(name), "fault": fault, "n_nights": len(group),
            "kappa_clean_median": group["kappa_clean"].median(),
            "kappa_fault_median": group["kappa_fault"].median(),
            "delta_mean": delta.mean(), "delta_ci_low": np.quantile(boot, 0.025),
            "delta_ci_high": np.quantile(boot, 0.975), "delta_median": np.median(delta)})
    summary = pd.DataFrame(summary_rows)
    comp_rows = []
    for a, b in ROBUSTNESS_PAIRS:
        for fault in cfg.robustness.faults:
            da = nights[(nights.model == a) & (nights.fault == fault)].set_index("night")["delta"]
            db = nights[(nights.model == b) & (nights.fault == fault)].set_index("night")["delta"]
            if len(da) and len(db):
                comp_rows.append({"model_a": a, "model_b": b, "fault": fault,
                                  **paired_comparison(da.to_numpy(),
                                                      db.reindex(da.index).to_numpy())})
    comparisons = pd.DataFrame(comp_rows)
    if len(comparisons):
        comparisons["p_holm"] = holm(comparisons["p_value"].tolist())
    nights.to_csv(tables / "robustness_nights.csv", index=False)
    summary.to_csv(tables / "robustness.csv", index=False)
    comparisons.to_csv(tables / "robustness_comparisons.csv", index=False)
    return {"robustness": summary, "robustness_nights": nights,
            "robustness_comparisons": comparisons}


def _external_fold(cfg: RunConfig, name: str, C: float | None, nights: list[NightData],
                   train: np.ndarray, test: np.ndarray, threads: int) -> dict[int, np.ndarray]:
    with threadpool_limits(limits=threads):
        model = make_model(cfg, name, C).fit([nights[i] for i in train])
        return {int(i): model.predict_proba(nights[i]) for i in test}


def run_external(cfg: RunConfig, hmc: list[NightData], external: list[NightData],
                 selection: dict, tables: Path, n_jobs: int) -> dict[str, pd.DataFrame]:
    """Sleep-EDF: cross-validated within the dataset, and a model trained on all of HMC."""
    logger = get_logger()
    folds = fold_indices(external, cfg.external.n_splits, cfg.seed)
    workers, threads = _parallel_plan(n_jobs, len(folds))
    rows, night_rows = [], []
    for name in cfg.external.models:
        C = external_C(selection, name)
        with timed(f"External: {name} within Sleep-EDF ({len(folds)} folds)"):
            parts = Parallel(n_jobs=workers)(
                delayed(_external_fold)(cfg, name, C, external, train, test, threads)
                for train, test in folds)
        within = {i: p for part in parts for i, p in part.items()}
        with timed(f"External: {name} trained on HMC, tested on Sleep-EDF"):
            with threadpool_limits(limits=n_jobs):
                model = make_model(cfg, name, C).fit(hmc)
            transfer = {i: model.predict_proba(n) for i, n in enumerate(external)}
        for setting, probas in (("within", within), ("transfer", transfer)):
            cms = np.stack([confusion(n.y, probas[i].argmax(1)) for i, n in enumerate(external)])
            pooled = from_confusion(cms.sum(axis=0))
            ci = bootstrap_ci(cms, cfg.cv.n_bootstrap, stable_seed(cfg.seed, name, setting))
            row = {"model": name, "label": model_label(name), "setting": setting,
                   "n_nights": len(external), "n_subjects": len({n.subject for n in external}),
                   "n_epochs": int(cms.sum())}
            for metric in HEADLINE:
                row[metric] = pooled[metric]
                row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = ci[metric]
            rows.append(row)
            for n, cm in zip(external, cms, strict=True):
                night_rows.append({"model": name, "setting": setting, "night": n.night_id,
                                   "subject": n.subject, "age": n.meta.get("age"),
                                   "sex": n.meta.get("sex"),
                                   "kappa": from_confusion(cm)["kappa"]})
    summary = pd.DataFrame(rows)
    nights = pd.DataFrame(night_rows)
    age_rows = []
    for (name, setting), group in nights.groupby(["model", "setting"], sort=False):
        known = group.dropna(subset=["age", "kappa"])
        rho, p = (stats.spearmanr(known["age"], known["kappa"]) if len(known) >= 5
                  else (np.nan, np.nan))
        for lo, hi, label in AGE_GROUPS:
            sub = known[(known["age"] >= lo) & (known["age"] < hi)]
            age_rows.append({"model": name, "label": model_label(name), "setting": setting,
                             "age_group": label, "n_nights": len(sub),
                             "kappa_median": sub["kappa"].median() if len(sub) else np.nan,
                             "spearman_rho_age": float(rho), "spearman_p": float(p)})
    ages = pd.DataFrame(age_rows)
    if nights["age"].isna().all():
        logger.warning("No ages found for the external nights: the age analysis is empty")
    comparisons = external_comparisons(nights)
    summary.to_csv(tables / "external.csv", index=False)
    nights.to_csv(tables / "external_nights.csv", index=False)
    ages.to_csv(tables / "external_age.csv", index=False)
    comparisons.to_csv(tables / "external_comparisons.csv", index=False)
    return {"external": summary, "external_nights": nights, "external_age": ages,
            "external_comparisons": comparisons}


def external_comparisons(nights: pd.DataFrame) -> pd.DataFrame:
    """UBM vs band powers with the same read-out on Sleep-EDF, in both settings. Most people
    there have two nights, so each person's κ is averaged over their nights first and the
    Wilcoxon test pairs people, not nights (Holm-corrected over all rows)."""
    present = set(nights["model"])
    rows = []
    for setting in ("within", "transfer"):
        sub = nights[nights["setting"] == setting]
        for a, b in EXTERNAL_COMPARISONS:
            if a not in present or b not in present:
                continue
            ka = sub[sub["model"] == a].groupby("subject")["kappa"].mean()
            kb = sub[sub["model"] == b].groupby("subject")["kappa"].mean().reindex(ka.index)
            stats_ab = paired_comparison(ka.to_numpy(), kb.to_numpy())
            stats_ab["n_subjects"] = stats_ab.pop("n_nights")
            rows.append({"setting": setting, "model_a": a, "model_b": b,
                         "label_a": model_label(a), "label_b": model_label(b), **stats_ab})
    table = pd.DataFrame(rows)
    if len(table):
        table["p_holm"] = holm(table["p_value"].tolist())
    return table
