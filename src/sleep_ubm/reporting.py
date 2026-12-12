"""Figures, markdown tables, ``RESULTS.md`` and the results block of ``README.md``."""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from sleep_ubm import plotting
from sleep_ubm.constants import STAGES
from sleep_ubm.evaluation import load_predictions
from sleep_ubm.metrics import CLINICAL
from sleep_ubm.specs import EXTERNAL_COMPARISONS, MODEL_SPECS, YASA, model_label
from sleep_ubm.utils import get_logger, read_json

if TYPE_CHECKING:
    from sleep_ubm.pipeline import Context

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
FAULT_TITLES = {"flat": "Electrode disconnected (flat)", "noise": "Loose electrode (noise)",
                "drop": "Channel missing"}
SETTING_NAMES = {"within": "Sleep-EDF CV", "transfer": "HMC-trained"}


def _f(x: float, digits: int = 2) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def _p(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


def markdown(frame: pd.DataFrame) -> str:
    """A GitHub markdown table (no external dependency)."""
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _read(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 1 else None


def headline_table(bench: pd.DataFrame) -> pd.DataFrame:
    main = plotting._main_models(bench)  # the figure's order, top to bottom
    return pd.DataFrame({
        "Model": main["model"].map(model_label),
        "Inputs": main["inputs"],
        "Cohen's κ [95% CI]": [f"{_f(r.kappa)} [{_f(r.kappa_ci_low)}–{_f(r.kappa_ci_high)}]"
                               for r in main.itertuples()],
        "Balanced accuracy": [f"{100 * r.balanced_accuracy:.1f}%" for r in main.itertuples()],
        "Accuracy": [f"{100 * r.accuracy:.1f}%" for r in main.itertuples()],
        "Macro F1": main["macro_f1"].map(_f),
        "κ per night, median [IQR]": [
            f"{_f(r.kappa_night_median)} [{_f(r.kappa_night_q25)}–{_f(r.kappa_night_q75)}]"
            for r in main.itertuples()],
    })


def efficiency_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Training nights (rows) by model (columns): κ mean ± SD."""
    wide = summary.assign(cell=[f"{_f(m)} ± {_f(s)}" for m, s in
                                zip(summary.kappa_mean, summary.kappa_sd.fillna(0), strict=True)])
    table = wide.pivot(index="size", columns="model", values="cell")
    order = sorted(table.index, key=lambda s: float("inf") if s == "all" else float(s))
    models = list(dict.fromkeys(summary["model"]))  # bp before ubm, as in the config
    table = table.loc[order, models].rename(columns=model_label).reset_index()
    return table.rename(columns={"size": "Training nights"}).fillna("–")


def external_table(external: pd.DataFrame) -> pd.DataFrame:
    """One row per model: κ and balanced accuracy within Sleep-EDF and trained on HMC."""
    models = list(dict.fromkeys(external["model"]))
    columns: dict[str, list[str]] = {"Model": [model_label(m) for m in models]}
    for setting, title in SETTING_NAMES.items():
        kappas, balanced = [], []
        for m in models:
            row = external[(external["model"] == m) & (external["setting"] == setting)]
            if row.empty:
                kappas.append("–")
                balanced.append("–")
                continue
            r = row.iloc[0]
            kappas.append(f"{_f(r.kappa)} [{_f(r.kappa_ci_low)}–{_f(r.kappa_ci_high)}]")
            balanced.append(f"{100 * r.balanced_accuracy:.1f}%")
        columns[f"{title}: κ [95% CI]"] = kappas
        columns[f"{title}: balanced accuracy"] = balanced
    return pd.DataFrame(columns)


def best_of(bench: pd.DataFrame, family: str) -> str | None:
    sub = bench[(bench["family"] == family) & ~bench["model"].str.endswith("_nohmm")]
    return None if sub.empty else str(sub.sort_values("kappa").iloc[-1]["model"])


def write_report(ctx: Context, readme: Path | None = None) -> Path:
    cfg, tables, figures = ctx.cfg, ctx.tables, ctx.figures
    logger = get_logger()
    bench = _read(tables / "benchmark.csv")
    if bench is None:
        raise RuntimeError("No benchmark results yet: run the benchmark stage first.")
    record = read_json(ctx.run_dir / "benchmark.json")
    sections: list[str] = []
    best_ubm, best_bp = best_of(bench, "ubm"), best_of(bench, "bp")
    trained = bench[bench["family"].isin(["ubm", "bp"]) & ~bench["model"].str.endswith("_nohmm")]
    best = str(trained.sort_values("kappa").iloc[-1]["model"])
    focus = best_ubm or best  # the model the study is about, for the per-night figures
    figure_names = []

    plotting.plot_benchmark(bench, figures / "benchmark.png")
    figure_names.append("benchmark.png")
    n_folds = len(record["folds"])
    ubm_note = (f"Universal Brain Model **{cfg.ubm.model}** (frozen; {cfg.ubm.windows_per_epoch} "
                f"x {cfg.ubm.window_sec:g}-s windows per epoch)" if cfg.ubm.backend !=
                "stub" else "a stand-in encoder (synthetic smoke test, not the real model)")
    sections.append(
        f"Held-out evaluation on **{record['n_nights']} HMC nights** "
        f"({record['n_epochs']:,} technician-scored 30-s epochs between lights off and lights "
        f"on), {n_folds}-fold cross-validation over participants. Embeddings: {ubm_note}.\n\n"
        "## Agreement with the technicians\n\n" + markdown(headline_table(bench))
        + "\n\nκ is pooled over all held-out epochs; the 95 % CI resamples whole nights. "
          "Models trained with class-balanced weights; *context* = the two epochs before and "
          "after; *HMM* = sequence smoothing.\n\n![Benchmark](figures/benchmark.png)")

    f1 = plotting._main_models(bench)
    f1_table = pd.DataFrame({"Model": f1["model"].map(model_label), "Inputs": f1["inputs"],
                             **{s: f1[f"f1_{s}"].map(_f) for s in STAGES}})
    sections.append("## F1 per sleep stage\n\n" + markdown(f1_table))

    ablation = bench[bench["model"].str.endswith("_nohmm")]
    if len(ablation):
        rows = []
        for r in ablation.itertuples():
            full = bench[bench["model"] == r.model[:-6]].iloc[0]
            bal_without = f"{100 * r.balanced_accuracy:.1f}%"
            bal_with = f"{100 * full['balanced_accuracy']:.1f}%"
            rows.append({"Model": model_label(r.model[:-6]), "Inputs": r.inputs,
                         "κ without HMM": _f(r.kappa),
                         "κ with HMM": _f(full["kappa"]),
                         "Balanced accuracy without / with": f"{bal_without} / {bal_with}",
                         "N1 recall without / with": f"{_f(r.recall_N1)} / "
                                                     f"{_f(full['recall_N1'])}"})
        sections.append("### What the HMM smoothing changes\n\n" + markdown(pd.DataFrame(rows))
                        + "\n\nThe HMM restores the natural stage frequencies, so it trades "
                          "some recall on rare stages (N1) for agreement on the common ones.")

    replication = _read(tables / "replication.csv")
    if replication is not None and len(replication):
        rep = plotting._main_models(replication)
        n_test, n_train = int(rep["n_test_nights"].iloc[0]), int(rep["n_train_nights"].iloc[0])
        table = pd.DataFrame({
            "Model": rep["model"].map(model_label), "Inputs": rep["inputs"],
            "Balanced accuracy [95% CI]": [
                f"{100 * r.balanced_accuracy:.1f}% [{100 * r.balanced_accuracy_ci_low:.1f}–"
                f"{100 * r.balanced_accuracy_ci_high:.1f}]" for r in rep.itertuples()],
            "Cohen's κ [95% CI]": [f"{_f(r.kappa)} [{_f(r.kappa_ci_low)}–{_f(r.kappa_ci_high)}]"
                                   for r in rep.itertuples()],
            "Macro F1": rep["macro_f1"].map(_f)})
        sections.append(
            "## The published comparison, on the same nights\n\nThe Universal Brain Model's "
            "authors report 79 % balanced accuracy over 31 HMC nights, against 69 % for band "
            "powers with the same read-out. NeuralBench splits HMC by participant (20 % test, "
            "20 % validation, random state 33), which gives exactly 31 test nights on the full "
            f"database. Here every model is trained on the other {n_train} nights available (C "
            f"chosen on the validation nights) and tested on the {n_test} test nights available."
            "\n\n" + markdown(table))

    comps = _read(tables / "comparisons.csv")
    if comps is not None and len(comps):
        table = pd.DataFrame({
            "Comparison (A vs B)": [f"{model_label(r.model_a)} vs {model_label(r.model_b)}"
                                    for r in comps.itertuples()],
            "Median Δκ per night [IQR]": [f"{r.median_diff:+.3f} [{r.q25_diff:+.3f} to "
                                          f"{r.q75_diff:+.3f}]" for r in comps.itertuples()],
            "Nights where A is better": [f"{100 * r.share_a_better:.0f}%"
                                         for r in comps.itertuples()],
            "p (Wilcoxon)": comps["p_value"].map(_p), "p (Holm)": comps["p_holm"].map(_p)})
        sections.append("## Paired comparisons (per-night κ)\n\n" + markdown(table))

    confusions = {}
    for name in [best_ubm, best_bp, YASA if YASA in set(bench["model"]) else None]:
        path = tables / "confusion" / f"{name}.csv"
        if name and path.exists():
            confusions[name] = pd.read_csv(path, index_col=0)
    if confusions:
        plotting.plot_confusions(confusions, figures / "confusion.png")
        figure_names.append("confusion.png")
        sections.append("## Confusion between stages\n\n![Confusion](figures/confusion.png)")

    per_night = _read(tables / "per_night.csv")
    pred_path = ctx.raw / "predictions" / f"{focus}.npz"
    if per_night is not None and pred_path.exists():
        sub = per_night[per_night["model"] == focus].dropna(subset=["kappa"])
        median_row = sub.iloc[(sub["kappa"] - sub["kappa"].median()).abs().argsort().iloc[0]]
        y, proba = load_predictions(pred_path)[str(median_row["night"])]
        plotting.plot_hypnogram(str(median_row["night"]), y, proba.argmax(axis=1), focus,
                                float(median_row["kappa"]), figures / "hypnogram.png")
        figure_names.append("hypnogram.png")
        sections.append("## One night, technician vs model\n\n![Hypnogram](figures/hypnogram.png)")

    clinical = _read(tables / "clinical_agreement.csv")
    clinical_nights = _read(tables / "clinical_nights.csv")
    if clinical is not None and clinical_nights is not None:
        rows = []
        shown = [n for n in dict.fromkeys([best_ubm, best_bp, YASA])
                 if n and n in set(clinical["model"])]
        for name in shown:
            for r in clinical[clinical["model"] == name].itertuples():
                rows.append({"Model": model_label(name), "Measure": CLINICAL[r.measure],
                             "Technician mean": _f(r.mean_true, 1),
                             "Model mean": _f(r.mean_pred, 1),
                             "Bias [95% limits]": f"{_f(r.bias, 1)} [{_f(r.loa_low, 1)} to "
                                                  f"{_f(r.loa_high, 1)}]",
                             "MAE": _f(r.mae, 1), "ICC(A,1)": _f(r.icc)})
        plotting.plot_bland_altman(clinical_nights, focus, figures / "clinical.png")
        figure_names.append("clinical.png")
        sections.append(
            "## Clinical sleep measures\n\nPer night, from the "
            "technician's and the model's hypnograms over the time in bed (AASM definitions; "
            "WASO = time in bed − sleep latency − total sleep time).\n\n"
            + markdown(pd.DataFrame(rows)) + f"\n\nBland-Altman plots for "
              f"{model_label(focus)}:\n\n![Bland-Altman](figures/clinical.png)")

    calib = _read(tables / "calibration.csv")
    curves_path = ctx.raw / "calibration_curves.json"
    if calib is not None and curves_path.exists():
        names = [n for n in (best_ubm, best_bp, YASA) if n in set(calib["model"])]
        plotting.plot_calibration(read_json(curves_path), names, figures / "calibration.png")
        figure_names.append("calibration.png")
        table = calib[calib["model"].isin(names)]
        sections.append("## Calibration\n\n" + markdown(pd.DataFrame({
            "Model": table["model"].map(model_label), "ECE": table["ece"].map(_f),
            "Brier score": table["brier"].map(_f)}))
            + "\n\n![Calibration](figures/calibration.png)")

    efficiency = _read(tables / "label_efficiency.csv")
    ext_efficiency = _read(tables / "external_label_efficiency.csv")
    if efficiency is not None and len(efficiency):
        plotting.plot_label_efficiency(efficiency, figures / "label_efficiency.png",
                                       ext_efficiency)
        figure_names.append("label_efficiency.png")
        text = ("## How many labelled nights are needed\n\nκ on the held-out fold (mean ± SD "
                "over folds and random draws of training nights). HMC:\n\n"
                + markdown(efficiency_table(efficiency)))
        if ext_efficiency is not None and len(ext_efficiency):
            text += ("\n\nSleep-EDF, which is not in the model's pretraining configuration "
                     "(cross-validated over people within Sleep-EDF):\n\n"
                     + markdown(efficiency_table(ext_efficiency)))
        sections.append(text + "\n\n![Label efficiency](figures/label_efficiency.png)")

    robust = _read(tables / "robustness.csv")
    if robust is not None and len(robust):
        plotting.plot_robustness(robust, figures / "robustness.png")
        figure_names.append("robustness.png")
        table = pd.DataFrame({
            "Fault": robust["fault"].map(FAULT_TITLES), "Model": robust["model"].map(model_label),
            "Nights": robust["n_nights"],
            "κ clean → fault (median)": [f"{_f(r.kappa_clean_median)} → {_f(r.kappa_fault_median)}"
                                         for r in robust.itertuples()],
            "Δκ mean [95% CI]": [f"{r.delta_mean:+.3f} [{r.delta_ci_low:+.3f} to "
                                 f"{r.delta_ci_high:+.3f}]" for r in robust.itertuples()]})
        text = ("## When an EEG electrode fails\n\nOne EEG channel per night (chosen at random, "
                "the same for every model) is disconnected (flat), loose (broadband noise at 3x "
                "its amplitude) or missing for the whole night. Fold models trained on clean "
                "nights are applied unchanged; for the band-power models a missing channel is "
                "replaced by the mean of the other EEG channels.\n\n" + markdown(table))
        rcomp = _read(tables / "robustness_comparisons.csv")
        if rcomp is not None and len(rcomp):
            text += "\n\n" + markdown(pd.DataFrame({
                "Fault": rcomp["fault"].map(FAULT_TITLES),
                "Δκ, UBM minus band powers": [f"{model_label(r.model_a)} vs "
                                              f"{model_label(r.model_b)}: {r.median_diff:+.3f}"
                                              for r in rcomp.itertuples()],
                "p (Holm)": rcomp["p_holm"].map(_p)}))
        sections.append(text + "\n\n![Robustness](figures/robustness.png)")

    external = _read(tables / "external.csv")
    ext_nights = _read(tables / "external_nights.csv")
    if external is not None and ext_nights is not None and len(external):
        plotting.plot_external(external, ext_nights, figures / "external.png")
        figure_names.append("external.png")
        first = external.iloc[0]
        k = min(cfg.external.n_splits, int(first.n_subjects))
        text = (f"## External validation: Sleep-EDF\n\n{int(first.n_nights)} nights from "
                f"{int(first.n_subjects)} people (EEG Fpz-Cz and Pz-Oz only, a different "
                "montage, hospital and decade; R&K stages 3 and 4 merged into N3). Sleep-EDF is "
                "not in the model's pretraining configuration. *Sleep-EDF CV*: trained and "
                f"tested within Sleep-EDF ({k}-fold cross-validation over people); "
                "*HMC-trained*: fitted on all HMC nights and applied unchanged.\n\n"
                + markdown(external_table(external)))
        ecomp = _read(tables / "external_comparisons.csv")
        if ecomp is not None and len(ecomp):
            text += ("\n\nUBM vs band powers with the same read-out, paired by participant "
                     "(κ averaged over each person's nights; Wilcoxon, Holm-corrected):\n\n"
                     + markdown(pd.DataFrame({
                         "Comparison (A vs B)": [f"{model_label(r.model_a)} vs "
                                                 f"{model_label(r.model_b)}"
                                                 for r in ecomp.itertuples()],
                         "Setting": ecomp["setting"].map(SETTING_NAMES),
                         "Median Δκ per participant [IQR]": [
                             f"{r.median_diff:+.3f} [{r.q25_diff:+.3f} to {r.q75_diff:+.3f}]"
                             for r in ecomp.itertuples()],
                         "Participants where A is better": [f"{100 * r.share_a_better:.0f}%"
                                                            for r in ecomp.itertuples()],
                         "p (Holm)": ecomp["p_holm"].map(_p)})))
        ages = _read(tables / "external_age.csv")
        if ages is not None and len(ages):
            within = ages[ages["setting"] == "within"]
            with_context = [m for m in dict.fromkeys(within["model"])
                            if m in MODEL_SPECS and MODEL_SPECS[m].context]
            if with_context:  # the best read-outs; the age trend is the same for the others
                within = within[within["model"].isin(with_context)]
            wide = within.pivot(index="age_group", columns="model", values="kappa_median")
            counts = within.groupby("age_group")["n_nights"].first()
            order = [g for g in ("< 40", "40-59", "60-79", ">= 80") if g in wide.index]
            wide = wide.loc[order]
            age_table = pd.DataFrame({"Age": order, "Nights": [int(counts[g]) for g in order],
                                      **{model_label(m): wide[m].map(_f) for m in wide.columns}})
            rho = within.drop_duplicates("model")
            text += ("\n\nMedian κ per night by age (cross-validated within Sleep-EDF):\n\n"
                     + markdown(age_table) + "\n\nSpearman correlation of κ with age: "
                     + "; ".join(f"{model_label(r.model)} ρ = {_f(r.spearman_rho_age)} "
                                 f"(p {_p(r.spearman_p)})" for r in rho.itertuples()) + ".")
        sections.append(text + "\n\n![External](figures/external.png)")

    excluded = _read(tables / "excluded_nights.csv")
    sections.append("## Data\n\n" + (
        f"{len(excluded)} night(s) were left out (`tables/excluded_nights.csv`)."
        if excluded is not None and len(excluded) else "No night was left out.")
        + " All tables are in `tables/`; per-epoch predictions and fitted models in `raw/` "
          "(not committed).")

    when = dt.date.today().isoformat()
    body = (f"# Results: {cfg.name}\n\n_Generated by `sleep-ubm report` on {when}._\n\n"
            + "\n\n".join(sections) + "\n")
    out = ctx.run_dir / "RESULTS.md"
    out.write_text(body, encoding="utf-8")
    logger.info("Report written: %s (%d figures)", out, len(figure_names))
    if readme is not None:
        update_readme(readme, ctx, bench, record)
    return out


def replication_sentence(tables: Path) -> str:
    """One sentence on the authors' test nights for the README ("" without those results)."""
    rep = _read(tables / "replication.csv")
    if rep is None or not {"ubm_lr", "bp_lr"} <= set(rep["model"]):
        return ""
    ba = dict(zip(rep["model"], rep["balanced_accuracy"], strict=True))
    top = rep.sort_values("balanced_accuracy").iloc[-1]
    return (f"\n\nOn the authors' {int(rep['n_test_nights'].iloc[0])} test nights (published: "
            f"79 % for the UBM, 69 % for band powers), balanced accuracy is "
            f"{100 * ba['ubm_lr']:.1f} % for the UBM linear probe and {100 * ba['bp_lr']:.1f} % "
            f"for band powers with the same read-out; the best model here, "
            f"{model_label(str(top['model']))}, reaches {100 * top['balanced_accuracy']:.1f} %.")


def external_sentence(tables: Path) -> str:
    """Sleep-EDF in two sentences for the README ("" without those results)."""
    ext = _read(tables / "external.csv")
    if ext is None or not len(ext):
        return ""
    kappa = {(r.model, r.setting): r.kappa for r in ext.itertuples()}

    def readout(name: str) -> str:
        return "with context + HMM" if MODEL_SPECS[name].context else "with a linear read-out"

    within, transfer = [], ""
    for ubm, bp in EXTERNAL_COMPARISONS:
        if (ubm, "within") in kappa and (bp, "within") in kappa:
            within.append(f"{_f(kappa[(ubm, 'within')])} for the UBM and "
                          f"{_f(kappa[(bp, 'within')])} for band powers {readout(ubm)}")
        if (ubm, "transfer") in kappa and (bp, "transfer") in kappa:
            transfer = (f" Trained on HMC and applied unchanged ({readout(ubm)}), κ is "
                        f"{_f(kappa[(ubm, 'transfer')])} for the UBM and "
                        f"{_f(kappa[(bp, 'transfer')])} for band powers.")
    if not within:
        return ""
    return ("\n\nOn Sleep-EDF, which is not in the model's pretraining configuration, Cohen's κ "
            "cross-validated over its participants is " + "; ".join(within) + "." + transfer)


def update_readme(readme: Path, ctx: Context, bench: pd.DataFrame, record: dict) -> None:
    """Replace the block between the RESULTS markers of README.md with the headline results."""
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        get_logger().warning("%s has no RESULTS markers; not updated", readme)
        return
    rel = ctx.run_dir.as_posix()
    block = (f"{START}\n_Run `{ctx.cfg.name}`: {record['n_nights']} held-out HMC nights, "
             f"{record['n_epochs']:,} scored epochs. Full report: [{rel}/RESULTS.md]"
             f"({rel}/RESULTS.md)._\n\n" + markdown(headline_table(bench))
             + replication_sentence(ctx.tables) + external_sentence(ctx.tables)
             + f"\n\n![Benchmark]({rel}/figures/benchmark.png)\n{END}")
    text = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block, text,
                  flags=re.DOTALL)
    readme.write_text(text, encoding="utf-8")
    get_logger().info("Updated the results block of %s", readme)
