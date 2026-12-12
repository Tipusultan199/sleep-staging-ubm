"""Static figures (PNG) for the README and the results report.

Style: the colour-blind-safe pair used across this portfolio (blue = Universal Brain Model,
orange = band-power features, grey = the YASA reference), thin marks, hairline axes and grid,
and titles that say what is shown. Every figure has a table twin in ``tables/``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sleep_ubm.constants import EPOCH_SEC, STAGES
from sleep_ubm.metrics import CLINICAL
from sleep_ubm.specs import MODEL_SPECS, model_family, model_label

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#8a8a8a"
FAMILY_COLOR = {"ubm": BLUE, "bp": ORANGE, "yasa": GREY}
SEQUENTIAL = LinearSegmentedColormap.from_list("white_blue", ["#ffffff", "#cfe2f8", BLUE,
                                                              "#0d3b73"])
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titlecolor": INK,
    "axes.labelcolor": INK_SECONDARY,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "text.color": INK,
}
# Conventional hypnogram order from top to bottom: wake, REM, N1, N2, N3.
HYPNO_LEVEL = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    return path


def _color(name: str) -> str:
    return FAMILY_COLOR.get(model_family(name), INK_SECONDARY)


def _main_models(bench: pd.DataFrame) -> pd.DataFrame:
    """Models without the no-HMM ablations: EEG-only first, then EEG + EOG + EMG, each by
    decreasing kappa (row 0 is drawn at the top)."""
    main = bench[~bench["model"].str.endswith("_nohmm")].copy()
    order = {"EEG": 0, "EEG + EOG + EMG": 1}
    main["_group"] = main["inputs"].map(order).fillna(2)
    main["_neg_kappa"] = -main["kappa"]
    return main.sort_values(["_group", "_neg_kappa"]).reset_index(drop=True)


def _family_legend(ax, names: pd.Series, **kwargs) -> None:
    handles = [Line2D([], [], color=c, marker="o", lw=1.5, label=lab) for c, lab in
               ((BLUE, "Universal Brain Model"), (ORANGE, "Band-power features"),
                (GREY, "YASA reference")) if (names.map(_color) == c).any()]
    ax.legend(handles=handles, fontsize=8, **kwargs)


def plot_benchmark(bench: pd.DataFrame, path: Path) -> Path:
    """Kappa with 95 % CI per model (left) and per-stage F1 (right), one row per model."""
    main = _main_models(bench)
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(10.5, 0.42 * len(main) + 1.9))
        ax, hx = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.25, 1]})
        y = np.arange(len(main))
        for i, row in main.iterrows():
            color = _color(row["model"])
            ax.hlines(i, row["kappa_ci_low"], row["kappa_ci_high"], color=color, lw=1.5)
            ax.plot(row["kappa"], i, "o", ms=5, color=color, mec="white", mew=0.8)
            ax.annotate(f"{row['kappa']:.2f}", (row["kappa_ci_high"], i), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.set_yticks(y, [f"{model_label(m)}  [{inp}]" for m, inp in
                          zip(main["model"], main["inputs"], strict=True)])
        ax.set_ylim(len(main) - 0.5, -0.5)  # row 0 at the top, like the heatmap
        ax.set_xlabel("Cohen's kappa (pooled held-out epochs, 95 % CI over nights)")
        lo = max(0.0, float(main["kappa_ci_low"].min()) - 0.05)
        ax.set_xlim(lo, min(1.0, float(main["kappa_ci_high"].max()) + 0.08))
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_title("Agreement with the technicians", loc="left")
        _family_legend(ax, main["model"], loc="upper left", bbox_to_anchor=(0.0, -0.16),
                       ncol=3)
        f1 = main[[f"f1_{s}" for s in STAGES]].to_numpy()
        hx.imshow(f1, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
        for (r, c), value in np.ndenumerate(f1):
            hx.text(c, r, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if value > 0.6 else INK)
        hx.set_xticks(range(len(STAGES)), STAGES)
        hx.set_yticks(y, [""] * len(y))
        hx.tick_params(length=0)
        for spine in hx.spines.values():
            spine.set_visible(False)
        hx.set_title("F1 score per sleep stage", loc="left")
        fig.tight_layout()
        return _save(fig, path)


def plot_confusions(confusions: dict[str, pd.DataFrame], path: Path) -> Path:
    """Row-normalised confusion matrices (percent of the technician's epochs of each stage)."""
    names = list(confusions)
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(3.4 * len(names), 3.4))
        axes = np.atleast_1d(fig.subplots(1, len(names)))
        for ax, name in zip(axes, names, strict=True):
            cm = confusions[name].to_numpy(dtype=float)
            pct = 100 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            ax.imshow(pct, cmap=SEQUENTIAL, vmin=0, vmax=100)
            for (r, c), value in np.ndenumerate(pct):
                ax.text(c, r, f"{value:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if value > 60 else INK)
            ax.set_xticks(range(len(STAGES)), STAGES)
            ax.set_yticks(range(len(STAGES)), STAGES)
            ax.set_xlabel("Model")
            ax.set_ylabel("Technician")
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(model_label(name), loc="left", fontsize=9)
        fig.suptitle("Where the stages are confused (% of each technician stage)", x=0.01,
                     ha="left", fontsize=10)
        fig.tight_layout()
        return _save(fig, path)


def plot_hypnogram(night_id: str, y_true: np.ndarray, y_pred: np.ndarray, name: str,
                   kappa: float, path: Path) -> Path:
    """Technician and model hypnograms of one night."""
    hours = np.arange(len(y_true) + 1) * EPOCH_SEC / 3600
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(10, 3.6))
        axes = fig.subplots(2, 1, sharex=True)
        for ax, labels, title, color in ((axes[0], y_true, "Technician", INK),
                                         (axes[1], y_pred, model_label(name), _color(name))):
            levels = np.array([HYPNO_LEVEL.get(int(v), np.nan) for v in labels], dtype=float)
            ax.stairs(levels, hours, baseline=None, color=color, lw=1.0)
            rem = np.where(np.asarray(labels) == 4, 3.0, np.nan)
            ax.stairs(rem, hours, baseline=None, color=color, lw=3.0)
            ax.set_yticks([4, 3, 2, 1, 0], ["W", "REM", "N1", "N2", "N3"])
            ax.set_ylim(-0.5, 4.5)
            ax.grid(axis="y")
            ax.set_axisbelow(True)
            ax.set_title(title, loc="left", fontsize=9)
        axes[1].set_xlabel("Hours after lights off")
        fig.suptitle(f"One held-out night ({night_id}, kappa {kappa:.2f}, the median night "
                     "for this model)", x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        return _save(fig, path)


def plot_bland_altman(clinical_nights: pd.DataFrame, name: str, path: Path,
                      measures: tuple[str, ...] = ("tst_min", "se_pct", "waso_min",
                                                   "n3_pct", "rem_pct", "rem_latency_min")
                      ) -> Path:
    """Model minus technician against their mean, per night, for clinical sleep measures."""
    sub = clinical_nights[clinical_nights["model"] == name]
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(11, 6))
        axes = fig.subplots(2, 3).ravel()
        for ax, key in zip(axes, measures, strict=True):
            m = sub[sub["measure"] == key].dropna(subset=["technician", "model_value"])
            t, p = m["technician"].to_numpy(), m["model_value"].to_numpy()
            if len(t) < 3:
                ax.set_visible(False)
                continue
            mean, diff = (t + p) / 2, p - t
            bias, sd = diff.mean(), diff.std(ddof=1)
            ax.scatter(mean, diff, s=12, color=_color(name), alpha=0.7, linewidths=0)
            ax.axhline(0, color=AXIS, lw=0.8)
            ax.axhline(bias, color=INK, lw=1.0)
            for limit in (bias - 1.96 * sd, bias + 1.96 * sd):
                ax.axhline(limit, color=INK_SECONDARY, lw=0.8, ls="--")
            ax.set_title(CLINICAL[key], loc="left", fontsize=9)
            ax.set_xlabel("Mean of technician and model")
            ax.set_ylabel("Model - technician")
            ax.grid(True)
            ax.set_axisbelow(True)
            ax.text(0.99, 0.97, f"bias {bias:+.1f}\n95 % limits {bias - 1.96 * sd:+.1f} to "
                    f"{bias + 1.96 * sd:+.1f}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.5, color=INK_SECONDARY,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5})
        fig.suptitle(f"Clinical sleep measures per night: {model_label(name)} vs technician "
                     "(solid = mean difference, dashed = 95 % limits of agreement)", x=0.01,
                     ha="left", fontsize=10)
        fig.tight_layout()
        return _save(fig, path)


def plot_label_efficiency(summary: pd.DataFrame, path: Path,
                          external: pd.DataFrame | None = None) -> Path:
    """Kappa vs labelled training nights: HMC, and Sleep-EDF beside it on the same scale."""
    panels = [("HMC", summary)]
    if external is not None and len(external):
        panels.append(("Sleep-EDF (not in pretraining)", external))
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(6.5 if len(panels) == 1 else 11, 4))
        axes = np.atleast_1d(fig.subplots(1, len(panels), sharey=True))
        for ax, (title, frame) in zip(axes, panels, strict=True):
            for name, group in frame.groupby("model", sort=False):
                group = group.sort_values("n_train")
                x, mean = group["n_train"].to_numpy(), group["kappa_mean"].to_numpy()
                sd = group["kappa_sd"].fillna(0).to_numpy()
                color = _color(name)
                ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
                ax.plot(x, mean, "-o", color=color, lw=2, ms=4, label=model_label(name))
            ax.set_xscale("log")
            ticks = sorted({int(round(v)) for v in frame["n_train"]})
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel("Labelled training nights (log scale)")
            ax.grid(True)
            ax.set_axisbelow(True)
            ax.legend(loc="lower right", fontsize=8)
            ax.set_title(title if len(panels) > 1 else
                         "Agreement vs. number of labelled nights (mean ± SD over folds and "
                         "draws)", loc="left", fontsize=9.5)
        axes[0].set_ylabel("Cohen's kappa on held-out nights")
        if len(panels) > 1:
            fig.suptitle("Agreement vs. number of labelled nights (mean ± SD over folds and "
                         "draws)", x=0.01, ha="left", fontsize=10, color=INK)
        fig.tight_layout()
        return _save(fig, path)


def plot_robustness(summary: pd.DataFrame, path: Path) -> Path:
    """Change in kappa under each simulated fault: one panel per fault, one row per model."""
    faults = list(dict.fromkeys(summary["fault"]))
    models = list(dict.fromkeys(summary["model"]))
    titles = {"flat": "Electrode disconnected", "noise": "Loose electrode (noise)",
              "drop": "Channel missing"}
    lo = min(0.0, float(summary["delta_ci_low"].min())) - 0.02
    hi = max(0.0, float(summary["delta_ci_high"].max())) + 0.02
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(3.3 * len(faults) + 2.6, 0.45 * len(models) + 1.9))
        axes = np.atleast_1d(fig.subplots(1, len(faults), sharey=True))
        for ax, fault in zip(axes, faults, strict=True):
            for i, name in enumerate(models):
                row = summary[(summary.fault == fault) & (summary.model == name)]
                if row.empty:
                    continue
                r = row.iloc[0]
                ax.hlines(i, r["delta_ci_low"], r["delta_ci_high"], color=_color(name), lw=1.5)
                ax.plot(r["delta_mean"], i, "o", ms=5, color=_color(name), mec="white",
                        mew=0.8)
            ax.axvline(0, color=AXIS, lw=0.8)
            ax.set_xlim(lo, hi)
            ax.grid(axis="x")
            ax.set_axisbelow(True)
            ax.set_title(titles.get(fault, fault), loc="left", fontsize=9)
            ax.set_xlabel("Change in kappa")
        axes[0].set_yticks(range(len(models)), [model_label(m) for m in models])
        axes[0].set_ylim(len(models) - 0.5, -0.5)
        fig.suptitle("One EEG channel fails all night: change in kappa vs the same night "
                     "intact (mean, 95 % CI; models trained on intact data)", x=0.01,
                     ha="left", fontsize=10)
        fig.tight_layout()
        return _save(fig, path)


def plot_external(summary: pd.DataFrame, nights: pd.DataFrame, path: Path) -> Path:
    """Kappa on Sleep-EDF (within-dataset CV vs trained on HMC) and per-night kappa by age."""
    settings = {"within": ("Trained and tested on Sleep-EDF (CV)", "o", -0.12),
                "transfer": ("Trained on HMC only", "D", 0.12)}
    models = list(dict.fromkeys(summary["model"]))
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(11, 0.6 * len(models) + 2.6))
        ax, bx = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.15, 1]})
        for i, name in enumerate(models):
            for setting, (_, marker, offset) in settings.items():
                row = summary[(summary.model == name) & (summary.setting == setting)]
                if row.empty:
                    continue
                r = row.iloc[0]
                ax.hlines(i + offset, r["kappa_ci_low"], r["kappa_ci_high"],
                          color=_color(name), lw=1.5)
                ax.plot(r["kappa"], i + offset, marker, ms=5, color=_color(name),
                        mec="white", mew=0.8)
        ax.set_yticks(range(len(models)), [model_label(m) for m in models])
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.set_xlabel("Cohen's kappa (95 % CI over nights)")
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.legend(handles=[Line2D([], [], color=INK_SECONDARY, marker=m, ls="none", label=lab)
                           for lab, m, _ in settings.values()], loc="upper left",
                  bbox_to_anchor=(0.0, -0.18), ncol=2, fontsize=8)
        ax.set_title("External validation on Sleep-EDF", loc="left")
        within = nights[nights.setting == "within"].dropna(subset=["age"])
        with_context = [m for m in dict.fromkeys(within["model"])
                        if m in MODEL_SPECS and MODEL_SPECS[m].context]
        if with_context:  # one model per colour: the context + HMM read-outs
            within = within[within["model"].isin(with_context)]
        for name, group in within.groupby("model", sort=False):
            bx.scatter(group["age"], group["kappa"], s=12, alpha=0.7, color=_color(name),
                       linewidths=0, label=model_label(name))
        bx.set_xlabel("Age (years)")
        bx.set_ylabel("Cohen's kappa per night")
        bx.grid(True)
        bx.set_axisbelow(True)
        bx.legend(loc="lower left", fontsize=8)
        bx.set_title("Per-night agreement by age (Sleep-EDF, CV)", loc="left")
        fig.tight_layout()
        return _save(fig, path)


def plot_calibration(curves: dict[str, list[dict]], names: list[str], path: Path) -> Path:
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(5, 4.4))
        ax = fig.subplots()
        ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8, ls="--")
        for name in names:
            points = curves.get(name, [])
            if not points:
                continue
            conf = [p["confidence"] for p in points]
            acc = [p["accuracy"] for p in points]
            ax.plot(conf, acc, "-o", ms=3.5, lw=1.5, color=_color(name), label=model_label(name))
        ax.set_xlabel("Model confidence (top stage probability)")
        ax.set_ylabel("Share of epochs scored correctly")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", fontsize=8)
        ax.set_title("Calibration on held-out nights (dashed = perfect)", loc="left",
                     fontsize=9.5)
        fig.tight_layout()
        return _save(fig, path)
