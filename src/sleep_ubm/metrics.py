"""Agreement with the technicians: epoch-level, per-night, clinical summary and calibration."""

from __future__ import annotations

import numpy as np
from scipy import stats

from sleep_ubm.constants import EPOCH_SEC, N_STAGES, STAGES

EPOCH_MIN = EPOCH_SEC / 60.0
HEADLINE = ("kappa", "balanced_accuracy", "accuracy", "macro_f1")
CLINICAL = {
    "tst_min": "Total sleep time (min)",
    "se_pct": "Sleep efficiency (%)",
    "sol_min": "Sleep onset latency (min)",
    "waso_min": "Wake after sleep onset (min)",
    "rem_latency_min": "REM latency (min)",
    "n1_pct": "N1 (% of sleep)",
    "n2_pct": "N2 (% of sleep)",
    "n3_pct": "N3 (% of sleep)",
    "rem_pct": "REM (% of sleep)",
}


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """5 x 5 counts, rows = technician, columns = model; unscored epochs are ignored."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ok = y_true >= 0
    cm = np.zeros((N_STAGES, N_STAGES), dtype=np.int64)
    np.add.at(cm, (y_true[ok].astype(int), y_pred[ok].astype(int)), 1)
    return cm


def from_confusion(cm: np.ndarray) -> dict[str, float]:
    """Accuracy, balanced accuracy, Cohen's kappa, macro F1 and per-stage F1 and recall."""
    cm = np.asarray(cm, dtype=np.float64)
    total = cm.sum()
    out: dict[str, float] = {}
    if total == 0:
        return {m: float("nan") for m in HEADLINE}
    rows, cols, diag = cm.sum(axis=1), cm.sum(axis=0), np.diag(cm)
    po = diag.sum() / total
    pe = (rows * cols).sum() / total ** 2
    out["accuracy"] = po
    out["kappa"] = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    present = rows > 0
    out["balanced_accuracy"] = float(np.mean(diag[present] / rows[present]))
    f1 = np.full(N_STAGES, np.nan)
    seen = (rows + cols) > 0
    f1[seen] = 2 * diag[seen] / (rows[seen] + cols[seen])
    out["macro_f1"] = float(np.nanmean(f1))
    for i, stage in enumerate(STAGES):
        out[f"f1_{stage}"] = float(f1[i])
        out[f"recall_{stage}"] = float(diag[i] / rows[i]) if rows[i] else float("nan")
    return out


def bootstrap_ci(night_cms: np.ndarray, n_boot: int, seed: int,
                 level: float = 0.95) -> dict[str, tuple[float, float]]:
    """Percentile CIs of the pooled metrics, resampling whole nights with replacement."""
    rng = np.random.default_rng(seed)
    night_cms = np.asarray(night_cms)
    n = len(night_cms)
    draws = {m: np.empty(n_boot) for m in HEADLINE}
    for b in range(n_boot):
        pooled = night_cms[rng.integers(0, n, n)].sum(axis=0)
        values = from_confusion(pooled)
        for m in HEADLINE:
            draws[m][b] = values[m]
    alpha = (1 - level) / 2
    return {m: (float(np.nanquantile(v, alpha)), float(np.nanquantile(v, 1 - alpha)))
            for m, v in draws.items()}


def paired_comparison(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Wilcoxon signed-rank test on paired per-night values (a - b)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    diff = a[ok] - b[ok]
    out = {"n_nights": int(ok.sum()), "median_diff": float(np.median(diff)) if len(diff) else
           float("nan"), "q25_diff": float(np.percentile(diff, 25)) if len(diff) else float("nan"),
           "q75_diff": float(np.percentile(diff, 75)) if len(diff) else float("nan"),
           "share_a_better": float(np.mean(diff > 0)) if len(diff) else float("nan")}
    if len(diff) < 2 or np.allclose(diff, 0):
        out["p_value"] = float("nan")
    else:
        out["p_value"] = float(stats.wilcoxon(diff).pvalue)
    return out


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (NaN entries are left out of the family)."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p), np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


def clinical_summary(hypnogram: np.ndarray) -> dict[str, float]:
    """Standard sleep measures of a hypnogram covering the time in bed (AASM definitions).

    Unscored epochs count as wake. WASO = time in bed - sleep onset latency - total sleep time.
    """
    h = np.where(np.asarray(hypnogram) < 0, 0, np.asarray(hypnogram))
    tib = len(h) * EPOCH_MIN
    sleep = h > 0
    tst = sleep.sum() * EPOCH_MIN
    out = {"tst_min": tst, "se_pct": 100 * tst / tib if tib else float("nan")}
    if sleep.any():
        onset = int(np.argmax(sleep))
        rem = np.flatnonzero(h == 4)
        out["sol_min"] = onset * EPOCH_MIN
        out["rem_latency_min"] = (rem[0] - onset) * EPOCH_MIN if len(rem) else float("nan")
    else:
        out["sol_min"] = tib
        out["rem_latency_min"] = float("nan")
    out["waso_min"] = tib - out["sol_min"] - tst
    for stage, key in ((1, "n1_pct"), (2, "n2_pct"), (3, "n3_pct"), (4, "rem_pct")):
        out[key] = 100 * float(np.mean(h[sleep] == stage)) if sleep.any() else float("nan")
    return {k: float(out[k]) for k in CLINICAL}


def icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    """Intraclass correlation, two-way random effects, absolute agreement, single rater."""
    data = np.column_stack([x, y]).astype(float)
    n, k = data.shape
    if n < 3:
        return float("nan")
    grand = data.mean()
    ss_rows = k * ((data.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((data.mean(axis=0) - grand) ** 2).sum()
    ss_err = ((data - grand) ** 2).sum() - ss_rows - ss_cols
    ms_rows, ms_cols = ss_rows / (n - 1), ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    denom = ms_rows + (k - 1) * ms_err + k * (ms_cols - ms_err) / n
    return float((ms_rows - ms_err) / denom) if denom > 0 else float("nan")


def agreement(true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Bland-Altman bias and 95 % limits of agreement, MAE, ICC(A,1) and Pearson r."""
    true, pred = np.asarray(true, dtype=float), np.asarray(pred, dtype=float)
    ok = np.isfinite(true) & np.isfinite(pred)
    true, pred = true[ok], pred[ok]
    diff = pred - true
    if len(diff) < 3:
        return {"n_nights": len(diff), **dict.fromkeys(
            ("mean_true", "mean_pred", "bias", "loa_low", "loa_high", "mae", "icc", "r"),
            float("nan"))}
    bias, sd = diff.mean(), diff.std(ddof=1)
    r = float(np.corrcoef(true, pred)[0, 1]) if true.std() > 0 and pred.std() > 0 else np.nan
    return {"n_nights": len(diff), "mean_true": float(true.mean()),
            "mean_pred": float(pred.mean()), "bias": float(bias),
            "loa_low": float(bias - 1.96 * sd), "loa_high": float(bias + 1.96 * sd),
            "mae": float(np.abs(diff).mean()), "icc": icc_a1(true, pred), "r": float(r)}


def calibration(proba: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> dict[str, object]:
    """Expected calibration error (top label), multi-class Brier score and the binned curve."""
    proba, y_true = np.asarray(proba, dtype=float), np.asarray(y_true)
    ok = y_true >= 0
    proba, y_true = proba[ok], y_true[ok].astype(int)
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    curve, ece = [], 0.0
    for b in range(n_bins):
        mask = which == b
        if mask.any():
            gap = abs(correct[mask].mean() - conf[mask].mean())
            ece += gap * mask.sum() / len(conf)
            curve.append({"confidence": float(conf[mask].mean()),
                          "accuracy": float(correct[mask].mean()), "count": int(mask.sum())})
    onehot = np.eye(N_STAGES)[y_true]
    brier = float(((proba - onehot) ** 2).sum(axis=1).mean())
    return {"ece": float(ece), "brier": brier, "curve": curve}
