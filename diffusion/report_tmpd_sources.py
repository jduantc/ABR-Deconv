"""Figures and tables for results/tmpd_sources_v2 (output of diffusion.compare_tmpd_sources).

Metric: SNR in dB of the reconstructed ABR against its true ABR, averaged over test records. Predicting an all-zero ABR
scores exactly 0 dB, so a method has extracted something from the EEG only if its interval sits above 0.
Intervals: 95% bootstrap over test SUBJECTS (records that share a subject share one noise recording, so they are
not independent).

    python -m diffusion.report_tmpd_sources results/tmpd_sources_v2
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SOURCES = [("quiet", "Quiet EEG (before playback)"), ("active", "Active EEG (study's source)"),
           ("white", "Matched-RMS white noise")]
DURATIONS = [("5", "5 s recordings"), ("0.5", "0.5 s recordings")]
# Fixed categorical order from the validated palette. Direct labels carry identity (several slots are <3:1 contrast).
METHODS = [("ridge", "Ridge", "#257de0"), ("wiener", "Wiener (Gaussian prior)", "#f47230"),
           ("dps", "DPS", "#00b894"), ("tmpd", "TMPD full covariance", "#f2a600"),
           ("tmpd_diag", "TMPD diagonal", "#ee7fac")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
rng = np.random.default_rng(0)


def bootstrap(values, subject, draws=4000):
    """Mean over records and a 95% interval from resampling subjects."""
    values, subject = np.asarray(values), np.asarray(subject)
    ids = np.unique(subject)
    per = {i: values[subject == i] for i in ids}
    means = [np.concatenate([per[i] for i in rng.choice(ids, len(ids))]).mean() for _ in range(draws)]
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main(folder):
    folder = Path(folder)
    data = {}
    for s, _ in SOURCES:
        for d, _ in DURATIONS:
            f = folder / f"{s}_{d}s.json"
            if f.exists():
                data[(s, d)] = json.loads(f.read_text())
    rows = []
    for (s, d), res in data.items():
        subject = res["meta"]["test_subject_index"]
        zero_rmse = np.mean(res["methods"]["zero"]["rmse"])
        for m, label, _ in METHODS:
            snr = res["methods"][m]["snr_db"]
            mean, lo, hi = bootstrap(snr, subject)
            rmse = float(np.mean(res["methods"][m]["rmse"]))
            rows.append({"source": s, "duration_s": d, "method": m, "snr_db": mean, "ci_low": lo, "ci_high": hi,
                         "rmse_uv": rmse, "zero_rmse_uv": float(zero_rmse),
                         "tuned_strength": res["methods"][m].get("zeta", res["methods"][m].get("lam", ""))})
        # Paired difference TMPD - DPS in dB, resampling subjects.
        for a, b in [("tmpd", "dps"), ("tmpd_diag", "dps"), ("tmpd", "tmpd_diag")]:
            diff = np.array(res["methods"][a]["snr_db"]) - np.array(res["methods"][b]["snr_db"])
            mean, lo, hi = bootstrap(diff, subject)
            rows.append({"source": s, "duration_s": d, "method": f"{a} minus {b}", "snr_db": mean,
                         "ci_low": lo, "ci_high": hi})
    with (folder / "summary.csv").open("w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: ["source", "duration_s", "method", "snr_db", "ci_low", "ci_high", "rmse_uv", "zero_rmse_uv", "tuned_strength"].index(k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(len(DURATIONS), len(SOURCES), figsize=(13, 6.4), sharex=True, layout="constrained")
    lo_all = min(r["ci_low"] for r in rows if " minus " not in r["method"])
    hi_all = max(r["ci_high"] for r in rows if " minus " not in r["method"])
    pad = .1 * (hi_all - lo_all)
    for i, (d, dlabel) in enumerate(DURATIONS):
        for j, (s, slabel) in enumerate(SOURCES):
            ax = axes[i, j]
            sub = {r["method"]: r for r in rows if r["source"] == s and r["duration_s"] == d and " minus " not in r["method"]}
            ax.axvline(0, color=INK, lw=1.2)
            ax.grid(axis="x", color=GRID, lw=.8)
            ax.set_axisbelow(True)
            for k, (m, label, color) in enumerate(METHODS):
                if m not in sub:
                    continue
                r = sub[m]
                y = len(METHODS) - 1 - k
                ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=color, lw=2.2, solid_capstyle="round")
                ax.plot(r["snr_db"], y, "o", ms=9, color=color, mec="white", mew=2)
            ys = [len(METHODS) - 1 - k for k in range(len(METHODS))]
            ax.set_yticks(ys, [lab for _, lab, _ in METHODS] if j == 0 else [], fontsize=9, color=INK)
            ax.tick_params(axis="y", length=0)
            ax.set_xlim(lo_all - pad, hi_all + pad)
            ax.set_ylim(-.6, len(METHODS) - .4)
            if i == 0:
                ax.set_title(slabel, fontsize=11, loc="left")
            ax.text(.99, .97, dlabel, transform=ax.transAxes, ha="right", va="top", fontsize=9.5, color=MUTED)
            if i == len(DURATIONS) - 1:
                ax.set_xlabel("SNR of reconstructed ABR (dB)")
    fig.suptitle("Does any method beat predicting a flat ABR?  Right of the black line: yes", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(folder / f"snr_by_condition.{ext}", dpi=200)
    plt.close(fig)

    # Paired differences between samplers.
    pairs = [("tmpd minus dps", "TMPD full  minus  DPS", "#f2a600"),
             ("tmpd_diag minus dps", "TMPD diagonal  minus  DPS", "#ee7fac"),
             ("tmpd minus tmpd_diag", "TMPD full  minus  TMPD diagonal", "#257de0")]
    fig, axes = plt.subplots(1, len(pairs), figsize=(13, 3.8), sharex=True, layout="constrained")
    conds = [(s, d) for d, _ in DURATIONS for s, _ in SOURCES if (s, d) in data]
    names = {"quiet": "quiet", "active": "active", "white": "white"}
    allv = [r for r in rows if " minus " in r["method"]]
    lo, hi = min(r["ci_low"] for r in allv), max(r["ci_high"] for r in allv)
    for ax, (key, title, color) in zip(axes, pairs):
        ax.axvline(0, color=INK, lw=1.2)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.set_axisbelow(True)
        for y, (s, d) in enumerate(reversed(conds)):
            r = next(r for r in allv if r["source"] == s and r["duration_s"] == d and r["method"] == key)
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=color, lw=2.2, solid_capstyle="round")
            ax.plot(r["snr_db"], y, "o", ms=9, color=color, mec="white", mew=2)
        ax.set_yticks(range(len(conds)), [f"{names[s]}, {d} s" for s, d in reversed(conds)])
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.set_xlim(lo - .1 * (hi - lo), hi + .1 * (hi - lo))
        ax.set_xlabel("SNR difference (dB); >0 favours first")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(folder / f"sampler_differences.{ext}", dpi=200)
    plt.close(fig)

    # Plain table for the report (also the relief for the low-contrast palette slots).
    lines = ["| source | duration | method | SNR dB [95% CI] | RMSE µV (zero baseline) | tuned strength |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        if " minus " in r["method"]:
            continue
        lines.append(f"| {r['source']} | {r['duration_s']} s | {r['method']} | {r['snr_db']:.2f} [{r['ci_low']:.2f}, "
                     f"{r['ci_high']:.2f}] | {r['rmse_uv']:.5f} ({r['zero_rmse_uv']:.5f}) | {r['tuned_strength']} |")
    (folder / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
