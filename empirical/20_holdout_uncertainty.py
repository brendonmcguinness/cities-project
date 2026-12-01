"""How sure are we about the held-out comparison? (uses output/holdout*.json)

Bootstrap over disasters: all counties of a disaster are resampled together, 10,000 times. This gives intervals for
each method's median error and for its median difference from the pooled model. Also Wilcoxon signed-rank tests
on the paired county errors. The sensitivity runs (prior sd 0.05 or 0.2; ACS threshold 3% or 5%; ACS capacity)
are summarised if they exist.

Writes output/holdout_uncertainty.json.
"""

import json
import numpy as np
from scipy.stats import wilcoxon
from common import OUT

rng = np.random.default_rng(20261118)
M = ("H", "A", "K", "none")


def boot(rows, B=10000):
    g = sorted(set(r["g"] for r in rows))
    by = {k: [r for r in rows if r["g"] == k] for k in g}
    E = {m: np.array([r["rmse"][m] for r in rows]) for m in M}
    out = dict(n_counties=len(rows), n_disasters=len(g))
    draws = {m: [] for m in M}
    diff = {m: [] for m in M[1:]}
    for _ in range(B):
        s = [r for k in rng.choice(g, len(g)) for r in by[k]]
        e = {m: np.array([r["rmse"][m] for r in s]) for m in M}
        for m in M:
            draws[m].append(np.median(e[m]))
        for m in M[1:]:
            diff[m].append(np.median(e[m] - e["H"]))
    for m in M:
        out[m] = dict(median=float(np.median(E[m])), ci95=[float(v) for v in np.percentile(draws[m], [2.5, 97.5])])
    for m in M[1:]:
        d = np.array(diff[m])
        w = wilcoxon(E[m], E["H"])
        out["diff_" + m] = dict(
            median_paired=float(np.median(E[m] - E["H"])),
            ci95=[float(v) for v in np.percentile(d, [2.5, 97.5])],
            p_pooled_better=float(np.mean(np.array(draws["H"]) < np.array(draws[m]))),
            wins=int(np.sum(E["H"] < E[m])),
            wilcoxon_p=float(w.pvalue),
        )
    return out


res = {"main": boot(json.load(open(OUT / "holdout.json"))["rows"])}
big = [r for r in json.load(open(OUT / "holdout.json"))["rows"] if r["loss"] >= 0.10]
res["loss_ge_10pct"] = boot(big)
for tag in ("_tau005", "_tau02", "_loss3", "_loss5", "_acscap"):
    f = OUT / f"holdout{tag}.json"
    if f.exists():
        d = json.load(open(f))
        res[tag[1:]] = dict(
            summary=d["summary"], n_events=d["n_events"], mu=d["all"]["H"]["mu"], boot=boot(d["rows"], B=2000)
        )
for k, v in res.items():
    b = v if "H" in v else v["boot"]
    print(
        f"{k:14s} n={b['n_counties']:2d}/{b['n_disasters']:2d}  H {100*b['H']['median']:.1f} [{100*b['H']['ci95'][0]:.1f},{100*b['H']['ci95'][1]:.1f}]"
        f"  K-H {100*b['diff_K']['median_paired']:.1f} [{100*b['diff_K']['ci95'][0]:.1f},{100*b['diff_K']['ci95'][1]:.1f}] p_better {b['diff_K']['p_pooled_better']:.2f} wilcox {b['diff_K']['wilcoxon_p']:.3f}"
        f"  A-H {100*b['diff_A']['median_paired']:.1f} [{100*b['diff_A']['ci95'][0]:.1f},{100*b['diff_A']['ci95'][1]:.1f}] wilcox {b['diff_A']['wilcoxon_p']:.3f}"
        f"  none-H {100*b['diff_none']['median_paired']:.1f} wilcox {b['diff_none']['wilcoxon_p']:.3f}"
    )
def fixed_vs_capacity(rows, B=10000):
    """Gain of the phi* = 1 model over capacity tracking, with its own bootstrap so the numbers above stay the same."""
    g = sorted(set(r["g"] for r in rows))
    by = {k: [r for r in rows if r["g"] == k] for k in g}
    gain = np.array([r["rmse"]["K"] - r["rmse"]["A"] for r in rows])
    rng_a = np.random.default_rng(20261118)
    draws = []
    for _ in range(B):
        s = [r for k in rng_a.choice(g, len(g)) for r in by[k]]
        draws.append(np.median([r["rmse"]["K"] - r["rmse"]["A"] for r in s]))
    return dict(
        median_paired=float(np.median(gain)),
        ci95=[float(v) for v in np.percentile(draws, [2.5, 97.5])],
        wins=int(np.sum(gain > 0)),
        wilcoxon_p=float(wilcoxon(gain).pvalue),
    )


res["main"]["A_vs_K"] = fixed_vs_capacity(json.load(open(OUT / "holdout.json"))["rows"])
a_k = res["main"]["A_vs_K"]
print(
    f"phi*=1 vs capacity tracking: {100*a_k['median_paired']:.1f} [{100*a_k['ci95'][0]:.1f},{100*a_k['ci95'][1]:.1f}]"
    f"  wins {a_k['wins']}  wilcox {a_k['wilcoxon_p']:.3f}"
)

json.dump(res, open(OUT / "holdout_uncertainty.json", "w"), indent=1)
