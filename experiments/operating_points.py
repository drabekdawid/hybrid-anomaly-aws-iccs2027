"""Pakiet B: punkty pracy i przedziały ufności z bootstrapu blokowego po źródłach (adresach).

Dla zapisanych wyników okien (flaws_main.py --save-scores) liczy:
- PR-AUC, recall przy FPR 1%, recall i precyzję przy budżecie 1 alertu na dobę,
- 95% przedziały ufności dla różnic AE+IF − X (średnia po zadaniach i ziarnach) z bootstrapu,
  w którym losowane ze zwracaniem są źródła (sourceIPAddress), wspólnie dla wszystkich zadań
  (okna jednego źródła i zadania na tym samym tle nie są niezależne).

Uruchomienie: .venv/Scripts/python experiments/operating_points.py [--tag main_scores|realistic] [--B 1000]
Wyjście: results/op_<tag>.csv, results/boot_<tag>.csv, results/op_<tag>.md
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iccs.flaws import PROC  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="main_scores")
ap.add_argument("--B", type=int, default=1000)
args = ap.parse_args()
C = PROC / "flaws_cache"
SD = ROOT / "results" / "scores" / args.tag
REF = "AE+IF"
FEATS = ["rarity_max", "rarity_mean"]

test_clean = pd.read_parquet(C / "test_clean.parquet")
days = (test_clean.win.max() - test_clean.win.min()).total_seconds() / 86400
ip_main = test_clean.loc[~test_clean.suspect, "sourceIPAddress"].to_numpy()
rx = re.compile(r"(.+?)_k(\d+)_s(\d+)$")


class Task:
    """Jeden plik testowy: etykiety, kody źródeł i posortowane wyniki każdego detektora."""

    def __init__(self, y, ip, scores):
        self.y = y.astype(float)
        self.ip = ip
        self.order = {m: np.argsort(-s, kind="stable") for m, s in scores.items()}
        self.edges = {}
        for m, s in scores.items():
            ss = s[self.order[m]]
            self.edges[m] = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]  # ostatni indeks każdej wartości

    def metrics(self, m, w):
        o, e = self.order[m], self.edges[m]
        yw, ww = self.y[o], w[o]
        tp = np.cumsum(yw * ww)[e]
        fp = np.cumsum((1 - yw) * ww)[e]
        P, N = tp[-1], fp[-1]
        rec = tp / P
        prec = tp / np.maximum(tp + fp, 1e-12)
        ap = np.sum(np.diff(np.r_[0, rec]) * prec)
        # punkty pracy z losowym rozstrzyganiem remisów (wartość oczekiwana = interpolacja w grupie remisu)
        fp0, tp0 = np.r_[0.0, fp], np.r_[0.0, tp]
        r_fpr = np.interp(0.01 * N, fp0, tp0) / P
        budget = days * np.sum(ww) / len(ww)  # 1 alert/dobę, w skali wag
        tpb = np.interp(budget, fp0 + tp0, tp0)
        return ap, r_fpr, tpb / P, tpb / budget


tasks, keys = [], []
for p in sorted(SD.glob("*.parquet")):
    scen, k, seed = rx.search(p.stem).groups()
    S = pd.read_parquet(p)
    if scen == "real-rules":
        F, ip = test_clean, test_clean.sourceIPAddress.to_numpy()
    elif args.tag == "realistic":
        F = pd.read_parquet(C / "realistic" / f"test_{scen}_k{k}_s{seed}.parquet")
        ip = F.sourceIPAddress.to_numpy()
    else:
        F, ip = pd.read_parquet(C / f"test_{scen}_k{k}_s{seed}.parquet"), ip_main
    assert len(F) == len(S) == len(ip), p.stem
    sc = {m: S[m].to_numpy(float) for m in S.columns if m != "y"}
    for f_ in FEATS:
        sc[f_] = F[f_].to_numpy(float)
    tasks.append(Task(S["y"].to_numpy(), ip, sc))
    keys.append((scen, int(k), int(seed)))

ips = pd.Index(np.unique(np.concatenate([t.ip for t in tasks]).astype(str)))
for t in tasks:
    t.code = ips.get_indexer(t.ip.astype(str))
# źródła losowane w bootstrapie: tylko adresy zewnętrzne; usługi AWS (połowa okien w jednym źródle
# ec2.amazonaws.com) są stałym tłem konta i zostają z wagą 1
from iccs.flaws_eval import is_ip  # noqa: E402
ext = is_ip(pd.Series(ips)).to_numpy()
ext_idx = np.flatnonzero(ext)

rows = []
for (scen, k, seed), t in zip(keys, tasks):
    w = np.ones(len(t.y))
    for m in t.order:
        ap_, rf, rb, pb = t.metrics(m, w)
        rows.append(dict(scenario=scen, k=k, seed=seed, model=m, pr_auc=ap_, recall_fpr1=rf, recall_1pd=rb, prec_1pd=pb))
op = pd.DataFrame(rows)
op.to_csv(ROOT / "results" / f"op_{args.tag}.csv", index=False)
inj = op[op.scenario != "real-rules"]
MET = ["pr_auc", "recall_fpr1", "recall_1pd", "prec_1pd"]
tab = inj.groupby("model")[MET].mean()
per_task = op.groupby(["scenario", "k", "model"])[["pr_auc", "recall_fpr1", "recall_1pd"]].mean().unstack()

# bootstrap blokowy: wspólne losowanie źródeł dla wszystkich zadań; statystyka = średnia różnica AE+IF − X
rng = np.random.default_rng(2027)
others = [m for m in tasks[0].order if m != REF]
inj_idx = [i for i, kk in enumerate(keys) if kk[0] != "real-rules"]
boot = {m: [] for m in others}
for b in range(args.B):
    cnt = np.ones(len(ips))
    cnt[ext_idx] = np.bincount(rng.integers(len(ext_idx), size=len(ext_idx)), minlength=len(ext_idx))
    acc = {m: [] for m in others}
    for i in inj_idx:
        t = tasks[i]
        w = cnt[t.code]
        if w[t.y == 1].sum() == 0:
            continue
        ref = t.metrics(REF, w)
        for m in others:
            if m in t.order:
                acc[m].append(np.subtract(ref, t.metrics(m, w)))
    for m in others:
        boot[m].append(np.mean(acc[m], axis=0))
brow = []
for m in others:
    B_ = np.array(boot[m])
    sub = inj[inj.set_index(["scenario", "k", "seed"]).index.isin(inj[inj.model == m].set_index(["scenario", "k", "seed"]).index)]
    point = sub[sub.model == REF][MET].mean() - sub[sub.model == m][MET].mean()  # te same zadania co w bootstrapie
    for j, met in enumerate(MET):
        lo, hi = np.percentile(B_[:, j], [2.5, 97.5])
        brow.append(dict(model=m, metric=met, diff=point[met], lo=lo, hi=hi, p_le0=np.mean(B_[:, j] <= 0)))
bt = pd.DataFrame(brow)
bt.to_csv(ROOT / "results" / f"boot_{args.tag}.csv", index=False)

with open(ROOT / "results" / f"op_{args.tag}.md", "w", encoding="utf-8") as f:
    f.write(f"# Punkty pracy i bootstrap blokowy ({args.tag})\n\n")
    f.write(f"Okres testowy {days:.0f} dni; budżet 1 alert/dobę = {days:.0f} okien; źródeł: {len(ips)}; B = {args.B}.\n\n")
    f.write("## Średnie po zadaniach ze wstrzyknięciami\n\n" + tab.round(3).to_markdown() + "\n\n")
    f.write(f"## Różnice {REF} − X, 95% CI (bootstrap po źródłach zewnętrznych)\n\n" + bt.round(3).to_markdown(index=False) + "\n\n")
    f.write("## Per zadanie\n\n" + per_task.round(3).to_markdown() + "\n")
print(tab.round(3).to_string())
print(bt.round(3).to_string())
