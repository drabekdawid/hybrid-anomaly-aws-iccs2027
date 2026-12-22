"""Sprawdza, czy liczby podane w paper/main.tex zgadzają się z wynikami w results/*.csv.

Każda pozycja: (opis, wartość w tekście, wartość policzona). Tolerancja = zaokrąglenie z tekstu.
Uruchomienie: .venv/Scripts/python experiments/verify_paper_numbers.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iccs.stats import friedman_nemenyi, wilcoxon_holm  # noqa: E402

R = ROOT / "results"
M = ["IF", "LOF", "OC-SVM", "AE", "AE->IF", "AE+IF", "IF[X+AEerr]"]
checks = []


def chk(desc, text, val, tol=None):
    tol = tol if tol is not None else 0.5 * 10 ** -len(str(text).split(".")[-1]) + 1e-9
    checks.append((desc, text, val, abs(float(text) - float(val)) <= tol))


a = pd.read_csv(R / "flaws_main.csv")
a["model"] = a.model.replace("AE+IF[ecdf,w=0.5]", "AE+IF")
t = a[a.model.isin(M)].groupby(["scenario", "k", "model"]).pr_auc.mean().unstack()[M]
inj = t.drop("real-rules")
chk("AE+IF najlepszy w 12 wstrzyknięciach", 12, int((inj.idxmax(axis=1) == "AE+IF").sum()), 0)
for m, v in [("AE+IF", .238), ("IF[X+AEerr]", .181), ("AE", .155), ("OC-SVM", .146), ("IF", .139), ("AE->IF", .091)]:
    chk(f"średnia wstrz. {m}", v, inj[m].mean())
chk("hijack < 0.15 (max)", 1, int(inj.loc["hijack"].max().max() < 0.15), 0)
for m, v in [("IF", .779), ("AE", .357), ("AE+IF", .717)]:
    chk(f"reguły {m}", v, t.loc[("real-rules", 0), m])
c, p, r, cd = friedman_nemenyi(t)
chk("Friedman chi2", 56.4, c); chk("Friedman p<1e-9", 1, int(p < 1e-9), 0); chk("CD", 2.50, cd)
for m, v in [("AE+IF", 1.15), ("IF[X+AEerr]", 2.69), ("IF", 3.69), ("AE", 3.69), ("OC-SVM", 4.46), ("AE->IF", 5.54), ("LOF", 6.77)]:
    chk(f"ranga {m}", v, r[m])
w = wilcoxon_holm(t, "AE+IF")
chk("Wilcoxon max p_holm < 0.01", 1, int(w.p_holm.max() < 0.01), 0)
chk("Nemenyi: wszyscy poza IF[x,e] odróżnieni", 1,
    int(all((r[m] - r["AE+IF"] > cd) == (m != "IF[X+AEerr]") for m in M if m != "AE+IF")), 0)

b = pd.read_csv(R / "flaws_trivial.csv")
tb = b.groupby(["scenario", "k", "model"]).pr_auc.mean().unstack()
ib = tb.drop("real-rules")
chk("rarity_max średnia", .220, ib.rarity_max.mean())
d = inj["AE+IF"] - ib.rarity_max
chk("rarity wygrywa", 7, int((d < 0).sum()), 0); chk("rarity przegrywa", 5, int((d > 0).sum()), 0)
wt = wilcoxon_holm(pd.concat([inj[["AE+IF"]], ib[["rarity_max"]]], axis=1), "AE+IF")
chk("rarity p", .85, wt.p.iloc[0], 0.005)
chk("evasion k15 AE+IF", .581, inj.loc[("evasion", 15), "AE+IF"]); chk("evasion k15 rarity", .334, ib.loc[("evasion", 15), "rarity_max"])
chk("rarity reguły", .206, tb.loc[("real-rules", 0), "rarity_max"])
chk("n_services discovery k15", .558, ib.loc[("discovery", 15), "n_services"])
chk("AE+IF discovery k15", .297, inj.loc[("discovery", 15), "AE+IF"])
best = ib.groupby(level=0).mean().idxmax(axis=1)
chk("najlepsza cecha: discovery=n_services, hijack=n_regions, ev/per=rarity", 1,
    int(best.to_dict() == {"discovery": "n_services", "evasion": "rarity_max", "hijack": "n_regions", "persistence": "rarity_max"}), 0)
orc = np.array([ib.loc[(s, k), best[s]] for s, k in ib.index])
chk("wyrocznia średnia", .258, orc.mean()); chk("AE+IF lepszy od wyroczni", 4, int((inj["AE+IF"].values > orc).sum()), 0)

g = a[a.scenario != "real-rules"].groupby("model").pr_auc.mean()
for k, v in [("AE+IF", .238), ("AE+IF[z,w=0.5]", .162), ("AE+IF[max,w=0.5]", .156), ("AE+IF[ecdf,w=0.75]", .254),
             ("AE+IF[ecdf,w=0.0]", .139), ("AE+IF[ecdf,w=1.0]", .155)]:
    chk(f"fuzja {k}", v, g[k])
chk("wewnętrzne wagi > oba", 1, int(min(g["AE+IF[ecdf,w=0.25]"], g["AE+IF"], g["AE+IF[ecdf,w=0.75]"]) > max(g["AE+IF[ecdf,w=0.0]"], g["AE+IF[ecdf,w=1.0]"])), 0)
z = pd.read_csv(R / "flaws_zdim.csv"); gz = z[z.scenario != "real-rules"].groupby("model").pr_auc.mean()
for k, v in [("AE+IF@z=2", .189), ("AE+IF@z=4", .192), ("AE+IF@z=16", .149), ("AE+IF@z=32", .127)]:
    chk(f"zdim {k}", v, gz[k])
cost = a[a.model.isin(M)].groupby("model")[["fit_s", "infer_us"]].mean()
chk("fit AE+IF ~13 s", 13, cost.fit_s["AE+IF"], 0.5); chk("infer AE+IF", 4.7, cost.infer_us["AE+IF"])
chk("OC-SVM µs", 68, cost.infer_us["OC-SVM"], 0.5); chk("LOF µs", 82, cost.infer_us["LOF"], 0.5)
chk("krotność min", 15, cost.infer_us["OC-SVM"] / cost.infer_us["AE+IF"], 0.5)
chk("krotność max", 17, cost.infer_us["LOF"] / cost.infer_us["AE+IF"], 0.6)

rob = {c: pd.read_csv(R / f"flaws_robust_{c}.csv") for c in ["clean", "contam0.01", "contam0.05"]}
ri = {c: d[d.scenario != "real-rules"].groupby("model").pr_auc.mean() for c, d in rob.items()}
T5, T10 = "Trim@base=AE+IF;q=0.05;it=1", "Trim@base=AE+IF;q=0.1;it=1"
for c, vals in [("clean", (.238, .139, .201, .132)), ("contam0.01", (.135, .131, .185, None)), ("contam0.05", (.088, .075, .114, .195))]:
    for m, v in zip(["AE+IF", "IF", T5, T10], vals):
        if v is not None:
            chk(f"skażenie {c} {m}", v, ri[c][m])
chk("spadek 1% w %", 43, 100 * (1 - ri["contam0.01"]["AE+IF"] / ri["clean"]["AE+IF"]), 0.5)
sc = {c: d[d.scenario.isin(["evasion", "persistence"])].groupby("model").pr_auc.mean()["AE+IF"] for c, d in rob.items()}
for c, v in zip(sc, [.341, .166, .094]):
    chk(f"typy ze skażenia {c}", v, sc[c])
for c, wins in [("contam0.01", 12), ("contam0.05", 13)]:
    q = rob[c].groupby(["scenario", "k", "model"]).pr_auc.mean().unstack()
    wr = wilcoxon_holm(q, T5).set_index("model").loc["AE+IF"]
    chk(f"trim wygrane {c}", wins, wr.wins, 0); chk(f"trim p_holm<=0.008 {c}", 1, int(wr.p_holm <= 0.008), 0)
qc = rob["clean"].groupby(["scenario", "k", "model"]).pr_auc.mean().unstack()
chk("trim na czystym nieistotny", 1, int(wilcoxon_holm(qc, T5).set_index("model").loc["AE+IF"].p_holm > 0.05), 0)
chk("q=0.10 najgorszy na czystym", 1, int(ri["clean"].idxmin() == T10), 0)
chk("q=0.10 najlepszy przy 5%", 1, int(ri["contam0.05"].idxmax() == T10), 0)
for m, vals in [("Trim@base=AE+IF;q=0.02;it=1", (.181, .155, .094)), ("Trim@base=AE+IF;q=0.05;it=2", (.189, .183, .114)),
                ("Trim@base=IF;q=0.05;it=1", (.185, .198, .168))]:
    for c, v in zip(["clean", "contam0.01", "contam0.05"], vals):
        chk(f"skażenie {c} {m}", v, ri[c][m])
ev = pd.read_parquet(ROOT / "data" / "processed" / "flaws_events.parquet")
chk("zdarzenia", 1939207, len(ev), 0); chk("błędy %", 78, 100 * ev.errorCode.notna().mean(), 0.5)
chk("RunInstances z jednego IP %", 67, 100 * ev[ev.eventName == "RunInstances"].sourceIPAddress.value_counts().iloc[0] / len(ev), 0.5)
sc_ = pd.read_csv(R / "flaws_scaling.csv"); sm = sc_[sc_.scenario != "real-rules"].groupby("model").pr_auc.mean()
for k, val in [("LOF", .037), ("LOF@scale=std", .037), ("LOF@scale=robust", .037), ("OC-SVM", .146), ("OC-SVM@scale=std", .112), ("OC-SVM@scale=robust", .149)]:
    chk(f"skalowanie {k}", val, sm[k])
trd = pd.read_parquet(ROOT / "data" / "processed" / "flaws_cache" / "train.parquet"); chk("duplikaty okien %", 91, 100 * trd.drop(columns=["sourceIPAddress", "win"]).duplicated().mean(), 0.5)
chk("okna testowe ~29500", 29500, len(pd.read_parquet(ROOT / "data" / "processed" / "flaws_cache" / "test_clean.parquet")), 100)
rr = {c: d[d.scenario == "real-rules"].groupby("model").pr_auc.mean() for c, d in rob.items()}
chk("reguły 5% AE+IF", .718, rr["contam0.05"]["AE+IF"]); chk("reguły 5% trim", .747, rr["contam0.05"][T5])

n = pd.read_csv(R / "nab_main.csv")
m48 = n[(n.w == 48) & n.model.isin(M)]
for met, ranks, means in [("vus_ref", {"OC-SVM": 2.44, "AE": 2.88, "AE+IF": 3.31}, {"OC-SVM": .312, "AE": .311, "AE+IF": .298}),
                          ("fc1", {"AE+IF": 2.94}, {"AE": .845, "AE+IF": .851})]:
    tt = m48.groupby(["series", "model"])[met].mean().unstack()[M]
    c, p, r, cd = friedman_nemenyi(tt)
    for k, v in ranks.items():
        chk(f"NAB {met} ranga {k}", v, r[k])
    for k, v in means.items():
        chk(f"NAB {met} średnia {k}", v, tt[k].mean())
    wn = wilcoxon_holm(tt, "AE+IF").set_index("model")
    if met == "vus_ref":
        chk("NAB VUS Friedman chi2", 25.6, c); chk("NAB VUS p<1e-3", 1, int(p < 1e-3), 0)
        chk("NAB VUS OC-SVM p_holm", .35, wn.p_holm["OC-SVM"]); chk("NAB VUS AE p_holm", .35, wn.p_holm["AE"])
        chk("ranga OC-SVM najlepsza", 1, int(r.idxmin() == "OC-SVM"), 0)
    else:
        chk("Fc1 ranga najlepsza AE+IF", 1, int(r.idxmin() == "AE+IF"), 0)
        for k in ["IF", "AE->IF", "IF[X+AEerr]"]:
            chk(f"Fc1 p_holm {k}", .034, wn.p_holm[k])
        for k in ["AE", "OC-SVM", "LOF"]:
            chk(f"Fc1 nieistotne {k}", 1, int(wn.p_holm[k] > 0.05), 0)
aw = n[n.model == "AE+IF"].groupby("w")[["vus_ref", "fc1"]].mean()
for wv, v1, v2 in [(12, .220, .731), (24, .251, .815), (48, .298, .851), (96, .305, .731)]:
    chk(f"okno {wv} VUS", v1, aw.vus_ref[wv]); chk(f"okno {wv} Fc1", v2, aw.fc1[wv])
chk("Spearman ours vs ref", .92, spearmanr(m48.vus_pr, m48.vus_ref).statistic)

C = ROOT / "data" / "processed" / "flaws_cache"
te = pd.read_parquet(C / "test_clean.parquet"); tr = pd.read_parquet(C / "train.parquet")
chk("okna testowe", 29528, len(te), 0); chk("okna uczące", 28709, len(tr), 0); chk("okna z reguł", 590, int(te.suspect.sum()), 0)
chk("udział okien usług AWS %", 64, 100 * (~te.sourceIPAddress.str.match(r"^(\d{1,3}\.){3}\d{1,3}$|^[0-9a-fA-F:]+:[0-9a-fA-F:]*$")).mean(), 0.5)
F = pd.read_parquet(C / "test_evasion_k5_s0.parquet"); chk("base rate", .010, F.y.mean())

# --- pakiet B: punkty pracy, bootstrap, ataki rozłożone w czasie ---
def opmean(tag):
    o = pd.read_csv(R / f"op_{tag}.csv"); return o[o.scenario != "real-rules"].groupby("model").mean(numeric_only=True)
om, orl = opmean("main_scores"), opmean("realistic")
bm = pd.read_csv(R / "boot_main_scores.csv").set_index(["model", "metric"]); br = pd.read_csv(R / "boot_realistic.csv").set_index(["model", "metric"])
for m, v_ in [("AE+IF", 36), ("IF[X+AEerr]", 24), ("rarity_mean", 23), ("OC-SVM", 20), ("rarity_max", 18)]:
    chk(f"R@1% {m} [%]", v_, 100 * om.recall_fpr1[m], 0.5)
chk("rarity_mean najlepsza cecha przy 1% (z dwóch)", 1, int(om.recall_fpr1["rarity_mean"] > om.recall_fpr1["rarity_max"]), 0)
chk("R@1/d AE+IF ~ połowa", .5, om.recall_1pd["AE+IF"], 0.01); chk("P@1/d AE+IF", .23, om.prec_1pd["AE+IF"])
chk("wszystkie CI (stały protokół) > 0", 1, int((bm.lo > 0).all()), 0)
for m, lo, hi in [("IF[X+AEerr]", .051, .065), ("rarity_max", .009, .033)]:
    chk(f"CI PR-AUC {m} lo", lo, bm.loc[(m, "pr_auc"), "lo"]); chk(f"CI PR-AUC {m} hi", hi, bm.loc[(m, "pr_auc"), "hi"])
ms = pd.read_csv(R / "flaws_main_scores.csv"); f_ = lambda d: d[d.scenario != "real-rules"].groupby("model").pr_auc.mean()
dm = f_(a[a.model.isin(M)]); chk("powtórka różni się o <= 0.002", 0.002, (f_(ms) - dm.reindex(f_(ms).index)).abs().max(), 0.0005)
ev5 = pd.read_parquet(C / "test_evasion_k5_s0.parquet"); mx = ev5.rarity_max.max()
chk("legalne okna z max rzadkością", 599, int(((ev5.rarity_max == mx) & ~ev5.y).sum()), 0)
chk("ich udział %", 2.1, 100 * ((ev5.rarity_max == mx) & ~ev5.y).sum() / (~ev5.y).sum())
chk("dni testu", 645, (te.win.max() - te.win.min()).days, 0)
chk("fałszywe alerty/dobę przy 1%", .44, 0.01 * (~ev5.y).sum() / 645)
for m in ["AE+IF", "IF[X+AEerr]", "rarity_max", "rarity_mean", "OC-SVM", "IF"]:
    pass
chk("spread PR-AUC AE+IF", .294, orl.pr_auc["AE+IF"]); chk("spread PR-AUC rarity_max", .307, orl.pr_auc["rarity_max"])
chk("spread CI rarity_max lo", -.023, br.loc[("rarity_max", "pr_auc"), "lo"]); chk("spread CI rarity_max hi", .001, br.loc[("rarity_max", "pr_auc"), "hi"])
chk("spread R@1% AE+IF", .310, orl.recall_fpr1["AE+IF"]); chk("spread R@1% rarity_max", .175, orl.recall_fpr1["rarity_max"])
chk("spread R@1% rarity_mean", .333, orl.recall_fpr1["rarity_mean"]); chk("spread R@1/d rarity_mean", .376, orl.recall_1pd["rarity_mean"])
chk("spread R@1/d AE+IF", .386, orl.recall_1pd["AE+IF"])
chk("spread rarity_mean nieistotne", 1, int(all(br.loc[("rarity_mean", x), "lo"] <= 0 <= br.loc[("rarity_mean", x), "hi"] for x in ["pr_auc", "recall_fpr1", "recall_1pd"])), 0)
opr = pd.read_csv(R / "op_realistic.csv"); ps = opr[opr.scenario != "real-rules"].groupby(["scenario", "model"]).pr_auc.mean().unstack()
learned = [x for x in ps.columns if x not in ("rarity_max", "rarity_mean")]
chk("spread AE+IF najlepszy uczony w 5 scen.", 5, int((ps[learned].idxmax(axis=1) == "AE+IF").sum()), 0)
chk("chain AE+IF", .325, ps.loc["chain", "AE+IF"]); chk("chain IF[x,e]", .275, ps.loc["chain", "IF[X+AEerr]"])
rb = [pd.read_parquet(f).y.mean() for f in (C / "realistic").glob("*.parquet")]; chk("spread base rate", .019, np.mean(rb))

_src = (ROOT / "experiments" / "operating_points.py").read_text(encoding="utf-8")
_ns = {"np": np, "days": 645.0}; exec(_src[_src.index("class Task"):_src.index("tasks, keys = []")], _ns)
_best = {"discovery": "n_services", "hijack": "n_regions", "evasion": "rarity_max", "persistence": "rarity_max"}
_o = []
for sc_ in _best:
    for k_ in [2, 5, 15]:
        for s_ in range(10):
            S_ = pd.read_parquet(R / "scores" / "main_scores" / f"{sc_}_k{k_}_s{s_}.parquet")
            F_ = pd.read_parquet(C / f"test_{sc_}_k{k_}_s{s_}.parquet")
            T_ = _ns["Task"](S_.y.to_numpy(), None, {"o": F_[_best[sc_]].to_numpy(float), "h": S_["AE+IF"].to_numpy(float)})
            _o.append((sc_, k_, T_.metrics("o", np.ones(len(S_)))[1], T_.metrics("h", np.ones(len(S_)))[1]))
_o = pd.DataFrame(_o, columns=["s", "k", "o", "h"]).groupby(["s", "k"]).mean()
chk("wyrocznia R@1%", .299, _o.o.mean()); chk("discovery k15 n_services R@1%", .939, _o.loc[("discovery", 15), "o"])
chk("discovery k15 AE+IF R@1%", .517, _o.loc[("discovery", 15), "h"]); chk("AE+IF R@1% 3 miejsca", .359, om.recall_fpr1["AE+IF"])

bad = [c for c in checks if not c[3]]
for d, tx, v, ok in checks:
    print(("OK  " if ok else "BŁĄD"), f"{d}: tekst {tx}, wynik {float(v):.4f}")
print(f"\n{len(checks) - len(bad)}/{len(checks)} zgodnych")
sys.exit(1 if bad else 0)
