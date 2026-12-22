"""Wykresy (PDF wektorowy) i tabele LaTeX do artykułu, wprost z results/*.csv.

Uruchomienie: .venv/Scripts/python experiments/paper_assets.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, P = ROOT / "results", ROOT / "paper"
W = 4.8  # szerokość kolumny LNCS w calach (122 mm)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "0.4",
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": "0.9", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "pdf.fonttype": 42})
# kolor + kształt + styl linii: czytelne również w druku czarno-białym
STY = {"AE+IF": dict(color="#2a78d6", marker="o", ls="-"),
       "AE": dict(color="#eb6834", marker="s", ls="--"),
       "IF": dict(color="#1baf7a", marker="^", ls="-."),
       "rarity_max": dict(color="black", marker="x", ls=":")}
LAB = {"rarity_max": "single feature (rarity max)"}
MODELS = ["IF", "LOF", "OC-SVM", "AE", "AE->IF", "IF[X+AEerr]", "AE+IF"]
TEX = {"AE->IF": r"AE$\to$IF", "IF[X+AEerr]": r"IF[$x$,$e$]"}
SCEN = ["discovery", "persistence", "evasion", "hijack"]

main = pd.read_csv(R / "flaws_main.csv")
main["model"] = main.model.replace("AE+IF[ecdf,w=0.5]", "AE+IF")
triv = pd.read_csv(R / "flaws_trivial.csv")
t = pd.concat([main, triv]).groupby(["scenario", "k", "model"]).pr_auc.mean().unstack()


(P / "figs").mkdir(parents=True, exist_ok=True)
(R / "figs").mkdir(parents=True, exist_ok=True)
(P / "tables").mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(P / "figs" / f"{name}.pdf")
    fig.savefig(R / "figs" / f"paper_{name}.png", dpi=200)
    plt.close(fig)


# --- rys. 1: PR-AUC wg scenariusza i natężenia ---
fig, axes = plt.subplots(1, 4, figsize=(W, 1.95), sharey=True, layout="constrained")
for ax, s in zip(axes, SCEN):
    for m, st in STY.items():
        ax.plot(range(3), t.loc[s, m], label=LAB.get(m, m), lw=1.4, ms=4.5, **st)
    ax.set_xticks(range(3), ["2", "5", "15"])
    ax.set_xlim(-0.2, 2.2)
    ax.set_ylim(0, 0.65)
    ax.set_title(s.capitalize(), fontsize=8)
    ax.set_xlabel("events $k$")
axes[0].set_ylabel("PR-AUC")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False,
           handlelength=2.6, columnspacing=1.2)
save(fig, "scenarios")

# --- rys. 2: waga fuzji (a) i skażenie danych uczących (b), 12 zadań ze wstrzyknięciami ---
fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.0), sharey=True, layout="constrained")
g = main[main.scenario != "real-rules"].copy()
ws = [0.0, 0.25, 0.5, 0.75, 1.0]
gm = g.groupby("model").pr_auc.mean()
gm["AE+IF[ecdf,w=0.5]"] = gm["AE+IF"]
for mode, lab, st in [("ecdf", "ECDF mean", dict(color="#2a78d6", marker="o", ls="-")),
                      ("z", "z-score mean", dict(color="#eb6834", marker="s", ls="--"))]:
    a.plot(ws, [gm[f"AE+IF[{mode},w={w}]"] for w in ws], label=lab, lw=1.4, ms=4.5, **st)
a.set_xticks(ws)
a.set_xlabel("autoencoder weight $w$")
a.set_ylabel("mean PR-AUC")
a.set_ylim(0, 0.4)
a.set_title("(a) Fusion rule", fontsize=8)
a.legend(frameon=False, loc="lower center")
sets = ["clean", "contam0.01", "contam0.05"]
rob = [pd.read_csv(R / f"flaws_robust_{c}.csv") for c in sets]
rob = [d[d.scenario != "real-rules"].groupby("model").pr_auc.mean() for d in rob]
for m, lab, st in [("AE+IF", "no trimming", dict(color="#2a78d6", marker="o", ls="-")),
                   ("Trim@base=AE+IF;q=0.05;it=1", "trimmed, $q=0.05$", dict(color="#eb6834", marker="s", ls="--")),
                   ("Trim@base=AE+IF;q=0.1;it=1", "trimmed, $q=0.10$", dict(color="#1baf7a", marker="^", ls="-."))]:
    b.plot(range(3), [r[m] for r in rob], label=lab, lw=1.4, ms=4.5, **st)
b.set_xticks(range(3), ["0%", "1%", "5%"])
b.set_xlabel("contaminated training windows")
b.set_title("(b) Contamination of AE+IF", fontsize=8)
b.legend(frameon=False, loc="upper right")
save(fig, "ablation")

# --- tabela główna ---
cols = MODELS + ["rarity_max", "n_regions"]
head = [TEX.get(c, c) for c in MODELS] + [r"$r_{\max}$", r"$n_{\mathrm{reg}}$"]
L = [r"\begin{tabular}{@{}ll" + "r" * 7 + "@{\\hspace{1em}}rr@{}}", r"\hline",
     r"Scenario & $k$ & " + " & ".join(head) + r"\\", r"\hline"]


def row(label, k, s):
    best = s[MODELS].round(3).max()
    cells = [(rf"\textbf{{{s[c]:.3f}}}" if c in MODELS and round(s[c], 3) == best else f"{s[c]:.3f}") for c in cols]
    return f"{label} & {k} & " + " & ".join(c.replace("0.", ".", 1) for c in cells) + r"\\"


for s in SCEN:
    lab = s.capitalize()
    for i, k in enumerate([2, 5, 15]):
        L.append(row(lab if i == 0 else "", k, t.loc[(s, k)]))
    L.append(r"\hline")
L.append(row("Rule-labelled", "--", t.loc[("real-rules", 0)]))
inj = t.drop(["real-rules"])
L += [r"\hline", row(r"Mean, 12 inj.\ tasks", "", inj.mean()), r"\hline", r"\end{tabular}"]
(P / "tables" / "flaws_main.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))

# --- NAB ---
nab = pd.read_csv(R / "nab_main.csv")
n = nab[(nab.w == 48) & nab.model.isin(MODELS)].groupby(["series", "model"])[["vus_ref", "fc1"]].mean()
rk = {m: n[m].unstack()[MODELS].rank(axis=1, ascending=False).mean() for m in ["vus_ref", "fc1"]}
mu = {m: n[m].unstack()[MODELS].mean() for m in ["vus_ref", "fc1"]}
cost = main[main.model.isin(MODELS)].groupby("model")[["fit_s", "infer_us"]].mean()
L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\hline",
     r"& \multicolumn{2}{c}{VUS-PR} & \multicolumn{2}{c}{$F_{c1}$} & \multicolumn{2}{c}{Cost on audit data}\\",
     r"Detector & mean & rank & mean & rank & fit [s] & score [\textmu s/window]\\", r"\hline"]
for m in MODELS:
    c = []
    for met in ["vus_ref", "fc1"]:
        f1 = f"{mu[met][m]:.3f}"
        f2 = f"{rk[met][m]:.2f}"
        c += [rf"\textbf{{{f1}}}" if m == mu[met].idxmax() else f1, rf"\textbf{{{f2}}}" if m == rk[met].idxmin() else f2]
    L.append(f"{TEX.get(m, m)} & " + " & ".join(c) + f" & {cost.fit_s[m]:.1f} & {cost.infer_us[m]:.1f}" + r"\\")
L += [r"\hline", r"\end{tabular}"]
(P / "tables" / "nab_cost.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))

import numpy as np  # noqa: E402

# --- punkty pracy (pakiet B): stały protokół i ataki rozłożone w czasie ---
opm = pd.read_csv(R / "op_main_scores.csv")
opr = pd.read_csv(R / "op_realistic.csv")
fa = opm[opm.scenario != "real-rules"].groupby("model")[["recall_fpr1", "recall_1pd", "prec_1pd"]].mean()
ra = opr[opr.scenario != "real-rules"].groupby("model")[["pr_auc", "recall_fpr1", "recall_1pd"]].mean()
rows_ = MODELS + ["rarity_max", "rarity_mean"]
L = [r"\begin{tabular}{@{}lrrrcrrr@{}}", r"\hline",
     r"& \multicolumn{3}{c}{Fixed $k$, 12 tasks} && \multicolumn{3}{c}{Spread-out, 5 tasks}\\",
     r"\cline{2-4}\cline{6-8}",
     r"Detector & R@1\% & R@1/d & P@1/d && PR-AUC & R@1\% & R@1/d\\", r"\hline"]
for m in rows_:
    if m == "rarity_max":
        L.append(r"\hline\multicolumn{8}{@{}l}{\emph{Single features}}\\")
    c1 = [fa.loc[m, x] for x in ["recall_fpr1", "recall_1pd", "prec_1pd"]]
    c2 = [ra.loc[m, x] for x in ["pr_auc", "recall_fpr1", "recall_1pd"]]
    f = lambda v, col, tab: (rf"\textbf{{{v:.3f}}}" if np.isclose(v, tab.drop(["rarity_max", "rarity_mean"])[col].max()) else f"{v:.3f}").replace("0.", ".", 1)
    cells = [f(v, x, fa) for v, x in zip(c1, ["recall_fpr1", "recall_1pd", "prec_1pd"])] + [""] + \
            [f(v, x, ra) for v, x in zip(c2, ["pr_auc", "recall_fpr1", "recall_1pd"])]
    name = {"rarity_max": r"max.\ rarity $r_{\max}$", "rarity_mean": "mean rarity"}.get(m, TEX.get(m, m))
    L.append(name + " & " + " & ".join(cells) + r"\\")
L += [r"\hline", r"\end{tabular}"]
(P / "tables" / "oppoints.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
