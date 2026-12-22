"""Analiza wyników: testy Friedmana/Nemenyi, Wilcoxon-Holm, wykresy CD, tabele ablacji.

Wejście: results/nab_main.csv, results/flaws_main.csv, (opcjonalnie) flaws_zdim.csv, flaws_contam*.csv
Wyjście: results/analysis.md, results/figs/*.png
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iccs.stats import friedman_nemenyi, wilcoxon_holm, cd_diagram  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results"
FIG = R / "figs"
FIG.mkdir(exist_ok=True)
MAIN = ["IF", "LOF", "OC-SVM", "AE", "AE->IF", "AE+IF", "IF[X+AEerr]"]
out = []


def md(df, digits=3):
    return df.round(digits).to_markdown()


def compare(table, title, fname):
    chi2, p, ranks, cd = friedman_nemenyi(table)
    cd_diagram(ranks, cd, FIG / fname, title)
    w = wilcoxon_holm(table, "AE+IF")
    out.append(f"\n### {title}\n\nZadania: {len(table.dropna())}, Friedman chi2={chi2:.2f}, p={p:.2e}, "
               f"CD (Nemenyi, a=0.05)={cd:.2f}\n\nŚrednie rangi:\n\n{md(ranks.to_frame('ranga'), 2)}\n\n"
               f"Wilcoxon (AE+IF vs model), korekta Holma:\n\n{md(w.set_index('model'), 4)}\n\n"
               f"![]({'figs/' + fname})\n")
    return ranks


nab = pd.read_csv(R / "nab_main.csv") if (R / "nab_main.csv").exists() else None
fl = pd.read_csv(R / "flaws_main.csv") if (R / "flaws_main.csv").exists() else None
if fl is not None:  # domyślny wariant fuzji z siatki = główny model AE+IF
    fl = pd.concat([fl, fl[fl.model == "AE+IF[ecdf,w=0.5]"].assign(model="AE+IF")])

tables = {}
if fl is not None:
    m = fl[fl.model.isin(MAIN)]
    t = m.groupby(["scenario", "k", "model"]).pr_auc.mean().unstack("model")[MAIN]
    t.index = [f"flaws:{a}:k{b}" for a, b in t.index]
    tables["flaws"] = t
    out.append("## flAWS: PR-AUC (średnia z ziaren)\n\n" + md(t))
    sd = m.groupby(["scenario", "k", "model"]).pr_auc.std().unstack("model")[MAIN]
    out.append("\nOdchylenie standardowe między ziarnami:\n\n" + md(sd))
    compare(t, "flAWS (PR-AUC, 12 wstrzyknięć + prawdziwe ataki)", "cd_flaws.png")
    cost = m.groupby("model")[["fit_s", "infer_us"]].mean().loc[MAIN]
    out.append("\n### Koszt (flAWS, CPU)\n\n" + md(cost, 2))
    g = fl[fl.model.str.startswith("AE+IF[")]
    if len(g):
        gg = g[g.scenario != "real-rules"].groupby("model").pr_auc.mean()
        out.append("\n### Ablacja fuzji (flAWS, średni PR-AUC na wstrzyknięciach)\n\n" + md(gg.to_frame()))

if nab is not None:
    for metric in ["vus_ref", "vus_pr", "fc1"]:
        m = nab[(nab.w == 48) & nab.model.isin(MAIN)]
        t = m.groupby(["series", "model"])[metric].mean().unstack("model")[MAIN]
        t.index = [f"nab:{s}" for s in t.index]
        tables[f"nab_{metric}"] = t
        compare(t, f"NAB w=48 ({metric})", f"cd_nab_{metric}.png")
    win = nab[nab.model.isin(MAIN)].groupby(["w", "model"])[["vus_ref", "vus_pr", "fc1"]].mean().unstack("w")
    out.append("\n### Ablacja długości okna (NAB)\n\n" + md(win))
    g = nab[(nab.w == 48) & nab.model.str.startswith("AE+IF")]
    out.append("\n### Ablacja fuzji (NAB, w=48)\n\n" +
               md(g.groupby("model")[["vus_ref", "vus_pr", "fc1"]].mean()))

if "flaws" in tables and "nab_vus_ref" in tables:
    both = pd.concat([tables["flaws"], tables["nab_vus_ref"]])
    compare(both, "Łącznie: flAWS (PR-AUC) + NAB (VUS-PR ref.)", "cd_all.png")

for tag in ["zdim", "contam0.01", "contam0.05", "contam_clean"]:
    p = R / f"flaws_{tag}.csv"
    if p.exists():
        d = pd.read_csv(p)
        t = d[d.scenario != "real-rules"].groupby(["model"]).pr_auc.mean()
        r = d[d.scenario == "real-rules"].groupby(["model"]).pr_auc.mean()
        out.append(f"\n### flAWS: {tag}\n\n" + md(pd.DataFrame({"wstrzyknięcia": t, "prawdziwe": r})))

(R / "analysis.md").write_text("# Analiza statystyczna\n" + "\n".join(out), encoding="utf-8")
print("zapisano", R / "analysis.md")
