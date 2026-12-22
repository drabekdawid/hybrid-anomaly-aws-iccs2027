"""Analiza odporności na skażenie: results/flaws_robust_{clean,contam0.01,contam0.05}.csv -> results/robust.md"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iccs.stats import wilcoxon_holm  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results"
TRAINS = ["clean", "contam0.01", "contam0.05"]
d = pd.concat([pd.read_csv(R / f"flaws_robust_{t}.csv").assign(train=t) for t in TRAINS])
d["model"] = d.model.str.replace("Trim@base=", "Trim:").str.replace(";", ",")
CONTAM_TYPES = {"evasion", "persistence"}  # typy użyte do skażenia zbioru uczącego
d["grupa"] = d.scenario.map(lambda s: "prawdziwe" if s == "real-rules"
                            else ("wstrz.: typy ze skażenia" if s in CONTAM_TYPES else "wstrz.: inne typy"))

out = ["# Odporność na skażenie danych uczących (10 ziaren)\n"]
t = d.groupby(["model", "grupa", "train"]).pr_auc.mean().unstack(["grupa", "train"])
out.append("## Średni PR-AUC\n\n" + t.round(3).to_markdown())
inj = d[d.scenario != "real-rules"].groupby(["model", "train"]).pr_auc.mean().unstack("train")[TRAINS]
inj["spadek_0->5%"] = 1 - inj["contam0.05"] / inj["clean"]
out.append("\n## Wszystkie wstrzyknięcia: względny spadek\n\n" + inj.round(3).to_markdown())

for tr in TRAINS:
    x = d[d.train == tr].groupby(["scenario", "k", "model"]).pr_auc.mean().unstack("model")
    w = wilcoxon_holm(x, "Trim:AE+IF,q=0.05,it=1")
    out.append(f"\n## Wilcoxon: Trim(AE+IF, q=0.05) vs reszta, zbiór uczący = {tr} (13 zadań)\n\n"
               + w.set_index("model").round(4).to_markdown())

(R / "robust.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
