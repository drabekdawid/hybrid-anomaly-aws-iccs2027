"""AE+IF kontra pojedyncze cechy na flAWS; zapisuje results/trivial.md."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iccs.stats import wilcoxon_holm  # noqa: E402

R = ROOT / "results"
a = pd.read_csv(R / "flaws_main.csv")
a["model"] = a.model.replace("AE+IF[ecdf,w=0.5]", "AE+IF")
a = a[a.model.isin(["IF", "LOF", "OC-SVM", "AE", "AE->IF", "AE+IF", "IF[X+AEerr]"])]
b = pd.read_csv(R / "flaws_trivial.csv")
t = pd.concat([a, b]).groupby(["scenario", "k", "model"]).pr_auc.mean().unstack()
feats = list(b.model.unique())
inj = t.drop("real-rules")
nohij = inj.drop("hijack")
out = ["# AE+IF kontra pojedyncze cechy (flAWS, PR-AUC)", t.round(3).T.to_markdown(),
       "## Średnie", pd.DataFrame({"12 wstrzyknięć": inj.mean(), "bez hijack (9)": nohij.mean(),
                                   "reguły": t.loc["real-rules"].iloc[0]}).round(3).to_markdown()]
for name, tab in [("13 zadań", t), ("12 wstrzyknięć", inj), ("9 wstrzyknięć bez hijack", nohij)]:
    w = wilcoxon_holm(tab[["AE+IF"] + feats], "AE+IF")
    out += [f"## Wilcoxon AE+IF vs cecha: {name}", w.round(4).to_markdown(index=False)]
(R / "trivial.md").write_text("\n\n".join(out), encoding="utf-8")
print("\n\n".join(out[2:]))
