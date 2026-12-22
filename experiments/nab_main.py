"""NAB: główne porównanie (10 ziaren) + ablacja długości okna i siatka fuzji AE+IF.

Uruchomienie: .venv/Scripts/python experiments/nab_main.py --seeds 10 --windows 12,24,48,96
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iccs.nab import load_series, window_features  # noqa: E402
from iccs.models import REGISTRY, AEplusIF  # noqa: E402
from iccs.metrics import pr_auc, vus_pr, vus_pr_ref, composite_f1  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--windows", default="12,24,48,96")
ap.add_argument("--models", default="IF,LOF,OC-SVM,AE,AE->IF,AE+IF,IF[X+AEerr]")
ap.add_argument("--tag", default="main")
args = ap.parse_args()
DETERMINISTIC = {"LOF", "OC-SVM"}
W_GRID, MODES = [0.0, 0.25, 0.5, 0.75, 1.0], ["ecdf", "max", "z"]

rows = []
for s in [s for s in load_series() if s.labels.any()]:
    for w in [int(x) for x in args.windows.split(",")]:
        X, y, split = window_features(s, w=w)
        for name in args.models.split(","):
            for seed in range(1 if name in DETERMINISTIC else args.seeds):
                t0 = time.perf_counter()
                m = REGISTRY[name](seed=seed).fit(X[:split])
                fit_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                if isinstance(m, AEplusIF):
                    a, b = m.components(X)
                    inf = (time.perf_counter() - t0) / len(X) * 1e6
                    for mode in MODES:
                        for wf in W_GRID:
                            sc = m.fuse(a, b, wf, mode)
                            lab = name if (mode, wf) == ("ecdf", 0.5) else f"{name}[{mode},w={wf}]"
                            rows.append(dict(series=s.name, w=w, model=lab, seed=seed, pr_auc=pr_auc(y, sc),
                                             vus_pr=vus_pr(y, sc), vus_ref=vus_pr_ref(y, sc, 48), fc1=composite_f1(y, sc),
                                             fit_s=fit_s, infer_us=inf))
                    continue
                sc = m.score(X)
                inf = (time.perf_counter() - t0) / len(X) * 1e6
                rows.append(dict(series=s.name, w=w, model=name, seed=seed, pr_auc=pr_auc(y, sc),
                                 vus_pr=vus_pr(y, sc), vus_ref=vus_pr_ref(y, sc, 48), fc1=composite_f1(y, sc), fit_s=fit_s, infer_us=inf))
    print("ok", s.name, flush=True)

res = pd.DataFrame(rows)
out = Path(__file__).resolve().parents[1] / "results"
res.to_csv(out / f"nab_{args.tag}.csv", index=False)
main = res[~res.model.str.contains(r"\[")]
print(main.groupby(["w", "model"])[["vus_pr", "fc1", "pr_auc"]].mean().round(3).to_string())
