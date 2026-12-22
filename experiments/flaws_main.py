"""Główny eksperyment flAWS na cache (flaws_build_cache.py).

Dla każdego ziarna: uczenie modeli na zbiorze uczącym (czystym lub skażonym), ocena na
wszystkich (scenariusz, k) tego ziarna oraz na prawdziwych atakach (reguły).
Dla AE+IF dodatkowo siatka fuzji (waga w, reguła) bez ponownego uczenia.

Przykłady:
  python experiments/flaws_main.py --seeds 10 --tag main
  python experiments/flaws_main.py --seeds 10 --models "AE+IF@z=2,AE+IF@z=4,AE+IF@z=16" --tag zdim
  python experiments/flaws_main.py --seeds 10 --models "IF,AE,AE+IF" --train contam0.05 --tag contam5
"""
import argparse
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iccs.flaws import PROC  # noqa: E402
from iccs.models import REGISTRY, AEplusIF  # noqa: E402
from iccs.metrics import pr_auc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--models", default="IF,LOF,OC-SVM,AE,AE->IF,AE+IF,IF[X+AEerr]")
ap.add_argument("--train", default="clean", help="clean | contam0.01 | contam0.05")
ap.add_argument("--fusion-grid", action="store_true")
ap.add_argument("--tag", default="main")
ap.add_argument("--cache", default="", help="podkatalog cache z testami, np. realistic")
ap.add_argument("--save-scores", action="store_true", help="zapis wyników okien do results/scores/<tag>/")
args = ap.parse_args()

C = PROC / "flaws_cache"
KEY = ["sourceIPAddress", "win"]
DETERMINISTIC = {"LOF", "OC-SVM"}
W_GRID, MODES = [0.0, 0.25, 0.5, 0.75, 1.0], ["ecdf", "max", "z"]


def parse(spec):
    name, _, kw = spec.partition("@")
    kwargs = {}
    for part in filter(None, kw.split(";")):
        k, v = part.split("=")
        kwargs[k] = float(v) if re.fullmatch(r"[\d.]+", v) and "." in v else (int(v) if v.isdigit() else v)
    return name, kwargs


clean_train = pd.read_parquet(C / "train.parquet")
feat_cols = [c for c in clean_train.columns if c not in KEY]
test_clean = pd.read_parquet(C / "test_clean.parquet")
Xreal, yreal = test_clean[feat_cols].to_numpy(np.float32), test_clean["suspect"].to_numpy(int)
tests = sorted((C / args.cache).glob("test_*_k*_s*.parquet"))
rx = re.compile(r"test_(\w+)_k(\d+)_s(\d+)")

rows, scores = [], {}
for seed in range(args.seeds):
    tr = clean_train if args.train == "clean" else pd.read_parquet(C / f"train_{args.train}_s{seed}.parquet")
    Xtr = tr[feat_cols].to_numpy(np.float32)
    my_tests = [(p, *rx.search(p.stem).groups()) for p in tests if p.stem.endswith(f"_s{seed}")]
    loaded = [(scen, int(k), pd.read_parquet(p)) for p, scen, k, _ in my_tests]
    for spec in args.models.split(","):
        name, kw = parse(spec)
        if name in DETERMINISTIC and seed > 0:
            continue
        t0 = time.perf_counter()
        m = REGISTRY[name](seed=seed, **kw).fit(Xtr)
        fit_s = time.perf_counter() - t0
        evals = [("real-rules", 0, Xreal, yreal)] + \
                [(scen, k, F[feat_cols].to_numpy(np.float32), F["y"].to_numpy(int)) for scen, k, F in loaded]
        for scen, k, X, y in evals:
            t0 = time.perf_counter()
            if isinstance(m, AEplusIF) and args.fusion_grid:
                a, b = m.components(X)
                inf = (time.perf_counter() - t0) / len(X) * 1e6
                for mode in MODES:
                    for w in W_GRID:
                        rows.append(dict(model=f"{spec}[{mode},w={w}]", seed=seed, scenario=scen, k=k,
                                         pr_auc=pr_auc(y, m.fuse(a, b, w, mode)), fit_s=fit_s, infer_us=inf))
            else:
                sc = m.score(X)
                inf = (time.perf_counter() - t0) / len(X) * 1e6
                if args.save_scores:
                    scores.setdefault((scen, k, seed), {"y": y})[spec] = sc.astype(np.float32)
                rows.append(dict(model=spec, seed=seed, scenario=scen, k=k, pr_auc=pr_auc(y, sc),
                                 fit_s=fit_s, infer_us=inf))
    print("ziarno", seed, "ok", flush=True)

res = pd.DataFrame(rows)
if args.save_scores:
    sd = Path(__file__).resolve().parents[1] / "results" / "scores" / args.tag
    sd.mkdir(parents=True, exist_ok=True)
    for (scen, k, seed), d in scores.items():
        pd.DataFrame(d).to_parquet(sd / f"{scen}_k{k}_s{seed}.parquet")
out = Path(__file__).resolve().parents[1] / "results"
out.mkdir(exist_ok=True)
res.to_csv(out / f"flaws_{args.tag}.csv", index=False)
print(res.pivot_table(index="model", columns=["scenario", "k"], values="pr_auc").round(3).to_string())
