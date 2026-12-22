"""flAWS CloudTrail: spłaszczenie do tabeli i cechy okienkowe per (sourceIP, okno czasowe)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "flaws" / "flaws_cloudtrail_logs"
PROC = ROOT / "data" / "processed"

COLS = ["eventTime", "eventSource", "eventName", "awsRegion", "sourceIPAddress",
        "userAgent", "errorCode", "userType", "userArn", "readOnly"]

READ_PREFIXES = ("Get", "List", "Describe", "Head", "Lookup")


def _flat(r: dict) -> tuple:
    ui = r.get("userIdentity") or {}
    name = r.get("eventName", "")
    return (r.get("eventTime"), r.get("eventSource"), name, r.get("awsRegion"),
            r.get("sourceIPAddress"), r.get("userAgent"), r.get("errorCode"),
            ui.get("type"), ui.get("arn"), name.startswith(READ_PREFIXES))


def build_table(force: bool = False) -> pd.DataFrame:
    out = PROC / "flaws_events.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)
    rows = []
    for f in sorted(RAW.glob("*.json.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            rows.extend(_flat(r) for r in json.load(fh)["Records"])
    df = pd.DataFrame(rows, columns=COLS)
    df["eventTime"] = pd.to_datetime(df["eventTime"], utc=True)
    for c in ["eventSource", "eventName", "awsRegion", "userType", "errorCode"]:
        df[c] = df[c].astype("category")
    df = df.sort_values("eventTime").reset_index(drop=True)
    PROC.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return df


def _entropy(counts: np.ndarray) -> float:
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def action_of(df: pd.DataFrame) -> pd.Series:
    return df["eventSource"].astype(str) + ":" + df["eventName"].astype(str)


def window_features(df: pd.DataFrame, freq: str = "1h", min_events: int = 1,
                    action_freq: pd.Series | None = None) -> pd.DataFrame:
    """Cechy per (sourceIPAddress, okno). Rzadkość akcji liczona względem `action_freq`
    (częstości z okresu uczącego, by uniknąć przecieku); domyślnie względem samego df.
    Akcje niewidziane w okresie uczącym dostają częstość min/10."""
    action = action_of(df)
    if action_freq is None:
        action_freq = action.value_counts(normalize=True)
    p = action.map(action_freq).astype(float).fillna(action_freq.min() / 10)
    d = df.assign(action=action, win=df["eventTime"].dt.floor(freq),
                  rarity=-np.log(p),
                  is_err=df["errorCode"].notna(),
                  is_denied=df["errorCode"].astype(str).str.contains("AccessDenied|Unauthorized", regex=True),
                  is_write=~df["readOnly"].astype(bool))
    g = d.groupby(["sourceIPAddress", "win"], observed=True)
    feats = g.agg(n=("action", "size"),
                  n_actions=("action", "nunique"),
                  n_services=("eventSource", "nunique"),
                  n_regions=("awsRegion", "nunique"),
                  n_agents=("userAgent", "nunique"),
                  err_rate=("is_err", "mean"),
                  denied_rate=("is_denied", "mean"),
                  write_rate=("is_write", "mean"),
                  rarity_mean=("rarity", "mean"),
                  rarity_max=("rarity", "max"))
    feats["action_entropy"] = g["action"].agg(lambda s: _entropy(s.value_counts().to_numpy()))
    feats["log_n"] = np.log1p(feats.pop("n"))
    feats = feats[feats["log_n"] >= np.log1p(min_events)]
    return feats.reset_index()
