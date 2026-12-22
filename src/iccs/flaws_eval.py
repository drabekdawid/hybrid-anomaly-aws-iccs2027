"""Protokół oceny na flAWS: reguły podejrzanych okien + półsyntetyczne wstrzyknięcia ataków.

- Okno = (sourceIPAddress, 1 h).
- Reguły R* oznaczają okna z *rzeczywistą* podejrzaną aktywnością (zbiór jest pełen ataków);
  takie okna wyłączamy z negatywów, aby nie karać detektora za trafienie prawdziwego ataku.
- Pozytywy = okna, do których wstrzyknięto k zdarzeń scenariusza (wzorowanego na MITRE ATT&CK
  for Cloud / Stratus Red Team). Wstrzykujemy do okien negatywnych, żeby atak „ukrył się” w ruchu.

Wersja 2 protokołu (2026-12-21), usuwa artefakty wykryte kontrolą pojedynczych cech:
- cele tylko wśród okien z adresów IP (nie usług AWS, np. ec2.amazonaws.com), bo tam atakujący
  by się nie pojawił;
- hijack obejmuje 1-2 regiony na okno zamiast 8; wcześniej okna z >=5 regionami były usuwane
  z negatywów regułą R_sweep, więc sama liczba regionów rozdzielała klasy;
- wstrzyknięte zdarzenia dostają user agenta losowanego spośród agentów danego okna, zamiast
  stałego, nowego agenta (który podbijał cechę n_agents).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRIV_ACTIONS = {"CreateAccessKey", "CreateUser", "AttachUserPolicy", "PutUserPolicy",
                "CreateLoginProfile", "UpdateAssumeRolePolicy", "StopLogging", "DeleteTrail",
                "PutBucketPolicy", "DeleteDetector", "UpdateTrail"}

SCENARIOS = {
    # T1580/T1087/T1526: rozpoznanie zasobów i tożsamości, część odmów dostępu
    "discovery": dict(actions=[("iam.amazonaws.com", "ListUsers"), ("iam.amazonaws.com", "ListRoles"),
                               ("iam.amazonaws.com", "ListPolicies"),
                               ("iam.amazonaws.com", "GetAccountAuthorizationDetails"),
                               ("s3.amazonaws.com", "ListBuckets"), ("ec2.amazonaws.com", "DescribeInstances"),
                               ("ec2.amazonaws.com", "DescribeSecurityGroups"),
                               ("lambda.amazonaws.com", "ListFunctions20150331"),
                               ("secretsmanager.amazonaws.com", "ListSecrets"),
                               ("sts.amazonaws.com", "GetCallerIdentity")],
                      err_rate=0.3, multi_region=False),
    # T1098/T1136: trwałość przez nowe tożsamości i klucze
    "persistence": dict(actions=[("iam.amazonaws.com", "CreateUser"), ("iam.amazonaws.com", "CreateAccessKey"),
                                 ("iam.amazonaws.com", "AttachUserPolicy"),
                                 ("iam.amazonaws.com", "CreateLoginProfile"),
                                 ("iam.amazonaws.com", "PutUserPolicy")],
                        err_rate=0.1, multi_region=False),
    # T1562.008: osłabianie obrony (logowanie, wykrywanie)
    "evasion": dict(actions=[("cloudtrail.amazonaws.com", "StopLogging"),
                             ("cloudtrail.amazonaws.com", "DeleteTrail"),
                             ("cloudtrail.amazonaws.com", "UpdateTrail"),
                             ("guardduty.amazonaws.com", "DeleteDetector"),
                             ("s3.amazonaws.com", "PutBucketPolicy")],
                    err_rate=0.2, multi_region=False),
    # T1496: przejęcie zasobów (np. kopanie kryptowalut) w wielu regionach
    "hijack": dict(actions=[("ec2.amazonaws.com", "RunInstances"), ("ec2.amazonaws.com", "DescribeRegions"),
                            ("ec2.amazonaws.com", "DescribeImages")],
                   err_rate=0.5, multi_region=True),
}
REGIONS = ["us-east-1", "us-west-2", "eu-west-1", "ap-southeast-1", "sa-east-1", "eu-central-1",
           "ap-northeast-1", "ca-central-1"]
ERRORS = ["AccessDenied", "Client.UnauthorizedOperation"]


def suspect_windows(df: pd.DataFrame, freq: str = "1h") -> pd.DataFrame:
    """Okna spełniające choć jedną regułę. Zwraca ramkę (sourceIPAddress, win, rules)."""
    name = df["eventName"].astype(str)
    err = df["errorCode"].astype(str)
    d = pd.DataFrame({"sourceIPAddress": df["sourceIPAddress"], "win": df["eventTime"].dt.floor(freq),
                      "run": name.eq("RunInstances"), "priv": name.isin(PRIV_ACTIONS),
                      "denied": err.str.contains("AccessDenied|Unauthorized", regex=True),
                      "name": name, "region": df["awsRegion"].astype(str)})
    g = d.groupby(["sourceIPAddress", "win"], observed=True)
    a = g.agg(run=("run", "sum"), priv=("priv", "any"), denied=("denied", "mean"),
              n_act=("name", "nunique"), n_reg=("region", "nunique"))
    rules = pd.DataFrame({"R_hijack": a["run"] >= 50,
                          "R_enum": (a["n_act"] >= 15) & (a["denied"] >= 0.2),
                          "R_priv": a["priv"],
                          "R_sweep": a["n_reg"] >= 5})
    rules = rules[rules.any(axis=1)]
    return rules.reset_index()


IP_RE = r"^(\d{1,3}\.){3}\d{1,3}$|^[0-9a-fA-F:]+:[0-9a-fA-F:]*$"


def is_ip(s: pd.Series) -> pd.Series:
    """True dla źródeł będących adresami IP (a nie usługami AWS typu ec2.amazonaws.com)."""
    return s.astype(str).str.match(IP_RE)


def inject(df_test: pd.DataFrame, targets: pd.DataFrame, scenario: str, k: int,
           rng: np.random.Generator) -> pd.DataFrame:
    """Dodaje k zdarzeń scenariusza do każdego okna docelowego (sourceIPAddress, win)."""
    sc = SCENARIOS[scenario]
    acts = sc["actions"]
    # user agenci obecni w oknach docelowych (wstrzyknięcie nie dodaje nowego agenta)
    sub = df_test[df_test["sourceIPAddress"].isin(set(targets["sourceIPAddress"]))]
    agents = (sub.assign(win=sub["eventTime"].dt.floor("1h"))
              .groupby(["sourceIPAddress", "win"], observed=True)["userAgent"]
              .agg(lambda s: sorted(set(map(str, s)))).to_dict())
    rows = []
    for ip, win in targets[["sourceIPAddress", "win"]].itertuples(index=False):
        ua = agents.get((ip, win)) or ["aws-cli/1.16.0 Python/3.6"]
        regions = (list(rng.choice(REGIONS, size=int(rng.integers(1, 3)), replace=False))
                   if sc["multi_region"] else ["us-east-1"])
        for _ in range(k):
            src, nm = acts[rng.integers(len(acts))]
            rows.append(dict(eventTime=win + pd.Timedelta(seconds=int(rng.integers(3600))),
                             eventSource=src, eventName=nm, awsRegion=regions[rng.integers(len(regions))],
                             sourceIPAddress=ip, userAgent=ua[rng.integers(len(ua))], userType="IAMUser",
                             userArn=None, readOnly=nm.startswith(("Get", "List", "Describe")),
                             errorCode=ERRORS[rng.integers(2)] if rng.random() < sc["err_rate"] else None))
    inj = pd.DataFrame(rows)
    out = pd.concat([df_test.astype({c: "object" for c in ["eventSource", "eventName", "awsRegion",
                                                           "userType", "errorCode"]}), inj],
                    ignore_index=True)
    return out


# Wariant "realistyczny" (2026-12-22): losowa liczba zdarzeń, atak rozłożony na kilka kolejnych
# godzin i scenariusz łańcuchowy (rozpoznanie -> trwałość -> osłabienie obrony).
SCENARIOS_R = dict(SCENARIOS)
SCENARIOS_R["chain"] = dict(actions=SCENARIOS["discovery"]["actions"] + SCENARIOS["persistence"]["actions"]
                            + SCENARIOS["evasion"]["actions"], err_rate=0.2, multi_region=False)


def inject_spread(df_test: pd.DataFrame, targets: pd.DataFrame, scenario: str, rng: np.random.Generator,
                  k_range=(2, 15), max_hours=3):
    """Dla każdego celu (ip, win): k ~ U{k_range}, zdarzenia rozłożone losowo na 1..max_hours kolejnych
    godzin od `win` (te same IP; kolejne godziny mogą nie mieć ruchu legalnego). Zdarzenia scenariusza
    łańcuchowego idą w kolejności etapów. Zwraca (zdarzenia, zbiór dotkniętych okien (ip, godzina))."""
    sc = SCENARIOS_R[scenario]
    acts = sc["actions"]
    sub = df_test[df_test["sourceIPAddress"].isin(set(targets["sourceIPAddress"]))]
    agents = sub.groupby("sourceIPAddress", observed=True)["userAgent"].agg(lambda s: sorted(set(map(str, s)))).to_dict()
    rows, hit = [], set()
    for ip, win in targets[["sourceIPAddress", "win"]].itertuples(index=False):
        ua = agents.get(ip) or ["aws-cli/1.16.0 Python/3.6"]
        k = int(rng.integers(k_range[0], k_range[1] + 1))
        h = int(rng.integers(1, max_hours + 1))
        regions = (list(rng.choice(REGIONS, size=int(rng.integers(1, 3)), replace=False))
                   if sc["multi_region"] else ["us-east-1"])
        if scenario == "chain":
            idx = np.sort(rng.integers(len(acts), size=k))  # etapy w kolejności
        else:
            idx = rng.integers(len(acts), size=k)
        offs = np.sort(rng.integers(h * 3600, size=k))
        for i, off in zip(idx, offs):
            src, nm = acts[i]
            t = win + pd.Timedelta(seconds=int(off))
            hit.add((ip, t.floor("1h")))
            rows.append(dict(eventTime=t, eventSource=src, eventName=nm, awsRegion=regions[rng.integers(len(regions))],
                             sourceIPAddress=ip, userAgent=ua[rng.integers(len(ua))], userType="IAMUser",
                             userArn=None, readOnly=nm.startswith(("Get", "List", "Describe")),
                             errorCode=ERRORS[rng.integers(2)] if rng.random() < sc["err_rate"] else None))
    out = pd.concat([df_test.astype({c: "object" for c in ["eventSource", "eventName", "awsRegion",
                                                           "userType", "errorCode"]}), pd.DataFrame(rows)],
                    ignore_index=True)
    return out, hit
