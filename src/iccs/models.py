"""Detektory: klasyczne, autoenkoder oraz hybryda AE->IF.

Wszystkie mają interfejs fit(X_train) / score(X) -> wyższy wynik = bardziej anomalne.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler


class IF:
    name = "IF"

    def __init__(self, seed=0):
        self.m = IsolationForest(n_estimators=200, random_state=seed)

    def fit(self, X):
        self.m.fit(X)
        return self

    def score(self, X):
        return -self.m.score_samples(X)


def _scaler(kind):
    """Opcjonalne skalowanie cech dla metod odległościowych (LOF, OC-SVM)."""
    from sklearn.preprocessing import RobustScaler
    return {None: None, "std": StandardScaler(), "robust": RobustScaler()}[kind]


class LOF:
    name = "LOF"

    def __init__(self, seed=0, scale=None):
        self.m = LocalOutlierFactor(n_neighbors=20, novelty=True)
        self.sc = _scaler(scale)

    def fit(self, X):
        if self.sc is not None:
            X = self.sc.fit_transform(X)
        self.m.fit(X)
        return self

    def score(self, X):
        if self.sc is not None:
            X = self.sc.transform(X)
        return -self.m.score_samples(X)


class OCSVM:
    name = "OC-SVM"

    def __init__(self, seed=0, scale=None):
        self.m = OneClassSVM(nu=0.05, gamma="scale")
        self.sc = _scaler(scale)

    def fit(self, X):
        if self.sc is not None:
            X = self.sc.fit_transform(X)
        self.m.fit(X)
        return self

    def score(self, X):
        if self.sc is not None:
            X = self.sc.transform(X)
        return -self.m.score_samples(X)


class _AENet(nn.Module):
    def __init__(self, d, h=32, z=8):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, z))
        self.dec = nn.Sequential(nn.Linear(z, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


class AE:
    """Gęsty autoenkoder; wynik = błąd rekonstrukcji (MSE)."""

    name = "AE"

    def __init__(self, seed=0, epochs=60, lr=1e-3, batch=128, z=8):
        self.seed, self.epochs, self.lr, self.batch, self.zdim = seed, epochs, lr, batch, z

    def fit(self, X):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.sc = StandardScaler().fit(X)
        Xt = torch.tensor(self.sc.transform(X), dtype=torch.float32)
        self.net = _AENet(X.shape[1], z=self.zdim)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), self.batch):
                xb = Xt[perm[i : i + self.batch]]
                rec, _ = self.net(xb)
                loss = ((rec - xb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def embed(self, X):
        Xt = torch.tensor(self.sc.transform(X), dtype=torch.float32)
        rec, z = self.net(Xt)
        err = ((rec - Xt) ** 2).mean(1, keepdim=True)
        return z.numpy(), err.numpy()

    def score(self, X):
        return self.embed(X)[1].ravel()


class AEIF:
    """Hybryda: Isolation Forest na [przestrzeń ukryta AE, log błędu rekonstrukcji]."""

    name = "AE->IF"

    def __init__(self, seed=0, **ae_kw):
        self.ae = AE(seed=seed, **ae_kw)
        self.iforest = IsolationForest(n_estimators=200, random_state=seed)

    def _feat(self, X):
        z, err = self.ae.embed(X)
        return np.hstack([z, np.log1p(err)])

    def fit(self, X):
        self.ae.fit(X)
        F = self._feat(X)
        self.fs = StandardScaler().fit(F)
        self.iforest.fit(self.fs.transform(F))
        return self

    def score(self, X):
        return -self.iforest.score_samples(self.fs.transform(self._feat(X)))


def _ecdf(train_scores):
    ref = np.sort(train_scores)
    return lambda s: np.searchsorted(ref, s, side="right") / len(ref)


class AEplusIF:
    """Fuzja późna: średnia z empirycznych dystrybuant (z danych uczących) wyników AE i IF."""

    name = "AE+IF"

    def __init__(self, seed=0, w=0.5, mode="ecdf", **ae_kw):
        """w = waga AE (0 -> sam IF, 1 -> sam AE).
        mode: 'ecdf' (średnia ważona dystrybuant empirycznych), 'max' (maksimum dystrybuant),
              'z' (średnia ważona wyników standaryzowanych statystykami z uczenia)."""
        self.ae, self.iforest, self.w, self.mode = AE(seed=seed, **ae_kw), IF(seed=seed), w, mode

    def fit(self, X):
        self.ae.fit(X)
        self.iforest.fit(X)
        a, b = np.log1p(self.ae.score(X)), self.iforest.score(X)
        self.c_ae, self.c_if = _ecdf(a), _ecdf(b)
        self.st = (a.mean(), a.std() + 1e-12, b.mean(), b.std() + 1e-12)
        return self

    def components(self, X):
        return np.log1p(self.ae.score(X)), self.iforest.score(X)

    def fuse(self, a, b, w=None, mode=None):
        w = self.w if w is None else w
        mode = self.mode if mode is None else mode
        if mode == "z":
            ma, sa, mb, sb = self.st
            return w * (a - ma) / sa + (1 - w) * (b - mb) / sb
        ca, cb = self.c_ae(a), self.c_if(b)
        # drobny składnik ciągły rozstrzyga remisy powyżej maksimum danych uczących
        tie = 1e-6 * (w * a + (1 - w) * b)
        if mode == "max":
            return np.maximum(ca, cb) + tie
        return w * ca + (1 - w) * cb + tie

    def score(self, X):
        return self.fuse(*self.components(X))


class IFaugAE:
    """Fuzja wczesna: Isolation Forest na [cechy wejściowe, log błędu rekonstrukcji AE]."""

    name = "IF[X+AEerr]"

    def __init__(self, seed=0, **ae_kw):
        self.ae = AE(seed=seed, **ae_kw)
        self.iforest = IsolationForest(n_estimators=200, random_state=seed)

    def _feat(self, X):
        return np.hstack([self.sc.transform(X), np.log1p(self.ae.score(X))[:, None]])

    def fit(self, X):
        self.ae.fit(X)
        self.sc = StandardScaler().fit(X)
        self.iforest.fit(self._feat(X))
        return self

    def score(self, X):
        return -self.iforest.score_samples(self._feat(X))


class Trimmed:
    """Uczenie z przycinaniem (trimmed training): uczymy model, usuwamy z danych uczących
    górne q najbardziej anomalnych okien i uczymy ponownie (it razy). Ogranicza wpływ
    skażenia danych uczących atakami, bez potrzeby etykiet. q ustalane a priori, nie na teście."""

    def __init__(self, seed=0, base="AE+IF", q=0.05, it=1, **kw):
        self.make = lambda: REGISTRY[base](seed=seed, **kw)
        self.q, self.it = q, it
        self.name = f"Trim({base},q={q},it={it})"

    def fit(self, X):
        keep = np.ones(len(X), dtype=bool)
        m = self.make().fit(X)
        for _ in range(self.it):
            s = m.score(X)
            keep = s < np.quantile(s, 1 - self.q)
            m = self.make().fit(X[keep])
        self.m, self.kept = m, keep
        return self

    def score(self, X):
        return self.m.score(X)


REGISTRY = {"IF": IF, "LOF": LOF, "OC-SVM": OCSVM, "AE": AE,
            "AE->IF": AEIF, "AE+IF": AEplusIF, "IF[X+AEerr]": IFaugAE, "Trim": Trimmed}
