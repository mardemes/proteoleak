"""
proteoleak.core — auditoria controlada de vazamento de dados em ML sobre dados ômicos.

Tres funcoes publicas:
    audit_split(...)     -> laudo de vazamento de um esquema de divisao
    honest_cv(...)       -> validacao cruzada correta (referencia)
    leakage_delta(...)   -> ablacao: quanto cada modo de vazamento infla a metrica

Projetado para matrizes proteomicas (amostras x proteinas) com valores ausentes,
lotes (TMT plex) e amostras pareadas do mesmo paciente.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
)

__all__ = ["LEAK_MODES", "audit_split", "honest_cv", "leakage_delta", "assert_grouped"]

LEAK_MODES = {
    "honest": "Honest pipeline (all learned steps inside the fold, split by patient)",
    "L1_impute": "Imputation fitted on the full matrix before splitting",
    "L2_scale": "Scaling/normalisation fitted on the full matrix before splitting",
    "L3_select": "Feature selection using the labels of the whole cohort",
    "L4_smote": "Synthetic oversampling applied before splitting",
    "L5_subject": "Sample-level split: paired samples of one patient span train and test",
    "L6_batch": "Batch (TMT plex) correction fitted on the full cohort before splitting",
}

DEFAULT_K = 300


# --------------------------------------------------------------------------- #
# 1. Laudo de vazamento
# --------------------------------------------------------------------------- #
def audit_split(train_idx, test_idx, groups=None, batch=None, X=None):
    """Audita uma divisao treino/teste e devolve um laudo.

    Parameters
    ----------
    train_idx, test_idx : array de indices
    groups : array, opcional — identificador de paciente por amostra
    batch  : array, opcional — identificador de lote (TMT plex) por amostra
    X      : DataFrame/array, opcional — a matriz, para checar linhas duplicadas

    Returns
    -------
    dict com as chaves: subject_leak, shared_patients, batch_imbalance,
    duplicate_rows, verdict
    """
    report = {}
    tr, te = np.asarray(train_idx), np.asarray(test_idx)

    if groups is not None:
        g = np.asarray(groups)
        shared = set(g[tr]) & set(g[te])
        report["shared_patients"] = sorted(map(str, shared))
        report["subject_leak"] = len(shared) > 0
    else:
        report["shared_patients"] = None
        report["subject_leak"] = None

    if batch is not None:
        b = np.asarray(batch)
        tab = pd.crosstab(b, np.where(np.isin(np.arange(len(b)), tr), "train", "test"))
        pure = (tab == 0).any(axis=1).mean() if tab.shape[1] == 2 else np.nan
        report["batch_imbalance"] = float(pure)
    else:
        report["batch_imbalance"] = None

    if X is not None:
        Xa = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        with np.errstate(invalid="ignore"):
            a = np.nan_to_num(Xa[tr]), np.nan_to_num(Xa[te])
        dup = 0
        seen = {hash(r.tobytes()) for r in a[0]}
        for r in a[1]:
            if hash(r.tobytes()) in seen:
                dup += 1
        report["duplicate_rows"] = int(dup)
    else:
        report["duplicate_rows"] = None

    flags = [report.get("subject_leak"), (report.get("duplicate_rows") or 0) > 0]
    report["verdict"] = "LEAK DETECTED" if any(f for f in flags if f) else "clean"
    return report


# --------------------------------------------------------------------------- #
# 2. Blocos de pre-processamento
# --------------------------------------------------------------------------- #
def assert_grouped(train_idx, test_idx, groups):
    """Levanta erro se algum paciente aparecer dos dois lados da divisao.
    Chame isto no seu pipeline honesto: um artigo sobre vazamento nao pode vazar."""
    g = np.asarray(groups)
    shared = set(g[np.asarray(train_idx)]) & set(g[np.asarray(test_idx)])
    if shared:
        raise AssertionError(
            f"{len(shared)} paciente(s) em treino e teste ao mesmo tempo: "
            f"{sorted(map(str, shared))[:5]}")


def _combat(X: pd.DataFrame, batch, parametric=True) -> pd.DataFrame:
    """Correcao de lote empirical-Bayes no espirito de ComBat (Johnson et al., 2007):
    encolhe a media e a variancia de cada lote na direcao da media entre lotes.
    Mais fiel que o centramento simples, e e o que a secao L6 do artigo deve usar."""
    Xv = X.to_numpy(dtype=float)
    batch = np.asarray(batch)
    grand = np.nanmean(Xv, axis=0)
    pooled_sd = np.nanstd(Xv, axis=0)
    pooled_sd[pooled_sd == 0] = 1.0
    Z = (Xv - grand) / pooled_sd

    gammas, deltas, ms = [], [], []
    for b in np.unique(batch):
        m = batch == b
        gammas.append(np.nanmean(Z[m], axis=0))
        deltas.append(np.nanvar(Z[m], axis=0))
        ms.append(m)
    gammas, deltas = np.asarray(gammas), np.asarray(deltas)

    if parametric and len(gammas) > 1:
        # encolhimento empirical-Bayes em direcao a media entre lotes
        gbar, tau2 = np.nanmean(gammas, axis=0), np.nanvar(gammas, axis=0)
        n_b = np.array([m.sum() for m in ms], dtype=float)[:, None]
        g_star = (n_b * tau2 * gammas + deltas * gbar) / (n_b * tau2 + deltas + 1e-12)
        dbar = np.nanmean(deltas, axis=0)
        d_star = (deltas + dbar) / 2.0
    else:
        g_star, d_star = gammas, deltas
    d_star = np.where(d_star <= 0, 1.0, d_star)

    out = Z.copy()
    for k, m in enumerate(ms):
        out[m] = (Z[m] - g_star[k]) / np.sqrt(d_star[k])
    return pd.DataFrame(out * pooled_sd + grand, columns=X.columns, index=X.index)


def _batch_center(X: pd.DataFrame, batch) -> pd.DataFrame:
    """Centraliza cada coluna dentro de cada lote (aproximacao leve de ComBat)."""
    out = X.copy()
    batch = np.asarray(batch)
    for b in np.unique(batch):
        m = batch == b
        out.loc[m, :] = out.loc[m, :] - np.nanmean(out.loc[m, :].to_numpy(), axis=0)
    return out


def _smote(X, y, rng, k=5):
    """Oversampling sintetico por interpolacao entre vizinhos da classe minoritaria."""
    classes, counts = np.unique(y, return_counts=True)
    need = counts.max() - counts.min()
    if need <= 0:
        return X, y
    minc = classes[int(np.argmin(counts))]
    Xm = X[y == minc]
    k = min(k, len(Xm) - 1)
    if k < 1:
        return X, y
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xm)
    _, idx = nn.kneighbors(Xm)
    i = rng.integers(0, len(Xm), need)
    j = idx[i, rng.integers(1, k + 1, need)]
    lam = rng.random((need, 1))
    return np.vstack([X, Xm[i] + lam * (Xm[j] - Xm[i])]), np.concatenate(
        [y, np.full(need, minc)]
    )


def _metrics(y_true, proba):
    yhat = (proba >= 0.5).astype(int)
    return dict(
        auroc=roc_auc_score(y_true, proba),
        auprc=average_precision_score(y_true, proba),
        bacc=balanced_accuracy_score(y_true, yhat),
        brier=brier_score_loss(y_true, proba),
    )


# --------------------------------------------------------------------------- #
# 3. Pipeline honesto e ablacao
# --------------------------------------------------------------------------- #
def _run(X, y, groups, batch, estimator, mode, seed, n_splits, k_features,
         batch_method="combat"):
    rng = np.random.default_rng(seed)
    Xw = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    pre_imp = pre_sc = pre_fs = False

    if mode == "L6_batch":
        Xw = _combat(Xw, batch) if batch_method == "combat" else _batch_center(Xw, batch)

    if mode == "L1_impute":
        Xw = pd.DataFrame(
            SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(Xw),
            columns=Xw.columns,
        )
        pre_imp = True

    if mode == "L2_scale":
        tmp = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(Xw)
        Xw = pd.DataFrame(StandardScaler().fit_transform(tmp), columns=Xw.columns)
        pre_imp = pre_sc = True

    if mode == "L3_select":
        tmp = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(Xw)
        sel = SelectKBest(f_classif, k=min(k_features, tmp.shape[1])).fit(tmp, y)
        Xw = pd.DataFrame(
            tmp[:, sel.get_support()], columns=np.asarray(Xw.columns)[sel.get_support()]
        )
        pre_imp = pre_fs = True

    Xa, ya, ga = Xw.to_numpy(), np.asarray(y).copy(), np.asarray(groups).copy()

    if mode == "L4_smote":
        tmp = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(Xa)
        Xa, ya = _smote(tmp, ya, rng)
        ga = np.concatenate(
            [ga, np.array([f"SYNTH{i}" for i in range(len(ya) - len(ga))], dtype=object)]
        )
        pre_imp = True

    steps = []
    if not pre_imp:
        steps.append(("imp", SimpleImputer(strategy="median", keep_empty_features=True)))
    if not pre_sc:
        steps.append(("sc", StandardScaler()))
    if not pre_fs:
        steps.append(("fs", SelectKBest(f_classif, k=min(k_features, Xa.shape[1]))))

    if mode == "L5_subject":
        splits = StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(Xa, ya)
    else:
        splits = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(
            Xa, ya, groups=ga
        )

    out = []
    for fold, (tr, te) in enumerate(splits):
        if mode != "L5_subject":
            assert_grouped(tr, te, ga)   # o honesto nunca pode vazar paciente
        from sklearn.base import clone

        pipe = Pipeline(steps + [("clf", clone(estimator))])
        pipe.fit(Xa[tr], ya[tr])
        proba = pipe.predict_proba(Xa[te])[:, 1]
        rec = _metrics(ya[te], proba)
        rec.update(fold=fold, mode=mode, seed=seed)
        out.append(rec)
    return pd.DataFrame(out)


def honest_cv(X, y, groups, estimator, batch=None, seed=0, n_splits=5,
              k_features=DEFAULT_K):
    """Validacao cruzada correta: agrupada por paciente, tudo aprendido dentro do fold."""
    return _run(X, y, groups, batch, estimator, "honest", seed, n_splits, k_features)


def leakage_delta(X, y, groups, estimator, batch=None, modes=None, seeds=(0,),
                  n_splits=5, k_features=DEFAULT_K, permute_labels=False):
    """Roda o pipeline honesto e cada modo de vazamento; devolve metricas por fold.

    Com permute_labels=True, os rotulos sao permutados no nivel do paciente: um
    pipeline que ainda assim supera AUROC 0.5 esta medindo artefato, nao sinal.
    """
    modes = list(modes or LEAK_MODES.keys())
    frames = []
    for seed in seeds:
        yy = np.asarray(y).copy()
        if permute_labels:
            rng = np.random.default_rng(1000 + seed)
            g = np.asarray(groups)
            uniq = np.unique(g)
            por_paciente = {u: np.unique(yy[g == u]) for u in uniq}
            varia = [u for u, v in por_paciente.items() if len(v) > 1]
            if varia:
                raise ValueError(
                    "permute_labels=True exige que o rotulo seja constante dentro de cada "
                    f"paciente, e {len(varia)} paciente(s) tem rotulos diferentes entre suas "
                    "amostras (p.ex. tumor vs normal do mesmo individuo). Para essa tarefa o "
                    "controle de permutacao por paciente nao se aplica: use-o nas tarefas cujo "
                    "rotulo e uma propriedade do paciente, como subtipo ou desfecho.")
            mapping = dict(zip(uniq, rng.permutation([por_paciente[u][0] for u in uniq])))
            yy = np.array([mapping[gi] for gi in g])
            if len(np.unique(yy)) < 2:
                raise ValueError(
                    "a permutacao por paciente deixou uma unica classe; a tarefa nao tem "
                    "variacao de rotulo entre pacientes.")
        for mode in modes:
            frames.append(
                _run(X, yy, groups, batch, estimator, mode, seed, n_splits, k_features)
            )
    res = pd.concat(frames, ignore_index=True)
    base = res[res["mode"] == "honest"].set_index(["seed", "fold"])["auroc"]
    res["delta_auroc"] = res.apply(
        lambda r: r["auroc"] - base.get((r["seed"], r["fold"]), np.nan), axis=1
    )
    return res
