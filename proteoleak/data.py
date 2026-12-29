"""
proteoleak.data — carga de coortes do CPTAC e simulador de controle.

load_cptac_cohort() tenta, nesta ordem:
  1. o pacote oficial `cptac` (pip install cptac)
  2. uma pasta local com as tabelas ja baixadas (--local-dir)
e levanta erro explicito se nenhuma via funcionar, em vez de devolver dado errado.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

__all__ = ["load_cptac_cohort", "simulate_cohort", "CANCER_CLASSES"]

# Nomes das classes do pacote cptac (v1.5.x). Confira com cptac.list_datasets().
CANCER_CLASSES = {
    "brca": "Brca",   # mama
    "luad": "Luad",   # adenocarcinoma de pulmao
    "coad": "Coad",   # colon
    "ucec": "Ucec",   # endometrio
    "hnscc": "Hnscc",
    "ccrcc": "Ccrcc",
}


def load_cptac_cohort(cancer="luad", source="umich", omics="proteomics",
                      local_dir=None, min_valid_frac=0.3):
    """Devolve (X, meta) de uma coorte do CPTAC.

    X    : DataFrame amostras x proteinas (log2), com NaN preservados.
    meta : DataFrame com patient, tissue (tumor/normal), plex (se disponivel)
           e as colunas clinicas que existirem.

    Parameters
    ----------
    cancer : 'brca' | 'luad' | 'coad' | 'ucec' | ...
    source : fonte dentro do CPTAC ('umich', 'bcm', 'washu', 'broad')
    local_dir : pasta com proteomics.tsv e clinical.tsv, se o download falhar
    min_valid_frac : descarta proteinas observadas em menos que esta fracao
    """
    if local_dir:
        X, meta = _load_local(local_dir)
    else:
        X, meta = _load_via_package(cancer, source, omics)

    keep = X.notna().mean() >= min_valid_frac
    X = X.loc[:, keep]

    if "tissue" not in meta.columns:
        # convencao do cptac: indice terminado em '.N' marca tecido normal
        meta["tissue"] = np.where(
            pd.Index(meta.index.astype(str)).str.endswith(".N"), "normal", "tumor"
        )
    if "patient" not in meta.columns:
        meta["patient"] = pd.Index(meta.index.astype(str)).str.replace(
            r"\.[NT]$", "", regex=True
        )
    # A tabela clinica so tem o ID do paciente, sem o ".N": a amostra normal herda
    # os dados clinicos do proprio paciente, como em simulate_cohort().
    clin = [c for c in meta.columns if c not in ("patient", "tissue", "plex")]
    if clin:
        meta[clin] = meta.groupby("patient")[clin].transform("first")
    if "plex" not in meta.columns:
        plex, is_real = _infer_plex(meta)
        meta["plex"] = plex
        meta.attrs["plex_is_real"] = is_real

    common = X.index.intersection(meta.index)
    return X.loc[common], meta.loc[common]


def _load_via_package(cancer, source, omics):
    import cptac  # noqa: F401

    cls = CANCER_CLASSES.get(cancer.lower())
    if cls is None:
        raise ValueError(f"coorte desconhecida: {cancer}")
    ds = getattr(cptac, cls)()
    X = ds.get_dataframe(omics, source)
    if isinstance(X.columns, pd.MultiIndex):           # (gene, id) -> gene
        X.columns = X.columns.get_level_values(0)
    X = X.groupby(level=0, axis=1).mean()
    meta = ds.get_clinical(source if source in ("mssm",) else "mssm")
    meta = meta.loc[:, ~meta.columns.duplicated()]     # ha nomes de coluna repetidos
    meta = meta.reindex(X.index)
    return X.astype(float), meta


def _load_local(local_dir):
    px = os.path.join(local_dir, "proteomics.tsv")
    cx = os.path.join(local_dir, "clinical.tsv")
    if not os.path.exists(px):
        raise FileNotFoundError(f"nao encontrei {px}")
    X = pd.read_csv(px, sep="\t", index_col=0).astype(float)
    meta = (
        pd.read_csv(cx, sep="\t", index_col=0)
        if os.path.exists(cx)
        else pd.DataFrame(index=X.index)
    )
    return X, meta.reindex(X.index)


def _infer_plex(meta, plex_size=11, strict=False):
    """Devolve o lote real quando existe. Sem metadado de lote, blocos sequenciais
    sao apenas um PROXY: a funcao avisa, e com strict=True recusa em vez de adivinhar.

    Se o seu artigo usa o proxy, isso precisa estar declarado nos metodos.
    O plex real do CPTAC esta no Proteomic Data Commons, nao no pacote cptac."""
    for col in ("tmt_plex", "plex", "batch", "Batch", "TMT_plex", "Experiment"):
        if col in meta.columns:
            return meta[col].to_numpy(), True
    if strict:
        raise KeyError(
            "nenhuma coluna de lote encontrada; passe --plex-col ou use strict=False "
            "para aceitar o proxy sequencial (e declare isso nos metodos)")
    warnings.warn(
        "LOTE NAO ENCONTRADO nos metadados: usando blocos sequenciais de "
        f"{plex_size} amostras como proxy. Declare isso nos metodos do artigo.",
        UserWarning, stacklevel=2)
    return (np.arange(len(meta)) // plex_size).astype(int), False


# --------------------------------------------------------------------------- #
# Simulador de controle: mesma estrutura, verdade conhecida
# --------------------------------------------------------------------------- #
def simulate_cohort(n_patients=120, n_prot=4000, plex_size=11, seed=0,
                    frac_paired=0.55, subtype_effect=0.45, outcome_effect=0.22):
    """Matriz proteomica sintetica com efeito de paciente, pares tumor/normal,
    lotes TMT e ausencia dependente da abundancia (MNAR)."""
    rng = np.random.default_rng(seed)
    pid = np.array([f"P{i:03d}" for i in range(n_patients)])
    subtype = rng.integers(0, 2, n_patients)
    outcome = rng.integers(0, 2, n_patients)
    paired = rng.random(n_patients) < frac_paired

    rows = []
    for i in range(n_patients):
        rows.append((pid[i], "tumor", subtype[i], outcome[i]))
        if paired[i]:
            rows.append((pid[i], "normal", subtype[i], outcome[i]))
    meta = pd.DataFrame(rows, columns=["patient", "tissue", "subtype", "outcome"])
    n = len(meta)
    meta["plex"] = (np.arange(n) // plex_size).astype(int)

    base = rng.normal(22, 1.6, n_prot)
    X = rng.normal(base, 0.55, size=(n, n_prot))

    pat_sig = {p: rng.normal(0, 0.9, n_prot) for p in pid}
    X += np.vstack([pat_sig[p] for p in meta["patient"]])

    tn_idx = rng.choice(n_prot, int(0.12 * n_prot), replace=False)
    X[np.ix_((meta["tissue"] == "tumor").to_numpy(), tn_idx)] += rng.normal(
        0, 1.5, len(tn_idx)
    )

    st_idx = rng.choice(n_prot, int(0.02 * n_prot), replace=False)
    X[np.ix_(meta["subtype"].to_numpy() == 1, st_idx)] += rng.normal(
        0, subtype_effect, len(st_idx)
    )

    oc_idx = rng.choice(n_prot, int(0.01 * n_prot), replace=False)
    X[np.ix_(meta["outcome"].to_numpy() == 1, oc_idx)] += rng.normal(
        0, outcome_effect, len(oc_idx)
    )

    for b in range(meta["plex"].nunique()):
        m = (meta["plex"] == b).to_numpy()
        X[m] += rng.normal(0, 0.7)
        X[m] *= rng.normal(1, 0.02)

    z = (X - X.mean()) / X.std()
    X = np.where(rng.random(X.shape) < 1 / (1 + np.exp(2.0 * (z + 0.8))), np.nan, X)

    return pd.DataFrame(X, columns=[f"PROT{i:04d}" for i in range(n_prot)]), meta
