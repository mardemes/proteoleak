#!/usr/bin/env python3
"""
Experimento principal do artigo ProteoLeak.

Uso tipico (dados reais do CPTAC, na sua maquina):

    python run_experiment.py --cohorts luad brca coad --seeds 5 --out resultados/

Se o download do CPTAC falhar, rode com a coorte de controle simulada:

    python run_experiment.py --simulate --seeds 5 --out resultados/

Gera:
    resultados/ablacao.csv          metricas por fold
    resultados/permutado.csv        controle de rotulo permutado
    resultados/resumo_delta.csv     delta de inflacao por modo
    resultados/atribuicao.csv       estabilidade das explicacoes
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from proteoleak.core import LEAK_MODES, leakage_delta  # noqa: E402
from proteoleak.data import load_cptac_cohort, simulate_cohort  # noqa: E402

warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402


def models(seed):
    return {
        "logreg_l1": LogisticRegression(
            penalty="l1", C=0.1, solver="liblinear", max_iter=2000, random_state=seed
        ),
        "hgb": HistGradientBoostingClassifier(
            max_iter=120, max_depth=3, learning_rate=0.1, random_state=seed
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(64,), max_iter=400, random_state=seed, early_stopping=True
        ),
    }


def build_task(X, meta, task, subtype_col=None, outcome_col=None,
               subtype_pos=None, outcome_pos=None):
    """Tres niveis de dificuldade: saturado, medio, fraco.

    Para dados reais, subtype_col e outcome_col sao OBRIGATORIAS: adivinhar a
    coluna clinica e exatamente o tipo de escolha silenciosa que este artigo
    critica. Passe --subtype-col e --outcome-col na linha de comando.
    """
    if task == "tumor_vs_normal":
        y = (meta["tissue"] == "tumor").to_numpy().astype(int)
        ok = np.ones(len(y), dtype=bool)
    else:
        col = subtype_col if task == "subtype" else outcome_col
        if col is None:
            col = "subtype" if task == "subtype" else "outcome"
            if col not in meta.columns:
                raise KeyError(
                    f"nenhuma coluna definida para a tarefa '{task}'. Passe "
                    f"--{task.replace('_','-')}-col com o nome exato da coluna clinica. "
                    f"Colunas disponiveis: {list(meta.columns)[:25]}")
        if col not in meta.columns:
            raise KeyError(f"coluna '{col}' nao existe. Disponiveis: {list(meta.columns)[:25]}")
        # ausentes sao descartados: factorize lhes da -1, que viraria classe 0
        ok = meta[col].notna().to_numpy()
        pos = subtype_pos if task == "subtype" else outcome_pos
        if pos is None:
            pos = pd.factorize(meta[col])[1][-1]
        y = (meta[col].astype(str) == str(pos)).to_numpy().astype(int)
        if y[ok].sum() == 0:
            raise ValueError(f"classe positiva {pos!r} nao existe em '{col}': "
                             f"{list(meta[col].dropna().unique())}")
        print(f"  tarefa {task}: coluna '{col}', classe positiva {pos!r}, prevalencia "
              f"{y[ok].mean():.1%} (n={int(ok.sum())})", flush=True)
    return (
        X[ok].reset_index(drop=True),
        np.asarray(y)[ok],
        meta.loc[ok, "patient"].to_numpy(),
        meta.loc[ok, "plex"].to_numpy(),
    )


def _guess(meta, candidates):
    for c in candidates:
        for col in meta.columns:
            if c.lower() in str(col).lower():
                return col
    raise KeyError(f"nenhuma coluna clinica util entre {candidates}; colunas: {list(meta.columns)[:20]}")


def attribution_stability(X, y, groups, seed=0, k=20):
    """Sobreposicao das k proteinas mais importantes entre honesto e vazado."""
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import SelectKBest, f_classif

    def top_features(mode):
        Xw = X.copy()
        if mode == "L3_select":
            tmp = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(Xw)
            sel = SelectKBest(f_classif, k=min(300, tmp.shape[1])).fit(tmp, y)
            cols = np.asarray(Xw.columns)[sel.get_support()]
            Xa = tmp[:, sel.get_support()]
            pipe = Pipeline([("sc", StandardScaler()),
                             ("clf", models(seed)["logreg_l1"])]).fit(Xa, y)
        else:
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("sc", StandardScaler()),
                ("fs", SelectKBest(f_classif, k=min(300, X.shape[1]))),
                ("clf", models(seed)["logreg_l1"]),
            ]).fit(X.to_numpy(), y)
            cols = np.asarray(X.columns)[pipe.named_steps["fs"].get_support()]
        coef = np.abs(pipe.named_steps["clf"].coef_.ravel())
        return list(cols[np.argsort(-coef)[:k]])

    honest = top_features("honest")
    rows = []
    for mode in ("L3_select", "L1_impute"):
        leaky = top_features(mode)
        rows.append(dict(mode=mode, overlap=len(set(honest) & set(leaky)) / k, k=k))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="*", default=["luad"])
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--local-dir", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tasks", nargs="*",
                    default=["tumor_vs_normal", "subtype", "outcome"])
    ap.add_argument("--subtype-col", default=None,
                    help="coluna clinica para a tarefa de subtipo (obrigatoria em dados reais)")
    ap.add_argument("--outcome-col", default=None,
                    help="coluna clinica para a tarefa de desfecho (obrigatoria em dados reais)")
    ap.add_argument("--out", default="resultados")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    all_rows, perm_rows, attr_rows = [], [], []

    for seed in range(args.seeds):
        for cohort in (["sim"] if args.simulate else args.cohorts):
            if args.simulate:
                X, meta = simulate_cohort(seed=seed)
            else:
                X, meta = load_cptac_cohort(cohort, local_dir=args.local_dir)
                print(f"[{cohort}] {X.shape[0]} amostras x {X.shape[1]} proteinas | "
                      f"{meta['patient'].nunique()} pacientes | "
                      f"{100*X.isna().mean().mean():.1f}% ausente", flush=True)

            for task in args.tasks:
                try:
                    Xt, yt, gt, bt = build_task(X, meta, task,
                                                args.subtype_col, args.outcome_col)
                except KeyError as e:
                    print(f"  pulando {task}: {e}")
                    continue
                if len(np.unique(yt)) < 2:
                    continue

                for mname, est in models(seed).items():
                    r = leakage_delta(Xt, yt, gt, est, batch=bt, seeds=(seed,))
                    r["task"], r["model"], r["cohort"] = task, mname, cohort
                    all_rows.append(r)

                p = leakage_delta(Xt, yt, gt, models(seed)["logreg_l1"], batch=bt,
                                  seeds=(seed,), permute_labels=True)
                p["task"], p["model"], p["cohort"] = task, "logreg_l1", cohort
                perm_rows.append(p)

                a = attribution_stability(Xt, yt, gt, seed=seed)
                a["task"], a["cohort"], a["seed"] = task, cohort, seed
                attr_rows.append(a)

    res = pd.concat(all_rows, ignore_index=True)
    res.to_csv(f"{args.out}/ablacao.csv", index=False)
    pd.concat(perm_rows, ignore_index=True).to_csv(f"{args.out}/permutado.csv", index=False)
    pd.concat(attr_rows, ignore_index=True).to_csv(f"{args.out}/atribuicao.csv", index=False)

    resumo = (res.groupby(["task", "mode"])["delta_auroc"]
                 .agg(mediana="median", q05=lambda s: s.quantile(.05),
                      q95=lambda s: s.quantile(.95), n="size").round(4))
    resumo.to_csv(f"{args.out}/resumo_delta.csv")
    print("\nDelta de inflacao de AUROC (mediana por tarefa e modo):")
    print(resumo.to_string())
    print(f"\nArquivos em {args.out}/")


if __name__ == "__main__":
    main()
