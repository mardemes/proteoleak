"""Analises complementares do artigo na coorte LUAD.
   python analises_extra/extra.py perm <subtype|outcome> <primeira> <ultima+1>
   python analises_extra/extra.py estab
Permutacao: 20 permutacoes por paciente, regressao logistica L1.
Estabilidade: sobreposicao media, entre pares de folds, das 20 proteinas de maior |coef|."""
import sys, os, itertools, warnings
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, RAIZ)
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from proteoleak.core import leakage_delta
from proteoleak.data import load_cptac_cohort
from run_experiment import models, build_task
OUT = os.path.join(RAIZ, "resultados_cptac"); os.makedirs(OUT, exist_ok=True)
A = ("histologic_grade", "tumor_stage_pathological", "G3 Poorly differentiated", "Stage I")
MODOS = ["honest", "L1_impute", "L2_scale", "L3_select", "L4_smote", "L5_subject"]
X, meta = load_cptac_cohort("luad")
if sys.argv[1] == "perm":
    t, a, b = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    Xt, y, g, bt = build_task(X, meta, t, *A)
    L = []
    for s in range(a, b):
        r = leakage_delta(Xt, y, g, models(s)["logreg_l1"], batch=bt, seeds=(s,), modes=MODOS, permute_labels=True)
        r["task"] = t; L.append(r)
    pd.concat(L).to_csv(f"{OUT}/perm20_{t}_{a:02d}.csv", index=False)
else:
    L = []
    for t in ("subtype", "outcome"):
        Xt, y, g, _ = build_task(X, meta, t, *A); V = Xt.to_numpy(); nomes = np.asarray(Xt.columns)
        cheio = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(V)
        glob = SelectKBest(f_classif, k=300).fit(cheio, y).get_support(indices=True)
        for s in range(5):
            top = {"honest": [], "L3_select": []}
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(V, y, g):
                p = Pipeline([("i", SimpleImputer(strategy="median", keep_empty_features=True)), ("s", StandardScaler()),
                              ("f", SelectKBest(f_classif, k=300)), ("c", models(s)["logreg_l1"])]).fit(V[tr], y[tr])
                q = Pipeline([("s", StandardScaler()), ("c", models(s)["logreg_l1"])]).fit(cheio[tr][:, glob], y[tr])
                for m, c, idx in (("honest", p["c"], p["f"].get_support(indices=True)), ("L3_select", q["c"], glob)):
                    w = np.abs(c.coef_.ravel()); o = np.argsort(-w)[:20]
                    top[m].append((set(idx[o]), int((w > 0).sum())))
            for m, v in top.items():
                L.append(dict(task=t, mode=m, seed=s, overlap=np.mean([len(a[0] & b[0])/20 for a, b in itertools.combinations(v, 2)]),
                              min_nonzero=min(n for _, n in v)))
    d = pd.DataFrame(L); d.to_csv(f"{OUT}/estabilidade.csv", index=False)
    print(d.groupby(["task", "mode"]).agg(overlap=("overlap","mean"), lo=("overlap","min"), hi=("overlap","max"), nz=("min_nonzero","min")).round(3))
