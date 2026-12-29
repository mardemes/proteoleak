"""Figuras e tabela-resumo do artigo (L1 a L5). Uso: python analises_extra/figuras_artigo.py <pasta_figuras> <pasta_dados>"""
import sys, os, glob
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, RAIZ)
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from proteoleak.figuras import ci, _style, LAB, COL, MARK, plt
F, D = sys.argv[1:3]; O = f"{RAIZ}/resultados_cptac"
NOME = {"tumor_vs_normal": "Tumour vs normal (saturated)", "subtype": "Histological grade, G3 vs rest", "outcome": "Stage I vs II–IV"}
MODOS = ["L3_select", "L4_smote", "L5_subject", "L2_scale", "L1_impute"]
def desenha(v, tasks, modos, xlabel, ref, out):
    _style(); fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
    yp = np.arange(len(modos))[::-1]
    for t, o in zip(tasks, np.linspace(.24, -.24, len(tasks))):
        a = np.array([v[t, m] for m in modos])
        ax.errorbar(a[:, 0], yp + o, xerr=[a[:, 0]-a[:, 1], a[:, 2]-a[:, 0]], fmt=MARK[t], color=COL[t], ms=5, lw=0, elinewidth=1.3, capsize=2.5, label=NOME[t])
    ax.axvline(ref, color="#777777", lw=.9, ls="--", zorder=0); ax.set_yticks(yp, [LAB[m] for m in modos])
    ax.set_xlabel(xlabel); ax.margins(x=.08, y=.1); ax.grid(axis="x", color="#E8E8E8", lw=.6); ax.set_axisbelow(True)
    fig.legend(loc="outside lower center", ncols=len(tasks)); fig.savefig(f"{F}/{out}"); plt.close(fig)
a = pd.read_csv(f"{O}/ablacao.csv"); L = []; vi = {}; vp = {}
for t in NOME:
    for m in MODOS:
        s = a[(a.task == t) & (a["mode"] == m)]; vi[t, m] = ci(s.delta)
        ps = s.groupby("seed").delta.median()
        L.append(dict(analise="inflacao_mediana", task=t, mode=m, valor=vi[t, m][0], ic_inf=vi[t, m][1], ic_sup=vi[t, m][2], n=len(s), min_por_semente=ps.min(), max_por_semente=ps.max()))
p = pd.concat(map(pd.read_csv, sorted(glob.glob(f"{O}/perm20_*.csv"))))
p.to_csv(f"{D}/permutado_20.csv", index=False)
for (t, m), s in p.groupby(["task", "mode"]):
    x = s.groupby("seed").auroc.mean(); h = tdist.ppf(.975, len(x)-1)*x.std()/len(x)**.5
    vp[t, m] = (x.mean(), x.mean()-h, x.mean()+h)
    L.append(dict(analise="permutado_media", task=t, mode=m, valor=x.mean(), ic_inf=x.mean()-h, ic_sup=x.mean()+h, n=len(x)))
desenha(vi, list(NOME), MODOS, "Inflation of AUROC relative to the honest pipeline", 0, "fig2_inflation_by_mode.png")
desenha(vp, ["subtype", "outcome"], ["honest"]+MODOS, "AUROC with labels permuted across patients (dashed: chance)", .5, "fig4_permuted_labels.png")
r = pd.DataFrame(L).round(4); r.to_csv(f"{D}/resumo_artigo.csv", index=False); print(r.to_string())
