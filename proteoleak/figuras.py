"""Redesenha as duas figuras do artigo a partir dos CSVs de resultado.

    python -m proteoleak.figuras resultados/

Usa so matplotlib: roda na sua maquina sem nada do ambiente em que foi criado.
"""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = {"L1_impute": "L1 Imputation", "L2_scale": "L2 Scaling",
       "L3_select": "L3 Feature selection", "L4_smote": "L4 Class balancing",
       "L5_subject": "L5 Subject (paired samples)", "L6_batch": "L6 Batch (TMT plex)",
       "honest": "Honest pipeline"}
TASKLAB = {"tumor_vs_normal": "Tumour vs normal (saturated)",
           "subtype": "Subtype (intermediate)", "outcome": "Outcome (weak)"}
COL = {"tumor_vs_normal": "#9E9E9E", "subtype": "#5B8FC9", "outcome": "#C8102E"}
MARK = {"tumor_vs_normal": "s", "subtype": "^", "outcome": "o"}
ORDER = ["L5_subject", "L3_select", "L4_smote", "L6_batch", "L2_scale", "L1_impute"]


def _style():
    plt.rcParams.update({
        "figure.dpi": 400, "savefig.dpi": 400, "savefig.bbox": "tight",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "axes.titlelocation": "left", "pdf.fonttype": 42,
    })


def ci(v, n=4000, seed=7):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    rng = np.random.default_rng(seed)
    bs = np.median(rng.choice(v, (n, len(v)), replace=True), axis=1)
    return np.median(v), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def figura_inflacao(res, out="fig2_inflation_by_mode.png"):
    """Figura 1 do artigo: delta de inflacao por modo e por tarefa."""
    base = res[res["mode"] == "honest"].set_index(["seed", "task", "model", "fold"])["auroc"]
    res = res.copy()
    res["delta"] = res.apply(
        lambda r: r["auroc"] - base.get((r.seed, r.task, r.model, r.fold), np.nan), axis=1)

    tasks = [t for t in ["tumor_vs_normal", "subtype", "outcome"] if t in set(res.task)]
    modes = [m for m in ORDER if m in set(res["mode"])]
    vals = {(t, m): ci(res[(res.task == t) & (res["mode"] == m)]["delta"].values)
            for t in tasks for m in modes}

    print("\nDELTA DE INFLACAO (mediana [IC95]) -- confira contra o texto do artigo")
    for t in tasks:
        print(f"  {t}:")
        for m in modes:
            v = vals[(t, m)]
            print(f"    {m:<12} {v[0]:+.3f}  [{v[1]:+.3f}, {v[2]:+.3f}]")

    _style()
    fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
    ypos = np.arange(len(modes))[::-1]
    off = dict(zip(tasks, np.linspace(0.26, -0.26, len(tasks))))
    for t in tasks:
        m = [vals[(t, k)][0] for k in modes]
        lo = [vals[(t, k)][0] - vals[(t, k)][1] for k in modes]
        hi = [vals[(t, k)][2] - vals[(t, k)][0] for k in modes]
        ax.errorbar(m, ypos + off[t], xerr=[lo, hi], fmt=MARK.get(t, "o"),
                    color=COL.get(t, "#444444"), ms=5, lw=0, elinewidth=1.3,
                    capsize=2.5, label=TASKLAB.get(t, t))
    ax.axvline(0, color="#999999", lw=0.8, zorder=0)
    ax.set_yticks(ypos); ax.set_yticklabels([LAB[k] for k in modes])
    ax.set_xlabel("Inflation of AUROC relative to the honest pipeline")
    ax.set_title("Supervised and subject-level leakage inflate; "
                 "unsupervised preprocessing does not")
    ax.margins(x=0.08, y=0.12)
    ax.grid(axis="x", color="#E8E8E8", lw=0.6, zorder=0)
    fig.legend(loc="outside lower center", ncols=min(3, len(tasks)))
    fig.savefig(out); plt.close(fig)
    print(f"  -> {out}")
    return vals


def figura_permutado(perm, out="fig4_permuted_labels.png"):
    """Figura 2 do artigo: AUROC com rotulos permutados por paciente."""
    tasks = [t for t in ["subtype", "outcome"] if t in set(perm.task)]
    modes = ["honest"] + [m for m in ORDER if m in set(perm["mode"])]
    vals = {(t, m): ci(perm[(perm.task == t) & (perm["mode"] == m)]["auroc"].values)
            for t in tasks for m in modes}

    print("\nROTULOS PERMUTADOS -- AUROC (esperado 0,50 no pipeline honesto)")
    for t in tasks:
        print(f"  {t}: " + ", ".join(f"{m}={vals[(t,m)][0]:.3f}" for m in modes))

    _style()
    fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
    ypos = np.arange(len(modes))[::-1]
    off = dict(zip(tasks, np.linspace(0.16, -0.16, len(tasks))))
    for t in tasks:
        m = [vals[(t, k)][0] for k in modes]
        lo = [vals[(t, k)][0] - vals[(t, k)][1] for k in modes]
        hi = [vals[(t, k)][2] - vals[(t, k)][0] for k in modes]
        ax.errorbar(m, ypos + off[t], xerr=[lo, hi], fmt=MARK.get(t, "o"),
                    color=COL.get(t, "#444444"), ms=5, lw=0, elinewidth=1.3,
                    capsize=2.5, label=TASKLAB.get(t, t))
    ax.axvline(0.5, color="#C8102E", lw=1.0, ls="--", zorder=0)
    ax.text(0.503, len(modes) - 0.55, "chance", color="#6B6B6B", fontsize=7, va="center")
    ax.set_yticks(ypos); ax.set_yticklabels([LAB[k] for k in modes])
    ax.set_xlabel("AUROC with labels permuted across patients")
    ax.set_title("Under permuted labels, a leaky pipeline still beats chance")
    ax.margins(x=0.08, y=0.10)
    ax.grid(axis="x", color="#E8E8E8", lw=0.6, zorder=0)
    fig.legend(loc="outside lower center", ncols=min(2, len(tasks)))
    fig.savefig(out); plt.close(fig)
    print(f"  -> {out}")
    return vals


def main(pasta="resultados"):
    res = pd.read_csv(f"{pasta}/ablacao.csv")
    figura_inflacao(res)
    try:
        figura_permutado(pd.read_csv(f"{pasta}/permutado.csv"))
    except FileNotFoundError:
        print("  (sem permutado.csv: figura 2 nao gerada)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "resultados")
