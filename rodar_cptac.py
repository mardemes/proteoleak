#!/usr/bin/env python3
"""
Roda os itens 1 a 4 da lista de pendencias, do download ao LaTeX pronto para colar.

Dois comandos, nesta ordem:

    python rodar_cptac.py explorar --coorte luad
    python rodar_cptac.py tudo     --coorte luad --subtype-col <COL> --outcome-col <COL>

O primeiro baixa a coorte e mostra as colunas clinicas disponiveis, para voce
escolher os alvos. O segundo roda o experimento, redesenha as duas figuras e
imprime a secao de dados, a Tabela 1 e os numeros do artigo, em LaTeX.
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")


def carregar(coorte, local_dir=None):
    from proteoleak.data import load_cptac_cohort
    print(f"\n[1/4] Carregando a coorte {coorte.upper()} ...", flush=True)
    X, meta = load_cptac_cohort(coorte, local_dir=local_dir)
    print(f"      {X.shape[0]} amostras x {X.shape[1]} proteinas")
    return X, meta


def descrever(X, meta):
    pares = int((meta.groupby("patient").size() >= 2).sum())
    d = dict(
        amostras=len(meta), proteinas=X.shape[1],
        pacientes=int(meta["patient"].nunique()), pares=pares,
        plexes=int(pd.Series(meta["plex"]).nunique()),
        ausente=100 * float(X.isna().mean().mean()),
        prot_meio=int((X.isna().mean() > 0.5).sum()),
        plex_real=bool(meta.attrs.get("plex_is_real", False)),
    )
    print(f"      {d['pacientes']} pacientes, {d['pares']} com amostra pareada")
    print(f"      {d['plexes']} lotes ({'metadado real' if d['plex_real'] else 'PROXY sequencial'})")
    print(f"      {d['ausente']:.1f}% de valores ausentes; "
          f"{d['prot_meio']} proteinas ausentes em mais da metade das amostras")
    return d


def mostrar_colunas(meta, maximo=40):
    print("\n[2/4] Colunas clinicas utilizáveis (2 a 8 categorias, poucos faltantes):\n")
    bons = []
    for c in meta.columns:
        if c in ("patient", "tissue", "plex"):
            continue
        s = meta[c].dropna()
        n = s.nunique()
        if 2 <= n <= 8 and len(s) >= 0.7 * len(meta):
            vc = s.value_counts()
            bons.append((c, n, len(s)))
            print(f"  {c!r}  ({n} categorias, {len(s)} preenchidas)")
            print(f"      {dict(list(vc.items())[:6])}")
    if not bons:
        print("  Nenhuma coluna obvia. Colunas existentes:")
        print(" ", list(meta.columns)[:maximo])
    print("\n  Escolha uma para --subtype-col e outra para --outcome-col.")
    print("  Prefira categorias balanceadas: 90/10 nao da para treinar.")
    return bons


def experimento(X, meta, args):
    from proteoleak.core import leakage_delta
    from run_experiment import models, build_task, attribution_stability

    print(f"\n[3/4] Rodando a ablacao ({args.seeds} sementes). "
          "Pode levar de minutos a uma hora.", flush=True)
    linhas, perm_linhas = [], []
    for seed in range(args.seeds):
        for task in args.tasks:
            try:
                Xt, yt, gt, bt = build_task(X, meta, task, args.subtype_col, args.outcome_col,
                                            args.subtype_pos, args.outcome_pos)
            except KeyError as e:
                print(f"      pulando {task}: {e}"); continue
            if len(np.unique(yt)) < 2:
                print(f"      pulando {task}: so uma classe"); continue
            for nome, est in models(seed).items():
                r = leakage_delta(Xt, yt, gt, est, batch=bt, seeds=(seed,))
                r["task"], r["model"], r["cohort"] = task, nome, args.coorte
                linhas.append(r)
            # o controle de permutacao so vale onde o rotulo e do paciente, nao da amostra
            constante = all(len(np.unique(yt[gt == u])) == 1 for u in np.unique(gt))
            if constante:
                p = leakage_delta(Xt, yt, gt, models(seed)["logreg_l1"], batch=bt,
                                  seeds=(seed,), permute_labels=True)
                p["task"], p["model"], p["cohort"] = task, "logreg_l1", args.coorte
                perm_linhas.append(p)
            elif seed == 0:
                print(f"      ({task}: rotulo varia dentro do paciente, "
                      "controle de permutacao nao se aplica)")
            print(f"      semente {seed}, tarefa {task}: ok", flush=True)

    os.makedirs(args.out, exist_ok=True)
    res = pd.concat(linhas, ignore_index=True).rename(columns={"delta_auroc": "delta"})
    res.to_csv(f"{args.out}/ablacao.csv", index=False)
    perm = (pd.concat(perm_linhas, ignore_index=True) if perm_linhas
            else pd.DataFrame(columns=["task", "mode", "auroc"]))
    perm.to_csv(f"{args.out}/permutado.csv", index=False)
    print(f"      {len(res)} ajustes de modelo gravados em {args.out}/")
    return res, perm


def latex(d, vals_inf, vals_perm, args):
    print("\n[4/4] COLE ISTO NO OVERLEAF\n" + "=" * 70)
    plex_txt = ("assigned to {} multiplex batches as recorded in the sample metadata"
                .format(d["plexes"]) if d["plex_real"] else
                "assigned to {} sequential blocks used as a proxy for the multiplex "
                "batch, since the batch is not recorded in the distributed tables"
                .format(d["plexes"]))
    print(r"""
%% ---- substitua a subsecao 3.1 Data inteira por isto ----
\subsection{Data}

We used the CPTAC %s cohort, retrieved through the \texttt{cptac} data API
\citep{lindgren2021} on \todo{DATA DO DOWNLOAD} (package version
\todo{VERSAO}). The cohort comprises %d samples from %d patients, of whom %d
contribute a paired tumour and adjacent-normal sample, quantified over %d
proteins. Samples are %s. Missing values account for %.1f\%% of the matrix, and
%d proteins are missing in more than half the samples; proteins observed in
fewer than 30\%% of samples were discarded before analysis.
""" % (args.coorte.upper(), d["amostras"], d["pacientes"], d["pares"],
       d["proteinas"], plex_txt, d["ausente"], d["prot_meio"]))

    print(r"""%% ---- Tabela 1 ----
\begin{table}[ht]
\centering
\small
\begin{tabular}{lr}
\toprule
\textbf{Property} & \textbf{Value} \\
\midrule
Patients & %d \\
Samples & %d \\
Patients with a paired normal sample & %d \\
Proteins quantified & %d \\
Multiplex batches & %d%s \\
Missing values & %.1f\%% \\
Proteins missing in $>$50\%% of samples & %d \\
\bottomrule
\end{tabular}
\caption{Characteristics of the CPTAC %s cohort as analysed.}
\label{tab:cohort}
\end{table}
""" % (d["pacientes"], d["amostras"], d["pares"], d["proteinas"], d["plexes"],
       "" if d["plex_real"] else " (proxy)", d["ausente"], d["prot_meio"],
       args.coorte.upper()))

    print("%% ---- numeros para o resumo, resultados e discussao ----")
    for t, rot in [("outcome", "weak-signal outcome"), ("subtype", "subtype"),
                   ("tumor_vs_normal", "tumour vs normal")]:
        got = [(m, v) for (tt, m), v in vals_inf.items() if tt == t]
        if not got:
            continue
        print(f"%% {rot}:")
        for m, v in sorted(got, key=lambda kv: -kv[1][0]):
            print(f"%%   {m:<12} $+{v[0]:.3f}$ $[{v[1]:.3f}, {v[2]:.3f}]$"
                  .replace("$+-", "$-"))
    print("%% rotulos permutados:")
    for (t, m), v in sorted(vals_perm.items()):
        print(f"%%   {t:<16} {m:<12} {v[0]:.3f}")
    print("=" * 70)
    print("\nTroque tambem, no texto: cada numero citado no resumo, na secao 4 e")
    print("na discussao. Os valores velhos sao da coorte simulada.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("comando", choices=["explorar", "tudo"])
    ap.add_argument("--coorte", default="luad", help="luad, brca, coad, ucec ...")
    ap.add_argument("--local-dir", default=None, help="pasta com proteomics.tsv, se o download falhar")
    ap.add_argument("--subtype-col", default=None)
    ap.add_argument("--outcome-col", default=None)
    ap.add_argument("--subtype-pos", default=None, help="categoria positiva; as demais viram classe 0")
    ap.add_argument("--outcome-pos", default=None, help="categoria positiva; as demais viram classe 0")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tasks", nargs="*",
                    default=["tumor_vs_normal", "subtype", "outcome"])
    ap.add_argument("--out", default="resultados_cptac")
    args = ap.parse_args()

    X, meta = carregar(args.coorte, args.local_dir)
    d = descrever(X, meta)

    if args.comando == "explorar":
        mostrar_colunas(meta)
        print("\nAgora rode:\n  python rodar_cptac.py tudo --coorte %s "
              "--subtype-col <COL> --outcome-col <COL>\n" % args.coorte)
        return

    if not args.subtype_col or not args.outcome_col:
        print("\nERRO: passe --subtype-col e --outcome-col. "
              "Rode antes 'explorar' para ver as opcoes.\n")
        sys.exit(1)

    res, perm = experimento(X, meta, args)
    from proteoleak.figuras import figura_inflacao, figura_permutado
    vi = figura_inflacao(res, out="fig2_inflation_by_mode.png")
    vp = figura_permutado(perm, out="fig4_permuted_labels.png") if len(perm) else {}
    latex(d, vi, vp, args)


if __name__ == "__main__":
    main()
