# ProteoLeak

Auditoria controlada de vazamento de dados (*data leakage*) em aprendizado de máquina
sobre proteômica clínica. Mede **quanto** cada modo de vazamento infla o desempenho
aparente, com ablação de um modo por vez e tudo o mais mantido fixo.

Seis modos auditados:

| Código | Modo | Específico de proteômica |
| --- | --- | --- |
| L1 | Imputação ajustada na matriz completa antes da divisão | parcialmente |
| L2 | Normalização/escala ajustada antes da divisão | não |
| L3 | Seleção de atributos usando os rótulos de toda a coorte | não |
| L4 | Balanceamento sintético (SMOTE) antes da divisão | não |
| **L5** | **Divisão por amostra: tumor e normal do mesmo paciente em lados opostos** | **sim** |
| **L6** | **Correção de lote TMT ajustada na coorte inteira** | **sim** |

L5 e L6 são a contribuição nova: auditorias feitas sobre transcriptômica não os alcançam.

## Instalação

Testado com Python 3.10 (o código usa recursos removidos no pandas 3).

```bash
git clone https://github.com/mardemes/proteoleak
cd proteoleak
pip install --only-binary=:all: -r requirements.txt
```

## Reproduzir o artigo (CPTAC LUAD)

```bash
python rodar_cptac.py explorar --coorte luad
python rodar_cptac.py tudo --coorte luad --subtype-col histologic_grade --subtype-pos "G3 Poorly differentiated" --outcome-col tumor_stage_pathological --outcome-pos "Stage I"
python analises_extra/extra.py perm subtype 0 20
python analises_extra/extra.py perm outcome 0 20
python analises_extra/extra.py estab
mkdir figuras dados
python analises_extra/figuras_artigo.py figuras dados
```

Nos resultados, `subtype` é o grau histológico (G3 contra o resto) e `outcome` é o
estágio (I contra II–IV). A amostra normal herda os dados clínicos do paciente.

**L6 não é estimado no artigo.** O pacote `cptac` não traz o lote TMT, e o código usa então
blocos sequenciais, que nesta coorte se confundem com o tecido. Não interprete as linhas
`L6_batch` sem o lote real.

## Coorte simulada

```bash
python run_experiment.py --simulate --tasks subtype outcome --seeds 5 --out resultados/
```

Se o download do CPTAC falhar, use `--local-dir` com uma pasta que contenha
`proteomics.tsv` (amostras × proteínas) e `clinical.tsv` com o mesmo índice.

## API

```python
from proteoleak.core import audit_split, honest_cv, leakage_delta

# 1. laudo de uma divisão que você já tem
audit_split(train_idx, test_idx, groups=patient_ids, batch=plex, X=X)
# -> {'subject_leak': True, 'shared_patients': ['C3L-00001'], 'verdict': 'LEAK DETECTED'}

# 2. validação cruzada correta
honest_cv(X, y, groups=patient_ids, estimator=clf, batch=plex)

# 3. quanto cada modo infla o SEU pipeline
leakage_delta(X, y, groups=patient_ids, estimator=clf, batch=plex, seeds=range(5))
```

## Controle de rótulo permutado

`leakage_delta(..., permute_labels=True)` permuta os rótulos **no nível do paciente**.
Um pipeline honesto deve cair para AUROC ≈ 0,5. Um pipeline que permanece acima disso
está medindo artefato, não sinal biológico. É o experimento que encerra a discussão
com revisores.

## Citação

Se este código for útil, cite o artigo associado e o pacote `cptac`, que é a via
oficial de acesso aos dados.

## Licença

MIT.
