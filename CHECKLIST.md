# PROBE-ML — lista de verificação para ML em proteômica clínica

*Proteomics Benchmarking and Evaluation checklist for Machine Learning*

Dez itens. Cada artigo que aplica aprendizado de máquina a dados de proteômica
clínica deveria poder responder "sim" a todos, ou declarar por que não.

## Divisão dos dados

1. **Divisão por paciente, não por amostra.** Todas as amostras de um mesmo
   indivíduo (tumor, normal pareado, réplicas técnicas, coletas em tempos
   diferentes) estão no mesmo lado da divisão?
   → `StratifiedGroupKFold(groups=patient_id)`, nunca `StratifiedKFold`.

2. **Lote declarado.** A alocação de amostras em lotes (TMT plex, corrida,
   instrumento, data) foi reportada, e a divisão foi checada contra confusão
   entre lote e rótulo?

3. **Validação externa.** Há pelo menos uma coorte independente, ou está
   declarado que o desempenho reportado é apenas interno?

## Pré-processamento

4. **Imputação dentro do fold.** O imputador foi ajustado só no treino de cada
   fold? Valores ausentes em proteômica são MNAR e a imputação global vaza
   informação do teste.

5. **Normalização dentro do fold.** Escala, quantis, mediana global e correção
   de lote foram ajustadas só no treino?

6. **Seleção de atributos dentro do fold.** Nenhum teste diferencial, ranking ou
   painel de biomarcadores foi calculado usando os rótulos da coorte inteira?

7. **Balanceamento dentro do fold.** SMOTE ou qualquer oversampling foi aplicado
   só depois da divisão?

## Avaliação

8. **Controle de rótulo permutado.** O pipeline foi rodado com rótulos
   permutados no nível do paciente, e o desempenho caiu para o acaso?

9. **Linha de base simples.** O modelo ômico foi comparado a uma linha de base
   clínica (idade, sexo, estágio) e a atributos escolhidos ao acaso?

10. **Métricas além da AUROC.** AUPRC, acurácia balanceada e calibração foram
    reportadas, com a prevalência das classes declarada?

## Como declarar conformidade

> "Este estudo segue a lista PROBE-ML. Itens 1–10 atendidos; o item 3 não se
> aplica porque não há coorte externa disponível para este tecido."

## Verificação automática

```python
from proteoleak.core import audit_split
audit_split(train_idx, test_idx, groups=patient_id, batch=plex, X=X)
```
