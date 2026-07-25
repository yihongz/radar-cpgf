# Registro de experimentos

Validação por 5 repetições de holdout dentro do treino, com divisão por dia para não quebrar grupos de compras. Split por data de publicação da fatura: treino até o extrato 202507, teste depois, encerrado em out/2025. Piso de materialidade de R$ 200. Seed 42.

| Run | Modelo | Parâmetros | P@0,5% (média ± dp) | Decisão |
|---|---|---|---|---|
| run0 | baseline_zscore | `{}` | 0.261 ± 0.066 | piso de comparação |
| run1 | isolation_forest | `{"n_estimators": 100, "max_samples": 256}` | 0.993 ± 0.010 | escolhido: melhor média na validação |
| run2 | isolation_forest | `{"n_estimators": 300, "max_samples": 256}` | 0.990 ± 0.009 | escolhido |
| run3 | isolation_forest | `{"n_estimators": 100, "max_samples": 2048}` | 0.929 ± 0.037 | amostra maior por árvore |
| run4 | isolation_forest | `{"n_estimators": 300, "max_samples": 2048}` | 0.941 ± 0.028 | combinação mais pesada |
| run5 | lof | `{"n_neighbors": 20}` | 0.226 ± 0.060 | vizinhança pequena |
| run6 | lof | `{"n_neighbors": 50}` | 0.307 ± 0.069 | vizinhança maior |
| run7 | ocsvm_sgd | `{"nu": 0.01}` | 0.095 ± 0.049 | fronteira linear, nu 1% |
| run8 | ocsvm_sgd | `{"nu": 0.05}` | 0.124 ± 0.083 | fronteira linear, nu 5% |

## Teste de reconstrução

Quanto cada regra de avaliação é derivável das features do modelo. AUC alta significa que concordar com a regra não é descoberta.

| Regra | AUC de reconstrução | Leitura |
|---|---|---|
| r1_teto | 0.421 | pouco derivável a partir das features |
| r2_fim_de_semana | 0.766 | parcialmente derivável |
| r3_fracionamento | 1.0 | reconstruível: a regra é praticamente uma função das features |
| r4_saque_alto | 0.996 | reconstruível: a regra é praticamente uma função das features |
| r5_frac_forte | 0.996 | reconstruível: a regra é praticamente uma função das features |

## Baselines univariados no teste

| Ordenado por | Precisão no topo |
|---|---|
| valor | 0.223 |
| n_par_dia | 1.000 |
| n_portador_dia | 0.459 |
| valor_vs_media_orgao | 0.236 |

Ordenar por `n_par_dia` satura a métrica agregada porque a regra de fracionamento é essa coluna. Por isso a precisão agregada não é usada como resultado principal.

## Onde o modelo tem papel próprio

As regras alcançam 9.6% do teste. Entre os 90.4% restantes, o topo do modelo tem valor mediano de R$ 492.47 contra R$ 550.00 do grupo, concentra 1.9% do dinheiro, tem desvio de Benford de 0.0712 contra 0.0283 e coincide em apenas 13% com uma ordenação por valor bruto.

## Estabilidade entre sementes

Precisão média 0.959 com desvio 0.028; sobreposição média do topo entre sementes 74% (mínima 63%).

## Versões anteriores

A primeira versão usava dia da semana e fim de semana como features, e como fim de semana também é regra de avaliação a precisão de 0,945 media a si mesma: 93% do topo eram compras de sábado. A segunda tirou o calendário, mas congelava o histórico no treino, o que fazia 43% do topo ser portador estreante. Esta versão conta o histórico as-of, corta por data de publicação da fatura, preserva compras repetidas no mesmo dia (que a deduplicação antiga apagava) e mede a derivabilidade de cada regra.

Modelo em models/modelo_final_cpgf.joblib.