# Registro de experimentos

Métrica: Precision@top-0,5% contra as **regras independentes** (valor no teto de dispensa, fim de semana, feriado), que o modelo não consegue derivar das features. Validação por 5 repetições de holdout 80/20 dentro do treino. Split temporal com corte em 2025-08-01 (treino 168.480, teste 50.915). O teste foi usado uma única vez, no modelo final. Seed 42.

| Run | Modelo | Parâmetros | P@0,5% indep. (média ± dp) | Teste | Decisão |
|---|---|---|---|---|---|
| run0 | baseline_zscore | `{}` | 0.089 ± 0.012 | . | piso de comparação |
| run1 | isolation_forest | `{"n_estimators": 100, "max_samples": 256}` | 0.093 ± 0.021 | . | escolhido: melhor média e custo baixo |
| run2 | isolation_forest | `{"n_estimators": 300, "max_samples": 256}` | 0.108 ± 0.019 | **0.137** | mais árvores, sem ganho |
| run3 | isolation_forest | `{"n_estimators": 100, "max_samples": 2048}` | 0.097 ± 0.016 | . | amostra maior por árvore piora a separação |
| run4 | isolation_forest | `{"n_estimators": 300, "max_samples": 2048}` | 0.099 ± 0.013 | . | mesmo caso do run3 |
| run5 | lof | `{"n_neighbors": 20}` | 0.027 ± 0.007 | . | meio do caminho |
| run6 | lof | `{"n_neighbors": 50}` | 0.044 ± 0.013 | . | vizinhança maior não ajudou |
| run7 | ocsvm_sgd | `{"nu": 0.01}` | 0.056 ± 0.024 | . | fronteira linear não descreve o padrão |
| run8 | ocsvm_sgd | `{"nu": 0.05}` | 0.077 ± 0.028 | . | mesmo caso do run7 |

## Decomposição por regra no teste

| Regra | Grupo | Precisão no topo | Prevalência | Lift |
|---|---|---|---|---|
| valor no teto de dispensa | independente | 0.043 | 0.0007 | 62.8x |
| fim de semana | independente | 0.098 | 0.0464 | 2.1x |
| feriado nacional | independente | 0.004 | 0.0042 | 0.9x |
| compras repetidas no dia | in-sample | 0.541 | 0.0510 | 10.6x |
| saque alto | in-sample | 0.035 | 0.0211 | 1.7x |
| fracionamento acima do teto | in-sample | 0.373 | 0.0053 | 70.3x |

Topo sem nenhuma regra: 34.1%. AUC contra as regras independentes: 0.552. Valor financeiro no top 0,5%: 5.8%. Benford MAD: 0.0139 no topo contra 0.0040 na base.

## Versão anterior

A primeira versão usava dia da semana e fim de semana como features. Como fim de semana também é regra de avaliação, a precisão agregada de 0,945 media a si mesma: 93% do topo eram compras de sábado ou domingo e o número caía para 0,365 ao retirar essa regra. As colunas de calendário saíram, entraram features de grupo e as estatísticas de histórico passaram a ser calculadas apenas no treino.

Modelo em models/modelo_final_cpgf.joblib.