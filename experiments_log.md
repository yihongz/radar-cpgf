# Registro de experimentos

Validação: 5 repetições de holdout 80/20 dentro do treino, métrica Precision no top 0,5% contra as regras de suspeita. Split temporal com corte em 2025-08-01 (treino 168.480, teste 50.915). O teste foi usado uma única vez, no modelo final. Seed 42.

| Run | Modelo | Parâmetros | P@0,5% (média ± dp) | Teste | Decisão |
|---|---|---|---|---|---|
| run0 | baseline_zscore | `{}` | 0.142 ± 0.012 | . | piso de comparação |
| run1 | isolation_forest | `{"n_estimators": 100, "max_samples": 256}` | 0.941 ± 0.031 | **0.945** | escolhido: melhor média e custo baixo |
| run2 | isolation_forest | `{"n_estimators": 300, "max_samples": 256}` | 0.922 ± 0.020 | . | mais árvores, sem ganho |
| run3 | isolation_forest | `{"n_estimators": 100, "max_samples": 2048}` | 0.806 ± 0.031 | . | amostra maior por árvore piora a separação |
| run4 | isolation_forest | `{"n_estimators": 300, "max_samples": 2048}` | 0.802 ± 0.019 | . | mesmo caso do run3 |
| run5 | lof | `{"n_neighbors": 20}` | 0.376 ± 0.048 | . | meio do caminho |
| run6 | lof | `{"n_neighbors": 50}` | 0.323 ± 0.030 | . | vizinhança maior não ajudou |
| run7 | ocsvm_sgd | `{"nu": 0.01}` | 0.050 ± 0.024 | . | fronteira linear não descreve o padrão |
| run8 | ocsvm_sgd | `{"nu": 0.05}` | 0.045 ± 0.035 | . | mesmo caso do run7 |

Modelo final no teste: Precision@0,5% 0.945; AUC 0.809; 2.4% do valor financeiro no top 0,5%; Benford MAD 0.027 no topo contra 0.004 na base; sensibilidade só com fracionamento 0.102 (acaso 0.051). Arquivo em models/modelo_final_cpgf.joblib.