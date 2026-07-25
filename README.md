# Radar CPGF

Painel de priorização de auditoria para os gastos do Cartão de Pagamento do Governo
Federal (CPGF). Um modelo de detecção de anomalias aprende o padrão de compra dos órgãos
e ordena as transações da mais atípica para a mais comum. São mais de 200 mil transações
em dois anos de fatura; ninguém revisa isso na mão, então o painel aponta por onde começar.

Ponto importante: transação atípica não é fraude. O sistema monta uma fila de prioridade
para revisão humana, nada além disso.

## Dados

Fonte oficial: [Portal da Transparência, CGU](https://portaldatransparencia.gov.br/download-de-dados/historico/cpgf),
faturas mensais do CPGF. Acesso em 30/06/2026, período de mai/2023 a nov/2025 (extratos
de 2024 e 2025).

Os arquivos brutos somam perto de 80 MB e por isso não estão versionados. Para baixar:

```
python -m src.download 2024 2025
```

O repositório inclui uma amostra pontuada com 30 mil transações (`data/sample/`), o
suficiente para o painel funcionar sem nenhum download.

## Como executar

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

Para reproduzir a análise completa, baixe os dados (comando acima) e rode os notebooks
na ordem: `01_eda`, `02_modelagem`, `03_interpretabilidade`.

## Estrutura

```
app/            painel Streamlit (panorama, fila de auditoria, modelo e caso novo)
data/sample/    amostra pontuada usada pelo painel
models/         modelo final, histórico do treino e metadados
notebooks/      EDA, experimentos e explicabilidade SHAP
src/            download, limpeza, regras de auditoria, modelos e SHAP
```

## Como o resultado é medido

Não existe rótulo público de fraude, então a avaliação usa seis regras clássicas de
auditoria como referência. Elas nunca entram no treino e estão separadas em dois grupos,
porque a distinção muda completamente a leitura dos números:

**Independentes.** O modelo não recebe nenhuma coluna capaz de reconstruí-las, então a
concordância do topo com elas é evidência de descoberta.

| Regra | Precisão no topo 0,5% | Prevalência | Lift |
|---|---|---|---|
| Valor no teto de dispensa (R$ 7.200 a R$ 8.000) | 0,043 | 0,0007 | **62,8x** |
| Fim de semana | 0,098 | 0,0464 | 2,1x |
| Feriado nacional | 0,004 | 0,0042 | 0,9x |

**In-sample.** Derivam das features de grupo e do indicador de saque. Mostram que o modelo
usa o sinal que recebeu, e não valem como prova de descoberta.

| Regra | Precisão no topo 0,5% | Prevalência | Lift |
|---|---|---|---|
| Fracionamento acima do teto | 0,373 | 0,0053 | 70,3x |
| Três ou mais compras no fornecedor no dia | 0,541 | 0,0510 | 10,6x |
| Saque alto | 0,035 | 0,0211 | 1,7x |

Além disso: **34% do topo não é explicado por nenhuma regra**, que é onde o modelo agrega
valor sobre um filtro; o top 0,5% concentra 5,8% do valor financeiro; e a Lei de Benford,
que não passa nem pelas features nem pelas regras, mostra desvio de 0,0139 no topo contra
0,0040 na base.

O destaque é a primeira linha: o modelo coloca compras coladas no teto de dispensa de
licitação no topo da fila 63 vezes mais do que o acaso, **sem receber nenhuma informação
sobre esse limite legal**.

## Comparação de métodos

Seleção por Precision@0,5% nas regras independentes, com cinco repetições de holdout
dentro do treino. Registro completo em `experiments_log.md`.

| Método | Precisão (validação) |
|---|---|
| Baseline (z-score robusto no valor) | 0,089 ± 0,012 |
| LOF (50 vizinhos) | 0,044 ± 0,013 |
| One-Class SVM linear (nu 5%) | 0,077 ± 0,028 |
| Isolation Forest (300 árvores, max_samples 256) | 0,108 ± 0,019 |

A distância entre o melhor método e a baseline encolheu bastante depois da correção, o que
é esperado: sem o atalho do calendário, a tarefa ficou genuinamente difícil. O ganho real
do Isolation Forest aparece no que a validação agregada não mostra, ou seja, na detecção
de fracionamento e nos achados fora de qualquer regra.

## Correção de uma versão anterior

A primeira versão usava dia da semana e fim de semana como features. Como fim de semana
também é uma das regras de avaliação, a métrica media a si mesma: 93% do topo eram compras
de sábado ou domingo, a precisão agregada aparecia como 0,945 e caía para 0,365 assim que
a regra saía da conta.

Três mudanças corrigiram o problema. As colunas de calendário saíram das features. Entraram
features de grupo (tamanho, soma e intervalo das compras do mesmo portador no mesmo
fornecedor no dia), que deram ao modelo o sinal do fracionamento: o padrão saiu de lift
1,2x para 70x no topo. E as estatísticas de portador e órgão passaram a ser calculadas
apenas no período de treino, porque antes vinham da base inteira e o treino enxergava o
período de teste.

## Limitações

- Atípico não é fraude; a decisão final é de quem audita.
- As métricas medem concordância com sinais de suspeita, não taxa real de fraude.
- Três regras são in-sample por construção: mostram uso do sinal, não descoberta.
- Treino cobre mai/2023 a jul/2025 e exige retreino conforme o padrão de gasto muda.
- Modelo único para todos os órgãos: um órgão com padrão próprio legítimo pode ficar
  sobre-representado no topo.
- Transações sigilosas (23% do publicado) não têm data nem portador e ficam fora.

## Autor

Paulo Almeida, disciplina Projeto Integrado (Ciência de Dados).
