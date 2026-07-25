# Radar CPGF

Priorização de auditoria para os gastos do Cartão de Pagamento do Governo Federal. Um
modelo de detecção de anomalias ordena as transações da mais atípica para a mais comum,
para responder uma pergunta operacional: se a capacidade de revisão é de 0,5% do volume,
quais compras entram nessa fila?

Transação atípica não é fraude. A saída é uma fila de prioridade para revisão humana.

## Dados

Fonte oficial: [Portal da Transparência, CGU](https://portaldatransparencia.gov.br/download-de-dados/historico/cpgf),
faturas mensais do CPGF. Acesso em 30/06/2026, extratos de 2024 e 2025.

Os arquivos brutos somam perto de 80 MB e não estão versionados. Para baixar:

```
python -m src.download 2024 2025
```

O repositório inclui uma amostra pontuada (`data/sample/`), suficiente para o painel
funcionar sem nenhum download.

## Como executar

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

Para reproduzir a análise, baixe os dados e rode os notebooks na ordem: `01_eda`,
`02_modelagem`, `03_interpretabilidade`.

## Estrutura

```
app/            painel Streamlit (panorama, fila, métricas e análise de caso novo)
data/sample/    amostra pontuada usada pelo painel
models/         modelo final e metadados
notebooks/      EDA, experimentos e explicabilidade SHAP
src/            download, limpeza, regras, modelos, SHAP e teste de reconstrução
```

## Como o resultado é avaliado

Não existe rótulo público de fraude. Cinco regras clássicas de auditoria servem de
referência e nunca entram no treino: valor logo abaixo do teto do cartão, compra em fim de
semana, três ou mais compras no mesmo fornecedor no dia, saque de valor alto e grupo do dia
somando acima do teto.

O problema é que concordar com uma regra não significa nada se o modelo já enxerga a
informação que a gera. Por isso o projeto mede isso antes de reportar qualquer resultado:
um classificador supervisionado tenta prever cada regra a partir das mesmas variáveis do
detector, e a AUC dessa tarefa diz o quanto a regra é derivável.

| Regra | AUC de reconstrução | Leitura |
|---|---|---|
| três ou mais compras no fornecedor no dia | 1,000 | é literalmente uma coluna do modelo |
| saque de valor alto | 0,996 | quase inteiramente derivável |
| grupo do dia somando acima do teto | 0,996 | quase inteiramente derivável |
| compra em fim de semana | 0,766 | parcialmente derivável pelo perfil do órgão |
| valor logo abaixo do teto do cartão | 0,421 | pouco derivável, mas com pouquíssimos casos |

A conclusão honesta é que a precisão agregada contra essas regras **não serve como
resultado do projeto**. Duas evidências sustentam isso: a maioria das regras é derivável,
e ordenar as transações por uma única coluna já satura a métrica.

| Critério de ordenação | Precisão no topo 0,5% |
|---|---|
| `n_par_dia` (contagem de compras no fornecedor no dia) | 1,000 |
| `n_portador_dia` | 0,459 |
| `valor_vs_media_orgao` | 0,236 |
| valor bruto | 0,223 |
| modelo (Isolation Forest) | 0,975 |

Nenhum modelo supera uma ordenação que é a própria definição do alvo. Reportar 0,975 como
conquista seria repetir, com outro nome, o erro descrito abaixo.

## Onde o modelo tem papel próprio

As regras alcançam 9,6% do conjunto de teste, e para essa fatia um filtro basta. A pergunta
sem atalho é como priorizar os **90,4% restantes**, e é aí que o resultado se sustenta:

- desvio de Benford de **0,071** no topo desse grupo, contra 0,028 no grupo inteiro;
- **13%** de coincidência com uma simples ordenação por valor, ou seja, não é a lista das
  compras mais caras;
- concentração de valor acima da proporção da fila.

## Correções aplicadas

O projeto passou por três correções de método, todas depois de medições que mostraram
resultados inflados.

**Fim de semana era feature e regra ao mesmo tempo.** O modelo aprendia o calendário: 93%
do topo eram compras de sábado e a precisão de 0,945 caía para 0,365 ao retirar aquela
regra do cálculo. O calendário saiu das variáveis.

**O histórico de portador vinha da base inteira.** Congelar as estatísticas no treino
trocava um viés por outro, e 43% do topo passava a ser portador estreante. O histórico
passou a ser contado as-of, apenas com o que já havia ocorrido antes de cada compra.

**O corte de treino usava a data do fato.** Como a fatura sai um ou dois meses depois, 7%
do treino vinha de publicações posteriores ao corte. O corte passou a ser por data de
publicação e o último mês do teste foi descartado por estar incompleto.

Duas decisões de dados vieram junto. A deduplicação antiga apagava 7.383 compras, e a
verificação mostrou que 3.816 grupos de linhas idênticas aparecem num único extrato,
contra apenas um grupo republicado entre faturas: eram compras reais, e várias delas o
próprio padrão de repetição que o projeto procura. E transações cujo favorecido é "NAO SE
APLICA" ou "SEM INFORMACAO", 16% da base, deixaram de formar grupo, porque agrupá-las
juntava compras sem relação entre si.

## Limitações

- A avaliação por regra mede uso do sinal, não descoberta, e o teste de reconstrução deixa isso explícito.
- A precisão agregada é saturada por ordenação univariada e não é usada como resultado.
- A fila varia entre execuções: sementes diferentes concordam em cerca de 74% do topo.
- Três órgãos concentram 74% do topo, então o modelo funciona em parte como classificador de órgão.
- O escore só se aplica cerca de dois meses após o fato, porque depende da fatura publicada.
- Transações sigilosas (23% do publicado) e compras abaixo de R$ 200 ficam fora.
- Transação atípica não é fraude.

## Autor

Paulo Almeida, disciplina Projeto Integrado (Ciência de Dados).
