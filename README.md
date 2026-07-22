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
models/         modelo final treinado e metadados
notebooks/      EDA, experimentos e explicabilidade SHAP
src/            download, limpeza, regras de suspeita, modelos e SHAP
```

## Resultados

Sem rótulo público de fraude, a avaliação usa a concordância do topo do ranking com
quatro regras clássicas de auditoria (valor colado no teto de dispensa, compra em fim de
semana, possível fracionamento e saque alto). As regras não entram no treino.

| Método | Precision no top 0,5% (validação) |
|---|---|
| Baseline (z-score robusto no valor) | 0,142 |
| One-Class SVM linear | 0,050 |
| LOF | 0,376 |
| Isolation Forest (100 árvores, max_samples 256) | 0,941 |

No teste temporal (ago a nov/2025, usado uma única vez), o Isolation Forest marcou 0,945
de precision no top 0,5%, AUC de 0,809 contra as regras e concentrou 2,4% do valor
financeiro em 0,5% das transações. A base inteira segue a Lei de Benford (MAD 0,004) e o
topo sinalizado desvia dela (0,027), um indício independente das regras. O registro
completo está em `experiments_log.md`.

## Limitações

- Atípico não é fraude; a decisão final é de quem audita.
- Treino cobre mai/2023 a jul/2025 e exige retreino conforme o padrão de gasto muda.
- Compras fracionadas são subestimadas pelo score (padrão de grupo, variáveis de linha).
- Transações sigilosas (23% do publicado) não têm data nem portador e ficam fora.

## Autor

Paulo Almeida, disciplina Projeto Integrado (Ciência de Dados).
