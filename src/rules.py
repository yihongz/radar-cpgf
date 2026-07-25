"""Regras de auditoria usadas para avaliar o ranking. Nenhuma entra no treino.

Cada regra é acompanhada de uma medida de quanto ela é derivável das features do
modelo (`src/reconstrucao.py`). Sem essa medida, concordância com regra não distingue
descoberta de repetição do próprio sinal: foi assim que a primeira versão do projeto
reportou 0,945 de precisão medindo o fim de semana contra si mesmo.
"""
import pandas as pd

# Limite usual por transação em suprimento de fundos. Não é o limite de dispensa da
# Lei 14.133/2021: é o teto administrativo praticado no cartão, e serve aqui como
# faixa de referência para procurar empilhamento de valores logo abaixo dele.
TETO_CARTAO = 8000.0

TODAS_AS_REGRAS = ["r1_teto", "r2_fim_de_semana", "r3_fracionamento",
                   "r4_saque_alto", "r5_frac_forte"]

NOMES_LEGIVEIS = {
    "r1_teto": "valor logo abaixo do teto do cartão",
    "r2_fim_de_semana": "compra em fim de semana",
    "r3_fracionamento": "três ou mais compras no fornecedor no dia",
    "r4_saque_alto": "saque de valor alto",
    "r5_frac_forte": "grupo do dia somando acima do teto",
}


def limiar_saque(df, quantil=0.95):
    """Limiar de saque alto, tolerante a distribuição concentrada.

    Os saques têm massa em valores redondos: 20% deles valem exatamente R$ 1.000, e o
    percentil 95 cai em cima desse degrau. Usar `>=` marcaria 22% dos saques em vez de
    5%, então o limiar sobe até o primeiro valor acima do degrau.
    """
    saques = df.loc[df["is_saque"] == 1, "valor"]
    if saques.empty:
        return float("inf")
    return float(saques.quantile(quantil))


def add_pseudo_labels(df, p95_saque=None):
    """Marca as cinco regras de referência e o rótulo agregado."""
    df = df.copy()
    df["r1_teto"] = df["valor"].between(0.9 * TETO_CARTAO, TETO_CARTAO).astype(int)
    df["r2_fim_de_semana"] = (df["DATA TRANSAÇÃO"].dt.dayofweek >= 5).astype(int)
    df["r3_fracionamento"] = (df["n_par_dia"] >= 3).astype(int)
    df["r5_frac_forte"] = (
        (df["n_par_dia"] >= 2) & (df["soma_par_dia"] > TETO_CARTAO) & (df["valor"] < TETO_CARTAO)
    ).astype(int)

    if p95_saque is None:
        p95_saque = limiar_saque(df)
    df["r4_saque_alto"] = ((df["is_saque"] == 1) & (df["valor"] > p95_saque)).astype(int)

    df["alguma_regra"] = df[TODAS_AS_REGRAS].max(axis=1)
    return df, p95_saque


def tabela_decomposta(topo, base, reconstrucao=None):
    """Precisão por regra no topo, com prevalência, lift e derivabilidade."""
    linhas = []
    for regra in TODAS_AS_REGRAS:
        prec, prev = topo[regra].mean(), base[regra].mean()
        linha = {
            "regra": NOMES_LEGIVEIS[regra],
            "precisao_topo": round(float(prec), 3),
            "prevalencia": round(float(prev), 4),
            "lift": round(float(prec / prev), 1) if prev > 0 else None,
        }
        if reconstrucao is not None:
            linha["auc_reconstrucao"] = reconstrucao.get(regra)
        linhas.append(linha)
    return pd.DataFrame(linhas)


def densidade_por_faixa(df, largura=800, ate=12000):
    """Contagem de transações por faixa de valor, para procurar empilhamento.

    Se houvesse fracionamento sistemático para não passar do teto, a faixa logo abaixo
    de R$ 8.000 teria um pico. O resultado observado é o contrário.
    """
    faixas = range(0, ate, largura)
    return pd.DataFrame([
        {"faixa": f"{i/1000:.1f}k a {(i+largura)/1000:.1f}k",
         "transacoes": int(df["valor"].between(i, i + largura).sum())}
        for i in faixas
    ])
