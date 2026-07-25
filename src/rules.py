"""Regras de auditoria usadas para avaliar o ranking. Nenhuma entra no treino.

As regras estão separadas em dois grupos, e a distinção é o que sustenta a avaliação:

INDEPENDENTES  o modelo não recebe nenhuma coluna que permita reconstruí-las, então a
               concordância do topo com elas é evidência de generalização.
IN-SAMPLE      derivam de features que o modelo enxerga. Servem para mostrar que ele usa
               o sinal que demos, e não valem como prova de descoberta.

O primeiro desenho do projeto tinha fim de semana como feature e como regra ao mesmo
tempo. A métrica se auto-validava: 93% do topo era fim de semana. As colunas de
calendário saíram das features e a regra virou verificação independente.
"""
import datetime as dt

import pandas as pd

TETO_DISPENSA = 8000.0

REGRAS_INDEPENDENTES = ["r1_teto", "r2_fim_de_semana", "r6_feriado"]
REGRAS_IN_SAMPLE = ["r3_fracionamento", "r4_saque_alto", "r5_frac_forte"]
TODAS_AS_REGRAS = REGRAS_INDEPENDENTES + REGRAS_IN_SAMPLE

NOMES_LEGIVEIS = {
    "r1_teto": "valor no teto de dispensa",
    "r2_fim_de_semana": "fim de semana",
    "r6_feriado": "feriado nacional",
    "r3_fracionamento": "compras repetidas no dia",
    "r4_saque_alto": "saque alto",
    "r5_frac_forte": "fracionamento acima do teto",
}


def _pascoa(ano):
    """Domingo de Páscoa pelo algoritmo de Butcher."""
    a, b, c = ano % 19, ano // 100, ano % 100
    d, e = b // 4, b % 4
    f, g, h = (b + 8) // 25, (b - (b + 8) // 25 + 1) // 3, (19 * a + b - d - ((b - (b + 8) // 25 + 1) // 3) + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mes = (h + l - 7 * m + 114) // 31
    dia = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(ano, mes, dia)


def feriados_nacionais(anos):
    """Feriados nacionais fixos e móveis dos anos informados."""
    datas = set()
    for ano in anos:
        for mes, dia in [(1, 1), (4, 21), (5, 1), (9, 7), (10, 12), (11, 2), (11, 15), (12, 25)]:
            datas.add(dt.date(ano, mes, dia))
        pascoa = _pascoa(ano)
        datas.add(pascoa - dt.timedelta(days=48))  # segunda de carnaval
        datas.add(pascoa - dt.timedelta(days=47))  # terça de carnaval
        datas.add(pascoa - dt.timedelta(days=2))   # sexta-feira santa
        datas.add(pascoa + dt.timedelta(days=60))  # corpus christi
    return datas


def add_pseudo_labels(df, p95_saque=None):
    """Marca as seis regras e o rótulo agregado de cada grupo.

    p95_saque é calculado no treino e reaproveitado no teste.
    """
    df = df.copy()
    data = df["DATA TRANSAÇÃO"]

    # independentes: o modelo não vê calendário nem a faixa legal
    df["r1_teto"] = df["valor"].between(0.9 * TETO_DISPENSA, TETO_DISPENSA).astype(int)
    df["r2_fim_de_semana"] = (data.dt.dayofweek >= 5).astype(int)
    feriados = feriados_nacionais(range(data.dt.year.min(), data.dt.year.max() + 1))
    df["r6_feriado"] = data.dt.date.isin(feriados).astype(int)

    # in-sample: derivam das features de grupo e do indicador de saque
    df["r3_fracionamento"] = (df["n_par_dia"] >= 3).astype(int)
    df["r5_frac_forte"] = (
        (df["n_par_dia"] >= 2) & (df["soma_par_dia"] > TETO_DISPENSA) & (df["valor"] < TETO_DISPENSA)
    ).astype(int)

    saques = df.loc[df["is_saque"] == 1, "valor"]
    if p95_saque is None:
        p95_saque = float(saques.quantile(0.95)) if len(saques) else float("inf")
    df["r4_saque_alto"] = ((df["is_saque"] == 1) & (df["valor"] >= p95_saque)).astype(int)

    df["suspeita_independente"] = df[REGRAS_INDEPENDENTES].max(axis=1)
    df["suspeita_in_sample"] = df[REGRAS_IN_SAMPLE].max(axis=1)
    df["alguma_regra"] = df[TODAS_AS_REGRAS].max(axis=1)
    return df, p95_saque


def tabela_decomposta(topo, base):
    """Precisão por regra no topo do ranking, com prevalência e lift."""
    linhas = []
    for regra in TODAS_AS_REGRAS:
        prec, prev = topo[regra].mean(), base[regra].mean()
        linhas.append({
            "regra": NOMES_LEGIVEIS[regra],
            "grupo": "independente" if regra in REGRAS_INDEPENDENTES else "in-sample",
            "precisao_topo": round(float(prec), 3),
            "prevalencia": round(float(prev), 4),
            "lift": round(float(prec / prev), 1) if prev > 0 else None,
        })
    return pd.DataFrame(linhas)
