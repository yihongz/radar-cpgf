"""Carga, limpeza e construção de features dos extratos do CPGF."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

SIGILO = "Informações protegidas por sigilo"

# O portal preenche o favorecido com estes rótulos quando não há contraparte real.
# Somados são 15% da base, e agrupar por eles junta compras que nada têm a ver
# entre si, inflando os indicadores de compra repetida.
FAVORECIDOS_SEM_CONTRAPARTE = {"NAO SE APLICA", "SEM INFORMACAO", "NÃO SE APLICA"}

# suavização do ticket médio de portadores com pouco histórico
PESO_PRIOR = 10

NUM_FEATURES = [
    "valor", "log_valor", "dia_do_mes", "is_saque",
    "n_par_dia", "razao_valor_grupo", "recencia_par", "par_novo", "n_portador_dia",
    "n_hist_portador", "media_hist_portador", "portador_sem_historico",
    "n_hist_orgao", "valor_vs_media_orgao",
]


def load_raw(raw_dir):
    """Concatena os CSVs mensais baixados do portal."""
    arquivos = sorted(glob.glob(str(Path(raw_dir) / "*.csv")))
    if not arquivos:
        raise FileNotFoundError(
            f"nenhum CSV em {raw_dir}; rode: python -m src.download 2024 2025"
        )
    df = pd.concat(
        (
            pd.read_csv(a, sep=";", encoding="latin-1", decimal=",",
                        thousands=".", low_memory=False)
            for a in arquivos
        ),
        ignore_index=True,
    )
    df.columns = [c.strip() for c in df.columns]
    return df


def clean_types(df):
    df = df.copy()
    df["DATA TRANSAÇÃO"] = pd.to_datetime(df["DATA TRANSAÇÃO"], dayfirst=True, errors="coerce")
    df["VALOR TRANSAÇÃO"] = pd.to_numeric(df["VALOR TRANSAÇÃO"], errors="coerce")
    df["extrato"] = df["ANO EXTRATO"] * 100 + df["MÊS EXTRATO"]
    return df


def split_sigilo(df):
    """Remove as transações sigilosas (não têm data nem portador)."""
    sigilosas = df["TRANSAÇÃO"].eq(SIGILO)
    return df.loc[~sigilosas].copy(), int(sigilosas.sum())


def drop_duplicatas_entre_extratos(df):
    """Remove a mesma transação republicada em faturas diferentes.

    Duas compras idênticas no mesmo dia dentro do mesmo extrato são mantidas: é
    exatamente o desenho de uma compra fracionada, e apagá-las destruiria o padrão
    que o projeto quer encontrar.
    """
    antes = len(df)
    chave = ["NOME ÓRGÃO", "NOME PORTADOR", "NOME FAVORECIDO",
             "TRANSAÇÃO", "DATA TRANSAÇÃO", "VALOR TRANSAÇÃO"]
    df = df.sort_values("extrato").copy()
    df["ordem_no_dia"] = df.groupby(chave + ["extrato"]).cumcount()
    df = df.drop_duplicates(subset=chave + ["ordem_no_dia"], keep="first")
    df = df.drop(columns="ordem_no_dia").reset_index(drop=True)
    return df, antes, len(df)


def add_features_basicas(df):
    """Features que dependem apenas da própria transação."""
    df = df.copy()
    df["valor"] = df["VALOR TRANSAÇÃO"]
    df["log_valor"] = np.log1p(df["valor"])
    df["dia_semana"] = df["DATA TRANSAÇÃO"].dt.dayofweek
    df["fim_de_semana"] = (df["dia_semana"] >= 5).astype("int64")
    df["dia_do_mes"] = df["DATA TRANSAÇÃO"].dt.day
    df["is_saque"] = df["TRANSAÇÃO"].str.contains("SAQUE", case=False, na=False).astype("int64")
    df["favorecido_real"] = ~df["NOME FAVORECIDO"].str.strip().str.upper().isin(
        FAVORECIDOS_SEM_CONTRAPARTE)
    return df


def add_features_grupo(df):
    """Sinais de compra fracionada: tamanho, participação e ritmo do grupo.

    Grupo é o conjunto de compras do mesmo portador no mesmo fornecedor no mesmo dia.
    Transações sem contraparte identificada não formam grupo. A fatura é publicada
    fechada, então olhar o dia inteiro reproduz o que o auditor tem em mãos.
    """
    df = df.copy()
    dia = df["DATA TRANSAÇÃO"].dt.normalize()
    valido = df["favorecido_real"]

    grupo = df[valido].groupby(["NOME PORTADOR", "NOME FAVORECIDO", dia[valido]])["valor"]
    df["n_par_dia"] = grupo.transform("size").reindex(df.index).fillna(1)
    soma = grupo.transform("sum").reindex(df.index).fillna(df["valor"])
    df["soma_par_dia"] = soma
    # participação da compra no grupo evita a colinearidade da soma com o próprio valor
    df["razao_valor_grupo"] = df["valor"] / soma.where(soma > 0, df["valor"])
    df["n_portador_dia"] = df.groupby(["NOME PORTADOR", dia])["valor"].transform("size")

    ordenado = df[valido].sort_values("DATA TRANSAÇÃO")
    anterior = ordenado.groupby(["NOME PORTADOR", "NOME FAVORECIDO"])["DATA TRANSAÇÃO"].shift()
    intervalo = (ordenado["DATA TRANSAÇÃO"] - anterior).dt.days.reindex(df.index)
    # recência decrescente em vez de sentinela: compra inédita recebe 0, não 999
    df["par_novo"] = intervalo.isna().astype("int64")
    df["recencia_par"] = (1 / (1 + intervalo)).fillna(0.0)
    return df


def add_historico_asof(df):
    """Histórico de portador e órgão contado apenas até a véspera de cada compra.

    Congelar as estatísticas no período de treino parecia resolver o vazamento, mas
    troca um viés por outro: no teste quase todo portador vira estreante e o modelo
    passa a premiar quem não estava no treino. Contando as-of, treino e teste usam a
    mesma definição.
    """
    df = df.sort_values("DATA TRANSAÇÃO").reset_index(drop=True).copy()
    df["_dia"] = df["DATA TRANSAÇÃO"].dt.normalize()

    def acumulado(chave):
        por_dia = (df.groupby([chave, "_dia"])["valor"].agg(["size", "sum"])
                     .reset_index()
                     .sort_values([chave, "_dia"]))
        por_dia["n"] = por_dia.groupby(chave)["size"].cumsum() - por_dia["size"]
        por_dia["soma"] = por_dia.groupby(chave)["sum"].cumsum() - por_dia["sum"]
        return por_dia.set_index([chave, "_dia"])[["n", "soma"]]

    for chave, prefixo in [("NOME PORTADOR", "portador"), ("NOME ÓRGÃO", "orgao")]:
        acum = acumulado(chave)
        posicao = pd.MultiIndex.from_arrays([df[chave], df["_dia"]])
        df[f"n_hist_{prefixo}"] = acum["n"].reindex(posicao).to_numpy()
        df[f"soma_hist_{prefixo}"] = acum["soma"].reindex(posicao).to_numpy()
    df = df.drop(columns="_dia")

    media_global = float(df["valor"].mean())
    # média encolhida para o prior: portador com poucas compras não define um padrão
    df["media_hist_portador"] = (
        (df["soma_hist_portador"] + PESO_PRIOR * media_global)
        / (df["n_hist_portador"] + PESO_PRIOR)
    )
    df["portador_sem_historico"] = (df["n_hist_portador"] == 0).astype("int64")
    media_orgao = (
        (df["soma_hist_orgao"] + PESO_PRIOR * media_global)
        / (df["n_hist_orgao"] + PESO_PRIOR)
    )
    df["valor_vs_media_orgao"] = df["valor"] / media_orgao
    return df.drop(columns=["soma_hist_portador", "soma_hist_orgao"])


def build_dataset(raw_dir, burn_in="2024-04-01"):
    """Pipeline completo. Retorna (df, resumo das etapas).

    burn_in descarta os primeiros meses, em que o histórico as-of ainda é raso demais
    para descrever comportamento.
    """
    df = clean_types(load_raw(raw_dir))
    resumo = {"linhas_brutas": len(df), "colunas": int(df.shape[1])}

    df, n_sigilo = split_sigilo(df)
    resumo["sigilo_removidos"] = n_sigilo
    resumo["linhas_sem_sigilo"] = len(df)

    df, antes, depois = drop_duplicatas_entre_extratos(df)
    resumo["dups_antes"] = antes
    resumo["dups_depois"] = depois
    resumo["dups_removidas"] = antes - depois

    df = add_historico_asof(add_features_grupo(add_features_basicas(df)))

    if burn_in:
        corte = pd.Timestamp(burn_in)
        resumo["burn_in"] = burn_in
        resumo["descartadas_burn_in"] = int((df["DATA TRANSAÇÃO"] < corte).sum())
        df = df[df["DATA TRANSAÇÃO"] >= corte].reset_index(drop=True)

    resumo["linhas_final"] = len(df)
    assert df["valor"].notna().all()
    assert df["DATA TRANSAÇÃO"].notna().all()
    return df, resumo


def split_temporal(df, extrato_corte=202507, fim_teste="2025-11-01"):
    """Separa treino e teste pela data de publicação da fatura, não pela do fato.

    Um gasto de julho aparece na fatura de agosto ou setembro, então cortar pela data
    da transação deixa entrar no treino informação publicada depois. O último mês do
    teste é descartado porque ainda não recebeu as faturas atrasadas.
    """
    treino = df[df["extrato"] <= extrato_corte].reset_index(drop=True)
    teste = df[(df["extrato"] > extrato_corte)
               & (df["DATA TRANSAÇÃO"] < pd.Timestamp(fim_teste))].reset_index(drop=True)
    return treino, teste
