"""Carga, limpeza e construção de features dos extratos do CPGF."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

SIGILO = "Informações protegidas por sigilo"

# features descritivas usadas na EDA (não é a lista do modelo, que fica em modeling.py)
NUM_FEATURES = [
    "valor", "log_valor", "dia_do_mes", "is_saque",
    "n_par_dia", "soma_par_dia", "dias_desde_ultima_par", "n_portador_dia",
    "n_trans_portador", "valor_medio_portador",
    "n_trans_orgao", "valor_vs_media_orgao",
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
    return df


def split_sigilo(df):
    """Remove as transações sigilosas (não têm data nem portador)."""
    sigilosas = df["TRANSAÇÃO"].eq(SIGILO)
    return df.loc[~sigilosas].copy(), int(sigilosas.sum())


def drop_exact_duplicates(df):
    antes = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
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
    return df


def add_features_grupo(df):
    """Sinais de compra fracionada: tamanho, soma e ritmo do grupo de compras.

    Um grupo é o conjunto de compras do mesmo portador no mesmo fornecedor no mesmo dia.
    A fatura é publicada fechada, então olhar o dia inteiro reproduz o que o auditor tem
    em mãos. As colunas ficam disponíveis para o modelo e são calculadas dentro de cada
    conjunto, sem cruzar treino e teste.
    """
    df = df.copy()
    dia = df["DATA TRANSAÇÃO"].dt.normalize()
    grupo = df.groupby(["NOME PORTADOR", "NOME FAVORECIDO", dia])["valor"]
    df["n_par_dia"] = grupo.transform("size")
    df["soma_par_dia"] = grupo.transform("sum")
    df["n_portador_dia"] = df.groupby(["NOME PORTADOR", dia])["valor"].transform("size")

    # dias desde a compra anterior do mesmo par; a primeira do par recebe 999
    ordenado = df.sort_values("DATA TRANSAÇÃO")
    anterior = ordenado.groupby(["NOME PORTADOR", "NOME FAVORECIDO"])["DATA TRANSAÇÃO"].shift()
    intervalo = (ordenado["DATA TRANSAÇÃO"] - anterior).dt.days
    df["dias_desde_ultima_par"] = intervalo.reindex(df.index).fillna(999)
    return df


def calcular_historico(treino):
    """Resume o comportamento de portadores e órgãos observado no treino."""
    return {
        "portador": treino.groupby("NOME PORTADOR")["valor"].agg(["size", "mean"]),
        "orgao": treino.groupby("NOME ÓRGÃO")["valor"].agg(["size", "mean"]),
        "valor_medio_geral": float(treino["valor"].mean()),
    }


def aplicar_historico(df, historico):
    """Traz o histórico do treino para qualquer conjunto, inclusive dados novos.

    Portador ou órgão que não aparece no treino entra como estreante: uma transação
    e o ticket médio geral. Sem isso, 17% do teste ficaria sem valor nessas colunas.
    """
    df = df.copy()
    hp, ho = historico["portador"], historico["orgao"]
    media_geral = historico["valor_medio_geral"]

    df["n_trans_portador"] = df["NOME PORTADOR"].map(hp["size"]).fillna(1)
    df["valor_medio_portador"] = df["NOME PORTADOR"].map(hp["mean"]).fillna(media_geral)
    df["n_trans_orgao"] = df["NOME ÓRGÃO"].map(ho["size"]).fillna(1)
    media_orgao = df["NOME ÓRGÃO"].map(ho["mean"]).fillna(media_geral)
    df["valor_vs_media_orgao"] = df["valor"] / media_orgao
    return df


def preparar(df, historico):
    """Aplica grupo e histórico a um conjunto já limpo e com features básicas."""
    return aplicar_historico(add_features_grupo(df), historico)


def build_dataset(raw_dir):
    """Pipeline bruto -> limpo -> features básicas. Retorna (df, resumo das etapas).

    As features de grupo e de histórico dependem do recorte de treino e por isso são
    aplicadas depois do split, com `calcular_historico` e `preparar`.
    """
    df = clean_types(load_raw(raw_dir))
    resumo = {"linhas_brutas": len(df), "colunas": int(df.shape[1])}

    df, n_sigilo = split_sigilo(df)
    resumo["sigilo_removidos"] = n_sigilo
    resumo["linhas_sem_sigilo"] = len(df)

    df, antes, depois = drop_exact_duplicates(df)
    resumo["dups_antes"] = antes
    resumo["dups_depois"] = depois
    resumo["dups_removidas"] = antes - depois

    df = add_features_basicas(df)
    resumo["linhas_final"] = len(df)

    assert df["valor"].notna().all()
    assert df["DATA TRANSAÇÃO"].notna().all()
    return df, resumo
