"""Carga e limpeza dos extratos do CPGF."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

SIGILO = "Informações protegidas por sigilo"

NUM_FEATURES = [
    "valor", "log_valor", "dia_semana", "fim_de_semana", "dia_do_mes",
    "is_saque", "n_trans_portador", "valor_medio_portador",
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


def add_features(df):
    """Features por transação usadas na EDA e no modelo."""
    df = df.copy()
    df["valor"] = df["VALOR TRANSAÇÃO"]
    df["log_valor"] = np.log1p(df["valor"])
    df["dia_semana"] = df["DATA TRANSAÇÃO"].dt.dayofweek
    df["fim_de_semana"] = (df["dia_semana"] >= 5).astype("int64")
    df["dia_do_mes"] = df["DATA TRANSAÇÃO"].dt.day
    df["is_saque"] = df["TRANSAÇÃO"].str.contains("SAQUE", case=False, na=False).astype("int64")
    df["n_trans_portador"] = df.groupby("NOME PORTADOR")["valor"].transform("size")
    df["valor_medio_portador"] = df.groupby("NOME PORTADOR")["valor"].transform("mean")
    df["n_trans_orgao"] = df.groupby("NOME ÓRGÃO")["valor"].transform("size")
    df["valor_vs_media_orgao"] = df["valor"] / df.groupby("NOME ÓRGÃO")["valor"].transform("mean")
    return df


def features_para_novos(novos, base):
    """Aplica a um lote novo as mesmas features do treino, usando a base como histórico."""
    df = novos.copy()
    df["DATA TRANSAÇÃO"] = pd.to_datetime(df["DATA TRANSAÇÃO"], dayfirst=True, errors="coerce")
    df["VALOR TRANSAÇÃO"] = pd.to_numeric(df["VALOR TRANSAÇÃO"], errors="coerce")
    df["valor"] = df["VALOR TRANSAÇÃO"]
    df["log_valor"] = np.log1p(df["valor"])
    df["dia_semana"] = df["DATA TRANSAÇÃO"].dt.dayofweek
    df["fim_de_semana"] = (df["dia_semana"] >= 5).astype("int64")
    df["dia_do_mes"] = df["DATA TRANSAÇÃO"].dt.day
    df["is_saque"] = df["TRANSAÇÃO"].str.contains("SAQUE", case=False, na=False).astype("int64")

    hist_portador = base.groupby("NOME PORTADOR")["valor"].agg(["size", "mean"])
    df["n_trans_portador"] = df["NOME PORTADOR"].map(hist_portador["size"]).fillna(1)
    df["valor_medio_portador"] = df["NOME PORTADOR"].map(hist_portador["mean"]).fillna(df["valor"])

    hist_orgao = base.groupby("NOME ÓRGÃO")["valor"].agg(["size", "mean"])
    df["n_trans_orgao"] = df["NOME ÓRGÃO"].map(hist_orgao["size"]).fillna(1)
    media_orgao = df["NOME ÓRGÃO"].map(hist_orgao["mean"]).fillna(base["valor"].mean())
    df["valor_vs_media_orgao"] = df["valor"] / media_orgao
    return df


def build_dataset(raw_dir):
    """Pipeline bruto -> limpo -> features. Retorna (df, resumo das etapas)."""
    df = clean_types(load_raw(raw_dir))
    resumo = {"linhas_brutas": len(df), "colunas": int(df.shape[1])}

    df, n_sigilo = split_sigilo(df)
    resumo["sigilo_removidos"] = n_sigilo
    resumo["linhas_sem_sigilo"] = len(df)

    df, antes, depois = drop_exact_duplicates(df)
    resumo["dups_antes"] = antes
    resumo["dups_depois"] = depois
    resumo["dups_removidas"] = antes - depois

    df = add_features(df)
    resumo["linhas_final"] = len(df)

    assert df["valor"].notna().all()
    assert df["DATA TRANSAÇÃO"].notna().all()
    return df, resumo
