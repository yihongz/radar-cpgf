"""Regras de suspeita usadas na avaliação do modelo (não entram no treino)."""

# teto histórico de dispensa de licitação (Lei 8.666), referência comum em auditoria
TETO_DISPENSA = 8000.0


def add_pseudo_labels(df, p95_saque=None):
    """Marca as quatro regras de suspeita e o rótulo-proxy agregado.

    p95_saque deve ser calculado no treino e reaproveitado no teste.
    """
    df = df.copy()
    df["r1_teto"] = df["valor"].between(0.9 * TETO_DISPENSA, TETO_DISPENSA).astype(int)
    df["r2_fim_de_semana"] = (df["fim_de_semana"] == 1).astype(int)

    tam_grupo = df.groupby(
        ["NOME PORTADOR", "NOME FAVORECIDO", df["DATA TRANSAÇÃO"].dt.date]
    )["valor"].transform("size")
    df["r3_fracionamento"] = (tam_grupo >= 3).astype(int)

    saques = df.loc[df["is_saque"] == 1, "valor"]
    if p95_saque is None:
        p95_saque = float(saques.quantile(0.95)) if len(saques) else float("inf")
    df["r4_saque_alto"] = ((df["is_saque"] == 1) & (df["valor"] >= p95_saque)).astype(int)

    df["pseudo_suspeita"] = df[
        ["r1_teto", "r2_fim_de_semana", "r3_fracionamento", "r4_saque_alto"]
    ].max(axis=1)
    return df, p95_saque
