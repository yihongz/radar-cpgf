"""Explicações SHAP do modelo final."""
import joblib
import shap

from .modeling import make_model_matrix

ROTULOS = {
    "log_valor": "Valor da compra (log)",
    "dia_do_mes": "Dia do mês",
    "is_saque": "Saque em dinheiro",
    "n_par_dia": "Compras no mesmo fornecedor no dia",
    "log_soma_par_dia": "Soma gasta nesse fornecedor no dia (log)",
    "dias_desde_ultima_par": "Dias desde a compra anterior no fornecedor",
    "n_portador_dia": "Compras do portador no dia",
    "log_n_trans_portador": "Nº de compras do portador (log)",
    "log_valor_medio_portador": "Ticket médio do portador (log)",
    "log_n_trans_orgao": "Volume de compras do órgão (log)",
    "log_valor_vs_media_orgao": "Valor vs. média do órgão (log)",
}


def carregar_modelo(caminho="models/modelo_final_cpgf.joblib"):
    return joblib.load(caminho)


def criar_explicador(pipe):
    return shap.TreeExplainer(pipe.named_steps["model"])


def explicar(pipe, explicador, df):
    """SHAP com sinal invertido: valor positivo empurra para 'mais atípica'."""
    X = make_model_matrix(df)
    sv = explicador(pipe.named_steps["scaler"].transform(X))
    return shap.Explanation(
        values=-sv.values,
        base_values=-sv.base_values,
        data=X.round(2).to_numpy(),
        feature_names=[ROTULOS[c] for c in X.columns],
    )
