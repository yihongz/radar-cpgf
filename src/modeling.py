"""Modelos de detecção de anomalia e avaliação por Precision@k."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import SGDOneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

SEED = 42
K_RATE = 0.005  # capacidade de auditoria assumida: 0,5% do volume

# Colunas de calendário (dia da semana, fim de semana) ficaram FORA de propósito: eram
# feature e regra de avaliação ao mesmo tempo, e o modelo passava a ranquear qualquer
# compra de sábado. O log1p aparece nas variáveis de cauda pesada porque, em métodos
# baseados em distância, uma compra de R$ 189 mil dominaria qualquer métrica.
MODEL_FEATURES = [
    "log_valor",
    "dia_do_mes",
    "is_saque",
    "n_par_dia",
    "log_soma_par_dia",
    "dias_desde_ultima_par",
    "n_portador_dia",
    "log_n_trans_portador",
    "log_valor_medio_portador",
    "log_n_trans_orgao",
    "log_valor_vs_media_orgao",
]


def make_model_matrix(df):
    x = pd.DataFrame(index=df.index)
    x["log_valor"] = df["log_valor"]
    x["dia_do_mes"] = df["dia_do_mes"]
    x["is_saque"] = df["is_saque"]
    x["n_par_dia"] = df["n_par_dia"]
    x["log_soma_par_dia"] = np.log1p(df["soma_par_dia"])
    x["dias_desde_ultima_par"] = df["dias_desde_ultima_par"]
    x["n_portador_dia"] = df["n_portador_dia"]
    x["log_n_trans_portador"] = np.log1p(df["n_trans_portador"])
    x["log_valor_medio_portador"] = np.log1p(df["valor_medio_portador"])
    x["log_n_trans_orgao"] = np.log1p(df["n_trans_orgao"])
    x["log_valor_vs_media_orgao"] = np.log1p(df["valor_vs_media_orgao"])
    return x


class RobustZScoreBaseline:
    """Baseline: distância robusta da mediana no log do valor."""

    def fit(self, X):
        v = X["log_valor"]
        self.med_ = float(v.median())
        self.mad_ = float((v - self.med_).abs().median()) or 1e-9
        return self

    def anomaly_score(self, X):
        return np.abs(X["log_valor"].to_numpy() - self.med_) / self.mad_


def build_method(name, params, seed=SEED):
    if name == "baseline_zscore":
        return RobustZScoreBaseline()
    if name == "isolation_forest":
        modelo = IsolationForest(random_state=seed, n_jobs=-1, **params)
    elif name == "lof":
        modelo = LocalOutlierFactor(novelty=True, n_jobs=-1, **params)
    elif name == "ocsvm_sgd":
        modelo = SGDOneClassSVM(random_state=seed, **params)
    else:
        raise ValueError(name)
    return Pipeline([("scaler", RobustScaler()), ("model", modelo)])


def anomaly_score(est, X):
    """Score de anomalia: quanto maior, mais atípica a transação."""
    if isinstance(est, RobustZScoreBaseline):
        return est.anomaly_score(X)
    return -est.score_samples(X)


def precision_at_rate(scores, y, rate=K_RATE):
    k = max(1, int(np.ceil(rate * len(scores))))
    topo = np.argsort(-scores)[:k]
    return float(np.mean(y[topo])), k


def repeated_holdout(df_train, name, params, n_reps=5, lof_fit_cap=60000, rate=K_RATE,
                     alvo="suspeita_independente"):
    """Holdout 80/20 repetido dentro do treino; média e desvio de Precision@k.

    O alvo padrão é o conjunto de regras independentes: escolher hiperparâmetro pela
    métrica que o modelo consegue derivar das próprias features premiaria a circularidade.
    """
    precisoes = []
    for i in range(n_reps):
        rng = np.random.RandomState(SEED + i)
        idx = rng.permutation(len(df_train))
        corte = int(0.8 * len(df_train))
        d_fit = df_train.iloc[idx[:corte]]
        d_val = df_train.iloc[idx[corte:]]
        if name == "lof" and len(d_fit) > lof_fit_cap:
            d_fit = d_fit.sample(lof_fit_cap, random_state=SEED + i)
        est = build_method(name, params, seed=SEED + i)
        est.fit(make_model_matrix(d_fit))
        sc = anomaly_score(est, make_model_matrix(d_val))
        p, _ = precision_at_rate(sc, d_val[alvo].to_numpy(), rate)
        precisoes.append(p)
    return {"mean": float(np.mean(precisoes)), "std": float(np.std(precisoes)), "reps": precisoes}


def first_digit_dist(valores):
    """Distribuição do primeiro dígito significativo (para a Lei de Benford)."""
    v = np.abs(np.asarray(valores, dtype=float))
    v = v[v >= 1]
    d = np.array([int(str(float(x)).lstrip("0.").replace(".", "")[0]) for x in v])
    d = d[(d >= 1) & (d <= 9)]
    return np.bincount(d, minlength=10)[1:10] / len(d)


def benford_mad(valores):
    """Desvio absoluto médio vs Benford (Nigrini: acima de 0,015 = não conforme)."""
    esperado = np.log10(1 + 1 / np.arange(1, 10))
    return float(np.mean(np.abs(first_digit_dist(valores) - esperado)))
