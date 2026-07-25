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

# Piso de materialidade. Auditoria não gasta hora de servidor com compra de R$ 1, e sem
# esse piso o detector enche a fila de valores irrisórios que são estatisticamente raros
# e operacionalmente irrelevantes.
PISO_MATERIALIDADE = 200.0

# Calendário ficou de fora de propósito: dia da semana era feature e regra de avaliação
# ao mesmo tempo, e o modelo passava a ranquear qualquer compra de sábado. O log1p
# aparece nas variáveis de cauda pesada porque, em métodos baseados em distância, uma
# compra de R$ 189 mil dominaria qualquer métrica.
MODEL_FEATURES = [
    "log_valor",
    "dia_do_mes",
    "is_saque",
    "n_par_dia",
    "razao_valor_grupo",
    "recencia_par",
    "n_portador_dia",
    "log_n_hist_portador",
    "log_media_hist_portador",
    "log_n_hist_orgao",
    "log_valor_vs_media_orgao",
]


def make_model_matrix(df):
    x = pd.DataFrame(index=df.index)
    x["log_valor"] = df["log_valor"]
    x["dia_do_mes"] = df["dia_do_mes"]
    x["is_saque"] = df["is_saque"]
    x["n_par_dia"] = df["n_par_dia"]
    x["razao_valor_grupo"] = df["razao_valor_grupo"]
    x["recencia_par"] = df["recencia_par"]
    x["n_portador_dia"] = df["n_portador_dia"]
    x["log_n_hist_portador"] = np.log1p(df["n_hist_portador"])
    x["log_media_hist_portador"] = np.log1p(df["media_hist_portador"])
    x["log_n_hist_orgao"] = np.log1p(df["n_hist_orgao"])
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
                     alvo="alguma_regra"):
    """Holdout repetido dentro do treino; média e desvio de Precision@k.

    A divisão é por dia, não por linha: compras do mesmo grupo precisam cair juntas de
    um lado só, senão o modelo vê parte do grupo no ajuste e o resto na validação.
    """
    precisoes = []
    dias = df_train["DATA TRANSAÇÃO"].dt.normalize()
    unicos = np.array(sorted(dias.unique()))
    for i in range(n_reps):
        rng = np.random.RandomState(SEED + i)
        sorteio = rng.permutation(len(unicos))
        corte = int(0.8 * len(unicos))
        dias_fit = set(unicos[sorteio[:corte]])
        mascara = dias.isin(dias_fit)
        d_fit = df_train[mascara]
        d_val = df_train[~mascara]
        if name == "lof" and len(d_fit) > lof_fit_cap:
            d_fit = d_fit.sample(lof_fit_cap, random_state=SEED + i)
        est = build_method(name, params, seed=SEED + i)
        est.fit(make_model_matrix(d_fit))
        sc = anomaly_score(est, make_model_matrix(d_val))
        p, _ = precision_at_rate(sc, d_val[alvo].to_numpy(), rate)
        precisoes.append(p)
    return {"mean": float(np.mean(precisoes)), "std": float(np.std(precisoes)), "reps": precisoes}


def aplicar_materialidade(df, piso=PISO_MATERIALIDADE):
    """Mantém apenas transações de valor relevante para auditoria."""
    return df[df["valor"] >= piso].reset_index(drop=True)


def baselines_univariados(df, rate=K_RATE, alvo="alguma_regra"):
    """Piso honesto: ordenar por uma única coluna, sem modelo nenhum.

    Se uma ordenação simples alcança o mesmo resultado, o modelo não se justifica.
    """
    y = df[alvo].to_numpy()
    linhas = []
    for coluna in ["valor", "n_par_dia", "n_portador_dia", "valor_vs_media_orgao"]:
        p, k = precision_at_rate(df[coluna].to_numpy(dtype=float), y, rate)
        linhas.append({"ordenado por": coluna, "precisao_topo": round(p, 3), "k": k})
    return pd.DataFrame(linhas)


def estabilidade_entre_seeds(df_train, df_test, name, params, seeds=range(42, 52), rate=K_RATE):
    """Roda o modelo com várias sementes e mede quanto a fila muda."""
    topos, precisoes = [], []
    y = df_test["alguma_regra"].to_numpy()
    k = max(1, int(np.ceil(rate * len(df_test))))
    for s in seeds:
        est = build_method(name, params, seed=s)
        est.fit(make_model_matrix(df_train))
        sc = anomaly_score(est, make_model_matrix(df_test))
        topos.append(set(np.argsort(-sc)[:k]))
        precisoes.append(float(np.mean(y[np.argsort(-sc)[:k]])))
    pares = [len(a & b) / k for i, a in enumerate(topos) for b in topos[i + 1:]]
    return {"precisao_media": float(np.mean(precisoes)),
            "precisao_dp": float(np.std(precisoes)),
            "sobreposicao_media": float(np.mean(pares)),
            "sobreposicao_minima": float(np.min(pares))}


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
