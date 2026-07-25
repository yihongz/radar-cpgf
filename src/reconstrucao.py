"""Mede o quanto cada regra de avaliação é derivável das features do modelo.

Sem rótulo de fraude, a avaliação depende de regras de referência, e o risco é medir o
modelo contra algo que ele já enxerga. Em vez de argumentar que isso não acontece, aqui
se treina um classificador supervisionado para prever cada regra a partir das mesmas
features do detector. AUC perto de 1 significa que a regra é reconstruível, e portanto a
concordância do ranking com ela mede uso do sinal, não descoberta.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

from .modeling import make_model_matrix
from .rules import TODAS_AS_REGRAS

# leitura da AUC de reconstrução
FAIXAS = [
    (0.95, "reconstruível: a regra é praticamente uma função das features"),
    (0.80, "muito derivável: o modelo tem quase toda a informação da regra"),
    (0.65, "parcialmente derivável"),
    (0.00, "pouco derivável a partir das features"),
]


def classificar(auc):
    for limite, texto in FAIXAS:
        if auc >= limite:
            return texto
    return FAIXAS[-1][1]


def testar(df, regras=None, amostra=40000, seed=42):
    """Retorna {regra: auc} e a tabela legível do teste de reconstrução."""
    regras = regras or TODAS_AS_REGRAS
    d = df.sample(min(amostra, len(df)), random_state=seed)
    X = make_model_matrix(d)
    resultado = {}
    for regra in regras:
        y = d[regra].to_numpy()
        if y.sum() < 20 or y.sum() == len(y):
            resultado[regra] = None  # positivos de menos para estimar
            continue
        clf = HistGradientBoostingClassifier(max_iter=120, random_state=seed)
        auc = cross_val_score(clf, X, y, cv=3, scoring="roc_auc", n_jobs=-1).mean()
        resultado[regra] = round(float(auc), 3)
    return resultado


def identidade_exata(df, regra, expressao):
    """Confere se a regra é literalmente uma expressão das features."""
    return bool(np.array_equal(df[regra].to_numpy(), expressao.astype(int).to_numpy()))
