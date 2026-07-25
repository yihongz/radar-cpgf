"""Radar CPGF: painel de priorização de auditoria.

Rodar a partir da raiz do repositório:
    streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.explain import criar_explicador, explicar
from src.modeling import MODEL_FEATURES, anomaly_score, first_digit_dist, make_model_matrix
from src.preprocess import add_features_basicas, add_features_grupo, aplicar_historico
from src.rules import NOMES_LEGIVEIS, REGRAS_INDEPENDENTES, TODAS_AS_REGRAS

AZUL = "#3a76c4"
VERMELHO = "#d1493f"
AREIA = "#e9c46a"
CINZA = "#6f6f6f"
DIAS = ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira",
        "sexta-feira", "sábado", "domingo"]

st.set_page_config(page_title="Radar CPGF", layout="wide")


def moeda(v):
    return "R$ " + f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def moeda_compacta(v):
    if v >= 1e9:
        return f"R$ {v/1e9:.1f} bi".replace(".", ",")
    if v >= 1e6:
        return f"R$ {v/1e6:.1f} mi".replace(".", ",")
    return moeda(v)


def frases_do_alerta(linha, valores_shap, n=3):
    """Traduz as maiores contribuições SHAP em frases sobre a transação."""
    frases = []
    for i in np.argsort(-valores_shap)[:n]:
        if valores_shap[i] <= 0:
            continue
        f = MODEL_FEATURES[i]
        if f == "is_saque" and linha["is_saque"] == 1:
            frases.append("é **saque em dinheiro**, modalidade com menor rastreabilidade")
        elif f == "log_valor":
            frases.append(f"valor de **{moeda(linha['valor'])}**, alto para o padrão geral")
        elif f == "dia_do_mes":
            frases.append(f"realizada no **dia {int(linha['dia_do_mes'])}** do mês")
        elif f == "n_par_dia" and linha["n_par_dia"] > 1:
            frases.append(f"**{int(linha['n_par_dia'])} compras** no mesmo fornecedor no mesmo dia")
        elif f == "log_soma_par_dia" and linha["n_par_dia"] > 1:
            frases.append(f"o conjunto do dia soma **{moeda(linha['soma_par_dia'])}** nesse fornecedor")
        elif f == "dias_desde_ultima_par":
            d = linha["dias_desde_ultima_par"]
            frases.append("primeira compra registrada nesse fornecedor" if d >= 999
                          else f"**{int(d)} dia(s)** desde a compra anterior no mesmo fornecedor")
        elif f == "n_portador_dia" and linha["n_portador_dia"] > 1:
            frases.append(f"o portador fez **{int(linha['n_portador_dia'])} compras** nesse dia")
        elif f == "log_n_trans_portador":
            frases.append(f"portador com **{int(linha['n_trans_portador'])} compras** no histórico")
        elif f == "log_valor_medio_portador":
            frases.append(f"ticket médio do portador de **{moeda(linha['valor_medio_portador'])}**")
        elif f == "log_n_trans_orgao":
            frases.append(f"órgão com **{int(linha['n_trans_orgao'])} compras** no histórico")
        elif f == "log_valor_vs_media_orgao":
            frases.append(f"valor **{linha['valor_vs_media_orgao']:.1f}x a média** do próprio órgão")
    return frases


def regras_da_linha(linha):
    ativas = [NOMES_LEGIVEIS[r] for r in TODAS_AS_REGRAS if linha.get(r, 0) == 1]
    return ", ".join(ativas) if ativas else "nenhuma"


@st.cache_data(show_spinner="Carregando transações...")
def carregar_base():
    completa = RAIZ / "data" / "processed" / "cpgf_scored.parquet"
    amostra = RAIZ / "data" / "sample" / "cpgf_scored_sample.parquet"
    caminho = completa if completa.exists() else amostra
    df = pd.read_parquet(caminho)
    df["mes"] = df["DATA TRANSAÇÃO"].dt.strftime("%Y-%m")
    return df, completa.exists()


@st.cache_resource(show_spinner="Carregando modelo...")
def carregar_modelo():
    pipe = joblib.load(RAIZ / "models" / "modelo_final_cpgf.joblib")
    meta = json.loads((RAIZ / "models" / "modelo_final_metadata.json").read_text())
    historico = joblib.load(RAIZ / "models" / "historico_treino.joblib")
    return pipe, criar_explicador(pipe), meta, historico


@st.cache_data(show_spinner="Calculando importâncias globais...")
def importancias_globais(n=2000):
    df, _ = carregar_base()
    pipe, expl, _, _ = carregar_modelo()
    exp = explicar(pipe, expl, df.sample(min(n, len(df)), random_state=42))
    return pd.Series(np.abs(exp.values).mean(axis=0), index=exp.feature_names).sort_values()


df, base_completa = carregar_base()
pipe, explicador, meta, historico = carregar_modelo()

st.title("Radar CPGF")
st.markdown(
    "Gastos com o **Cartão de Pagamento do Governo Federal** ordenados por atipicidade, "
    "para apontar o que auditar primeiro. São mais de 200 mil transações no período; "
    "ninguém revisa tudo isso na mão."
)
st.warning(
    "**Limitações. Leia antes de usar.**\n"
    "- Transação **atípica não é fraude**: o painel prioriza a investigação; a conclusão é sempre do auditor.\n"
    "- O modelo **não vê o calendário**. Fim de semana e feriado continuam sendo filtros do auditor, "
    "e servem aqui como verificação independente do ranking.\n"
    "- Modelo treinado com dados de mai/2023 a jul/2025. Mudança de padrão pede novo treino.\n"
    "- Transações sigilosas (23% do publicado) saem sem data e sem portador e ficam fora da análise."
)

with st.sidebar:
    st.header("Sobre o projeto")
    st.markdown(
        "**1. O problema.** Auditar milhares de compras públicas sem nenhuma priorização.\n\n"
        "**2. Os dados.** Extratos abertos do CPGF (Portal da Transparência, CGU), "
        "mai/2023 a nov/2025, acesso em 30/06/2026.\n\n"
        "**3. O modelo.** Isolation Forest: aprende o padrão de compra e mede o quanto "
        "cada transação foge dele, com atenção às compras repetidas no mesmo fornecedor.\n\n"
        "**4. As limitações.** No aviso amarelo no topo, sempre visível."
    )
    st.markdown("[Fonte oficial dos dados](https://portaldatransparencia.gov.br/download-de-dados/historico/cpgf)")
    if not base_completa:
        st.caption(
            "Executando com a amostra versionada (30 mil transações). Para a base completa, "
            "rode `python -m src.download 2024 2025` e os notebooks."
        )
    st.caption("Paulo Almeida · Projeto Integrado (Ciência de Dados)")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Panorama", "Fila de auditoria", "Como o modelo decide", "Analisar caso novo"])

# ---------------------------------------------------------------- panorama
with tab1:
    filtro_orgao = st.multiselect(
        "Filtrar por órgão superior (vazio = todos)",
        options=sorted(df["NOME ÓRGÃO SUPERIOR"].unique()),
    )
    base = df[df["NOME ÓRGÃO SUPERIOR"].isin(filtro_orgao)] if filtro_orgao else df

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transações", f"{len(base):,}".replace(",", "."))
    c2.metric("Valor total", moeda_compacta(base["valor"].sum()), help=moeda(base["valor"].sum()))
    c3.metric("Sinalizadas (top 0,5%)", f"{int(base['sinalizada'].sum()):,}".replace(",", "."))
    pct_valor = base.loc[base["sinalizada"] == 1, "valor"].sum() / max(base["valor"].sum(), 1) * 100
    c4.metric("Valor sinalizado", f"{pct_valor:.1f}%",
              help="Fatia do valor total concentrada nas transações sinalizadas.")

    serie = base.groupby("mes", as_index=False)["valor"].sum()
    fig = px.line(serie, x="mes", y="valor", markers=True,
                  labels={"mes": "", "valor": "valor total (R$)"},
                  title="Gasto mensal no cartão")
    fig.update_traces(line_color=AZUL, line_width=2, marker_size=7)
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=330)
    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns(2)
    top_orgaos = (base[base["sinalizada"] == 1]
                  .groupby("NOME ÓRGÃO SUPERIOR", as_index=False)
                  .size().nlargest(10, "size"))
    fig = px.bar(top_orgaos.sort_values("size"), x="size", y="NOME ÓRGÃO SUPERIOR",
                 orientation="h", labels={"size": "transações sinalizadas", "NOME ÓRGÃO SUPERIOR": ""},
                 title="Órgãos com mais transações sinalizadas")
    fig.update_traces(marker_color=AZUL)
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=380)
    col_a.plotly_chart(fig, use_container_width=True)

    grupo = base.groupby("n_par_dia", as_index=False).agg(
        transacoes=("valor", "size"), sinalizadas=("sinalizada", "sum"))
    grupo = grupo[grupo["n_par_dia"] <= 8]
    grupo["taxa"] = grupo["sinalizadas"] / grupo["transacoes"] * 100
    fig = px.bar(grupo, x="n_par_dia", y="taxa",
                 labels={"n_par_dia": "compras no mesmo fornecedor no dia", "taxa": "% sinalizado"},
                 title="Quanto mais compras repetidas no dia, mais o radar sinaliza")
    fig.update_traces(marker_color=AZUL)
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=380)
    col_b.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Uma compra isolada raramente é sinalizada. O radar reage quando o mesmo portador "
        "volta ao mesmo fornecedor várias vezes no mesmo dia, que é o desenho típico de uma "
        "compra fracionada para não passar pelo teto de licitação."
    )

# ---------------------------------------------------------------- fila
with tab2:
    st.markdown("**As transações mais atípicas, na ordem em que merecem revisão.**")
    n = st.slider("Tamanho da fila", 50, 500, 100, step=50)
    fila = df.nlargest(n, "score").reset_index(drop=True)
    fila["regras"] = fila.apply(regras_da_linha, axis=1)

    tabela = fila[["DATA TRANSAÇÃO", "NOME ÓRGÃO SUPERIOR", "NOME PORTADOR",
                   "NOME FAVORECIDO", "TRANSAÇÃO", "valor", "percentil", "regras"]].copy()
    tabela.insert(0, "nº", range(1, len(tabela) + 1))
    tabela["valor"] = tabela["valor"].map(moeda)
    tabela["percentil"] = tabela["percentil"].map(lambda p: f"{p:.1f}")
    tabela.columns = ["nº", "data", "órgão superior", "portador", "favorecido",
                      "tipo", "valor", "percentil de atipicidade", "regras de suspeita"]
    st.dataframe(tabela, hide_index=True, height=340)

    st.divider()
    pos = st.selectbox(
        "Detalhar transação",
        options=range(len(fila)),
        format_func=lambda i: f"{i+1}º · {moeda(fila.iloc[i]['valor'])} · {fila.iloc[i]['NOME ÓRGÃO SUPERIOR']}",
    )
    caso = fila.iloc[[pos]]
    linha = fila.iloc[pos]

    c1, c2, c3 = st.columns(3)
    c1.metric("Valor", moeda(linha["valor"]))
    c2.metric("Percentil de atipicidade", f"{linha['percentil']:.1f} de 100")
    c3.metric("Compras no fornecedor no dia", int(linha["n_par_dia"]),
              help="Quantas compras o mesmo portador fez nesse fornecedor no mesmo dia.")

    exp = explicar(pipe, explicador, caso)
    shap.plots.waterfall(exp[0], max_display=11, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 4.6)
    st.pyplot(fig, clear_figure=True, use_container_width=False)

    frases = frases_do_alerta(linha, exp.values[0])
    if frases:
        st.markdown("**O que puxou o alerta:** " + "; ".join(frases) + ".")
    st.caption("Barras vermelhas empurram a transação para 'mais atípica'; azuis, para 'mais comum'.")

# ---------------------------------------------------------------- modelo
with tab3:
    st.markdown("**O modelo em números, na linguagem de quem audita.**")
    teto = next(r for r in meta["decomposicao"] if "teto" in r["regra"])
    frac = next(r for r in meta["decomposicao"] if "acima do teto" in r["regra"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Compras coladas no teto de licitação", f"{teto['lift']:.0f}x mais no topo",
              help="Compras entre R$ 7.200 e R$ 8.000 aparecem no topo da fila 63 vezes mais "
                   "do que na base, e o modelo não recebe nenhuma informação sobre esse "
                   "limite legal. É a evidência mais forte de que ele descobre padrão.")
    c2.metric("Fracionamento acima do teto", f"{frac['lift']:.0f}x mais no topo",
              help="Grupos de compras no mesmo fornecedor no mesmo dia que somados passam de "
                   "R$ 8.000. O modelo recebe o tamanho e a soma do grupo, então aqui ele usa "
                   "um sinal que demos, e não descobre sozinho.")
    c3.metric("Achados fora de qualquer regra", f"{meta['teste_sem_regra']*100:.0f}%",
              help="Fatia do topo que nenhuma regra de auditoria explicaria. É onde o "
                   "modelo agrega valor além de um filtro.")

    st.subheader("De onde vem o acerto, regra por regra")
    dec = pd.DataFrame(meta["decomposicao"])
    fig = px.bar(dec.sort_values("lift"), x="lift", y="regra", orientation="h", color="grupo",
                 color_discrete_map={"independente": AZUL, "in-sample": AREIA},
                 labels={"lift": "quantas vezes mais frequente no topo do que na base",
                         "regra": "", "grupo": ""},
                 log_x=True)
    fig.add_vline(x=1, line_dash="dash", line_color=VERMELHO)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=360,
                      legend=dict(orientation="h", y=1.15))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Em azul, as regras que o modelo não consegue enxergar: a concordância com elas é "
        "evidência independente. Em areia, as regras ligadas às informações que o modelo "
        "recebe, entre elas o fracionamento: mostram que ele usa o sinal que demos, e por "
        "isso não valem como prova de descoberta. A tabela completa está em experiments_log.md."
    )

    st.subheader("O que pesa na decisão")
    imp = importancias_globais()
    fig = px.bar(imp, orientation="h",
                 labels={"value": "impacto médio no score (|SHAP|)", "index": ""})
    fig.update_traces(marker_color=AZUL, showlegend=False)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=420)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Validação independente: Lei de Benford")
    topo = df[df["sinalizada"] == 1]
    digitos = pd.DataFrame({
        "dígito": list(range(1, 10)) * 2,
        "frequência": np.concatenate([first_digit_dist(df["valor"].to_numpy()),
                                      first_digit_dist(topo["valor"].to_numpy())]),
        "conjunto": ["base completa"] * 9 + ["topo sinalizado"] * 9,
    })
    fig = px.bar(digitos, x="dígito", y="frequência", color="conjunto", barmode="group",
                 color_discrete_map={"base completa": AZUL, "topo sinalizado": VERMELHO})
    esperado = np.log10(1 + 1 / np.arange(1, 10))
    fig.add_trace(go.Scatter(x=list(range(1, 10)), y=esperado, mode="lines+markers",
                             name="esperado (Benford)", line=dict(color=CINZA, dash="dash"),
                             marker=dict(symbol="diamond", size=8)))
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=360,
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Em valores financeiros legítimos, o primeiro dígito costuma seguir a curva de Benford "
        "(linha tracejada). A base completa acompanha a curva; o topo sinalizado desvia dela, "
        "um indício que não passa nem pelas features nem pelas regras de suspeita."
    )

    with st.expander("Detalhes técnicos do modelo"):
        st.markdown(
            f"- **Algoritmo:** Isolation Forest ({meta['params']['n_estimators']} árvores, "
            f"max_samples={meta['params']['max_samples']}), comparado com baseline estatística, "
            "LOF e One-Class SVM.\n"
            f"- **Treino:** transações até {meta['corte_temporal']}; avaliação única no período seguinte.\n"
            f"- **Métrica de seleção:** Precision@0,5% contra as regras independentes "
            f"({meta['teste_precision_independente']:.3f} no teste, acaso "
            f"{meta['teste_acaso_independente']:.3f}).\n"
            "- **Calendário fora das features:** dia da semana e fim de semana eram feature e "
            "regra de avaliação ao mesmo tempo, o que inflava a métrica. Foram removidos.\n"
            "- **Código:** `src/` deste repositório; experimentos em `experiments_log.md`."
        )

# ---------------------------------------------------------------- caso novo
with tab4:
    st.markdown(
        "**Suba um arquivo com transações novas e receba o score na hora.** "
        "O pipeline aplica as mesmas transformações do treino (funções de `src/`), "
        "usando o histórico de portadores e órgãos aprendido no período de treino."
    )
    modelo_csv = (
        "DATA TRANSAÇÃO;NOME ÓRGÃO;NOME PORTADOR;NOME FAVORECIDO;TRANSAÇÃO;VALOR TRANSAÇÃO\n"
        "15/12/2025;Ministério da Saúde;FULANO DE TAL;POSTO XYZ LTDA;COMPRA A/V - R$ - APRES;7850,00\n"
        "15/12/2025;Ministério da Saúde;FULANO DE TAL;POSTO XYZ LTDA;COMPRA A/V - R$ - APRES;7200,00\n"
        "15/12/2025;Ministério da Saúde;FULANO DE TAL;POSTO XYZ LTDA;COMPRA A/V - R$ - APRES;6900,00\n"
        "14/12/2025;Ministério da Saúde;FULANO DE TAL;SAQUE;SAQUE CASH/ATM BB;950,00\n"
    )
    st.download_button("Baixar modelo de arquivo (CSV)", modelo_csv.encode("utf-8"),
                       file_name="modelo_caso_novo.csv", mime="text/csv")
    st.caption(
        "O modelo de arquivo traz três compras seguidas no mesmo fornecedor no mesmo dia, "
        "somando mais de R$ 21 mil: é o desenho de uma compra fracionada."
    )

    arquivo = st.file_uploader("CSV separado por ponto e vírgula, colunas do modelo acima", type="csv")
    if arquivo is not None:
        novos = None
        try:
            novos = pd.read_csv(arquivo, sep=";", decimal=",")
            if novos.shape[1] < 2:
                arquivo.seek(0)
                novos = pd.read_csv(arquivo, sep=",", decimal=".")
        except Exception as erro:
            st.error(f"Não consegui ler o arquivo: {erro}")

        obrigatorias = {"DATA TRANSAÇÃO", "NOME ÓRGÃO", "NOME PORTADOR",
                        "NOME FAVORECIDO", "TRANSAÇÃO", "VALOR TRANSAÇÃO"}
        if novos is not None and not obrigatorias.issubset(novos.columns):
            st.error("Faltam colunas: " + ", ".join(sorted(obrigatorias - set(novos.columns))))
            novos = None

        if novos is not None:
            casos = aplicar_historico(add_features_grupo(add_features_basicas(
                novos.assign(**{
                    "DATA TRANSAÇÃO": pd.to_datetime(novos["DATA TRANSAÇÃO"], dayfirst=True, errors="coerce"),
                    "VALOR TRANSAÇÃO": pd.to_numeric(novos["VALOR TRANSAÇÃO"], errors="coerce"),
                }))), historico)
            casos = casos.dropna(subset=["valor", "DATA TRANSAÇÃO"])

            if len(casos) == 0:
                st.error("Nenhuma linha válida após a leitura. Confira datas e valores.")
            else:
                casos["score"] = anomaly_score(pipe, make_model_matrix(casos))
                casos["percentil"] = casos["score"].map(lambda s: (df["score"] < s).mean() * 100)
                casos = casos.sort_values("score", ascending=False).reset_index(drop=True)

                resumo = casos[["DATA TRANSAÇÃO", "NOME ÓRGÃO", "NOME PORTADOR",
                                "TRANSAÇÃO", "valor", "n_par_dia", "percentil"]].copy()
                resumo["valor"] = resumo["valor"].map(moeda)
                resumo["percentil"] = resumo["percentil"].map(lambda p: f"{p:.1f}")
                resumo.columns = ["data", "órgão", "portador", "tipo", "valor",
                                  "compras no fornecedor no dia", "percentil de atipicidade"]
                st.dataframe(resumo, hide_index=True)

                idx = 0
                if len(casos) > 1:
                    idx = st.selectbox(
                        "Detalhar linha",
                        options=range(len(casos)),
                        format_func=lambda i: f"{i+1}ª · {moeda(casos.iloc[i]['valor'])} · {casos.iloc[i]['NOME ÓRGÃO']}",
                    )
                caso_novo = casos.iloc[[idx]]
                linha_nova = casos.iloc[idx]

                c1, c2, c3 = st.columns(3)
                c1.metric("Valor", moeda(linha_nova["valor"]))
                c2.metric("Percentil de atipicidade", f"{linha_nova['percentil']:.1f} de 100")
                c3.metric("Entraria na fila de 0,5%?",
                          "sim" if linha_nova["percentil"] >= 99.5 else "não")

                exp_novo = explicar(pipe, explicador, caso_novo)
                shap.plots.waterfall(exp_novo[0], max_display=11, show=False)
                fig = plt.gcf()
                fig.set_size_inches(9, 4.6)
                st.pyplot(fig, clear_figure=True, use_container_width=False)

                frases_novo = frases_do_alerta(linha_nova, exp_novo.values[0])
                if frases_novo:
                    st.markdown("**O que pesou:** " + "; ".join(frases_novo) + ".")
                st.caption(
                    "As compras repetidas são contadas dentro do próprio arquivo enviado. "
                    "Portador ou órgão fora do histórico de treino entram como estreantes e "
                    "recebem valores neutros, então o score deles é menos confiável."
                )
