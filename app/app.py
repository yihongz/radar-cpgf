"""Radar CPGF: painel de priorização de auditoria.

Rodar a partir da raiz do repositório:
    streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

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
from src.preprocess import features_para_novos

AZUL = "#3a76c4"
VERMELHO = "#d1493f"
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
        elif f == "fim_de_semana" and linha["fim_de_semana"] == 1:
            frases.append("caiu em **fim de semana**")
        elif f == "dia_semana":
            frases.append(f"realizada numa **{DIAS[int(linha['dia_semana'])]}**")
        elif f == "dia_do_mes":
            frases.append(f"realizada no **dia {int(linha['dia_do_mes'])}** do mês")
        elif f == "log_n_trans_portador":
            frases.append(f"portador com **{int(linha['n_trans_portador'])} compras** no período")
        elif f == "log_valor_medio_portador":
            frases.append(f"ticket médio do portador de **{moeda(linha['valor_medio_portador'])}**")
        elif f == "log_n_trans_orgao":
            frases.append(f"órgão com **{int(linha['n_trans_orgao'])} compras** no período")
        elif f == "log_valor_vs_media_orgao":
            frases.append(f"valor **{linha['valor_vs_media_orgao']:.1f}× a média** do próprio órgão")
    return frases


@st.cache_data(show_spinner="Carregando transações...")
def carregar_base():
    completa = RAIZ / "data" / "processed" / "cpgf_scored.parquet"
    amostra = RAIZ / "data" / "sample" / "cpgf_scored_sample.parquet"
    if completa.exists():
        df = pd.read_parquet(completa)
        completo = True
    else:
        df = pd.read_parquet(amostra)
        completo = False
    df["mes"] = df["DATA TRANSAÇÃO"].dt.strftime("%Y-%m")
    return df, completo


@st.cache_resource(show_spinner="Carregando modelo...")
def carregar_modelo():
    import joblib
    pipe = joblib.load(RAIZ / "models" / "modelo_final_cpgf.joblib")
    meta = json.loads((RAIZ / "models" / "modelo_final_metadata.json").read_text())
    return pipe, criar_explicador(pipe), meta


@st.cache_data(show_spinner="Calculando importâncias globais...")
def importancias_globais(n=2000):
    df, _ = carregar_base()
    pipe, expl, _ = carregar_modelo()
    exp = explicar(pipe, expl, df.sample(min(n, len(df)), random_state=42))
    return pd.Series(np.abs(exp.values).mean(axis=0), index=exp.feature_names).sort_values()


df, base_completa = carregar_base()
pipe, explicador, meta = carregar_modelo()

st.title("Radar CPGF")
st.markdown(
    "Gastos com o **Cartão de Pagamento do Governo Federal** ordenados por atipicidade, "
    "para apontar o que auditar primeiro. São mais de 200 mil transações no período; "
    "ninguém revisa tudo isso na mão."
)
st.warning(
    "**Limitações. Leia antes de usar.**\n"
    "- Transação **atípica não é fraude**: o painel prioriza a investigação; a conclusão é sempre do auditor.\n"
    "- Modelo treinado com dados de mai/2023 a jul/2025. Mudança de padrão pede novo treino.\n"
    "- Compras **fracionadas** (várias pequenas relacionadas) são subestimadas pelo score. Consulte a coluna de regras na fila.\n"
    "- Transações sigilosas (23% do publicado) saem sem data e sem portador e ficam fora da análise."
)

with st.sidebar:
    st.header("Sobre o projeto")
    st.markdown(
        "**1. O problema.** Auditar milhares de compras públicas sem nenhuma priorização.\n\n"
        "**2. Os dados.** Extratos abertos do CPGF (Portal da Transparência, CGU), "
        "mai/2023 a nov/2025, acesso em 30/06/2026.\n\n"
        "**3. O modelo.** Isolation Forest: aprende o padrão de gasto e mede o quanto "
        "cada transação foge dele.\n\n"
        "**4. As limitações.** No aviso amarelo no topo, sempre visível."
    )
    st.markdown("[Fonte oficial dos dados](https://portaldatransparencia.gov.br/download-de-dados/historico/cpgf)")
    if not base_completa:
        st.caption(
            "Executando com a amostra versionada (30 mil transações). Para a base completa, "
            "rode `python -m src.download 2024 2025` e o notebook 03."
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
    c2.metric("Valor total", moeda_compacta(base["valor"].sum()),
              help=moeda(base["valor"].sum()))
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

    dist = base.groupby(base["DATA TRANSAÇÃO"].dt.dayofweek, as_index=False)["valor"].count()
    dist["dia"] = dist["DATA TRANSAÇÃO"].map(lambda d: DIAS[d].split("-")[0])
    fig = px.bar(dist, x="dia", y="valor",
                 labels={"dia": "", "valor": "nº de transações"},
                 title="Transações por dia da semana")
    fig.update_traces(marker_color=AZUL)
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=380)
    col_b.plotly_chart(fig, use_container_width=True)
    st.caption(
        "O gasto se concentra em dias úteis e valores baixos. É esse padrão que o modelo aprende, "
        "e compras muito fora dele sobem no ranking de atipicidade."
    )

# ---------------------------------------------------------------- fila
with tab2:
    st.markdown("**As transações mais atípicas, na ordem em que merecem revisão.**")
    n = st.slider("Tamanho da fila", 50, 500, 100, step=50)
    fila = df.nlargest(n, "score").reset_index(drop=True)

    regras_nomes = {
        "r1_teto": "valor no teto de dispensa",
        "r2_fim_de_semana": "fim de semana",
        "r3_fracionamento": "possível fracionamento",
        "r4_saque_alto": "saque alto",
    }
    fila["regras"] = fila.apply(
        lambda r: ", ".join(nome for col, nome in regras_nomes.items() if r[col] == 1) or "nenhuma",
        axis=1,
    )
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
    c3.metric("Dia", DIAS[int(linha["dia_semana"])])

    exp = explicar(pipe, explicador, caso)
    shap.plots.waterfall(exp[0], max_display=9, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 4.2)
    st.pyplot(fig, clear_figure=True, use_container_width=False)

    frases = frases_do_alerta(linha, exp.values[0])
    if frases:
        st.markdown("**O que puxou o alerta:** " + "; ".join(frases) + ".")
    st.caption("Barras vermelhas empurram a transação para 'mais atípica'; azuis, para 'mais comum'.")

# ---------------------------------------------------------------- modelo
with tab3:
    st.markdown("**O modelo em números, na linguagem de quem audita.**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Concordância no topo da fila",
              f"{meta['teste_precision_05']*100:.0f} em 100",
              help="Das transações sinalizadas no período de teste, quantas batem com ao menos "
                   "uma regra clássica de suspeita (teto de dispensa, fim de semana, fracionamento, saque alto).")
    c2.metric("Capacidade de ordenação (AUC)", f"{meta['teste_auc_proxy']:.2f}",
              help="1,0 = ordenação perfeita das suspeitas; 0,5 = ordem aleatória.")
    c3.metric("Fila diária", "0,5% do volume",
              help="Capacidade de auditoria assumida ao definir o corte do ranking.")

    st.subheader("O que pesa na decisão (importância global)")
    imp = importancias_globais()
    fig = px.bar(imp, orientation="h",
                 labels={"value": "impacto médio no score (|SHAP|)", "index": ""})
    fig.update_traces(marker_color=AZUL, showlegend=False)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Saque em dinheiro e o calendário da compra (dia do mês, dia da semana) pesam mais "
        "do que o valor em si na decisão do modelo."
    )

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
        "um indício de padrão numérico incomum que não depende das nossas regras de suspeita."
    )

    with st.expander("Detalhes técnicos do modelo"):
        st.markdown(
            f"- **Algoritmo:** Isolation Forest ({meta['params']['n_estimators']} árvores, "
            f"max_samples={meta['params']['max_samples']}), comparado com baseline estatística, "
            "LOF e One-Class SVM no módulo 3.\n"
            f"- **Treino:** transações até {meta['corte_temporal']}; avaliação única no período seguinte.\n"
            f"- **Validação:** concordância com regras de negócio (Precision@0,5% = "
            f"{meta['teste_precision_05']:.3f}), AUC proxy = {meta['teste_auc_proxy']:.3f} e Lei de Benford.\n"
            "- **Código:** `src/` deste repositório; experimentos em `experiments_log.md`."
        )

# ---------------------------------------------------------------- caso novo
with tab4:
    st.markdown(
        "**Suba um arquivo com transações novas e receba o score na hora.** "
        "O pipeline aplica as mesmas transformações do treino (funções de `src/`), "
        "usando a base histórica para as variáveis de comportamento."
    )
    modelo_csv = (
        "DATA TRANSAÇÃO;NOME ÓRGÃO;NOME PORTADOR;NOME FAVORECIDO;TRANSAÇÃO;VALOR TRANSAÇÃO\n"
        "15/12/2025;Ministério da Saúde;FULANO DE TAL;POSTO XYZ LTDA;COMPRA A/V - R$ - APRES;7850,00\n"
        "14/12/2025;Ministério da Saúde;FULANO DE TAL;SAQUE;SAQUE CASH/ATM BB;950,00\n"
    )
    st.download_button("Baixar modelo de arquivo (CSV)", modelo_csv.encode("utf-8"),
                       file_name="modelo_caso_novo.csv", mime="text/csv")

    arquivo = st.file_uploader("CSV separado por ponto e vírgula, colunas do modelo acima", type="csv")
    if arquivo is not None:
        try:
            novos = pd.read_csv(arquivo, sep=";", decimal=",")
            if novos.shape[1] < 2:
                arquivo.seek(0)
                novos = pd.read_csv(arquivo, sep=",", decimal=".")
        except Exception as erro:
            st.error(f"Não consegui ler o arquivo: {erro}")
            novos = None

        obrigatorias = {"DATA TRANSAÇÃO", "NOME ÓRGÃO", "NOME PORTADOR", "TRANSAÇÃO", "VALOR TRANSAÇÃO"}
        if novos is not None and not obrigatorias.issubset(novos.columns):
            st.error("Faltam colunas: " + ", ".join(sorted(obrigatorias - set(novos.columns))))
            novos = None

        if novos is not None:
            casos = features_para_novos(novos, df)
            casos = casos.dropna(subset=["valor", "DATA TRANSAÇÃO"])
            if len(casos) == 0:
                st.error("Nenhuma linha válida após a leitura. Confira datas e valores.")
            else:
                casos["score"] = anomaly_score(pipe, make_model_matrix(casos))
                casos["percentil"] = casos["score"].map(
                    lambda s: (df["score"] < s).mean() * 100)
                casos = casos.sort_values("score", ascending=False).reset_index(drop=True)

                resumo = casos[["DATA TRANSAÇÃO", "NOME ÓRGÃO", "NOME PORTADOR",
                                "TRANSAÇÃO", "valor", "percentil"]].copy()
                resumo["valor"] = resumo["valor"].map(moeda)
                resumo["percentil"] = resumo["percentil"].map(lambda p: f"{p:.1f}")
                resumo.columns = ["data", "órgão", "portador", "tipo", "valor",
                                  "percentil de atipicidade"]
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
                acima = linha_nova["percentil"] >= 99.5
                c3.metric("Entraria na fila de 0,5%?", "sim" if acima else "não")

                exp_novo = explicar(pipe, explicador, caso_novo)
                shap.plots.waterfall(exp_novo[0], max_display=9, show=False)
                fig = plt.gcf()
                fig.set_size_inches(9, 4.2)
                st.pyplot(fig, clear_figure=True, use_container_width=False)

                frases_novo = frases_do_alerta(linha_nova, exp_novo.values[0])
                if frases_novo:
                    st.markdown("**O que pesou:** " + "; ".join(frases_novo) + ".")
                st.caption(
                    "Portador ou órgão ausentes do histórico entram com valores neutros; "
                    "o score deles tende a ser menos confiável."
                )
