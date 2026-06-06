
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="Asignación Estratégica Óptima de Capital")

st.title("Asignación Estratégica Óptima de Capital para Empresa Constructora y Desarrolladora")
st.markdown("""
Herramienta ejecutiva basada en la lógica de Harry Markowitz adaptada a alternativas estratégicas empresariales.
Carga una base histórica de ROI por unidad de negocio, proyecto, canal o iniciativa para estimar la mejor asignación de capital.
""")

with st.sidebar:
    st.header("Configuración")
    simulaciones = st.number_input("Número de simulaciones", min_value=100, max_value=100000, value=5000, step=100)
    presupuesto = st.number_input("Presupuesto total disponible", min_value=0.0, value=1000000.0)
    riesgo_max = st.number_input("Riesgo máximo permitido (0=sin límite)", min_value=0.0, value=0.0)
    roi_min = st.number_input("ROI mínimo esperado (0=sin límite)", value=0.0)
    horizonte = st.selectbox("Horizonte de planeación", ["Mensual","Trimestral","Anual","Multianual"])

archivo = st.file_uploader("Cargar archivo Excel (.xlsx)", type=["xlsx"])

if archivo is None:
    st.info("Cargue un archivo Excel para iniciar el análisis.")
    st.stop()

try:
    df = pd.read_excel(archivo)

    if df.shape[0] < 3:
        st.error("Se requieren al menos 3 observaciones históricas.")
        st.stop()

    fecha_col = df.columns[0]
    alternativas = list(df.columns[1:])

    if len(alternativas) < 1:
        st.error("Debe existir al menos una alternativa estratégica.")
        st.stop()

    datos = df.copy()
    for c in alternativas:
        datos[c] = pd.to_numeric(datos[c], errors="coerce")

    datos = datos.dropna()

    retornos = datos[alternativas].mean()
    riesgos = datos[alternativas].std()

    resumen = pd.DataFrame({
        "ROI Esperado": retornos,
        "Riesgo": riesgos
    })

    corr = datos[alternativas].corr()
    cov = datos[alternativas].cov()

    st.subheader("Retorno esperado y riesgo")
    st.dataframe(resumen)

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Matriz de Correlación")
        st.dataframe(corr)
        fig_corr = px.imshow(corr, text_auto=True, aspect="auto", title="Heatmap Correlación")
        st.plotly_chart(fig_corr, use_container_width=True)

    with c2:
        st.subheader("Matriz de Covarianza")
        st.dataframe(cov)
        fig_cov = px.imshow(cov, text_auto=True, aspect="auto", title="Heatmap Covarianza")
        st.plotly_chart(fig_cov, use_container_width=True)

    st.sidebar.subheader("Restricciones por alternativa")
    min_inv, max_inv, max_pct, min_pct = {}, {}, {}, {}
    excluir = {}

    for a in alternativas:
        excluir[a] = st.sidebar.checkbox(f"Excluir {a}", False)
        min_inv[a] = st.sidebar.number_input(f"Min inversión {a}", min_value=0.0, value=0.0, key=f"mn_{a}")
        max_inv[a] = st.sidebar.number_input(f"Max inversión {a}", min_value=0.0, value=presupuesto, key=f"mx_{a}")
        max_pct[a] = st.sidebar.slider(f"Max % {a}", 0.0, 1.0, 1.0, key=f"mp_{a}")
        min_pct[a] = st.sidebar.slider(f"Min % {a}", 0.0, 1.0, 0.0, key=f"mip_{a}")

    n = len(alternativas)
    resultados = []

    for _ in range(int(simulaciones)):
        pesos = np.random.random(n)

        for i, a in enumerate(alternativas):
            if excluir[a]:
                pesos[i] = 0

        if pesos.sum() == 0:
            continue

        pesos = pesos / pesos.sum()

        valido = True

        for i, a in enumerate(alternativas):
            monto = pesos[i] * presupuesto

            if pesos[i] > max_pct[a] or pesos[i] < min_pct[a]:
                valido = False

            if monto < min_inv[a] or monto > max_inv[a]:
                valido = False

        port_roi = np.sum(pesos * retornos.values)
        port_riesgo = np.sqrt(np.dot(pesos.T, np.dot(cov.values, pesos)))

        if riesgo_max > 0 and port_riesgo > riesgo_max:
            valido = False

        if roi_min > 0 and port_roi < roi_min:
            valido = False

        if not valido:
            continue

        sharpe = port_roi / port_riesgo if port_riesgo > 0 else 0

        resultados.append({
            "ROI": port_roi,
            "Riesgo": port_riesgo,
            "Sharpe": sharpe,
            "Pesos": pesos
        })

    if len(resultados) == 0:
        st.warning("Ninguna simulación cumple las restricciones.")
        st.stop()

    res = pd.DataFrame([{
        "ROI": r["ROI"],
        "Riesgo": r["Riesgo"],
        "Sharpe": r["Sharpe"]
    } for r in resultados])

    idx = res["Sharpe"].idxmax()
    mejor = resultados[idx]

    st.subheader("Frontera Eficiente Estratégica")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=res["Riesgo"], y=res["ROI"],
        mode="markers",
        text=res["Sharpe"]
    ))
    fig.add_trace(go.Scatter(
        x=[mejor["Riesgo"]],
        y=[mejor["ROI"]],
        mode="markers",
        marker=dict(symbol="star", size=16, color="red"),
        name="Óptima"
    ))
    st.plotly_chart(fig, use_container_width=True)

    asignacion = pd.DataFrame({
        "Alternativa": alternativas,
        "Peso %": mejor["Pesos"] * 100,
        "Capital": mejor["Pesos"] * presupuesto
    })

    st.subheader("Asignación Óptima")
    st.dataframe(asignacion)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ROI Esperado", f"{mejor['ROI']:.4f}")
    m2.metric("Riesgo", f"{mejor['Riesgo']:.4f}")
    m3.metric("Sharpe", f"{mejor['Sharpe']:.4f}")
    m4.metric("Capital", f"${presupuesto:,.2f}")

    fig_dona = px.pie(asignacion, values="Capital", names="Alternativa", hole=0.5,
                      title="Distribución Óptima del Capital")
    st.plotly_chart(fig_dona, use_container_width=True)

    mayor = asignacion.sort_values("Capital", ascending=False).iloc[0]["Alternativa"]
    menor = asignacion.sort_values("Capital").iloc[0]["Alternativa"]

    st.subheader("Resumen Ejecutivo")
    st.markdown(f"""
    - La alternativa que recibe mayor capital es **{mayor}**.
    - La alternativa más subponderada es **{menor}**.
    - ROI esperado del portafolio óptimo: **{mejor['ROI']:.4f}**.
    - Riesgo esperado: **{mejor['Riesgo']:.4f}**.
    - La diversificación reduce el riesgo al combinar alternativas con correlaciones diferentes.
    - Restricciones aplicadas: presupuesto, mínimos, máximos, concentración, ROI y riesgo.
    - Recomendación final: ejecutar la asignación óptima mostrada para maximizar retorno ajustado por riesgo.
    """)

except Exception as e:
    st.error(f"Error: {e}")
