"""
Dashboard interactivo — Proyecto Integrador: Cambio Climático y Calentamiento Global
Relación entre emisiones de CO2, consumo de combustibles fósiles y temperatura.

Ejecutar localmente:   streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import (r2_score, confusion_matrix,
                             classification_report, accuracy_score)

# ----------------------------------------------------------------------
# Configuración general
# ----------------------------------------------------------------------
st.set_page_config(page_title="Dashboard Clima · CO₂ y Temperatura",
                   page_icon="🌍", layout="wide")

COL_CO2 = "Emision_anual_de_CO2"          # toneladas
COL_FOS = "Consumo_de_combustibles_fosiles"  # TWh
COL_TMP = "Average surface temperature"      # °C

PALETTE = px.colors.qualitative.Set2


# ----------------------------------------------------------------------
# Carga y preparación de datos (cacheado)
# ----------------------------------------------------------------------
@st.cache_data
def cargar_datos(path="Base_de_Datos_Proyecto.csv"):
    df = pd.read_csv(path, decimal=",")
    for c in [COL_CO2, COL_FOS, COL_TMP]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False),
                              errors="coerce")
    df = df.dropna(subset=[COL_CO2, COL_FOS, COL_TMP]).copy()

    # Anomalía por país: temperatura menos su línea base 1980-2000 (quita la geografía)
    base = (df[df["Anio"].between(1980, 2000)]
            .groupby("Pais")[COL_TMP].mean())
    df["anom"] = df[COL_TMP] - df["Pais"].map(base)
    return df


@st.cache_data
def serie_global(df):
    """Agregado mundial por año."""
    return (df.groupby("Anio")
              .agg(co2=(COL_CO2, "sum"),
                   fosil=(COL_FOS, "sum"),
                   temp_anom=("anom", "mean"))
              .reset_index().dropna())


@st.cache_data
def correlaciones_por_pais(df):
    filas = []
    for pais, d in df.groupby("Pais"):
        filas.append({
            "Pais": pais,
            "corr_CO2": d[COL_CO2].corr(d[COL_TMP]),
            "corr_fosil": d[COL_FOS].corr(d[COL_TMP]),
        })
    return pd.DataFrame(filas)


df = cargar_datos()
g = serie_global(df)

# Diccionario para trabajar CO2 / Fósil con la misma interfaz
VARS = {
    "CO₂ (emisiones, t)": {"col": COL_CO2, "gcol": "co2", "unidad": "toneladas",
                           "escala": 1e9, "esc_lbl": "Gt"},
    "Consumo fósil (TWh)": {"col": COL_FOS, "gcol": "fosil", "unidad": "TWh",
                            "escala": 1000, "esc_lbl": "miles de TWh"},
}

# ----------------------------------------------------------------------
# Barra lateral — navegación
# ----------------------------------------------------------------------
st.sidebar.title("🌍 Navegación")
seccion = st.sidebar.radio(
    "Ir a:",
    ["🏠 Inicio", "🔍 Exploración (EDA)", "🌡️ Relación global",
     "🗺️ Relación por país", "📈 Proyección a 2050",
     "🤖 Clasificación (KNN)", "📝 Conclusiones"]
)
st.sidebar.markdown("---")
st.sidebar.caption(f"Datos: {len(df)} registros · "
                   f"{df['Pais'].nunique()} países · "
                   f"{int(df['Anio'].min())}–{int(df['Anio'].max())}")


# ======================================================================
# 1. INICIO
# ======================================================================
if seccion == "🏠 Inicio":
    st.title("Cambio Climático y Calentamiento Global")
    st.markdown("### Relación entre emisiones de CO₂, consumo de combustibles "
                "fósiles y la temperatura media")

    st.markdown(
        "Este dashboard analiza la relación entre las **emisiones de CO₂**, el "
        "**consumo de combustibles fósiles** y el **incremento de la temperatura "
        "media**, con datos de 10 países entre 1970 y 2024, para identificar "
        "tendencias y proyectar el calentamiento futuro."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Países", df["Pais"].nunique())
    c2.metric("Años", f"{int(df['Anio'].min())}–{int(df['Anio'].max())}")
    corr_glob = g["co2"].corr(g["temp_anom"])
    c3.metric("Correlación CO₂–Temp (global)", f"{corr_glob:.2f}")
    anom_ult = g.loc[g["Anio"].idxmax(), "temp_anom"]
    c4.metric("Anomalía último año", f"+{anom_ult:.2f} °C")

    st.markdown("---")
    st.subheader("Temperatura media global (anomalía) a lo largo del tiempo")
    fig = px.line(g, x="Anio", y="temp_anom", markers=True,
                  labels={"Anio": "Año", "temp_anom": "Anomalía de temperatura (°C)"})
    fig.update_traces(line_color="#c0392b")
    fig.add_hline(y=0, line_dash="dot", line_color="gray")
    st.plotly_chart(fig, use_container_width=True)

    st.info("Usá el menú de la izquierda para recorrer el análisis: exploración, "
            "relación (global y por país), proyección a 2050 y clasificación KNN.")


# ======================================================================
# 2. EXPLORACIÓN (EDA)
# ======================================================================
elif seccion == "🔍 Exploración (EDA)":
    st.title("🔍 Análisis exploratorio")

    paises = st.multiselect("Filtrar países",
                            sorted(df["Pais"].unique()),
                            default=sorted(df["Pais"].unique()))
    d = df[df["Pais"].isin(paises)] if paises else df

    variable = st.selectbox("Variable a visualizar",
                            [COL_TMP, COL_CO2, COL_FOS])
    st.subheader(f"Evolución temporal · {variable}")
    fig = px.line(d.sort_values("Anio"), x="Anio", y=variable, color="Pais",
                  color_discrete_sequence=PALETTE,
                  labels={"Anio": "Año"})
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Estadística descriptiva")
        st.dataframe(d[[COL_CO2, COL_FOS, COL_TMP]].describe().round(2),
                     use_container_width=True)
    with col2:
        st.subheader("Temperatura media por país")
        tmp_pais = (d.groupby("Pais")[COL_TMP].mean()
                    .sort_values().round(1).reset_index())
        st.dataframe(tmp_pais, use_container_width=True, hide_index=True)

    with st.expander("Ver datos crudos"):
        st.dataframe(d, use_container_width=True)


# ======================================================================
# 3. RELACIÓN GLOBAL
# ======================================================================
elif seccion == "🌡️ Relación global":
    st.title("🌡️ Relación a nivel global")
    st.markdown("Sumamos todas las emisiones/consumos del mundo por año y las "
                "cruzamos con la anomalía de temperatura global. **Es donde la "
                "relación aparece con claridad.**")

    etiqueta = st.radio("Variable predictora", list(VARS.keys()), horizontal=True)
    v = VARS[etiqueta]
    gcol, escala, esc_lbl = v["gcol"], v["escala"], v["esc_lbl"]

    X = g[[gcol]].values
    y = g["temp_anom"].values
    modelo = LinearRegression().fit(X, y)
    r2 = modelo.score(X, y)
    corr = g[gcol].corr(g["temp_anom"])
    cv = cross_val_score(modelo, X, y,
                         cv=KFold(5, shuffle=True, random_state=1),
                         scoring="r2").mean()

    c1, c2, c3 = st.columns(3)
    c1.metric("Correlación", f"{corr:.2f}")
    c2.metric("R² (in-sample)", f"{r2:.2f}")
    c3.metric("R² (validación cruzada)", f"{cv:.2f}")

    xs = np.linspace(g[gcol].min(), g[gcol].max(), 100)
    ys = modelo.predict(xs.reshape(-1, 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g[gcol] / escala, y=g["temp_anom"], mode="markers",
                             marker=dict(size=9, color=g["Anio"],
                                         colorscale="Viridis", showscale=True,
                                         colorbar=dict(title="Año")),
                             text=g["Anio"], name="Observado"))
    fig.add_trace(go.Scatter(x=xs / escala, y=ys, mode="lines",
                             line=dict(color="#c0392b", width=3),
                             name=f"Ajuste (R²={r2:.2f})"))
    fig.update_layout(xaxis_title=f"{etiqueta} — global ({esc_lbl})",
                      yaxis_title="Anomalía de temperatura (°C)",
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

    st.success(f"Por cada unidad extra ({esc_lbl}), la anomalía sube "
               f"**{modelo.coef_[0]*escala:+.3f} °C**.")
    st.caption("Nota: CO₂ y consumo fósil están correlacionados al 0.99 — son "
               "prácticamente la misma variable. Por eso los dos modelos dan casi "
               "idéntico y NO deben combinarse en una sola regresión.")


# ======================================================================
# 4. RELACIÓN POR PAÍS
# ======================================================================
elif seccion == "🗺️ Relación por país":
    st.title("🗺️ Relación por país")
    st.markdown("¿La temperatura de cada país sigue a **sus propias** emisiones? "
                "Acá aparece el hallazgo más interesante del proyecto.")

    etiqueta = st.radio("Variable", list(VARS.keys()), horizontal=True)
    v = VARS[etiqueta]
    col = v["col"]
    corr_col = "corr_CO2" if col == COL_CO2 else "corr_fosil"

    tabla = correlaciones_por_pais(df).sort_values(corr_col, ascending=False)
    tabla["Signo"] = np.where(tabla[corr_col] > 0, "Positiva", "Negativa")

    fig = px.bar(tabla.sort_values(corr_col), x=corr_col, y="Pais",
                 orientation="h", color="Signo",
                 color_discrete_map={"Positiva": "#c0392b", "Negativa": "#2471a3"},
                 text=tabla.sort_values(corr_col)[corr_col].round(2),
                 labels={corr_col: "Correlación con la temperatura"})
    fig.add_vline(x=0, line_color="black")
    fig.update_layout(showlegend=True)
    st.plotly_chart(fig, use_container_width=True)

    st.warning("**Francia, Alemania y Reino Unido dan correlación NEGATIVA**: "
               "redujeron sus emisiones durante décadas y aun así se calentaron. "
               "La temperatura de un país no responde a sus propias emisiones, "
               "sino al CO₂ **global**.")

    st.subheader("Explorar un país")
    pais_sel = st.selectbox("País", tabla["Pais"].tolist())
    d = df[df["Pais"] == pais_sel].sort_values("Anio")
    r = d[col].corr(d[COL_TMP])
    color = "#c0392b" if r > 0 else "#2471a3"
    fig2 = px.scatter(d, x=col, y=COL_TMP, color="Anio",
                      color_continuous_scale="Viridis",
                      labels={col: etiqueta, COL_TMP: "Temperatura (°C)"},
                      title=f"{pais_sel}  ·  correlación = {r:+.2f}")
    # Línea de tendencia calculada a mano (evita depender de statsmodels)
    coef = np.polyfit(d[col], d[COL_TMP], 1)
    xs = np.linspace(d[col].min(), d[col].max(), 50)
    fig2.add_trace(go.Scatter(x=xs, y=np.polyval(coef, xs), mode="lines",
                              line=dict(color=color, width=3),
                              name="Tendencia"))
    st.plotly_chart(fig2, use_container_width=True)


# ======================================================================
# 5. PROYECCIÓN A 2050
# ======================================================================
elif seccion == "📈 Proyección a 2050":
    st.title("📈 Proyección de calentamiento a 2050")
    st.markdown("Encadenamos dos modelos: **año → variable** (tendencia) y luego "
                "**variable → temperatura** (modelo de relación). No predecimos la "
                "temperatura desde el año directamente.")

    etiqueta = st.radio("Driver de la proyección", list(VARS.keys()), horizontal=True)
    v = VARS[etiqueta]
    gcol = v["gcol"]

    modelo_rel = LinearRegression().fit(g[[gcol]], g["temp_anom"])
    m_trend = LinearRegression().fit(g[["Anio"]], g[gcol])

    # Backtest honesto
    tr = g[g["Anio"] <= 2012]
    te = g[g["Anio"] > 2012]
    m_bt = LinearRegression().fit(tr[["Anio"]], tr[gcol])
    r2_bt = r2_score(te[gcol], m_bt.predict(te[["Anio"]]))

    anios_fut = pd.DataFrame({"Anio": np.arange(2025, 2051)})
    var_fut = pd.DataFrame({gcol: m_trend.predict(anios_fut)})
    temp_fut = modelo_rel.predict(var_fut)

    c1, c2 = st.columns(2)
    c1.metric("Anomalía proyectada 2050", f"+{temp_fut[-1]:.2f} °C")
    c2.metric("R² backtest tendencia (2013–24)", f"{r2_bt:.2f}",
              help="Negativo = la tendencia lineal no es confiable. "
                   "Tratar como ESCENARIO, no como predicción exacta.")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["Anio"], y=g["temp_anom"], mode="markers",
                             marker=dict(color="gray", size=6), name="Observado"))
    fig.add_trace(go.Scatter(x=g["Anio"], y=modelo_rel.predict(g[[gcol]]),
                             mode="lines", line=dict(color="#2471a3", width=3),
                             name="Modelo de relación (ajuste)"))
    fig.add_trace(go.Scatter(x=anios_fut["Anio"], y=temp_fut, mode="lines",
                             line=dict(color="#c0392b", width=3, dash="dash"),
                             name="Proyección 2025–2050"))
    fig.add_vline(x=2024, line_dash="dot", line_color="gray")
    fig.update_layout(xaxis_title="Año",
                      yaxis_title="Anomalía de temperatura (°C)",
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

    if r2_bt < 0:
        st.warning("El backtest da R² negativo: las emisiones globales no siguen "
                   "una recta perfecta (se aplanaron tras ~2012). Presentar como "
                   "**escenario de tendencia lineal**, no como predicción dura.")


# ======================================================================
# 6. CLASIFICACIÓN KNN
# ======================================================================
elif seccion == "🤖 Clasificación (KNN)":
    st.title("🤖 Clasificación del nivel de calentamiento (KNN)")
    st.markdown("Clasificamos cada país-año en **Bajo / Medio / Alto** calentamiento "
                "(terciles de la anomalía) a partir de año, CO₂ y consumo fósil.")

    k = st.slider("Número de vecinos (k)", 3, 21, 7, step=2)
    incluir_anio = st.checkbox("Incluir 'Año' como variable", value=True,
                               help="Sin el año, la precisión cae: a nivel país las "
                                    "emisiones propias no explican bien la temperatura.")

    dfk = df.copy()
    dfk["nivel"] = pd.qcut(dfk["anom"], 3, labels=["Bajo", "Medio", "Alto"])
    feats = (["Anio"] if incluir_anio else []) + [COL_CO2, COL_FOS]
    Xk, yk = dfk[feats], dfk["nivel"]

    Xtr, Xte, ytr, yte = train_test_split(Xk, yk, test_size=0.25,
                                          random_state=42, stratify=yk)
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    knn.fit(Xtr, ytr)
    pred = knn.predict(Xte)
    acc = accuracy_score(yte, pred)

    c1, c2 = st.columns(2)
    c1.metric("Accuracy (test)", f"{acc:.2f}", help="Azar = 0.33")
    c2.metric("Variables usadas", ", ".join(feats))

    labels = ["Bajo", "Medio", "Alto"]
    cm = confusion_matrix(yte, pred, labels=labels)
    fig = px.imshow(cm, text_auto=True, x=labels, y=labels,
                    color_continuous_scale="Blues",
                    labels=dict(x="Predicho", y="Real", color="Casos"),
                    title=f"Matriz de confusión (acc={acc:.2f})")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Reporte de clasificación detallado"):
        rep = classification_report(yte, pred, zero_division=0, output_dict=True)
        st.dataframe(pd.DataFrame(rep).T.round(2), use_container_width=True)


# ======================================================================
# 7. CONCLUSIONES
# ======================================================================
elif seccion == "📝 Conclusiones":
    st.title("📝 Conclusiones")
    st.markdown(
        """
- **Existe una relación fuerte entre emisiones y temperatura a escala global**
  (correlación ≈ 0.89, R² ≈ 0.80). Por cada gigatonelada extra de CO₂, la anomalía
  sube alrededor de 0.09 °C.

- **CO₂ y consumo de combustibles fósiles son intercambiables** (correlación 0.99):
  quemar fósiles genera el CO₂. Por eso ambos modelos dan resultados casi idénticos,
  y no deben combinarse en una misma regresión.

- **A nivel país la relación se rompe**: Francia, Alemania y Reino Unido muestran
  correlación *negativa* porque bajaron sus emisiones y aun así se calentaron. La
  temperatura de un país responde al CO₂ **global**, no al propio.

- **Proyección a 2050**: bajo un escenario de tendencia lineal, la anomalía llegaría
  a ≈ +1.7 °C sobre la base 1980–2000. Es un escenario, no una predicción dura: el
  backtest muestra que la trayectoria de emisiones es la mayor fuente de incertidumbre.

- **La clasificación KNN** alcanza ≈ 59 % de acierto (vs 33 % del azar), distinguiendo
  bien los niveles Bajo y Alto de calentamiento.
        """
    )
    st.caption("Proyecto Integrador — Ciencia de Datos Ambientales.")
