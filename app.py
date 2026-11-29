import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y PALETA EDITORIAL (AZUL MARINO, ORO Y VERDE PETRÓLEO)
# ==============================================================================
st.set_page_config(
    page_title="Análisis Longitudinal del Sueño | Huawei Band 10",
    layout="wide",
    initial_sidebar_state="expanded"
)

NAVY = "#0B192C"
NAVY_LIGHT = "#1A3250"
GOLD = "#C9A227"
PETROL = "#1B6B72"
BG_IVORY = "#F6F7F9"
CARD_WHITE = "#FFFFFF"
TEXT_DARK = "#1E293B"
TEXT_MUTED = "#64748B"
BORDER_SUBTLE = "#E2E8F0"

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
        color: {TEXT_DARK};
    }}
    .main {{
        background-color: {BG_IVORY};
    }}

    /* Animación de entrada suave */
    @keyframes fadeIn {{
        from {{ opacity: 0; transform: translateY(10px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    .fade-in {{
        animation: fadeIn 0.55s ease-out forwards;
    }}

    /* Encabezado principal */
    .hero-header {{
        background: linear-gradient(125deg, {NAVY} 0%, {NAVY_LIGHT} 70%, {PETROL} 100%);
        color: #FFFFFF;
        padding: 32px 38px;
        border-radius: 12px;
        border-bottom: 4px solid {GOLD};
        margin-bottom: 24px;
        box-shadow: 0 10px 25px rgba(11, 25, 44, 0.14);
        animation: fadeIn 0.6s ease-out;
    }}
    .hero-kicker {{
        font-size: 0.78rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: {GOLD};
        font-weight: 600;
        margin-bottom: 8px;
    }}
    .hero-title {{
        font-family: 'Playfair Display', serif;
        font-size: 1.95rem;
        font-weight: 700;
        line-height: 1.25;
        margin: 0;
        color: #FFFFFF;
    }}
    .hero-subtitle {{
        font-size: 0.95rem;
        color: #CBD5E1;
        margin-top: 10px;
        margin-bottom: 0;
        font-weight: 300;
    }}

    /* Tarjetas KPI con transición dinámica */
    .kpi-card {{
        background-color: {CARD_WHITE};
        border: 1px solid {BORDER_SUBTLE};
        border-top: 3px solid {NAVY};
        padding: 18px 20px;
        border-radius: 10px;
        transition: transform 0.25s ease, box-shadow 0.25s ease, border-top-color 0.25s ease;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }}
    .kpi-card:hover {{
        transform: translateY(-4px);
        box-shadow: 0 10px 20px rgba(11, 25, 44, 0.09);
        border-top-color: {GOLD};
    }}
    .kpi-label {{
        font-size: 0.72rem;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: {TEXT_MUTED};
        font-weight: 600;
    }}
    .kpi-value {{
        font-family: 'Playfair Display', serif;
        font-size: 1.85rem;
        color: {NAVY};
        font-weight: 700;
        margin: 6px 0 4px 0;
    }}
    .kpi-sub {{
        font-size: 0.8rem;
        color: {PETROL};
        font-weight: 500;
    }}

    /* Encabezado técnico por unidad */
    .unit-box {{
        background-color: {CARD_WHITE};
        border-left: 4px solid {GOLD};
        border-top: 1px solid {BORDER_SUBTLE};
        border-right: 1px solid {BORDER_SUBTLE};
        border-bottom: 1px solid {BORDER_SUBTLE};
        padding: 18px 24px;
        border-radius: 8px;
        margin-bottom: 20px;
        animation: fadeIn 0.45s ease-out;
    }}
    .unit-tag {{
        display: inline-block;
        background-color: {NAVY};
        color: {GOLD};
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 1.2px;
        padding: 4px 10px;
        border-radius: 4px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }}
    .unit-title {{
        font-family: 'Playfair Display', serif;
        font-size: 1.35rem;
        color: {NAVY};
        margin: 2px 0 6px 0;
    }}
    .unit-def {{
        font-size: 0.92rem;
        color: {TEXT_MUTED};
        margin: 0;
        line-height: 1.5;
    }}

    /* Pestañas minimalistas */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        background-color: transparent;
        border-bottom: 1px solid {BORDER_SUBTLE};
        padding-bottom: 6px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background-color: transparent;
        color: {TEXT_MUTED};
        font-weight: 600;
        font-size: 0.86rem;
        padding: 10px 16px;
        border-radius: 6px;
        transition: all 0.2s ease;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        color: {NAVY};
        background-color: #E2E8F0;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {NAVY} !important;
        color: #FFFFFF !important;
        border-bottom: 2px solid {GOLD} !important;
    }}

    /* Caja de diagnóstico del simulador */
    .sim-result {{
        background-color: {CARD_WHITE};
        border: 1px solid {BORDER_SUBTLE};
        border-left: 5px solid {NAVY};
        padding: 22px;
        border-radius: 8px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px rgba(11, 25, 44, 0.06);
    }}
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 1. CARGA DE DATOS PRIMARIOS (127 NOCHES MEDIDAS + 20 DÍAS SIN REGISTRO)
# ==============================================================================
@st.cache_data
def cargar_datos():
    registros = [
        ("2026-02-21", 0, 26), ("2026-02-22", 7, 7), ("2026-02-23", 9, 39),
        ("2026-02-24", 5, 33), ("2026-02-25", 6, 47), ("2026-02-26", 6, 16),
        ("2026-02-27", 5, 0),
        ("2026-03-02", 7, 44), ("2026-03-03", 5, 36), ("2026-03-04", 7, 8),
        ("2026-03-05", 6, 18), ("2026-03-07", 8, 9), ("2026-03-18", 7, 6),
        ("2026-03-19", 5, 51), ("2026-03-20", 7, 46), ("2026-03-21", 8, 42),
        ("2026-03-22", 7, 50), ("2026-03-23", 8, 7), ("2026-03-24", 6, 47),
        ("2026-03-25", 7, 55), ("2026-03-26", 7, 46), ("2026-03-27", 7, 54),
        ("2026-03-28", 7, 15), ("2026-03-29", 1, 33),
        ("2026-04-05", 6, 20), ("2026-04-06", 6, 41), ("2026-04-07", 2, 40),
        ("2026-04-08", 8, 42), ("2026-04-09", 7, 0), ("2026-04-10", 10, 19),
        ("2026-04-11", 9, 6), ("2026-04-12", 9, 30), ("2026-04-13", 7, 36),
        ("2026-04-14", 6, 47), ("2026-04-15", 7, 30), ("2026-04-16", 6, 40),
        ("2026-04-17", 7, 21), ("2026-04-20", 7, 2), ("2026-04-21", 6, 59),
        ("2026-04-22", 6, 5), ("2026-04-23", 7, 19), ("2026-04-24", 8, 56),
        ("2026-04-25", 6, 41), ("2026-04-26", 7, 27), ("2026-04-27", 7, 0),
        ("2026-04-28", 7, 35), ("2026-04-29", 7, 21), ("2026-04-30", 6, 39),
        ("2026-05-01", 9, 55), ("2026-05-28", 8, 10), ("2026-05-30", 9, 38),
        ("2026-06-01", 4, 23), ("2026-06-03", 8, 40), ("2026-06-04", 7, 19),
        ("2026-06-05", 9, 34), ("2026-06-06", 7, 29), ("2026-06-07", 8, 17),
        ("2026-06-08", 8, 24), ("2026-06-11", 8, 26), ("2026-06-12", 7, 52),
        ("2026-06-13", 10, 24), ("2026-06-14", 8, 47), ("2026-06-17", 8, 5),
        ("2026-06-18", 8, 0), ("2026-06-19", 9, 42), ("2026-06-20", 11, 52),
        ("2026-06-22", 8, 27), ("2026-06-23", 7, 7), ("2026-06-24", 7, 13),
        ("2026-06-25", 7, 26), ("2026-06-26", 7, 48), ("2026-06-29", 4, 25),
        ("2026-06-30", 8, 10),
        ("2026-07-01", 7, 3), ("2026-07-16", 6, 42), ("2026-07-17", 7, 52),
        ("2026-07-18", 8, 49), ("2026-07-20", 7, 52), ("2026-07-21", 8, 37),
        ("2026-07-22", 7, 32), ("2026-07-23", 1, 36), ("2026-07-24", 8, 9),
        ("2026-07-25", 8, 13), ("2026-07-26", 8, 43), ("2026-07-27", 8, 1),
        ("2026-07-28", 7, 31), ("2026-07-31", 8, 19),
        ("2026-08-02", 8, 6), ("2026-08-03", 6, 50), ("2026-08-04", 8, 37),
        ("2026-08-05", 6, 52), ("2026-08-06", 7, 52), ("2026-08-07", 8, 27),
        ("2026-08-08", 8, 46), ("2026-08-10", 9, 0), ("2026-08-11", 8, 13),
        ("2026-08-12", 8, 16), ("2026-08-13", 7, 52), ("2026-08-14", 8, 32),
        ("2026-08-15", 7, 45), ("2026-08-16", 6, 57), ("2026-08-20", 9, 2),
        ("2026-08-21", 7, 46), ("2026-08-24", 7, 42), ("2026-08-25", 3, 53),
        ("2026-08-26", 5, 20), ("2026-08-27", 6, 19), ("2026-08-28", 7, 50),
        ("2026-08-29", 7, 32), ("2026-08-31", 6, 55),
        ("2026-09-01", 8, 6), ("2026-09-02", 6, 54), ("2026-09-03", 7, 53),
        ("2026-09-04", 6, 30), ("2026-09-05", 7, 56), ("2026-09-06", 7, 58),
        ("2026-09-07", 6, 43), ("2026-09-08", 7, 9), ("2026-09-09", 5, 35),
        ("2026-09-10", 7, 52), ("2026-09-11", 8, 27), ("2026-09-15", 6, 34),
        ("2026-09-16", 9, 34), ("2026-09-17", 6, 57), ("2026-09-18", 9, 43),
        ("2026-09-19", 8, 56), ("2026-09-21", 7, 20)
    ]
    df_obs = pd.DataFrame(registros, columns=["fecha", "horas", "minutos"])
    df_obs["fecha"] = pd.to_datetime(df_obs["fecha"])
    df_obs["horas_sueno"] = (df_obs["horas"] + df_obs["minutos"] / 60.0).round(2)

    ausencias = pd.to_datetime([
        "2026-02-28", "2026-03-01", "2026-03-06", "2026-04-18", "2026-04-19",
        "2026-06-02", "2026-06-09", "2026-06-10", "2026-06-15", "2026-06-16",
        "2026-06-21", "2026-07-19", "2026-08-01", "2026-08-09", "2026-08-22",
        "2026-08-23", "2026-09-12", "2026-09-13", "2026-09-14", "2026-09-20"
    ])
    df_nulos = pd.DataFrame({"fecha": ausencias, "horas_sueno": np.nan})

    df = pd.concat([df_obs[["fecha", "horas_sueno"]], df_nulos], ignore_index=True)
    df = df.sort_values("fecha").reset_index(drop=True)
    df["id_registro"] = [f"REG-{i+1:03d}" for i in range(len(df))]

    dias_es = {0: "Lunes", 1: "Martes", 2: "Miércoles", 3: "Jueves", 4: "Viernes", 5: "Sábado", 6: "Domingo"}
    meses_es = {2: "Febrero", 3: "Marzo", 4: "Abril", 5: "Mayo", 6: "Junio", 7: "Julio", 8: "Agosto", 9: "Septiembre"}

    df["dia_semana"] = df["fecha"].dt.dayofweek.map(dias_es)
    df["es_fin_semana"] = (df["fecha"].dt.dayofweek >= 4).astype(int)
    df["tipo_dia"] = np.where(df["es_fin_semana"] == 1, "Fin de Semana", "Día Laborable")
    df["mes"] = df["fecha"].dt.month.map(meses_es)
    return df

df_raw = cargar_datos()
n_medidos = int(df_raw["horas_sueno"].notna().sum())
n_nulos = int(df_raw["horas_sueno"].isna().sum())
n_duplicados = int(df_raw.duplicated(subset=["fecha"]).sum())

# ==============================================================================
# 2. PROCESAMIENTO ESTADÍSTICO (U2 Y U3)
# ==============================================================================
serie_raw = df_raw["horas_sueno"].dropna()
media_raw = serie_raw.mean()
mediana_raw = serie_raw.median()
moda_raw = serie_raw.mode()[0]
var_raw = serie_raw.var()
std_raw = serie_raw.std()
rango_raw = serie_raw.max() - serie_raw.min()

Q1, Q3 = serie_raw.quantile(0.25), serie_raw.quantile(0.75)
IQR = Q3 - Q1
lim_inf, lim_sup = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
n_outliers = int(((df_raw["horas_sueno"] < lim_inf) | (df_raw["horas_sueno"] > lim_sup)).sum())

df_clean = df_raw.copy()
df_clean["horas_sueno"] = df_clean["horas_sueno"].fillna(mediana_raw).clip(lower=lim_inf, upper=lim_sup).round(2)
df_clean["horas_noche_anterior"] = df_clean["horas_sueno"].shift(1).fillna(mediana_raw).round(2)
df_clean["promedio_3_dias"] = df_clean["horas_sueno"].rolling(window=3, min_periods=1).mean().round(2)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clean[["horas_sueno", "promedio_3_dias"]])

# ==============================================================================
# 3. INFERENCIA ESTADÍSTICA (U4)
# ==============================================================================
g_fds = df_clean[df_clean["tipo_dia"] == "Fin de Semana"]["horas_sueno"]
g_lab = df_clean[df_clean["tipo_dia"] == "Día Laborable"]["horas_sueno"]
t_stat, p_val_t = stats.ttest_ind(g_fds, g_lab, equal_var=False)
diff_medias = g_fds.mean() - g_lab.mean()
se_diff = np.sqrt(g_fds.var(ddof=1)/len(g_fds) + g_lab.var(ddof=1)/len(g_lab))
ci_low, ci_high = stats.t.interval(0.95, len(g_fds) + len(g_lab) - 2, loc=diff_medias, scale=se_diff)

corr_matrix = df_clean[["horas_sueno", "horas_noche_anterior", "promedio_3_dias", "es_fin_semana"]].corr().round(2)

# ==============================================================================
# 4. MODELADO NO SUPERVISADO K-MEANS (U5)
# ==============================================================================
siluetas = {}
for k in range(2, 7):
    km_eval = KMeans(n_clusters=k, random_state=42, n_init=10)
    siluetas[k] = round(silhouette_score(X_scaled, km_eval.fit_predict(X_scaled)), 3)

kmeans_model = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters_raw = kmeans_model.fit_predict(X_scaled)
centroides_orig = scaler.inverse_transform(kmeans_model.cluster_centers_)
orden = np.argsort(centroides_orig[:, 0])

mapa_perfiles = {
    orden[0]: "Perfil I: Déficit de Descanso",
    orden[1]: "Perfil II: Descanso Estable",
    orden[2]: "Perfil III: Compensación Prolongada"
}
df_clean["Perfil"] = pd.Series(clusters_raw).map(mapa_perfiles)

# ==============================================================================
# BARRA LATERAL: FILTROS DINÁMICOS
# ==============================================================================
with st.sidebar:
    st.markdown(f"<h3 style='font-family:Playfair Display, serif; color:{NAVY}; margin-bottom:2px;'>Panel de Control</h3>", unsafe_allow_html=True)
    st.caption("Estudio Longitudinal • Huawei Band 10")
    st.divider()

    mes_sel = st.selectbox("Periodo Mensual", ["Todos (Febrero – Septiembre)"] + list(df_clean["mes"].unique()))
    dia_sel = st.radio("Clasificación de Jornada", ["Todas", "Día Laborable", "Fin de Semana"])
    rango_hrs = st.slider(
        "Intervalo de Duración (horas)",
        float(df_clean["horas_sueno"].min()),
        float(df_clean["horas_sueno"].max()),
        (float(df_clean["horas_sueno"].min()), float(df_clean["horas_sueno"].max())),
        0.1
    )

    st.divider()
    with st.expander("Ficha Técnica del Conjunto de Datos"):
        st.write(f"**Registros totales:** {len(df_clean)}")
        st.write(f"**Mediciones directas:** {n_medidos}")
        st.write(f"**Ausencias imputadas:** {n_nulos}")
        st.write(f"**Duplicados detectados:** {n_duplicados}")

df_view = df_clean[(df_clean["horas_sueno"] >= rango_hrs[0]) & (df_clean["horas_sueno"] <= rango_hrs[1])].copy()
if mes_sel != "Todos (Febrero – Septiembre)":
    df_view = df_view[df_view["mes"] == mes_sel]
if dia_sel != "Todas":
    df_view = df_view[df_view["tipo_dia"] == dia_sel]

# ==============================================================================
# ENCABEZADO PRINCIPAL Y TARJETAS KPI
# ==============================================================================
st.markdown("""
<div class="hero-header">
    <div class="hero-kicker">Análisis Estadístico y Aprendizaje No Supervisado</div>
    <h1 class="hero-title">¿Existen diferencias estadísticamente significativas en la duración del sueño entre días laborables y fines de semana?</h1>
    <p class="hero-subtitle">Estudio longitudinal de registros biométricos primarios (Febrero – Septiembre de 2026) recolectados mediante Huawei Band 10.</p>
</div>
""", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Registros en Vista</div>
    <div class="kpi-value">{len(df_view)}</div><div class="kpi-sub">De {len(df_clean)} jornadas totales</div></div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Mediana de Duración</div>
    <div class="kpi-value">{df_view['horas_sueno'].median():.2f} h</div><div class="kpi-sub">Referencia clínica: 7.0 – 9.0 h</div></div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Brecha de Fin de Semana</div>
    <div class="kpi-value">+{diff_medias*60:.0f} min</div><div class="kpi-sub">Prueba t: p = {p_val_t:.4f}</div></div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Índice de Silueta (k=3)</div>
    <div class="kpi-value">{siluetas[3]}</div><div class="kpi-sub">Validación del modelo K-Means</div></div>""", unsafe_allow_html=True)

st.write("")

# ==============================================================================
# NAVEGACIÓN POR UNIDADES
# ==============================================================================
t1, t2, t3, t4, t5, t6 = st.tabs([
    "U1 | Contexto y Ética",
    "U2 | Descriptiva y Tukey",
    "U3 | Limpieza y Z-Score",
    "U4 | Prueba t y Pearson",
    "U5 | K-Means",
    "U6 | Simulador y Síntesis"
])

# ------------------------------------------------------------------------------
# U1: CONTEXTO, DATOS PRIMARIOS Y ÉTICA
# ------------------------------------------------------------------------------
with t1:
    st.markdown("""
    <div class="unit-box">
        <span class="unit-tag">U1 • Planteamiento, Recolección Primaria y Ética</span>
        <h3 class="unit-title">Definición del Problema y Gobernanza de Datos</h3>
        <p class="unit-def">Establece la pregunta de investigación, la procedencia verificable de los registros y los principios de privacidad, anonimización y alcance estadístico que rigen el estudio.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Origen de los Datos Primarios y Variables", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Procedencia:** Registros biométricos primarios obtenidos mediante un dispositivo *wearable* (Huawei Band 10) bajo un enfoque longitudinal de caso único ($n = 1$).")
            st.markdown(f"**Cobertura:** {len(df_raw)} jornadas cronológicas entre febrero y septiembre de 2026 ({n_medidos} mediciones efectivas y {n_nulos} días sin uso del dispositivo).")
        with c2:
            st.markdown("**Variables originales:** `fecha`, `dia_semana`, `tipo_dia`, `mes` y `horas_sueno`.")
            st.markdown("**Variables derivadas:** `horas_noche_anterior` y `promedio_3_dias`, construidas exclusivamente a partir de la serie temporal real.")

    with st.expander("Consideraciones Éticas, Privacidad y Limitaciones"):
        st.markdown("""
        - **Consentimiento informado:** Los registros pertenecen íntegramente a la autora del estudio, garantizando autorización plena y ausencia de datos de terceros.
        - **Anonimización:** Se excluye cualquier dato personal identificable (PII); cada observación se indexa mediante códigos internos (`REG-001` a `REG-147`).
        - **Alcance metodológico:** Al tratarse de un estudio de caso único, los hallazgos describen un patrón individual y no son extrapolables a la población general ni sustituyen una evaluación médica.
        """)

    with st.expander("Inspección de la Muestra Cruda (Primeros 10 Registros)"):
        st.dataframe(df_raw[["id_registro", "fecha", "dia_semana", "tipo_dia", "mes", "horas_sueno"]].head(10), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# U2: ESTADÍSTICA DESCRIPTIVA Y REGLA DE TUKEY
# ------------------------------------------------------------------------------
with t2:
    st.markdown("""
    <div class="unit-box">
        <span class="unit-tag">U2 • Estadística Descriptiva y Regla de Tukey (IQR)</span>
        <h3 class="unit-title">Exploración de Tendencia Central, Dispersión y Valores Atípicos</h3>
        <p class="unit-def">Resume el comportamiento central y la variabilidad de los datos crudos; la regla de Tukey utiliza el rango intercuartílico (IQR) para detectar observaciones extremas que distorsionan el promedio.</p>
    </div>
    """, unsafe_allow_html=True)

    g1, g2 = st.columns(2)
    with g1:
        fig_hist = px.histogram(
            df_view, x="horas_sueno", nbins=15,
            title="Distribución de Frecuencias de la Duración del Sueño",
            labels={"horas_sueno": "Duración (horas)", "count": "Frecuencia (jornadas)"},
            color_discrete_sequence=[NAVY]
        )
        fig_hist.add_vline(x=mediana_raw, line_dash="dash", line_color=GOLD, annotation_text=f"Mediana ({mediana_raw:.2f} h)")
        fig_hist.update_layout(plot_bgcolor="white", paper_bgcolor="white", title_font_color=NAVY)
        st.plotly_chart(fig_hist, use_container_width=True)

    with g2:
        fig_box = px.box(
            df_view, x="tipo_dia", y="horas_sueno", color="tipo_dia",
            title="Comparativa de Dispersión por Tipo de Jornada (Boxplot)",
            labels={"tipo_dia": "", "horas_sueno": "Duración (horas)"},
            color_discrete_sequence=[PETROL, NAVY],
            points="all"
        )
        fig_box.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white", title_font_color=NAVY)
        st.plotly_chart(fig_box, use_container_width=True)

    with st.expander("Tabla de Indicadores Descriptivos y Diagnóstico de Atípicos", expanded=False):
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Media Cruda", f"{media_raw:.2f} h")
        m2.metric("Mediana", f"{mediana_raw:.2f} h")
        m3.metric("Moda", f"{moda_raw:.2f} h")
        m4.metric("Varianza", f"{var_raw:.2f} h²")
        m5.metric("Desv. Estándar", f"{std_raw:.2f} h")
        m6.metric("Atípicos (Tukey)", f"{n_outliers}")
        st.caption(f"Rango total observado: {rango_raw:.2f} horas. Límites de Tukey: [{lim_inf:.2f} h, {lim_sup:.2f} h].")

    with st.expander("Evolución Cronológica Completa (Febrero – Septiembre 2026)"):
        fig_line = px.scatter(
            df_view, x="fecha", y="horas_sueno", color="tipo_dia",
            labels={"fecha": "Fecha", "horas_sueno": "Duración (horas)", "tipo_dia": "Jornada"},
            color_discrete_sequence=[PETROL, NAVY]
        )
        fig_line.add_hline(y=7.0, line_dash="dot", line_color=GOLD, annotation_text="Umbral mínimo recomendado (7.0 h)")
        fig_line.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_line, use_container_width=True)

# ------------------------------------------------------------------------------
# U3: LIMPIEZA, IMPUTACIÓN Y ESTANDARIZACIÓN Z-SCORE
# ------------------------------------------------------------------------------
with t3:
    st.markdown("""
    <div class="unit-box">
        <span class="unit-tag">U3 • Imputación por Mediana, Winsorización IQR y Z-Score</span>
        <h3 class="unit-title">Preprocesamiento y Estandarización de Variables</h3>
        <p class="unit-def">Corrige valores faltantes mediante la mediana, acota extremos con límites intercuartílicos y transforma las variables a escala Z-Score (media 0, desviación 1) para garantizar equidad en algoritmos de distancia.</p>
    </div>
    """, unsafe_allow_html=True)

    c_l1, c_l2 = st.columns([1.15, 1])
    with c_l1:
        comp_df = pd.DataFrame({
            "Indicador de Calidad": ["Valores Faltantes", "Registros Duplicados", "Media", "Desviación Estándar", "Mínimo", "Máximo"],
            "Antes (Crudo)": [f"{n_nulos}", f"{n_duplicados}", f"{media_raw:.2f} h", f"{std_raw:.2f} h", f"{serie_raw.min():.2f} h", f"{serie_raw.max():.2f} h"],
            "Después (Limpio)": ["0", "0", f"{df_clean['horas_sueno'].mean():.2f} h", f"{df_clean['horas_sueno'].std():.2f} h", f"{df_clean['horas_sueno'].min():.2f} h", f"{df_clean['horas_sueno'].max():.2f} h"]
        })
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with c_l2:
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Box(y=serie_raw, name="Antes (Crudo)", marker_color="#94A3B8"))
        fig_comp.add_trace(go.Box(y=df_clean["horas_sueno"], name="Después (Limpio)", marker_color=NAVY))
        fig_comp.update_layout(title="Efecto de la Limpieza sobre la Dispersión", yaxis_title="Horas", plot_bgcolor="white", paper_bgcolor="white", title_font_color=NAVY)
        st.plotly_chart(fig_comp, use_container_width=True)

    with st.expander("Detalle Metodológico de las Transformaciones Aplicadas"):
        st.markdown("""
        1. **Imputación por mediana:** Los 20 días sin registro se sustituyeron por la mediana observada para preservar la tendencia central sin sesgo por valores extremos.
        2. **Winsorización (acotamiento IQR):** Los valores atípicos se ajustaron a los límites de Tukey para evitar la pérdida de registros cronológicos.
        3. **Ingeniería de características y Z-Score:** Se calculó el promedio móvil de 3 días y se estandarizaron las variables antes de ingresar al modelo K-Means.
        """)

# ------------------------------------------------------------------------------
# U4: INFERENCIA ESTADÍSTICA (PRUEBA t DE WELCH Y CORRELACIÓN DE PEARSON)
# ------------------------------------------------------------------------------
with t4:
    st.markdown("""
    <div class="unit-box">
        <span class="unit-tag">U4 • Prueba t de Welch, Intervalo de Confianza y Correlación de Pearson</span>
        <h3 class="unit-title">Contraste de Hipótesis y Asociación Lineal</h3>
        <p class="unit-def">La prueba t de Welch evalúa si la diferencia entre medias de dos grupos es estadísticamente significativa; la correlación de Pearson cuantifica la fuerza y dirección de la relación lineal entre variables numéricas.</p>
    </div>
    """, unsafe_allow_html=True)

    col_i1, col_i2 = st.columns([1.05, 1])
    with col_i1:
        st.markdown(f"#### Resultado del Contraste de Hipótesis ($\\alpha = 0.05$)")
        decision = "Se rechaza la hipótesis nula ($H_0$): existe evidencia estadísticamente significativa de una mayor duración del sueño en fines de semana." if p_val_t < 0.05 else "No se rechaza la hipótesis nula ($H_0$): la diferencia observada puede atribuirse a la variabilidad natural."
        st.info(decision)
        st.markdown(f"""
        - **Media en Fin de Semana:** `{g_fds.mean():.2f}` horas
        - **Media en Día Laborable:** `{g_lab.mean():.2f}` horas
        - **Diferencia estimada:** `+{diff_medias*60:.0f}` minutos (`+{diff_medias:.2f}` horas)
        - **Estadístico $t$ de Welch:** `{t_stat:.3f}` | **$p$-valor:** `{p_val_t:.4f}`
        - **Intervalo de Confianza (95%):** `[{ci_low:.2f}, {ci_high:.2f}]` horas
        """)

    with col_i2:
        fig_corr = px.imshow(
            corr_matrix, text_auto=True,
            color_continuous_scale=[[0.0, "#F6F7F9"], [0.5, PETROL], [1.0, NAVY]],
            title="Matriz de Correlación de Pearson",
            labels=dict(color="r"),
            x=["Hoy", "Noche Anterior", "Prom. 3 Días", "Fin de Semana"],
            y=["Hoy", "Noche Anterior", "Prom. 3 Días", "Fin de Semana"]
        )
        fig_corr.update_layout(plot_bgcolor="white", paper_bgcolor="white", title_font_color=NAVY)
        st.plotly_chart(fig_corr, use_container_width=True)

    with st.expander("Nota Metodológica sobre Correlación y Causalidad"):
        st.write("El coeficiente de Pearson mide exclusivamente asociación lineal entre pares de variables. Una correlación elevada entre la duración diaria y el promedio móvil de 3 días refleja dependencia matemática temporal y no implica causalidad directa.")

# ------------------------------------------------------------------------------
# U5: MODELADO NO SUPERVISADO (K-MEANS Y COEFICIENTE DE SILUETA)
# ------------------------------------------------------------------------------
with t5:
    st.markdown("""
    <div class="unit-box">
        <span class="unit-tag">U5 • Agrupamiento K-Means y Coeficiente de Silueta</span>
        <h3 class="unit-title">Segmentación No Supervisada de Perfiles de Descanso</h3>
        <p class="unit-def">K-Means agrupa automáticamente las observaciones en clústeres homogéneos según su cercanía matemática; el coeficiente de silueta mide qué tan bien definidas y separadas se encuentran dichas agrupaciones.</p>
    </div>
    """, unsafe_allow_html=True)

    g_km1, g_km2 = st.columns([1.5, 1])
    with g_km1:
        fig_km = px.scatter(
            df_clean, x="horas_sueno", y="promedio_3_dias", color="Perfil",
            title="Segmentación de Jornadas: Duración Diaria vs. Tendencia de 3 Días",
            labels={"horas_sueno": "Duración diaria (horas)", "promedio_3_dias": "Promedio móvil de 3 días (horas)"},
            color_discrete_map={
                "Perfil I: Déficit de Descanso": GOLD,
                "Perfil II: Descanso Estable": PETROL,
                "Perfil III: Compensación Prolongada": NAVY
            }
        )
        fig_km.add_trace(go.Scatter(
            x=centroides_orig[:, 0], y=centroides_orig[:, 1],
            mode="markers", name="Centroides",
            marker=dict(color="#000000", size=12, symbol="x")
        ))
        fig_km.update_layout(plot_bgcolor="white", paper_bgcolor="white", title_font_color=NAVY)
        st.plotly_chart(fig_km, use_container_width=True)

    with g_km2:
        df_sil = pd.DataFrame({"Clústeres (k)": list(siluetas.keys()), "Coeficiente de Silueta": list(siluetas.values())})
        fig_sil = px.bar(
            df_sil, x="Clústeres (k)", y="Coeficiente de Silueta",
            title="Evaluación de Cohesión por Número de Clústeres",
            color_discrete_sequence=[PETROL]
        )
        fig_sil.update_layout(plot_bgcolor="white", paper_bgcolor="white", title_font_color=NAVY)
        st.plotly_chart(fig_sil, use_container_width=True)

    with st.expander("Tabla Resumen de Centroides y Volumen por Perfil", expanded=True):
        resumen = df_clean.groupby("Perfil").agg(
            Jornadas=("id_registro", "count"),
            Media_Diaria=("horas_sueno", "mean"),
            Media_3_Dias=("promedio_3_dias", "mean")
        ).round(2).reset_index()
        st.dataframe(resumen, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# U6: SIMULADOR INTERACTIVO Y CONCLUSIONES
# ------------------------------------------------------------------------------
with t6:
    st.markdown("""
    <div class="unit-box">
        <span class="unit-tag">U6 • Comunicación Ejecutiva y Simulación Predictiva</span>
        <h3 class="unit-title">Clasificador Interactivo y Síntesis de Hallazgos</h3>
        <p class="unit-def">Traduce los resultados estadísticos y el modelo K-Means en una herramienta operativa que permite evaluar nuevos escenarios de descanso y emitir recomendaciones fundamentadas.</p>
    </div>
    """, unsafe_allow_html=True)

    s1, s2 = st.columns([1, 1.2])
    with s1:
        st.markdown("#### Parámetros de Simulación")
        in_hoy = st.slider("Duración de la jornada actual (horas)", 5.0, 10.0, 7.5, 0.1)
        in_3d = st.slider("Promedio móvil de los últimos 3 días (horas)", 5.5, 9.5, 7.4, 0.1)

        pred_idx = kmeans_model.predict(scaler.transform([[in_hoy, in_3d]]))[0]
        perfil_pred = mapa_perfiles[pred_idx]

        if "Perfil I" in perfil_pred:
            borde = GOLD
            recomendacion = "Se identifica acumulación de deuda de sueño. Se recomienda adelantar el horario de descanso entre 45 y 60 minutos en la siguiente jornada."
        elif "Perfil II" in perfil_pred:
            borde = PETROL
            recomendacion = "El patrón se mantiene dentro del intervalo saludable. Se sugiere conservar la regularidad actual de horarios."
        else:
            borde = NAVY
            recomendacion = "Se observa una fase de compensación prolongada. Conviene moderar la hora de despertar para evitar desajustes al inicio de la semana laboral."

        st.markdown(f"""
        <div class="sim-result" style="border-left-color: {borde};">
            <div style="font-size:0.72rem; letter-spacing:1.2px; color:{TEXT_MUTED}; font-weight:700; text-transform:uppercase;">Clasificación Asignada por K-Means</div>
            <div style="font-family:'Playfair Display', serif; font-size:1.45rem; color:{NAVY}; font-weight:700; margin:6px 0;">{perfil_pred}</div>
            <div style="font-size:0.92rem; color:{TEXT_DARK}; line-height:1.5;">{recomendacion}</div>
        </div>
        """, unsafe_allow_html=True)

    with s2:
        st.markdown("#### Síntesis de Hallazgos")
        with st.expander("1. Respuesta a la Pregunta de Investigación", expanded=True):
            st.write(f"El contraste de hipótesis mediante la prueba t de Welch confirma una diferencia de **+{diff_medias*60:.0f} minutos** en fines de semana respecto a días laborables ($p = {p_val_t:.4f}$), evidenciando un patrón sistemático de compensación.")
        with st.expander("2. Robustez Estadística ante Anomalías"):
            st.write(f"La detección de {n_outliers} jornadas atípicas mediante la regla de Tukey demuestra que la mediana ({mediana_raw:.2f} h) representa con mayor fidelidad el descanso habitual que la media aritmética cruda.")
        with st.expander("3. Utilidad de la Segmentación K-Means"):
            st.write("La combinación de la duración diaria con la tendencia móvil de 3 días permite diferenciar de manera objetiva episodios de déficit, estabilidad y compensación, facilitando el monitoreo preventivo.")
