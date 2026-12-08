"""
Willakuy · protección y restauración de bosques de queñual (Polylepis) en el Parque Nacional Huascarán.

    GFS actual (Open-Meteo) -> modelo de downscaling (models/modelo.pt) -> riesgo de incendio a 3 km
                                                                        -> días aptos para plantar
                                                                        -> quebradas priorizadas y aviso

Ejecutar desde la raíz del repositorio:  streamlit run app/app.py
"""
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import altair as alt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
from gfs_forecast import get_gfs_forecast  # noqa: E402
from modelo import Ensamble  # noqa: E402
import riesgo  # noqa: E402

STATIC = APP / "recursos" / "static.npz"
CACHE = APP / "gfs_cache.npz"
RESPALDO = APP / "recursos" / "gfs_respaldo.npz"     # última descarga buena, por si Open-Meteo falla
FOTO_PORTADA = "app/static/img/huascaran_norte.jpg"   # servida por Streamlit (enableStaticServing)
FOTO_QUENUAL = APP / "static" / "img" / "quenual_llanganuco.jpg"

st.set_page_config(page_title="Willakuy · queñuales del Huascarán", page_icon=":material/forest:", layout="wide")

# Nivel de riesgo -> (color de texto, fondo tenue, color markdown de Streamlit). Siempre va con su palabra.
RIESGO = {"Alto": ("#B91C1C", "#FEE2E2", "red"), "Medio": ("#B45309", "#FEF3C7", "orange"),
          "Bajo": ("#166534", "#DCFCE7", "green")}
RGB = {"Alto": [220, 38, 38], "Medio": [245, 158, 11], "Bajo": [22, 163, 74]}
TINTA, TINTA_2, PAPEL = "#132A1C", "#4B6352", "#F7F9F6"
TITULAR = "'Bricolage Grotesque', sans-serif"

# Íconos dibujados (trazo 2, 24x24) para el HTML propio; los widgets usan Material Symbols de Streamlit.
_SVG = {"fuego": "M12 3c1 3 4 4.5 4 8.5a4 4 0 0 1-8 0c0-2 1-3 2-4 0 1.5.8 2.5 2 2.5-1-2.5-.5-5 0-7z",
        "brote": "M12 21v-8M12 13c0-4-3-6-7-6 0 4 3 6 7 6zM12 11c0-3 2.5-5 6-5 0 3-2.5 5-6 5z",
        "ok": "M20 12a8 8 0 1 1-16 0 8 8 0 0 1 16 0zM8.5 12.5l2.5 2.5 4.5-5",
        "no": "M20 12a8 8 0 1 1-16 0 8 8 0 0 1 16 0zM6.5 6.5l11 11"}


def icono(nombre, tam=20):
    return (f"<svg class='wk-ic' width='{tam}' height='{tam}' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
            f"stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
            f"<path d='{_SVG[nombre]}'/></svg>")


st.markdown(f"""
<style>
.block-container {{padding-top: 2.6rem; padding-bottom: 2.5rem;}}
::selection {{background:#CDE7C9; color:{TINTA};}}
.wk-ic {{flex:none; vertical-align:-4px;}}
.wk-hero {{position:relative; border-radius:14px; overflow:hidden; color:{PAPEL}; min-height:168px;
          padding:26px 28px 22px; display:flex; flex-direction:column; justify-content:flex-end; gap:10px;
          background:linear-gradient(90deg, rgba(19,42,28,.94) 0%, rgba(19,42,28,.78) 45%, rgba(19,42,28,.18) 100%),
                     url('{FOTO_PORTADA}') center 38% / cover no-repeat, {TINTA};}}
.wk-hero h1 {{font-family:{TITULAR}; font-weight:800; font-size:2.6rem; line-height:1; letter-spacing:-.03em;
             margin:0; padding:0; color:{PAPEL};}}
.wk-hero h1 a {{display:none !important;}}
.wk-hero p {{margin:0; max-width:52ch; font-size:1.02rem; line-height:1.4; color:#DCE7DE;}}
.wk-hero .wk-quechua {{font-size:.85rem; color:#B9CDBE; font-style:italic;}}
.wk-badges {{display:flex; flex-wrap:wrap; gap:6px;}}
.wk-badge {{font-size:.78rem; color:#E3EDE5; border:1px solid rgba(247,249,246,.35); border-radius:999px;
           padding:3px 10px; background:rgba(19,42,28,.35);}}
.wk-estado {{border-radius:12px; padding:16px 20px; margin:16px 0 4px 0; border:1px solid; display:flex; gap:14px;}}
.wk-estado h2 {{font-family:{TITULAR}; font-weight:700; margin:0 0 6px 0; font-size:1.35rem; line-height:1.25;
               letter-spacing:-.01em; padding:0;}}
.wk-estado p {{margin:3px 0; font-size:1rem; color:{TINTA}; max-width:75ch;}}
.wk-estado .wk-meta {{font-size:.86rem; color:{TINTA_2}; margin-top:8px;}}
.wk-cargando {{border:1px dashed #B9CBB9; color:{TINTA_2}; background:#EEF3EC;}}
.wk-h {{font-family:{TITULAR}; font-size:1.2rem; font-weight:700; letter-spacing:-.01em; color:{TINTA};
       margin:2rem 0 .2rem 0 !important; padding:0;}}
.wk-h a, .wk-estado h2 a {{display:none !important;}}
.wk-nota {{font-size:.88rem; color:{TINTA_2}; margin:0 0 .5rem 0;}}
.wk-leyenda {{display:flex; align-items:center; flex-wrap:wrap; gap:6px 10px; font-size:.82rem; color:{TINTA_2}; margin-top:6px;}}
.wk-grad {{flex:0 1 220px; min-width:120px; height:10px; border-radius:5px;}}
.wk-creditos {{font-size:.78rem; color:{TINTA_2};}}
.wk-creditos a {{color:{TINTA_2};}}
[data-testid="stSidebar"] [data-testid="stImage"] img {{border-radius:10px;}}
</style>
""", unsafe_allow_html=True)


def miles(n):
    return f"{int(n):,}".replace(",", " ")          # espacio que no corta la cifra


def titulo(texto, nota=None):
    st.markdown(f"<p class='wk-h' role='heading' aria-level='2'>{texto}</p>"
                + (f"<p class='wk-nota'>{nota}</p>" if nota else ""), unsafe_allow_html=True)


@st.cache_resource
def cargar_modelo():
    return Ensamble.cargar(), dict(np.load(STATIC))


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def correr(modo, desde, hasta):
    modelo, static = cargar_modelo()
    aviso = None
    if modo == "actual":
        try:
            X, t = get_gfs_forecast(forecast_hours=120, past_hours=3, cache_path=str(CACHE), cache_max_age_h=3)
            np.savez_compressed(RESPALDO, X=X, times=t)
        except Exception as e:  # sin internet o límite de la API: usamos la última descarga
            if not RESPALDO.exists():
                raise
            d = np.load(RESPALDO)
            X, t = d["X"], d["times"]
            aviso = f"No se pudo descargar el GFS ({type(e).__name__}); se usa la última descarga guardada."
        lluvia = riesgo.lluvia_por_quebrada(t)
    else:
        X, t = get_gfs_forecast(start_date=desde, end_date=hasta)
        lluvia = riesgo.lluvia_por_quebrada(t, desde, hasta)
    Y = modelo.predecir(X, t)                 # <- el modelo de downscaling, el mismo de Kaggle
    return X, np.asarray(t), Y, lluvia, aviso


def fuego_sin_modelo(X, static):
    """Índice de incendio con el GFS de 27 km tal cual (celda más cercana), para comparar con el modelo."""
    gi = np.abs(static["gfs_lats"][None, :] - static["wrf_lats"][:, None]).argmin(1)
    gj = np.abs(static["gfs_lons"][None, :] - static["wrf_lons"][:, None]).argmin(1)
    g = X[:, gi][:, :, gj]
    return riesgo.fosberg(g[..., 1], g[..., 0], np.hypot(g[..., 2], g[..., 3]))


# ---------------------------------------------------------------------------
# Mapa interactivo: celdas de 3 km con sus datos + quebradas
# ---------------------------------------------------------------------------
CAPAS = {"Incendio": ("fuego", "YlOrRd", 0, 80, "Índice de incendio máximo (0-100)", ":material/local_fire_department:"),
         "Helada": ("tmin", "coolwarm", -10, 20, "Temperatura mínima (°C)", ":material/ac_unit:"),
         "Humedad": ("rhmin", "BrBG", 0, 100, "Humedad mínima (%)", ":material/water_drop:")}

# Posición de cada etiqueta para que no se pisen donde las quebradas están juntas.
ETIQUETA = {"Cojup": ("end", [-10, 0]), "Quilcayhuanca": ("start", [10, -9]), "Shallap": ("start", [10, 9]),
            "Ishinca": ("end", [-10, 0]), "Parón": ("end", [-10, 0]), "Santa Cruz": ("end", [-10, 0])}


def leyenda(cmap, vmin, vmax, etiqueta):
    cols = [matplotlib.colors.to_hex(plt.get_cmap(cmap)(x)) for x in np.linspace(0, 1, 6)]
    st.markdown(f"<div class='wk-leyenda'><span>{vmin}</span><div class='wk-grad' style='background:linear-gradient("
                f"90deg,{','.join(cols)})'></div><span>{vmax}</span><span>{etiqueta}. Celdas tenues: fuera del "
                f"hábitat de queñual.</span></div>", unsafe_allow_html=True)


def quebrada_cercana(static):
    """Nombre de la quebrada más cercana (≤ 15 km) para cada celda, o cadena vacía."""
    la, lo = np.meshgrid(static["wrf_lats"], static["wrf_lons"], indexing="ij")
    mejor, nombre = np.full(la.shape, 15.0), np.full(la.shape, "", dtype=object)
    for n, (qa, qo) in riesgo.QUEBRADAS.items():
        d = np.hypot((la - qa) * 111.3, (lo - qo) * 111.3 * np.cos(np.radians(qa)))
        m = d < mejor
        mejor[m], nombre[m] = d[m], n
    return nombre


def fmt(x, dec=0):
    return f"{x:.{dec}f}".replace("-", "−")


def celdas(capa, res, static):
    """Una entrada por celda de 3 km: polígono, color de la capa y el texto que aparece al pasar el cursor."""
    clave, cmap, vmin, vmax = CAPAS[capa][:4]
    z = res[clave]
    rgba = (plt.get_cmap(cmap)(np.clip((z - vmin) / (vmax - vmin), 0, 1)) * 255).astype(int)
    hab = riesgo.mascara_habitat(static)
    pend = riesgo.pendiente_grados(static)
    cerca = quebrada_cercana(static)
    la, lo, dem = static["wrf_lats"], static["wrf_lons"], static["dem"]
    dla, dlo = float(abs(la[1] - la[0])) / 2, float(abs(lo[1] - lo[0])) / 2
    filas = []
    for i in range(len(la)):
        for j in range(len(lo)):
            a, o = float(la[i]), float(lo[j])
            # floats de Python redondeados: los tipos de numpy llegan mal al mapa (deck.gl) y rompen la capa
            s, n, w, e = round(a - dla, 5), round(a + dla, 5), round(o - dlo, 5), round(o + dlo, 5)
            lugar = f" · cerca de Quebrada {cerca[i, j]}" if cerca[i, j] else ""
            filas.append({
                "poly": [[w, s], [e, s], [e, n], [w, n]],
                "color": [*rgba[i, j, :3].tolist(), 215 if hab[i, j] else 70],
                "titulo": f"Celda {i:02d}-{j:02d} · {miles(dem[i, j])} m{lugar}",
                # texto plano por campo: deck.gl escapa el HTML que va dentro de los valores
                "l1": f"Índice de incendio: {fmt(res['fuego'][i, j])} / 100",
                "l2": f"T mín.: {fmt(res['tmin'][i, j], 1)} °C · Humedad mín.: {fmt(res['rhmin'][i, j])} %",
                "l3": f"Viento máx.: {fmt(res['vmax'][i, j], 1)} m/s · Pendiente: {fmt(pend[i, j])}°",
                "l4": f"Hábitat potencial de queñual: {'sí' if hab[i, j] else 'no'}",
                "accion": riesgo.recomendacion_celda(res['fuego'][i, j], res['aptos'][i, j], hab[i, j], pend[i, j])})
    return filas


def mapa(capa, res, static, df, focos, elegida):
    capas = [pdk.Layer("PolygonLayer", celdas(capa, res, static), get_polygon="poly", get_fill_color="color",
                       stroked=False, pickable=True, auto_highlight=True, highlight_color=[19, 42, 28, 90])]
    puntos = []
    for _, f in df.iterrows():
        anc, off = ETIQUETA.get(f["Quebrada"], ("start", [10, 0]))
        puntos.append({"nombre": f["Quebrada"], "lat": riesgo.QUEBRADAS[f["Quebrada"]][0],
                       "lon": riesgo.QUEBRADAS[f["Quebrada"]][1], "color": RGB[f["Incendio"]],
                       "radio": 2600 if f["Quebrada"] == elegida else 1600, "anc": anc, "off": off,
                       "titulo": f"Quebrada {f['Quebrada']}",
                       "l1": f"Incendio {f['Incendio'].lower()} · índice máx. {f['Índice máx.']:.0f}",
                       "l2": f"Peor momento: {riesgo.fmt_hora(f['Hora más crítica'])}",
                       "l3": f"T mín.: {fmt(f['T mín. (°C)'], 1)} °C · Humedad mín.: {f['Humedad mín. (%)']:.0f} %",
                       "l4": f"Días para plantar: {f['Días para plantar']}",
                       "accion": "Patrullar y prohibir quemas." if f["Incendio"] == "Alto" else
                                 "No realizar quemas." if f["Incendio"] == "Medio" else "Sin alerta de incendio."})
    capas.append(pdk.Layer("ScatterplotLayer", puntos, get_position="[lon, lat]", get_fill_color="color",
                           get_radius="radio", get_line_color=[255, 255, 255], line_width_min_pixels=2,
                           stroked=True, pickable=True))
    capas.append(pdk.Layer("TextLayer", puntos, get_position="[lon, lat]", get_text="nombre", get_size=13,
                           get_color=[19, 42, 28], get_text_anchor="anc", get_alignment_baseline='"center"',
                           get_pixel_offset="off", font_weight=700, outline_width=3, outline_color=[255, 255, 255],
                           font_settings={"sdf": True}, character_set='"auto"',
                           font_family='"Arial, Helvetica, sans-serif"'))
    if focos is not None and len(focos):
        capas.append(pdk.Layer("ScatterplotLayer", focos.rename(columns={"latitude": "lat", "longitude": "lon"}),
                               get_position="[lon, lat]", get_fill_color=[0, 0, 0], get_radius=900, pickable=False))
    vista = pdk.ViewState(latitude=-9.35, longitude=-77.52, zoom=7.55, pitch=0)
    # sin zoom con la rueda: así la página se desplaza aunque el cursor pase por el mapa (zoom con + y −)
    vistas = [pdk.View(type="MapView", controller={"scrollZoom": False, "dragRotate": False, "touchRotate": False})]
    estilo = {"backgroundColor": TINTA, "color": PAPEL, "fontFamily": "Atkinson Hyperlegible, sans-serif",
              "fontSize": "13px", "lineHeight": "1.45", "maxWidth": "290px", "borderRadius": "8px", "padding": "10px 12px"}
    return pdk.Deck(layers=capas, views=vistas, initial_view_state=vista, map_style=pdk.map_styles.CARTO_LIGHT,
                    tooltip={"html": "<b>{titulo}</b><br/>{l1}<br/>{l2}<br/>{l3}<br/>{l4}<br/><i>{accion}</i>",
                             "style": estilo})


# ---------------------------------------------------------------------------
# Gráficos de la quebrada (ejes en español, umbrales visibles)
# ---------------------------------------------------------------------------
EJE_DIA = "['dom','lun','mar','mié','jue','vie','sáb'][utcday(datum.value)] + ' ' + utcdate(datum.value)"


def graficos(serie):
    """Tres gráficos (incendio, T mínima, humedad) con nombres de columna simples: Vega lee el '.' como anidado."""
    d = pd.DataFrame({"t": serie["Hora (Lima)"].dt.strftime("%Y-%m-%dT%H:00:00Z"),   # hora de Lima como UTC del eje
                      "fuego": serie["Índice de incendio"], "tmin": serie["T mín. (°C)"], "rh": serie["Humedad (%)"]})
    x = alt.X("t:T", title=None, scale=alt.Scale(type="utc"),
              axis=alt.Axis(labelExpr=EJE_DIA, tickCount="day", grid=True))
    tip = alt.Tooltip("t:T", title="Hora (Lima)", format="%d/%m %H:00", formatType="utc")

    def estilo(c):
        return (c.configure_view(stroke=None)
                .configure_axis(labelColor=TINTA_2, titleColor=TINTA_2, labelFont="Atkinson Hyperlegible",
                                titleFont="Atkinson Hyperlegible", labelFontSize=12, titleFontSize=12))

    bandas = pd.DataFrame({"y0": [0, riesgo.FUEGO_MEDIO, riesgo.FUEGO_ALTO],
                           "y1": [riesgo.FUEGO_MEDIO, riesgo.FUEGO_ALTO, 100], "c": ["#DCFCE7", "#FEF3C7", "#FEE2E2"]})
    fondo = alt.Chart(bandas).mark_rect(opacity=0.7).encode(y="y0:Q", y2="y1:Q", color=alt.Color("c:N", scale=None))
    fuego = alt.Chart(d).mark_line(color="#B91C1C", strokeWidth=2.5).encode(
        x, alt.Y("fuego:Q", scale=alt.Scale(domain=[0, 100]), title="Índice de incendio"),
        tooltip=[tip, alt.Tooltip("fuego:Q", title="Índice", format=".0f")])
    t = alt.Chart(d).mark_line(color="#2563EB").encode(
        x, alt.Y("tmin:Q", title="T mín. (°C)"), tooltip=[tip, alt.Tooltip("tmin:Q", title="T mín. (°C)", format=".1f")])
    helada = alt.Chart(pd.DataFrame({"y": [riesgo.PLANTAR_TMIN]})).mark_rule(strokeDash=[4, 4], color="#2563EB").encode(y="y:Q")
    rh = alt.Chart(d).mark_line(color="#0F766E").encode(
        x, alt.Y("rh:Q", scale=alt.Scale(domain=[0, 100]), title="Humedad (%)"),
        tooltip=[tip, alt.Tooltip("rh:Q", title="Humedad (%)", format=".0f")])
    return (estilo((fondo + fuego).properties(height=180)), estilo((t + helada).properties(height=120)),
            estilo(rh.properties(height=120)))


def estado_html(df, ha_alto, meta):
    n_alto, n_medio = int((df["Incendio"] == "Alto").sum()), int((df["Incendio"] == "Medio").sum())
    top = df.iloc[0]
    if n_alto:
        nivel, ic, titulo_ = "Alto", "fuego", f"Riesgo alto de incendio en {n_alto} de {len(df)} quebradas"
        detalle = (f"{miles(ha_alto)} ha de hábitat de queñual expuestas. Momento más crítico: "
                   f"{riesgo.fmt_hora(top['Hora más crítica'])} en {top['Quebrada']}. Patrullar primero: "
                   + ", ".join(df[df["Incendio"] == "Alto"]["Quebrada"].head(3)) + ".")
    elif n_medio:
        nivel, ic, titulo_ = "Medio", "fuego", f"Riesgo moderado de incendio en {n_medio} de {len(df)} quebradas"
        detalle = f"Pico el {riesgo.fmt_hora(top['Hora más crítica'])} en {top['Quebrada']}. No realizar quemas."
    else:
        nivel, ic, titulo_ = "Bajo", "ok", "Riesgo de incendio bajo en todo el parque"
        detalle = "Ninguna quebrada supera el umbral de alerta en este periodo."
    plantar = df[df["Días para plantar"] != "ninguno"]
    if len(plantar):
        linea = (f"{icono('brote', 18)} Buenas condiciones para plantar en {len(plantar)} de {len(df)} quebradas: "
                 + ", ".join(plantar["Quebrada"].head(4)) + ("…" if len(plantar) > 4 else "."))
    else:
        linea = f"{icono('no', 18)} Ninguna quebrada con días aptos para plantar en este periodo."
    color, fondo, _ = RIESGO[nivel]
    return (f"<div class='wk-estado' role='status' style='background:{fondo}; border-color:{color}55'>"
            f"<div style='color:{color}'>{icono(ic, 28)}</div><div>"
            f"<h2 style='color:{color}'>{titulo_}</h2><p>{detalle}</p><p>{linea}</p>"
            f"<p class='wk-meta'>{meta}</p></div></div>")


# ---------------------------------------------------------------------------
# Barra lateral: el escenario y el bosque que se protege
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image(str(FOTO_QUENUAL), caption="Queñual (Polylepis) junto a la laguna Llanganuco.")
    st.subheader("Escenario", anchor=False)
    modo = st.radio("Datos", ["Pronóstico actual", "Temporada seca 2024 (demo)"], index=0,
                    help="La demo muestra julio de 2024, temporada seca, cuando el riesgo de incendio es mayor.")
    if modo != "Pronóstico actual":
        desde = st.date_input("Desde", date(2024, 7, 20), format="DD/MM/YYYY")
        hasta = st.date_input("Hasta", desde + timedelta(days=3), format="DD/MM/YYYY")
    horizonte = st.select_slider("Horizonte", options=[24, 48, 72, 96], value=96,
                                 format_func=lambda h: f"{h // 24} día" + ("s" if h > 24 else ""))
    with st.expander("¿Cómo se calcula?"):
        st.markdown(
            f"- **Incendio:** índice de Fosberg con temperatura, humedad y viento del modelo a 3 km. "
            f"≥ {riesgo.FUEGO_ALTO:.0f} alto, ≥ {riesgo.FUEGO_MEDIO:.0f} medio.\n"
            f"- **Plantar:** día sin helada bajo {riesgo.PLANTAR_TMIN:.0f} °C, humedad media ≥ {riesgo.PLANTAR_RH:.0f} % "
            f"y viento < {riesgo.PLANTAR_VIENTO:.0f} m/s.\n"
            f"- **Hábitat potencial:** celdas entre {riesgo.BANDA[0]} y {riesgo.BANDA[1]} m.\n"
            "- **Pendiente:** calculada del relieve a 3 km; subestima las laderas locales.\n"
            "- **Complementos externos:** lluvia (Open-Meteo) y focos de calor (NASA FIRMS); no los predice el modelo.")

# ---------------------------------------------------------------------------
# Portada (se pinta antes del cálculo, para que la primera carga no quede en blanco)
# ---------------------------------------------------------------------------
demo = modo != "Pronóstico actual"
st.markdown(
    f"<header class='wk-hero'><h1>Willakuy</h1>"
    f"<p>Riesgo de incendio y ventanas de plantación a 3 km para los bosques de queñual del Parque Nacional "
    f"Huascarán.</p><p class='wk-quechua'>willakuy: «avisar», en quechua</p><div class='wk-badges'>"
    f"<span class='wk-badge'>GFS 27 km → IA 3 km</span>"
    f"<span class='wk-badge'>{'Demo · temporada seca 2024' if demo else 'Pronóstico de hoy'}</span></div></header>",
    unsafe_allow_html=True)
estado = st.empty()
estado.markdown(
    "<div class='wk-estado wk-cargando' role='status'><div><h2 style='font-size:1.1rem'>Preparando el pronóstico "
    "a 3 km…</h2><p style='color:inherit'>Descargamos el GFS y corremos el modelo. La primera carga tarda unos "
    "30 segundos; después es inmediata.</p></div></div>", unsafe_allow_html=True)

try:
    if demo:
        X, t, Y, lluvia, aviso = correr("pasado", str(desde), str(hasta))
    else:
        X, t, Y, lluvia, aviso = correr("actual", None, None)
except Exception as e:
    estado.error(f"No se pudo obtener el pronóstico ({type(e).__name__}). Revisa la conexión a internet o prueba "
                 "la demo de temporada seca en la barra lateral.")
    st.stop()
_, static = cargar_modelo()

ini = 0 if demo else int(np.searchsorted(t, datetime.now(timezone.utc).strftime("%Y%m%d%H")))
sl = slice(ini, ini + horizonte)
Xh, th, Yh = X[sl], t[sl], Y[sl]
ll = None if lluvia is None else {k: v[sl] for k, v in lluvia.items()}
if len(th) == 0:
    estado.error("El pronóstico descargado no cubre las próximas horas. Vuelve a cargar la página en unos minutos.")
    st.stop()

df, series, ffwi = riesgo.evaluar(Yh, Xh, th, static, ll)
res = riesgo.resumen_celdas(Yh, ffwi, th)
focos = riesgo.focos_firms(static)
habitat = riesgo.mascara_habitat(static)
ha_alto = int((habitat & (ffwi.max(0) >= riesgo.FUEGO_ALTO)).sum() * riesgo.HA_CELDA)
ha_alto_gfs = int((habitat & (fuego_sin_modelo(Xh, static).max(0) >= riesgo.FUEGO_ALTO)).sum() * riesgo.HA_CELDA)
d0, d1 = riesgo.a_lima(th[0]), riesgo.a_lima(th[-1])
meta = f"Periodo: {riesgo.fmt_dia(d0)} {d0.hour}:00 → {riesgo.fmt_dia(d1)} {d1.hour}:00, hora de Lima."
if ha_alto or ha_alto_gfs:
    meta += (f" Con el modelo a 3 km: {miles(ha_alto)} ha en riesgo alto; con el GFS de 27 km sin el modelo: "
             f"{miles(ha_alto_gfs)} ha.")
if focos is not None:
    meta += f" Focos de calor activos (NASA FIRMS): {len(focos)}."
estado.markdown(estado_html(df, ha_alto, meta), unsafe_allow_html=True)
if aviso:
    st.warning(aviso)

# La selección de quebrada se recuerda por orden del ranking: si cambia el escenario o el horizonte,
# el orden cambia y la elección vuelve a la quebrada más crítica (evita mostrar una y marcar otra).
CLAVE_Q = "quebrada_" + "_".join(df["Quebrada"])


def resaltar_nivel(v):
    color, fondo, _ = RIESGO.get(v, (TINTA, "transparent", ""))
    return f"background-color:{fondo}; color:{color}; font-weight:700"


# ---------------------------------------------------------------------------
# Mapa + listas de decisión
# ---------------------------------------------------------------------------
izq, der = st.columns([5, 4], gap="large")
with der:
    titulo("Prioridades por quebrada")
    t_fuego, t_plantar = st.tabs([":material/local_fire_department: ¿Dónde patrullo?", ":material/eco: ¿Dónde planto?"])
    with t_fuego:
        v = df[["Quebrada", "Incendio", "Índice máx.", "Hora más crítica"]].copy()
        v["Hora más crítica"] = v["Hora más crítica"].map(lambda d: f"{riesgo.fmt_dia(d)} {d.hour}:00")
        st.dataframe(v.style.map(resaltar_nivel, subset=["Incendio"]), hide_index=True, width="stretch", height=460,
                     column_config={
                         "Quebrada": st.column_config.TextColumn("Quebrada", width="medium"),
                         "Incendio": st.column_config.TextColumn("Riesgo", width="small"),
                         "Índice máx.": st.column_config.NumberColumn("Índice", format="%d", width="small",
                                                                      help="Índice de incendio máximo, 0 a 100"),
                         "Hora más crítica": st.column_config.TextColumn("Peor momento", width="small")})
    with t_plantar:
        p = df[["Quebrada", "Días para plantar", "T mín. (°C)", "Humedad mín. (%)", "Lluvia total (mm)"]].copy()
        p["n"] = p["Días para plantar"].map(lambda s: 0 if s == "ninguno" else s.count(",") + 1)
        p = p.sort_values(["n", "T mín. (°C)"], ascending=False).drop(columns="n")
        p["Días para plantar"] = p["Días para plantar"].str.replace("ninguno", "Ninguno")
        if ll is None:
            p = p.drop(columns="Lluvia total (mm)")
        apto = lambda s: f"color:{RIESGO['Bajo'][0]}; font-weight:700" if s != "Ninguno" else f"color:{TINTA_2}"
        st.dataframe(p.style.map(apto, subset=["Días para plantar"]).format(precision=1), hide_index=True,
                     width="stretch", height=460)

with izq:
    titulo("Mapa a 3 km", "Toca o pasa el cursor sobre cualquier celda o quebrada para ver sus datos y la acción sugerida.")
    capa = st.segmented_control("Capa", list(CAPAS), default="Incendio", label_visibility="collapsed",
                                format_func=lambda c: f"{CAPAS[c][5]} {c}") or "Incendio"
    elegida = st.session_state.get(CLAVE_Q) or df["Quebrada"].iloc[0]
    st.pydeck_chart(mapa(capa, res, static, df, focos, elegida), height=470)
    _, cm, vmin, vmax, etiqueta, _ = CAPAS[capa]
    leyenda(cm, vmin, vmax, etiqueta)

# ---------------------------------------------------------------------------
# Detalle de una quebrada y aviso para compartir
# ---------------------------------------------------------------------------
titulo("Aviso para la quebrada", "Elige la quebrada. La llama roja o naranja marca riesgo alto o medio de incendio.")
nivel_de = dict(zip(df["Quebrada"], df["Incendio"]))
nombre = st.pills("Quebrada", list(df["Quebrada"]), default=df["Quebrada"].iloc[0], key=CLAVE_Q,
                  format_func=lambda q: q if nivel_de[q] == "Bajo" else
                  f":{RIESGO[nivel_de[q]][2]}[:material/local_fire_department: {q}]",
                  label_visibility="collapsed") or df["Quebrada"].iloc[0]
fila = df[df["Quebrada"] == nombre].iloc[0]
a, b = st.columns([2, 3], gap="large")
with a:
    st.markdown(f"**Quebrada {nombre}** · :{RIESGO[fila['Incendio']][2]}[incendio {fila['Incendio'].lower()}] · "
                f"{miles(fila['Altura media (m)'])} m · ~{miles(fila['Hectáreas (aprox.)'])} ha de hábitat")
    st.caption("Copia el aviso con el botón de la esquina y envíalo por radio, WhatsApp o a las comunidades.")
    st.code(riesgo.mensaje(fila), language=None, wrap_lines=True)
with b:
    g_fuego, g_t, g_rh = graficos(series[nombre])
    st.altair_chart(g_fuego)
    ct, crh = st.columns(2)
    ct.altair_chart(g_t)
    crh.altair_chart(g_rh)

with st.expander("¿Por qué no basta con el pronóstico global? El aporte del modelo de IA"):
    st.markdown(
        "El GFS ve la cordillera en celdas de ~27 km: una sola celda mezcla nevados, quebradas y el valle. "
        "Nuestro modelo de IA, entrenado para imitar al modelo físico WRF, baja ese pronóstico a celdas de 3 km "
        "usando el relieve. Así el índice de incendio se calcula para el bosque, no para un promedio de 27 km.\n\n"
        f"En este periodo: **{miles(ha_alto)} ha** de hábitat en riesgo alto con el modelo, frente a "
        f"**{miles(ha_alto_gfs)} ha** con el GFS sin bajar de escala.")
    st.dataframe(df[["Quebrada", "Índice GFS sin modelo", "Índice máx.", "Altura media (m)"]].rename(
        columns={"Índice máx.": "Índice con el modelo"}), hide_index=True, width="stretch")

st.caption("Datos: pronóstico GFS vía Open-Meteo · modelo de downscaling entrenado con simulaciones WRF del proyecto "
           "AIRE-ANDINO (PUCP) · lluvia de Open-Meteo y focos de calor de NASA FIRMS como complemento. Umbrales "
           "orientativos, a validar con SERNANP. Coordenadas de quebradas aproximadas; el hábitat se estima por altitud, "
           "no es un inventario de bosques.")
st.markdown(
    "<p class='wk-creditos'>Fotos (Wikimedia Commons, CC BY-SA 4.0): "
    "<a href='https://commons.wikimedia.org/wiki/File:Huascar%C3%A1n_Norte,_desde_el_Km_42,_ruta_a_Portachuelo.jpg'>"
    "Huascarán Norte, desde el Km 42</a>, Carlo Brescia · "
    "<a href='https://commons.wikimedia.org/wiki/File:Laguna_Llanganuco_y_Que%C3%B1ual,_Huaraz-_Peru.jpg'>"
    "Laguna Llanganuco y Queñual</a>, Chasquido breve · "
    "<a href='https://creativecommons.org/licenses/by-sa/4.0/deed.es'>licencia</a>. "
    "Tipografías Atkinson Hyperlegible y Bricolage Grotesque (SIL OFL).</p>", unsafe_allow_html=True)
