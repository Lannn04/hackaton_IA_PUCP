"""
Willakuy · protección y restauración de bosques de queñual (Polylepis) en el Parque Nacional Huascarán.

    GFS actual (Open-Meteo) -> modelo de downscaling (models/modelo.pt) -> riesgo de incendio a 3 km
                                                                        -> días aptos para plantar
                                                                        -> quebradas priorizadas y aviso

Ejecutar desde la raíz del repositorio:  streamlit run app/app.py
"""
import os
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
FOTO_PORTADA = "app/static/img/huascaran_norte.jpg"
VIDEO_PORTADA = "app/static/video/portada.mp4"        # fondo de la portada, sin sonido y en bucle   # servida por Streamlit (enableStaticServing)
FOTO_QUENUAL = APP / "static" / "img" / "quenual_llanganuco.jpg"
# Video de presentación (≤ 5 min). Recomendado: YouTube "no listado". Se puede fijar con la variable de entorno
# WILLAKUY_VIDEO o en .streamlit/secrets.toml (VIDEO_URL = "https://youtu.be/...").
VIDEO_URL = os.environ.get("WILLAKUY_VIDEO", "")

st.set_page_config(page_title="Willakuy · queñuales del Huascarán", page_icon=":material/forest:", layout="wide")
if not VIDEO_URL:
    try:
        VIDEO_URL = st.secrets.get("VIDEO_URL", "")
    except Exception:                                   # sin secrets.toml
        VIDEO_URL = ""

# Nivel de riesgo -> (color de texto, fondo tenue, color markdown de Streamlit). Siempre va con su palabra.
RIESGO = {"Alto": ("#B91C1C", "#FEE2E2", "red"), "Medio": ("#B45309", "#FEF3C7", "orange"),
          "Bajo": ("#166534", "#DCFCE7", "green")}
RGB = {"Alto": [220, 38, 38], "Medio": [245, 158, 11], "Bajo": [22, 163, 74]}
TINTA, TINTA_2, PAPEL = "#132A1C", "#4B6352", "#F7F9F6"
TITULAR = "'Helvetica Neue', Helvetica, Arial, sans-serif"
AMBAR, AMBAR_OSC = "#F4B740", "#A16207"     # acento cálido: sobre foto oscura / sobre papel (AA)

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
/* Portada a sangre: foto del Huascarán, titular grande en tinta sobre la neblina y botón para ver el video */
.st-key-wk_portada {{position:relative; gap:0;}}
.wk-hero {{position:relative; isolation:isolate; border-radius:20px; overflow:hidden; color:#fff; min-height:min(78vh, 680px);
          padding:48px 6% 40px; display:flex; flex-direction:column; justify-content:flex-end; gap:16px; background:#0F1F15;}}
.wk-hero::before {{content:''; position:absolute; inset:0; z-index:-2; background:url('{FOTO_PORTADA}') center 38% / cover no-repeat;
                  animation:wk-acerca 2.4s cubic-bezier(.2,.7,.2,1) both;}}
.wk-hero::after {{content:''; position:absolute; inset:0; z-index:-1;
                 background:linear-gradient(90deg, rgba(10,22,15,.92) 0%, rgba(10,22,15,.78) 40%, rgba(10,22,15,.25) 78%, rgba(10,22,15,.1) 100%),
                            linear-gradient(0deg, rgba(10,22,15,.55) 0%, rgba(10,22,15,0) 45%);}}
.wk-ceja {{display:flex; align-items:center; gap:8px; font-size:.8rem; font-weight:700; color:#fff; margin:0;
          letter-spacing:.01em;}}
.wk-ceja svg {{color:{AMBAR};}}
.wk-hero h1 {{font-family:{TITULAR} !important; font-weight:700 !important; font-size:clamp(2.6rem, 5.2vw, 4.2rem) !important;
             line-height:1.02 !important; letter-spacing:-.035em; margin:0 !important; padding:0 !important; color:#fff !important;}}
.wk-hero h1 .wk-sub {{display:block; color:{AMBAR};}}
.wk-hero h1 a, .wk-hero [data-testid='stHeaderActionElements'] {{display:none !important;}}
.wk-hero p {{margin:0; max-width:48ch; font-size:1.08rem; line-height:1.5; color:rgba(255,255,255,.86);}}
.wk-hero .wk-quechua {{font-size:.88rem; color:rgba(255,255,255,.6); font-style:italic;}}
.wk-badges {{display:flex; flex-wrap:wrap; gap:8px;}}
.wk-badge {{display:inline-flex; align-items:center; gap:8px; font-size:.82rem; font-weight:700; color:#fff;
           border:1px solid rgba(255,255,255,.22); border-radius:999px; padding:6px 14px; background:rgba(255,255,255,.08);
           backdrop-filter:blur(6px);}}
.wk-vivo {{position:relative; width:8px; height:8px; border-radius:50%; background:#4ADE80; flex:none;}}
.wk-vivo::after {{content:''; position:absolute; inset:0; border-radius:50%; background:#4ADE80;
                 animation:wk-latido 2s cubic-bezier(0,0,.2,1) infinite;}}
.wk-hero-vid {{position:absolute; inset:0; width:100%; height:100%; object-fit:cover; z-index:-2;}}
.wk-check {{color:#FACC15; font-weight:800;}}
.wk-hero p.wk-ceja {{color:#D1D5DB; font-size:.85rem; font-weight:600; max-width:none;}}
.wk-hero h1 {{max-width:20ch;}}
.wk-cta {{display:flex; flex-wrap:wrap; align-items:center; gap:14px; min-height:52px; padding-left:226px; margin-top:10px;}}
.wk-btn {{display:inline-flex; align-items:center; min-height:52px; padding:0 24px; border-radius:999px; font-weight:600;
         font-size:.95rem; text-decoration:none !important; border:1px solid transparent; backdrop-filter:blur(6px);
         transition:transform .2s ease, background .2s ease;}}
.wk-btn:hover {{transform:translateY(-1px);}}
.wk-btn:focus-visible {{outline:3px solid {AMBAR}; outline-offset:3px;}}
.wk-btn-verde {{background:rgba(16,42,34,.65); border-color:#10B981; color:#6EE7B7 !important;}}
.wk-btn-verde:hover {{background:rgba(16,185,129,.2);}}
.wk-btn-vidrio {{background:rgba(51,65,85,.55); border-color:rgba(148,163,184,.25); color:#E2E8F0 !important;}}
.wk-btn-vidrio:hover {{background:rgba(71,85,105,.7);}}
.wk-hero p.wk-vivo-txt {{display:flex; align-items:center; gap:10px; font-size:.8rem; color:#94A3B8; margin-top:18px; max-width:none;}}
#wk-mapa, #wk-como {{scroll-margin-top:70px;}}
.wk-pie {{margin:2.5rem 0 0 0; padding-top:14px; border-top:1px solid rgba(19,42,28,.14); font-size:.8rem; color:{TINTA_2};
         display:flex; flex-wrap:wrap; justify-content:space-between; gap:6px 20px;}}
.wk-pie b {{color:{TINTA};}}
.wk-hero > *:not(video) {{animation:wk-sube .7s cubic-bezier(.2,.7,.2,1) both;}}
.wk-hero > :nth-child(2) {{animation-delay:.08s;}} .wk-hero > :nth-child(3) {{animation-delay:.16s;}}
.wk-hero > :nth-child(4) {{animation-delay:.24s;}} .wk-hero > :nth-child(5) {{animation-delay:.32s;}}
.st-key-ver_video {{position:absolute; left:6%; bottom:78px; width:auto !important; z-index:2;
                   animation:wk-sube .7s .4s cubic-bezier(.2,.7,.2,1) both;}}
.st-key-ver_video button {{border-radius:999px; min-height:52px; padding:0 22px 0 6px !important; gap:12px;
                          background:#fff; border:none; color:{TINTA}; font-weight:700; font-size:1rem;
                          box-shadow:0 10px 30px rgba(0,0,0,.25); transition:transform .3s cubic-bezier(.2,.7,.2,1), box-shadow .3s;}}
.st-key-ver_video button:hover {{background:#fff; color:{TINTA}; transform:translateY(-2px); box-shadow:0 14px 34px rgba(0,0,0,.32);}}
.st-key-ver_video button:active {{transform:translateY(0) scale(.98);}}
.st-key-ver_video button:focus-visible {{outline:3px solid {AMBAR}; outline-offset:3px;}}
.st-key-ver_video button [data-testid="stIconMaterial"] {{background:#1B5E20; color:#fff; border-radius:999px;
                          width:40px !important; min-width:40px; height:40px; flex:none; display:grid; place-items:center;
                          font-size:26px; line-height:40px; text-align:center; overflow:visible; margin:0 !important;}}
.st-key-ver_video button > div {{display:flex; align-items:center; gap:12px;}}
.st-key-ver_video button span:has(> [data-testid='stIconMaterial']) {{width:40px !important; height:40px; flex:none; display:inline-flex;}}
.st-key-ver_video button > div > span {{display:flex; align-items:center; gap:12px; margin:0 !important;}}
/* Franja de fuentes de datos, como sello de respaldo bajo la portada */
.wk-fuentes {{text-align:center; margin:26px 0 28px 0; animation:wk-aparece 1s .5s ease both;}}
.wk-fuentes p {{font-size:.72rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; color:{TINTA_2}; margin:0 0 10px 0;}}
.wk-fuentes ul {{list-style:none; display:flex; flex-wrap:wrap; justify-content:center; gap:8px 30px; margin:0; padding:0;}}
.wk-fuentes li {{font-size:.78rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:{TINTA}; margin:0;}}
.wk-fuentes li::before {{content:'✦'; color:{AMBAR_OSC}; margin-right:7px;}}
/* Ceja de sección: rótulo corto en ámbar sobre el título */
.wk-eyebrow {{display:flex; align-items:center; gap:8px; font-size:.74rem; font-weight:700; letter-spacing:.14em;
             text-transform:uppercase; color:{AMBAR_OSC}; margin:2.4rem 0 .35rem 0;}}
.wk-eyebrow::before {{content:''; width:6px; height:6px; border-radius:50%; background:{AMBAR_OSC};}}
.wk-eyebrow + .wk-h, div:has(> div > .wk-eyebrow) + div .wk-h {{margin-top:0 !important;}}
.st-key-wk_mapa {{position:relative; gap:0;}}
.st-key-wk_mapa_ficha {{position:absolute; top:12px; right:12px; width:min(240px, 44%); z-index:5; gap:0;
                       background:#fff; border-radius:16px; overflow:hidden; box-shadow:0 18px 40px rgba(10,22,15,.28);
                       animation:wk-sube .45s cubic-bezier(.2,.7,.2,1) both;}}
.wk-mf-img {{margin:0; position:relative;}}
.wk-mf-img img {{display:block; width:100%; height:140px; object-fit:cover; background:#2A3B2F;}}
.wk-mf-img figcaption {{position:absolute; right:6px; bottom:4px; font-size:.62rem; color:rgba(255,255,255,.85);
                       text-shadow:0 1px 2px rgba(0,0,0,.7);}}
.wk-mf-cuerpo {{padding:12px 14px 4px 14px;}}
.wk-mf-tit {{font-family:{TITULAR}; font-weight:700; font-size:1.15rem; letter-spacing:-.02em; margin:0; color:{TINTA};}}
.wk-mf-niv {{display:flex; flex-wrap:wrap; gap:2px 12px; font-size:.82rem; font-weight:700; margin:2px 0 8px 0;}}
.st-key-wk_mapa_ficha dl {{display:grid; grid-template-columns:auto 1fr; margin:0; font-size:.82rem;}}
.st-key-wk_mapa_ficha dt, .st-key-wk_mapa_ficha dd {{margin:0; padding:4px 0; border-top:1px solid rgba(19,42,28,.1);}}
.st-key-wk_mapa_ficha dt {{color:{TINTA_2}; padding-right:10px;}}
.st-key-wk_mapa_ficha dd {{color:{TINTA}; text-align:right; font-weight:700;}}
.wk-mf-acc {{font-size:.8rem; line-height:1.4; color:{TINTA}; margin:8px 0 0 0;}}
.st-key-mapa_reset {{padding:6px 14px 14px 14px;}}
.st-key-mapa_reset button {{width:100%; border-radius:999px; min-height:36px; font-size:.85rem;}}
@media (max-width: 640px) {{ .st-key-wk_mapa_ficha {{position:static; width:auto; margin-top:10px; box-shadow:none;
                                                     border:1px solid rgba(19,42,28,.14);}} }}
@keyframes wk-sube {{from {{opacity:0; transform:translateY(16px);}} to {{opacity:1; transform:none;}}}}
@keyframes wk-aparece {{from {{opacity:0;}} to {{opacity:1;}}}}
@keyframes wk-acerca {{from {{transform:scale(1.08);}} to {{transform:scale(1);}}}}
@keyframes wk-latido {{75%, 100% {{transform:scale(2.6); opacity:0;}}}}
@media (max-width: 640px) {{
  .wk-hero {{min-height:560px; padding:28px 22px 96px;}}
  .wk-cta {{padding-left:0;}}
  .wk-hero::after {{background:linear-gradient(0deg, rgba(10,22,15,.94) 0%, rgba(10,22,15,.8) 60%, rgba(10,22,15,.35) 100%);}}
  .st-key-ver_video {{left:22px; bottom:24px;}}
  .wk-kpis {{grid-template-columns:1fr 1fr;}}
  .wk-kpi:nth-child(odd) {{padding-left:0; box-shadow:none;}}
}}
@media (prefers-reduced-motion: reduce) {{
  .wk-hero::before, .wk-hero > *, .st-key-ver_video, .wk-btn, .wk-fuentes, .wk-kpi, .wk-estado-tit, .wk-vivo::after {{animation:none !important;}}
  .st-key-ver_video button {{transition:none;}}
}}
.wk-estado {{margin:0;}}
.wk-estado-tit {{display:flex; align-items:flex-start; gap:12px;}}
.wk-estado-tit svg {{margin-top:6px;}}
.wk-estado h2 {{font-family:{TITULAR}; font-weight:700; margin:0; font-size:clamp(1.5rem, 2.6vw, 2rem); line-height:1.15;
               letter-spacing:-.02em; padding:0;}}
.wk-periodo {{font-size:.9rem; color:{TINTA_2}; margin:4px 0 0 0;}}
.wk-kpis {{display:grid; grid-template-columns:repeat(auto-fit, minmax(148px, 1fr)); margin:18px 0 4px 0;
          border-top:1px solid rgba(19,42,28,.14); border-bottom:1px solid rgba(19,42,28,.14);}}
.wk-kpi {{padding:16px 18px 16px 0; animation:wk-sube .6s cubic-bezier(.2,.7,.2,1) both;}}
.wk-kpi:nth-child(2) {{animation-delay:.06s;}} .wk-kpi:nth-child(3) {{animation-delay:.12s;}}
.wk-kpi:nth-child(4) {{animation-delay:.18s;}} .wk-kpi:nth-child(5) {{animation-delay:.24s;}}
.wk-kpi:nth-child(6) {{animation-delay:.3s;}} .wk-kpi:nth-child(7) {{animation-delay:.36s;}}
.wk-estado-tit {{animation:wk-sube .6s cubic-bezier(.2,.7,.2,1) both;}}
.wk-kpi + .wk-kpi {{padding-left:18px; box-shadow:inset 1px 0 0 rgba(19,42,28,.14);}}
.wk-num {{font-family:{TITULAR}; font-weight:700; font-size:clamp(2.2rem, 3.6vw, 3rem); line-height:1;
         letter-spacing:-.03em; font-variant-numeric:tabular-nums; color:{TINTA};}}
.wk-num small {{font-size:.42em; font-weight:700; color:{TINTA_2}; letter-spacing:0; margin-left:4px;}}
.wk-et {{font-size:.92rem; color:{TINTA}; margin-top:6px;}}
.wk-et .wk-i {{margin-left:6px; vertical-align:-3px;}}
.wk-sub2 {{font-size:.82rem; color:{TINTA_2}; margin-top:2px;}}
.wk-cargando {{color:{TINTA_2}; font-size:1rem; margin:26px 0 0 0; display:flex; align-items:center; gap:10px;}}
/* Ayuda con "i": se abre al pasar el cursor o al enfocar con teclado o al tocar */
.wk-i {{position:relative; display:inline-grid; place-items:center; width:18px; height:18px; flex:none; border-radius:50%;
       border:1.5px solid {TINTA_2}; color:{TINTA_2}; font:italic 700 11px/1 Georgia, serif; cursor:help; outline:none;}}
.wk-i:hover, .wk-i:focus-visible {{border-color:{TINTA}; color:{TINTA};}}
.wk-i:focus-visible {{box-shadow:0 0 0 3px #A7D3A0;}}
.wk-tip {{visibility:hidden; opacity:0; position:absolute; z-index:50; bottom:calc(100% + 8px); left:50%;
         transform:translateX(-50%); width:max-content; max-width:260px; background:{TINTA}; color:{PAPEL};
         font:400 .82rem/1.4 'Atkinson Hyperlegible', sans-serif; font-style:normal; padding:8px 10px; border-radius:8px;
         text-align:left; transition:opacity .12s ease; pointer-events:none;}}
.wk-i:hover .wk-tip, .wk-i:focus .wk-tip {{visibility:visible; opacity:1;}}
.wk-h {{font-family:{TITULAR}; font-size:1.6rem; font-weight:700; letter-spacing:-.025em; color:{TINTA};
       margin:2rem 0 .5rem 0 !important; padding:0; display:flex; align-items:center; gap:8px;}}
.wk-h a, .wk-estado h2 a {{display:none !important;}}
.wk-nota {{font-size:.88rem; color:{TINTA_2}; margin:0 0 .5rem 0;}}
.wk-leyenda {{display:flex; align-items:center; flex-wrap:wrap; gap:6px 10px; font-size:.82rem; color:{TINTA_2}; margin-top:6px;}}
.wk-grad {{flex:0 1 220px; min-width:120px; height:10px; border-radius:5px;}}
/* Ficha de la quebrada: lista de datos con separadores finos, sin caja */
.wk-ficha-tit {{font-family:{TITULAR}; font-weight:700; font-size:1.5rem; letter-spacing:-.02em; margin:0; color:{TINTA};}}
.wk-ficha-meta {{font-size:.92rem; color:{TINTA_2}; margin:2px 0 10px 0;}}
.wk-ficha dl {{display:grid; grid-template-columns:minmax(110px, auto) 1fr; margin:0;
              border-top:1px solid rgba(19,42,28,.14);}}
.wk-ficha dt, .wk-ficha dd {{padding:9px 0; margin:0; border-bottom:1px solid rgba(19,42,28,.14); font-size:.95rem;}}
.wk-ficha dt {{color:{TINTA_2}; padding-right:14px;}}
.wk-ficha dd {{color:{TINTA};}}
.wk-ficha .wk-accion {{font-weight:700;}}
.st-key-aviso {{margin-top:14px;}}
.st-key-aviso [data-testid="stCode"] pre {{background:#FFFFFF; border:1px solid rgba(19,42,28,.16); border-radius:6px;
                                          font-size:.86rem; line-height:1.5;}}
.wk-creditos {{font-size:.78rem; color:{TINTA_2};}}
.wk-creditos a {{color:{TINTA_2};}}
[data-testid="stSidebar"] [data-testid="stImage"] img {{border-radius:10px;}}
/* Barra lateral: marca, secciones con rótulo y tipografía más grande */
[data-testid="stSidebarUserContent"] {{padding-top:0;}}
.wk-marca {{font-family:{TITULAR}; font-weight:700; font-size:2rem; line-height:1; letter-spacing:-.035em; color:#F7F9F6; margin:0 0 4px 0;}}
.wk-marca span {{display:block; font-family:'Atkinson Hyperlegible', sans-serif; text-transform:none; letter-spacing:0;
                font-weight:400; font-size:.95rem; line-height:1.35; color:#CDE7C9; margin-top:8px;}}
.wk-side-h {{font-family:{TITULAR}; font-weight:700; font-size:.74rem; letter-spacing:.14em; text-transform:uppercase;
            color:{AMBAR}; margin:1.6rem 0 .5rem 0; padding-top:1rem; border-top:1px solid rgba(247,249,246,.18);}}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{font-size:1rem; font-weight:700;}}
[data-testid="stSidebar"] [role="radiogroup"] label p {{font-size:1.02rem;}}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{color:#CDE7C9 !important; font-size:.86rem;}}
.wk-niveles {{list-style:none; margin:0; padding:0; display:grid; gap:10px;}}
.wk-niveles li {{display:flex; gap:10px; align-items:flex-start; margin:0; padding:0;}}
.wk-niveles li::marker {{content:none;}}
.wk-punto {{flex:none; width:12px; height:12px; border-radius:50%; margin-top:5px;}}
.wk-niveles b {{display:block; color:#F7F9F6; font-size:.98rem;}}
.wk-niveles div span {{display:block; color:#CDE7C9; font-size:.86rem; line-height:1.35;}}
.wk-actual {{font-size:.86rem; color:#CDE7C9; line-height:1.45; margin:.4rem 0 0 0;}}
.wk-actual b {{color:#F7F9F6;}}
[data-testid="stSidebar"] [data-testid="stExpander"] {{margin-top:1.2rem;}}
[data-testid="stSidebarCollapsedControl"] [data-testid="stIconMaterial"] {{color:{TINTA} !important;}}
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"] {{color:#F7F9F6 !important;}}
[data-testid="stSidebarCollapseButton"] span {{color:#F7F9F6 !important;}}
</style>
""", unsafe_allow_html=True)


def miles(n):
    return f"{int(n):,}".replace(",", " ")          # espacio que no corta la cifra


def ayuda(texto):
    """Ícono "i" con la explicación; se abre con el cursor, el teclado (Tab) o un toque."""
    return (f"<span class='wk-i' tabindex='0' role='button' aria-label='Ayuda: {texto}'>i"
            f"<span class='wk-tip' role='tooltip'>{texto}</span></span>")


def titulo(texto, ayuda_=None, ceja=None, ancla=None):
    st.markdown((f"<span id='{ancla}'></span>" if ancla else "") + (f"<p class='wk-eyebrow'>{ceja}</p>" if ceja else "") +
                f"<p class='wk-h' role='heading' aria-level='2'>{texto}{ayuda(ayuda_) if ayuda_ else ''}</p>",
                unsafe_allow_html=True)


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
ETIQUETA = {"Cojup": ("end", [-16, 0]), "Quilcayhuanca": ("start", [16, -9]), "Shallap": ("start", [16, 9]),
            "Ishinca": ("end", [-16, 0]), "Parón": ("end", [-16, 0]), "Santa Cruz": ("end", [-16, 0])}


def leyenda(cmap, vmin, vmax, etiqueta):
    cols = [matplotlib.colors.to_hex(plt.get_cmap(cmap)(x)) for x in np.linspace(0, 1, 6)]
    st.markdown(f"<div class='wk-leyenda'><span>{vmin}</span><div class='wk-grad' style='background:linear-gradient("
                f"90deg,{','.join(cols)})'></div><span>{vmax}</span><span>{etiqueta}</span>"
                f"{ayuda('Celdas de 3 km. Las tenues están fuera del hábitat potencial de queñual. El recuadro es la zona que cubre el modelo; fuera de él no hay datos.')}</div>", unsafe_allow_html=True)


def quebrada_cercana(static, max_km=15.0):
    """Nombre de la quebrada más cercana (≤ max_km) para cada celda, o cadena vacía."""
    la, lo = np.meshgrid(static["wrf_lats"], static["wrf_lons"], indexing="ij")
    mejor, nombre = np.full(la.shape, float(max_km)), np.full(la.shape, "", dtype=object)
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
    junto = quebrada_cercana(static, 4.5)          # tocar una celda pegada a la quebrada también la abre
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
                "poly": [[w, s], [e, s], [e, n], [w, n]], "nombre": junto[i, j],
                "color": [*rgba[i, j, :3].tolist(), 225 if hab[i, j] else 120],
                "titulo": f"Celda {i:02d}-{j:02d} · {miles(dem[i, j])} m{lugar}",
                # texto plano por campo: deck.gl escapa el HTML que va dentro de los valores
                "l1": f"Índice de incendio: {fmt(res['fuego'][i, j])} / 100",
                "l2": f"T mín.: {fmt(res['tmin'][i, j], 1)} °C · Humedad mín.: {fmt(res['rhmin'][i, j])} %",
                "l3": f"Viento máx.: {fmt(res['vmax'][i, j], 1)} m/s · Pendiente: {fmt(pend[i, j])}°",
                "l4": f"Hábitat potencial de queñual: {'sí' if hab[i, j] else 'no'}",
                "accion": riesgo.recomendacion_celda(res['fuego'][i, j], res['aptos'][i, j], hab[i, j], pend[i, j])})
    return filas


def geojson_qgis(res, static, df):
    """Celdas de 3 km (polígonos) y quebradas (puntos) con sus atributos, listas para abrir en QGIS."""
    import json
    hab, pend, cerca = riesgo.mascara_habitat(static), riesgo.pendiente_grados(static), quebrada_cercana(static)
    la, lo, dem = static["wrf_lats"], static["wrf_lons"], static["dem"]
    dla, dlo = float(abs(la[1] - la[0])) / 2, float(abs(lo[1] - lo[0])) / 2
    feats = []
    for i in range(len(la)):
        for j in range(len(lo)):
            a, o = float(la[i]), float(lo[j])
            anillo = [[round(o - dlo, 5), round(a - dla, 5)], [round(o + dlo, 5), round(a - dla, 5)],
                      [round(o + dlo, 5), round(a + dla, 5)], [round(o - dlo, 5), round(a + dla, 5)],
                      [round(o - dlo, 5), round(a - dla, 5)]]
            feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [anillo]}, "properties": {
                "tipo": "celda", "cell_id": f"{i:02d}-{j:02d}", "altitud_m": int(dem[i, j]),
                "pendiente_deg": round(float(pend[i, j]), 1), "habitat_quenual": bool(hab[i, j]),
                "quebrada_cercana": cerca[i, j] or None, "indice_incendio_max": round(float(res["fuego"][i, j]), 1),
                "tmin_c": round(float(res["tmin"][i, j]), 1), "humedad_min_pct": round(float(res["rhmin"][i, j]), 0),
                "viento_max_ms": round(float(res["vmax"][i, j]), 1), "dias_aptos_plantar": int(res["aptos"][i, j]),
                # hábitat potencial (plantones y regeneración) en ladera: donde la escorrentía arranca árboles jóvenes
                "ladera_critica": bool(hab[i, j] and pend[i, j] >= riesgo.LADERA_GRADOS)}})
    for _, f in df.iterrows():
        lat, lon = riesgo.QUEBRADAS[f["Quebrada"]]
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]}, "properties": {
            "tipo": "quebrada", "nombre": f["Quebrada"], "incendio": f["Incendio"], "laderas": f["Laderas"],
            "indice_incendio_max": float(f["Índice máx."]), "tmin_c": float(f["T mín. (°C)"]),
            "humedad_min_pct": float(f["Humedad mín. (%)"]),
            "lluvia_max_24h_mm": None if pd.isna(f["Lluvia máx. 24 h (mm)"]) else float(f["Lluvia máx. 24 h (mm)"]),
            "pendiente_max_deg": float(f["Pendiente máx. (°)"]), "dias_para_plantar": f["Días para plantar"],
            "accion": riesgo.accion(f)}})
    return json.dumps({"type": "FeatureCollection", "name": "willakuy",
                       "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
                       "features": feats}, ensure_ascii=False)


def imagen_satelital(nombre, ancho=520, alto=300):
    """Imagen satelital de la quebrada (Esri World Imagery); la descarga el navegador del usuario."""
    la_q, lo_q = riesgo.QUEBRADAS[nombre]
    dla, dlo = .045, .045 * ancho / alto
    return ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?"
            f"bbox={lo_q - dlo:.4f},{la_q - dla:.4f},{lo_q + dlo:.4f},{la_q + dla:.4f}&bboxSR=4326&imageSR=3857"
            f"&size={ancho},{alto}&format=jpg&f=image")


def ficha_mapa(fila):
    c_f, c_l = RIESGO[fila["Incendio"]][0], RIESGO.get(fila["Laderas"], (TINTA_2,))[0]
    ll = fila["Lluvia máx. 24 h (mm)"]
    datos = [("T mín.", f"{fmt(fila['T mín. (°C)'], 1)} °C"), ("Humedad mín.", f"{fila['Humedad mín. (%)']:.0f} %"),
             ("Lluvia 24 h", "sin dato" if ll is None or pd.isna(ll) else f"{ll:.0f} mm"),
             ("Pendiente", f"{fila['Pendiente máx. (°)']:.0f}°"), ("Plantar", fila["Días para plantar"].capitalize())]
    return (f"<figure class='wk-mf-img'><img src='{imagen_satelital(fila['Quebrada'])}' alt='Vista satelital de la "
            f"quebrada {fila['Quebrada']}' loading='lazy'><figcaption>Imagen: Esri, Maxar, Earthstar Geographics"
            f"</figcaption></figure><div class='wk-mf-cuerpo'><p class='wk-mf-tit'>Quebrada {fila['Quebrada']}</p>"
            f"<p class='wk-mf-niv'><span style='color:{c_f}'>Incendio {fila['Incendio'].lower()}</span>"
            f"<span style='color:{c_l}'>Laderas {fila['Laderas'].lower()}</span></p><dl>"
            + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in datos) +
            f"</dl><p class='wk-mf-acc'>{riesgo.accion(fila)}</p></div>")


def mapa(capa, res, static, df, focos, elegida, foco=None):
    capas = [pdk.Layer("PolygonLayer", celdas(capa, res, static), get_polygon="poly", get_fill_color="color",
                       stroked=False, pickable=True, auto_highlight=True, highlight_color=[19, 42, 28, 90])]
    puntos = []
    for _, f in df.iterrows():
        anc, off = ETIQUETA.get(f["Quebrada"], ("start", [16, 0]))
        puntos.append({"nombre": f["Quebrada"], "lat": riesgo.QUEBRADAS[f["Quebrada"]][0],
                       "lon": riesgo.QUEBRADAS[f["Quebrada"]][1], "color": RGB[f["Incendio"]],
                       "radio": 13 if f["Quebrada"] == elegida else 9, "anc": anc, "off": off,
                       "titulo": f"Quebrada {f['Quebrada']}",
                       "l1": f"Incendio {f['Incendio'].lower()} · índice máx. {f['Índice máx.']:.0f}",
                       "l2": f"Peor momento: {riesgo.fmt_hora(f['Hora más crítica'])}",
                       "l3": f"T mín.: {fmt(f['T mín. (°C)'], 1)} °C · Humedad mín.: {f['Humedad mín. (%)']:.0f} %",
                       "l4": f"Días para plantar: {f['Días para plantar']}",
                       "accion": "Patrullar y prohibir quemas." if f["Incendio"] == "Alto" else
                                 "No realizar quemas." if f["Incendio"] == "Medio" else "Sin alerta de incendio."})
    capas.append(pdk.Layer("ScatterplotLayer", puntos, id="quebradas", get_position="[lon, lat]", get_fill_color="color",
                           get_radius="radio", radius_units='"pixels"', get_line_color=[255, 255, 255], line_width_min_pixels=2,
                           stroked=True, pickable=True))
    capas.append(pdk.Layer("TextLayer", puntos, get_position="[lon, lat]", get_text="nombre", get_size=12,
                           get_color=[19, 42, 28], get_text_anchor="anc", get_alignment_baseline='"center"',
                           get_pixel_offset="off", font_weight=700, character_set='"auto"',
                           font_family='"Helvetica Neue, Helvetica, Arial, sans-serif"',
                           background=True, get_background_color=[255, 255, 255, 235], background_padding=[6, 3, 6, 3],
                           get_border_color=[19, 42, 28, 60], get_border_width=1))
    if focos is not None and len(focos):
        capas.append(pdk.Layer("ScatterplotLayer", focos.rename(columns={"latitude": "lat", "longitude": "lon"}),
                               get_position="[lon, lat]", get_fill_color=[0, 0, 0], get_radius=900, pickable=False))
    la, lo = static["wrf_lats"], static["wrf_lons"]
    s_, n_, w_, e_ = float(la.min()) - .02, float(la.max()) + .02, float(lo.min()) - .02, float(lo.max()) + .02
    # Fuera de la región del modelo no hay datos: se atenúa (sin taparlo) para que se vea dónde está la zona
    mundo = [[-180.0, -85.0], [180.0, -85.0], [180.0, 85.0], [-180.0, 85.0]]
    hueco = [[w_, s_], [w_, n_], [e_, n_], [e_, s_]]
    capas.insert(0, pdk.Layer("PolygonLayer", [{"poly": [mundo, hueco]}], get_polygon="poly",
                              get_fill_color=[247, 249, 246, 120], stroked=False, pickable=False))
    capas.append(pdk.Layer("PathLayer", [{"p": hueco + [hueco[0]]}], get_path="p", get_color=[19, 42, 28, 200],
                           width_min_pixels=2, pickable=False))
    if foco:   # acercamiento a la quebrada tocada; el centro se corre al este para que la ficha no la tape
        la_q, lo_q = riesgo.QUEBRADAS[foco]
        vista = pdk.ViewState(latitude=la_q, longitude=lo_q + .085, zoom=10.8, min_zoom=6, max_zoom=12.5, pitch=0,
                              transition_duration=900)
    else:
        vista = pdk.ViewState(latitude=(s_ + n_) / 2, longitude=(w_ + e_) / 2, zoom=8.1, min_zoom=6, max_zoom=12.5,
                              pitch=0, transition_duration=900)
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


def kpi(numero, etiqueta, ayuda_, sub=None, color=None, unidad=None):
    est = f" style='color:{color}'" if color else ""
    return (f"<div class='wk-kpi'><div class='wk-num'{est}>{numero}{f'<small>{unidad}</small>' if unidad else ''}</div>"
            f"<div class='wk-et'>{etiqueta}{ayuda(ayuda_)}</div>" + (f"<div class='wk-sub2'>{sub}</div>" if sub else "")
            + "</div>")


HELADA, SECO = 0.0, 30.0       # °C de helada para plantones; % de humedad que ya es aire seco (favorece quemas)


def estado_html(df, ha_alto, ha_gfs, periodo, n_focos):
    n, n_alto, n_medio = len(df), int((df["Incendio"] == "Alto").sum()), int((df["Incendio"] == "Medio").sum())
    top = df.iloc[0]
    fria = df.loc[df["T mín. (°C)"].idxmin()]
    seca = df.loc[df["Humedad mín. (%)"].idxmin()]
    heladas = df[df["T mín. (°C)"] < HELADA]["Quebrada"]
    secas = int((df["Humedad mín. (%)"] < SECO).sum())
    lad_alto = df[df["Laderas"] == "Alto"]["Quebrada"]
    lad_medio = int((df["Laderas"] == "Medio").sum())
    hay_lluvia = bool((df["Laderas"] != "Sin dato").any())
    fuego_top = df.loc[df["Índice máx."].idxmax()]
    partes = []                                    # titular: las amenazas del periodo, la más grave primero
    if n_alto:
        partes.append("patrullar " + ", ".join(df[df["Incendio"] == "Alto"]["Quebrada"].head(3)))
    elif n_medio:
        partes.append(f"no realizar quemas ({n_medio} quebradas en riesgo medio)")
    if len(lad_alto):
        partes.append("lluvia fuerte en laderas de " + ", ".join(lad_alto.head(3)) + ": proteger plantones")
    elif lad_medio:
        partes.append(f"lluvia en laderas de {lad_medio} quebradas: revisar zanjas y barreras")
    if len(heladas):
        partes.append(f"helada en {len(heladas)} quebradas: proteger plantones")
    if secas and not n_alto:
        partes.append(f"aire seco en {secas} quebradas")
    nivel = "Alto" if (n_alto or len(lad_alto)) else "Medio" if (n_medio or lad_medio or len(heladas) or secas) else "Bajo"
    ic = "ok" if nivel == "Bajo" else "fuego" if (n_alto or n_medio) else "no"
    titulo_ = ("; ".join(partes)[:1].upper() + "; ".join(partes)[1:]) if partes else "Sin alertas de incendio, helada, sequedad ni lluvia en laderas"
    color = RIESGO[nivel][0]
    plantar = int((df["Días para plantar"] != "ninguno").sum())
    pico = fuego_top["Hora más crítica"]
    cifras = [
        kpi(n_alto, "Quebradas con riesgo alto de incendio",
            f"Índice de incendio de Fosberg ≥ {riesgo.FUEGO_ALTO:.0f} en algún momento del periodo, calculado con "
            "temperatura, humedad y viento del modelo a 3 km.", color=RIESGO["Alto"][0] if n_alto else None,
            unidad=f"/ {n}", sub=f"{miles(ha_alto)} ha de queñual · GFS sin el modelo: {miles(ha_gfs)} ha"),
        kpi(len(heladas), "Quebradas con helada",
            f"Temperatura mínima del modelo bajo {HELADA:.0f} °C en algún momento: daña plántulas de queñual.",
            color="#1D4ED8" if len(heladas) else None, unidad=f"/ {n}",
            sub=f"mín. {fmt(fria['T mín. (°C)'], 1)} °C en {fria['Quebrada']}"),
        kpi(len(lad_alto) if hay_lluvia else "—", "Quebradas con lluvia fuerte en ladera",
            f"Lluvia acumulada ≥ {riesgo.LLUVIA_ALTA:.0f} mm en 24 h sobre laderas de {riesgo.LADERA_GRADOS:.0f}° o más "
            "(pendiente del relieve a 3 km): riesgo de deslizamiento que arrastra suelo y árboles. La lluvia viene del "
            "GFS (Open-Meteo), no de nuestro modelo.", color=RIESGO["Alto"][0] if len(lad_alto) else None,
            unidad=f"/ {n}" if hay_lluvia else None,
            sub=((f"{lad_medio} en riesgo medio" if lad_medio else
                  f"máx. {df['Lluvia máx. 24 h (mm)'].max():.0f} mm en 24 h") if hay_lluvia else "sin dato de lluvia")),
        kpi(f"{seca['Humedad mín. (%)']:.0f}", "Humedad mínima",
            f"La humedad relativa más baja del periodo entre las quebradas. Bajo {SECO:.0f} % el pasto seca rápido "
            "y una quema se descontrola con facilidad.", unidad="%",
            color=RIESGO["Medio"][0] if seca["Humedad mín. (%)"] < SECO else None, sub=f"en {seca['Quebrada']}"),
        kpi(plantar, "Quebradas aptas para plantar",
            f"Al menos un día sin helada bajo {riesgo.PLANTAR_TMIN:.0f} °C, humedad media ≥ {riesgo.PLANTAR_RH:.0f} % "
            f"y viento < {riesgo.PLANTAR_VIENTO:.0f} m/s.", color=RIESGO["Bajo"][0] if plantar else None, unidad=f"/ {n}"),
        kpi(f"{pico.hour}:00", "Pico de riesgo de incendio", "Hora de Lima con el índice de incendio más alto del periodo.",
            sub=f"{riesgo.fmt_dia(pico)} · {fuego_top['Quebrada']}"),
    ]
    if n_focos is not None:
        cifras.append(kpi(n_focos, "Focos de calor activos", "Detecciones satelitales de NASA FIRMS en las últimas 24 h. "
                          "No salen del modelo: son un complemento.", color=RIESGO["Alto"][0] if n_focos else None))
    return (f"<section class='wk-estado' role='status'><div class='wk-estado-tit' style='color:{color}'>"
            f"{icono(ic, 30)}<h2 style='color:{color}'>{titulo_}</h2></div>"
            f"<p class='wk-periodo'>{periodo}</p><div class='wk-kpis'>{''.join(cifras)}</div></section>")


# ---------------------------------------------------------------------------
# Barra lateral: el escenario y el bosque que se protege
# ---------------------------------------------------------------------------
NIVELES = [("#FCA5A5", "Incendio alto", f"Índice ≥ {riesgo.FUEGO_ALTO:.0f}. Patrullar y prohibir quemas."),
           ("#FCD34D", "Incendio medio", f"Índice {riesgo.FUEGO_MEDIO:.0f}–{riesgo.FUEGO_ALTO - 1:.0f}. No realizar quemas."),
           ("#86EFAC", "Bajo", "Vigilancia habitual."),
           ("#93C5FD", "Helada", f"Mínima bajo {HELADA:.0f} °C. Proteger plantones."),
           ("#E7D3A1", "Aire seco", f"Humedad bajo {SECO:.0f} %. El pasto arde con facilidad."),
           ("#C4B5FD", "Lluvia en ladera", f"≥ {riesgo.LLUVIA_ALTA:.0f} mm en 24 h sobre pendiente. Evitar el ingreso.")]

with st.sidebar:
    st.markdown("<div class='wk-marca'>Willakuy<span>Alerta para los queñuales del Huascarán</span></div>",
                unsafe_allow_html=True)
    st.markdown("<p class='wk-side-h'>Escenario</p>", unsafe_allow_html=True)
    modo = st.radio("Qué pronóstico ver", ["Pronóstico actual", "Temporada seca 2024 (demo)"],
                    index=1 if st.query_params.get("demo") == "1" else 0,   # enlace directo: ?demo=1
                    captions=["GFS de hoy, hora de Lima", "Julio de 2024, cuando el riesgo es mayor"])
    if modo != "Pronóstico actual":
        desde = st.date_input("Desde", date(2024, 7, 20), format="DD/MM/YYYY")
        hasta = st.date_input("Hasta", desde + timedelta(days=3), format="DD/MM/YYYY")
    horizonte = st.select_slider("Días hacia adelante", options=[24, 48, 72, 96], value=96,
                                 format_func=lambda h: f"{h // 24} día" + ("s" if h > 24 else ""))
    st.markdown("<p class='wk-side-h'>Niveles de alerta</p><ul class='wk-niveles'>" + "".join(
        f"<li><span class='wk-punto' style='background:{c}'></span><div><b>{n}</b><span>{d}</span></div></li>"
        for c, n, d in NIVELES) + "</ul>", unsafe_allow_html=True)
    with st.expander("¿Cómo se calcula?"):
        st.markdown(
            f"- **Incendio:** índice de Fosberg con temperatura, humedad y viento del modelo a 3 km. "
            f"≥ {riesgo.FUEGO_ALTO:.0f} alto, ≥ {riesgo.FUEGO_MEDIO:.0f} medio.\n"
            f"- **Plantar:** día sin helada bajo {riesgo.PLANTAR_TMIN:.0f} °C, humedad media ≥ {riesgo.PLANTAR_RH:.0f} % "
            f"y viento < {riesgo.PLANTAR_VIENTO:.0f} m/s.\n"
            f"- **Hábitat potencial:** celdas entre {riesgo.BANDA[0]} y {riesgo.BANDA[1]} m.\n"
            "- **Pendiente:** calculada del relieve a 3 km; subestima las laderas locales.\n"
            "- **Complementos externos:** lluvia (Open-Meteo) y focos de calor (NASA FIRMS); no los predice el modelo.")
    st.image(str(FOTO_QUENUAL), caption="Queñual (Polylepis) junto a la laguna Llanganuco.")

# ---------------------------------------------------------------------------
# Portada (se pinta antes del cálculo, para que la primera carga no quede en blanco)
# ---------------------------------------------------------------------------
demo = modo != "Pronóstico actual"


@st.dialog("Willakuy en 5 minutos", width="large")
def ver_video():
    if VIDEO_URL:
        st.video(VIDEO_URL, autoplay=True)
    else:
        st.info("El video de presentación todavía no está publicado. Configura VIDEO_URL (YouTube no listado).")


with st.container(key="wk_portada"):
    st.markdown(
        f"<header class='wk-hero'>"
        f"<video class='wk-hero-vid' src='{VIDEO_PORTADA}' poster='{FOTO_PORTADA}' autoplay muted loop playsinline "
        f"aria-hidden='true'></video>"
        f"<p class='wk-ceja'><span class='wk-check'>✓</span>Para guardaparques y equipos de restauración del Parque Nacional Huascarán</p>"
        f"<h1>Alerta temprana e IA<span class='wk-sub'>para los queñuales</span></h1>"
        f"<p>Llevamos el pronóstico global a escala de quebrada (3 km) y lo cruzamos con el relieve, las pendientes y el "
        f"hábitat de <em>Polylepis</em> para avisar a tiempo de incendios, heladas y lluvia intensa en laderas.</p>"
        f"<div class='wk-cta'><a class='wk-btn wk-btn-verde' href='#wk-mapa'>Ver el mapa de riesgo →</a>"
        f"<a class='wk-btn wk-btn-vidrio' href='#wk-como'>Cómo funciona ↓</a></div>"
        f"<p class='wk-vivo-txt'><span class='wk-vivo'></span>"
        f"{'Demo: temporada seca de julio de 2024' if demo else 'Pronóstico GFS en vivo (hora de Lima)'}"
        f" · 12 quebradas del Parque Nacional Huascarán</p></header>",
        unsafe_allow_html=True)
    if st.button("Ver la presentación", key="ver_video", icon=":material/play_arrow:",
                 help="Video de 5 minutos: el problema, el modelo y cómo se usa"):
        ver_video()
st.markdown("<div class='wk-fuentes'><p>Construido con datos abiertos y oficiales</p><ul><li>NOAA GFS</li><li>WRF 3 km</li>"
            "<li>NASA FIRMS</li><li>Open-Meteo</li><li>Relieve SRTM</li><li>OpenStreetMap</li></ul></div>",
            unsafe_allow_html=True)
st.markdown("<p class='wk-eyebrow'>Resumen del periodo</p>", unsafe_allow_html=True)
estado = st.empty()
estado.markdown("<p class='wk-cargando' role='status'>Preparando el pronóstico a 3 km… la primera carga tarda "
                "unos 30 segundos.</p>", unsafe_allow_html=True)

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
periodo = f"{riesgo.fmt_dia(d0)} {d0.hour}:00 → {riesgo.fmt_dia(d1)} {d1.hour}:00 · hora de Lima"
estado.markdown(estado_html(df, ha_alto, ha_alto_gfs, periodo, None if focos is None else len(focos)),
                unsafe_allow_html=True)
modelo_ = cargar_modelo()[0]
piezas_ = f"{len(modelo_.modelos)} U-Net + análogos" + (" + LightGBM" if modelo_.gbm else "")
with st.sidebar:
    st.markdown(f"<p class='wk-side-h'>Datos en pantalla</p><p class='wk-actual'><b>GFS</b> {periodo}<br>"
                f"<b>Modelo</b> {piezas_}, 27 km → 3 km</p>", unsafe_allow_html=True)
if aviso:
    st.warning(aviso)

# La selección de quebrada se recuerda por orden del ranking: si cambia el escenario o el horizonte,
# el orden cambia y la elección vuelve a la quebrada más crítica (evita mostrar una y marcar otra).
CLAVE_Q = "quebrada_" + "_".join(df["Quebrada"])
nivel_de = dict(zip(df["Quebrada"], df["Incendio"]))
st.session_state.setdefault(CLAVE_Q, df["Quebrada"].iloc[0])   # sin default en el widget: el mapa también la fija


def resaltar_nivel(v):
    color, fondo, _ = RIESGO.get(v, (TINTA, "transparent", ""))
    return f"background-color:{fondo}; color:{color}; font-weight:700"


# ---------------------------------------------------------------------------
# Mapa + listas de decisión
# ---------------------------------------------------------------------------
izq, der = st.columns([4, 5], gap="large")
with der:
    titulo("Prioridades por quebrada", ceja="Decisión de la semana", ayuda_="Ordenadas de mayor a menor riesgo. Cambia de pestaña para ver dónde plantar.")
    t_fuego, t_plantar = st.tabs([":material/local_fire_department: ¿Dónde patrullo?", ":material/eco: ¿Dónde planto?"])
    with t_fuego:
        v = df[["Quebrada", "Incendio", "Laderas", "Índice máx.", "Hora más crítica"]].copy()
        v["Hora más crítica"] = v["Hora más crítica"].map(lambda d: f"{riesgo.fmt_dia(d)} {d.hour}:00")
        st.dataframe(v.style.map(resaltar_nivel, subset=["Incendio", "Laderas"]), hide_index=True, width="stretch", height=470,
                     column_config={
                         "Quebrada": st.column_config.TextColumn("Quebrada", width="medium"),
                         "Incendio": st.column_config.TextColumn("Incendio", width="small"),
                         "Laderas": st.column_config.TextColumn("Laderas", width="small",
                                                                help="Lluvia fuerte (GFS) sobre pendientes: riesgo de deslizamiento"),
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
                     width="stretch", height=470)

with izq:
    titulo("Mapa a 3 km", ceja="Dónde está el riesgo", ancla="wk-mapa", ayuda_="Toca un punto de quebrada: el mapa se acerca y muestra su imagen "
           "satelital, sus datos y la acción sugerida. Pasa el cursor por una celda para ver sus valores.")
    capa = st.segmented_control("Qué muestra el mapa", list(CAPAS), default="Incendio",
                                format_func=lambda c: f"{CAPAS[c][5]} {c}") or "Incendio"
    # Al tocar una quebrada: se acerca el mapa, aparece su ficha con imagen y queda elegida para el aviso
    # enlace directo a una quebrada (?quebrada=Cojup): se aplica una sola vez por sesión
    q_url = st.query_params.get("quebrada")
    if q_url in nivel_de and not st.session_state.get("_q_url_usada"):
        st.session_state.update(_q_url_usada=True, zoom_q=q_url, **{CLAVE_Q: q_url})
    sel = st.session_state.get("mapa_clic") or {}
    objs = [o for lista in ((sel.get("selection") or {}).get("objects") or {}).values() for o in lista]
    clic = next((o["nombre"] for o in objs if o.get("nombre") in nivel_de), None)
    if clic != st.session_state.get("_ultimo_clic"):
        st.session_state["_ultimo_clic"] = clic
        if clic in nivel_de:
            st.session_state["zoom_q"] = clic
            st.session_state[CLAVE_Q] = clic
    foco = st.session_state.get("zoom_q") if st.session_state.get("zoom_q") in nivel_de else None
    elegida = foco or st.session_state.get(CLAVE_Q) or df["Quebrada"].iloc[0]
    with st.container(key="wk_mapa"):
        st.pydeck_chart(mapa(capa, res, static, df, focos, elegida, foco), height=600, on_select="rerun",
                        selection_mode="single-object", key="mapa_clic")
        if foco:
            with st.container(key="wk_mapa_ficha"):
                st.markdown(ficha_mapa(df[df["Quebrada"] == foco].iloc[0]), unsafe_allow_html=True)
                st.button("Ver toda la región", key="mapa_reset", icon=":material/zoom_out_map:",
                          on_click=lambda: st.session_state.pop("zoom_q", None))
    _, cm, vmin, vmax, etiqueta, _ = CAPAS[capa]
    leyenda(cm, vmin, vmax, etiqueta)
    st.download_button("Descargar capas para QGIS (GeoJSON)", geojson_qgis(res, static, df), icon=":material/download:",
                       file_name=f"willakuy_{th[0]}.geojson", mime="application/geo+json",
                       help="Celdas de 3 km y quebradas con sus datos, en EPSG:4326. Ábrelo en QGIS con Capa → Añadir capa vectorial.")

# ---------------------------------------------------------------------------
# Detalle de una quebrada y aviso para compartir
# ---------------------------------------------------------------------------
titulo("Aviso para enviar", ceja="De la alerta a la acción", ayuda_="Elige la quebrada. La llama roja o naranja marca riesgo alto o medio. "
       "Copia el mensaje con el botón de la esquina y mándalo por radio o WhatsApp.")
nombre = st.pills("Quebrada", list(df["Quebrada"]), key=CLAVE_Q,
                  format_func=lambda q: q if nivel_de[q] == "Bajo" else
                  f":{RIESGO[nivel_de[q]][2]}[:material/local_fire_department: {q}]",
                  label_visibility="collapsed",
                  on_change=lambda: st.session_state.update(zoom_q=st.session_state.get(CLAVE_Q))) or df["Quebrada"].iloc[0]
fila = df[df["Quebrada"] == nombre].iloc[0]
a, b = st.columns([2, 3], gap="large")
with a:
    color_q = RIESGO[fila["Incendio"]][0]
    filas_ficha = "".join(f"<dt>{tema}</dt><dd>{valor[0].upper() + valor[1:]}</dd>" for tema, valor in riesgo.lineas(fila))
    st.markdown(
        f"<div class='wk-ficha'><p class='wk-ficha-tit'>Quebrada {nombre}</p>"
        f"<p class='wk-ficha-meta'><span style='color:{color_q}; font-weight:700'>Incendio {fila['Incendio'].lower()}"
        f"</span> · {miles(fila['Altura media (m)'])} m · ~{miles(fila['Hectáreas (aprox.)'])} ha de hábitat</p>"
        f"<dl>{filas_ficha}<dt>Acción</dt><dd class='wk-accion'>{riesgo.accion(fila)}</dd></dl></div>",
        unsafe_allow_html=True)
    with st.container(key="aviso"):
        st.markdown(f"<p class='wk-et'>Mensaje para copiar{ayuda('Texto plano listo para radio, WhatsApp o correo. Cópialo con el botón de la esquina superior derecha.')}</p>",
                    unsafe_allow_html=True)
        st.code(riesgo.mensaje(fila, periodo), language=None, wrap_lines=True)
with b:
    g_fuego, g_t, g_rh = graficos(series[nombre])
    st.altair_chart(g_fuego)
    ct, crh = st.columns(2)
    ct.altair_chart(g_t)
    crh.altair_chart(g_rh)

st.markdown("<span id='wk-como'></span>", unsafe_allow_html=True)
with st.expander("Cómo funciona: aporte del modelo de IA frente al GFS"):
    st.markdown(
        "El GFS ve la cordillera en celdas de ~27 km: una sola celda mezcla nevados, quebradas y el valle. "
        "Nuestro modelo de IA, entrenado para imitar al modelo físico WRF, baja ese pronóstico a celdas de 3 km "
        "usando el relieve. Así el índice de incendio se calcula para el bosque, no para un promedio de 27 km.\n\n"
        f"En este periodo: **{miles(ha_alto)} ha** de hábitat en riesgo alto con el modelo, frente a "
        f"**{miles(ha_alto_gfs)} ha** con el GFS sin bajar de escala.")
    st.dataframe(df[["Quebrada", "Índice GFS sin modelo", "Índice máx.", "Altura media (m)"]].rename(
        columns={"Índice máx.": "Índice con el modelo"}), hide_index=True, width="stretch")

with st.expander("Fuentes y supuestos"):
    st.caption("Datos: pronóstico GFS vía Open-Meteo · modelo de downscaling entrenado con simulaciones WRF del "
               "proyecto AIRE-ANDINO (PUCP) · lluvia de Open-Meteo y focos de calor de NASA FIRMS como complemento. Umbrales "
               "orientativos, a validar con SERNANP. Coordenadas de quebradas aproximadas; el hábitat se estima por "
               "altitud, no es un inventario de bosques.")
st.markdown(
    "<p class='wk-creditos'>Fotos (Wikimedia Commons, CC BY-SA 4.0): "
    "<a href='https://commons.wikimedia.org/wiki/File:Huascar%C3%A1n_Norte,_desde_el_Km_42,_ruta_a_Portachuelo.jpg'>"
    "Huascarán Norte, desde el Km 42</a>, Carlo Brescia · "
    "<a href='https://commons.wikimedia.org/wiki/File:Laguna_Llanganuco_y_Que%C3%B1ual,_Huaraz-_Peru.jpg'>"
    "Laguna Llanganuco y Queñual</a>, Chasquido breve · "
    "<a href='https://creativecommons.org/licenses/by-sa/4.0/deed.es'>licencia</a>. "
    "Tipografía Atkinson Hyperlegible (SIL OFL).</p>", unsafe_allow_html=True)
st.markdown("<footer class='wk-pie'><span><b>Willakuy</b> · Hackathon IA PUCP 2026</span>"
            "<span>Equipo: Alina Fernanda Castañeda Ramos · Gimena Anyeline Tenipuclla Flores</span></footer>",
            unsafe_allow_html=True)
