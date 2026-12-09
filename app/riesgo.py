"""
Lógica del producto: de los mapas de 3 km del modelo a decisiones para proteger y restaurar
los bosques de queñual (Polylepis) en el Parque Nacional Huascarán.

  1. Riesgo de incendio: índice de Fosberg (FFWI) con temperatura, humedad y viento DEL MODELO.
  2. Ventanas para plantar queñuales: días sin helada fuerte, con humedad y poco viento, DEL MODELO.
  3. Complementos externos (no los predice el modelo): lluvia de Open-Meteo y focos de calor NASA FIRMS.

Umbrales orientativos, a validar con SERNANP y especialistas en restauración.
"""
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

# Quebradas con bosques de queñual (coordenadas aproximadas del sector).
QUEBRADAS = {
    "Santa Cruz": (-8.925, -77.680), "Parón": (-9.000, -77.700), "Llanganuco": (-9.065, -77.635),
    "Ulta": (-9.130, -77.560), "Honda": (-9.250, -77.480), "Ishinca": (-9.380, -77.440),
    "Cojup": (-9.470, -77.440), "Quilcayhuanca": (-9.460, -77.400), "Shallap": (-9.500, -77.360),
    "Rajucolta": (-9.600, -77.370), "Queshque": (-9.800, -77.300), "Pumapampa": (-9.880, -77.300),
}
BANDA = (3500, 4600)          # altitud (m) del hábitat potencial de Polylepis en la zona
RADIO = 2                      # celdas alrededor del punto: 5x5 = ~15 km
HA_CELDA = 900                 # una celda de 3 km x 3 km

FUEGO_ALTO, FUEGO_MEDIO = 50.0, 30.0
PLANTAR_TMIN, PLANTAR_RH, PLANTAR_VIENTO = -2.0, 70.0, 7.0
# Lluvia acumulada en 24 h (mm) sobre laderas: deslizamientos que arrastran suelo y árboles.
# La lluvia NO sale de nuestro modelo: es el GFS de Open-Meteo (complemento externo). Umbrales orientativos.
LLUVIA_MEDIA, LLUVIA_ALTA = 15.0, 25.0
LADERA_GRADOS = 10.0           # pendiente media a 3 km (subestima la local): 10° ya es ladera marcada
NIVEL = {0: "Bajo", 1: "Medio", 2: "Alto"}
DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]


def a_lima(t_utc):
    return datetime.strptime(str(t_utc), "%Y%m%d%H") - timedelta(hours=5)


def fmt_hora(d):
    return f"{DIAS[d.weekday()]} {d.day:02d} a las {d.hour}:00"


def fmt_dia(d):
    return f"{DIAS[d.weekday()]} {d.day:02d}"


# ---------------------------------------------------------------------------
# Índice de incendio
# ---------------------------------------------------------------------------
def fosberg(T_k, rh, viento_ms):
    """Fosberg Fire Weather Index (0-100) a partir de T (K), RH (%) y viento (m/s)."""
    T = (np.asarray(T_k) - 273.15) * 9 / 5 + 32            # °F
    H = np.clip(rh, 0, 100)
    U = np.asarray(viento_ms) * 2.23694                     # mph
    m = np.where(H < 10, 0.03229 + 0.281073 * H - 0.000578 * H * T,
                 np.where(H < 50, 2.22749 + 0.160107 * H - 0.01478 * T,
                          21.0606 + 0.005565 * H ** 2 - 0.00035 * H * T - 0.483199 * H))
    r = np.clip(m, 0, 30) / 30
    eta = 1 - 2 * r + 1.5 * r ** 2 - 0.5 * r ** 3
    return np.clip(eta * np.sqrt(1 + U ** 2) / 0.3002, 0, 100)


# ---------------------------------------------------------------------------
# Celdas de cada quebrada
# ---------------------------------------------------------------------------
def celdas_quebrada(static, lat, lon):
    la, lo, dem = static["wrf_lats"], static["wrf_lons"], static["dem"]
    i0, j0 = int(np.abs(la - lat).argmin()), int(np.abs(lo - lon).argmin())
    cand = [(i, j) for i in range(max(0, i0 - RADIO), min(70, i0 + RADIO + 1))
            for j in range(max(0, j0 - RADIO), min(35, j0 + RADIO + 1))]
    banda = [(i, j) for i, j in cand if BANDA[0] <= dem[i, j] <= BANDA[1]]
    return banda or [(i0, j0)]


def mascara_habitat(static):
    dem = static["dem"]
    return (dem >= BANDA[0]) & (dem <= BANDA[1])


def pendiente_grados(static):
    """Pendiente media de cada celda (grados) a partir del relieve a 3 km. Subestima las laderas locales."""
    la, lo = static["wrf_lats"], static["wrf_lons"]
    dy = abs(la[1] - la[0]) * 111_320
    dx = abs(lo[1] - lo[0]) * 111_320 * np.cos(np.radians(la.mean()))
    gy, gx = np.gradient(static["dem"].astype(float), dy, dx)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def resumen_celdas(Y, ffwi, times):
    """Por celda de 3 km en el periodo: índice de incendio máx., T mín., humedad mín., viento máx. y días aptos para plantar."""
    T = Y[..., 1] - 273.15
    rh, v = Y[..., 0], np.hypot(Y[..., 2], Y[..., 3])
    dias = np.array([a_lima(t).date() for t in times])
    aptos = np.zeros(T.shape[1:], int)
    for d in np.unique(dias):
        m = dias == d
        if m.sum() < 12:                                   # solo días con datos suficientes
            continue
        aptos += ((T[m].min(0) > PLANTAR_TMIN) & (rh[m].mean(0) >= PLANTAR_RH) & (v[m].max(0) < PLANTAR_VIENTO))
    return {"fuego": ffwi.max(0), "tmin": T.min(0), "rhmin": rh.min(0), "vmax": v.max(0), "aptos": aptos}


def recomendacion_celda(fuego, aptos, habitat, pendiente):
    """Acción sugerida para una celda (variables del modelo + relieve)."""
    if fuego >= FUEGO_ALTO:
        return "Riesgo alto de incendio: priorizar patrullaje y prohibir quemas." if habitat else \
            "Riesgo alto de incendio fuera del hábitat: vigilar quemas de pastos."
    if fuego >= FUEGO_MEDIO:
        return "Riesgo moderado: no realizar quemas."
    if habitat and aptos and pendiente >= LADERA_GRADOS:
        return f"Ladera apta para plantar queñual ({aptos} día{'s' if aptos > 1 else ''}): ayuda a fijar el suelo."
    if habitat and aptos:
        return f"Apta para plantar queñual ({aptos} día{'s' if aptos > 1 else ''})."
    return "Sin acción prioritaria en este periodo."


# ---------------------------------------------------------------------------
# Complementos externos
# ---------------------------------------------------------------------------
def lluvia_por_quebrada(times, start_date=None, end_date=None, timeout=30):
    """Precipitación horaria (mm) del GFS en Open-Meteo para cada quebrada. None si falla."""
    nombres = list(QUEBRADAS)
    params = {"latitude": ",".join(str(QUEBRADAS[n][0]) for n in nombres),
              "longitude": ",".join(str(QUEBRADAS[n][1]) for n in nombres),
              "hourly": "precipitation", "models": "gfs_global", "timezone": "GMT"}
    if start_date:
        url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
        params.update(start_date=start_date, end_date=end_date or start_date)
    else:
        url = "https://api.open-meteo.com/v1/forecast"
        params.update(past_hours=6, forecast_hours=120)
    try:
        r = requests.get(url, params=params, timeout=timeout)
        r.raise_for_status()
        js = r.json()
        js = js if isinstance(js, list) else [js]
        out = {}
        for n, j in zip(nombres, js):
            serie = dict(zip((s.replace("-", "").replace("T", "")[:10] for s in j["hourly"]["time"]),
                             j["hourly"]["precipitation"]))
            out[n] = np.array([serie.get(str(t)) or 0.0 for t in times], float)
        return out
    except Exception:
        return None


def focos_firms(static, dias=2, timeout=20):
    """Focos de calor activos (NASA FIRMS, VIIRS) en la zona. Requiere la variable FIRMS_MAP_KEY. None si no hay."""
    clave = os.environ.get("FIRMS_MAP_KEY")
    if not clave:
        return None
    caja = f"{static['wrf_lons'].min():.2f},{static['wrf_lats'].min():.2f},{static['wrf_lons'].max():.2f},{static['wrf_lats'].max():.2f}"
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{clave}/VIIRS_SNPP_NRT/{caja}/{dias}"
    try:
        from io import StringIO
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return pd.read_csv(StringIO(r.text))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------
def ventanas_plantar(horas, Tmin_h, rh_h, v_h):
    """Días aptos para plantar: sin helada fuerte, humedad media alta y poco viento."""
    df = pd.DataFrame({"dia": [h.date() for h in horas], "T": Tmin_h, "RH": rh_h, "V": v_h})
    g = df.groupby("dia").agg(tmin=("T", "min"), rh=("RH", "mean"), vmax=("V", "max"), n=("T", "size"))
    g = g[g["n"] >= 12]                                   # solo días con datos suficientes
    g["apto"] = (g["tmin"] > PLANTAR_TMIN) & (g["rh"] >= PLANTAR_RH) & (g["vmax"] < PLANTAR_VIENTO)
    return g


def evaluar(Y, X_gfs, times, static, lluvias=None):
    """
    Y: (H,70,35,4) salida del modelo. Devuelve el ranking de quebradas, series horarias y el mapa FFWI.
    """
    horas = [a_lima(t) for t in times]
    rh, T = Y[..., 0], Y[..., 1]
    viento = np.hypot(Y[..., 2], Y[..., 3])
    ffwi = fosberg(T, rh, viento)                          # (H,70,35)
    filas, series = [], {}
    gi = lambda lat: int(np.abs(static["gfs_lats"] - lat).argmin())
    gj = lambda lon: int(np.abs(static["gfs_lons"] - lon).argmin())
    for nombre, (lat, lon) in QUEBRADAS.items():
        cel = celdas_quebrada(static, lat, lon)
        ii, jj = np.array(cel).T
        f = ffwi[:, ii, jj].max(1)                          # peor celda de la quebrada, hora a hora
        tmin_h = (T[:, ii, jj] - 273.15).min(1)
        rh_h, v_h = rh[:, ii, jj].mean(1), viento[:, ii, jj].max(1)
        k = int(f.argmax())
        n_fuego = 2 if f.max() >= FUEGO_ALTO else 1 if f.max() >= FUEGO_MEDIO else 0
        horas_fuego = int((f >= FUEGO_MEDIO).sum())
        plan = ventanas_plantar(horas, tmin_h, rh_h, v_h)
        aptos = [fmt_dia(pd.Timestamp(d)) for d in plan.index[plan["apto"]]]
        ll = None if lluvias is None else lluvias.get(nombre)
        pend = float(pendiente_grados(static)[ii, jj].max())
        if ll is None:
            lluvia24, laderas = None, "Sin dato"
        else:
            lluvia24 = float(np.convolve(ll, np.ones(24), "valid").max() if len(ll) >= 24 else np.sum(ll))
            empinada = pend >= LADERA_GRADOS
            laderas = ("Alto" if lluvia24 >= LLUVIA_ALTA and empinada else
                       "Medio" if lluvia24 >= LLUVIA_ALTA or (lluvia24 >= LLUVIA_MEDIA and empinada) else "Bajo")
        # Lo que diría el GFS sin el modelo: la celda de 27 km del centro de la quebrada
        xg = X_gfs[:, gi(lat), gj(lon)]
        f_gfs = fosberg(xg[:, 1], xg[:, 0], np.hypot(xg[:, 2], xg[:, 3])).max()
        filas.append({
            "Quebrada": nombre, "Celdas de hábitat": len(cel), "Hectáreas (aprox.)": len(cel) * HA_CELDA,
            "Altura media (m)": int(static["dem"][ii, jj].mean()),
            "Prioridad": 3 * n_fuego + 2.5 * {"Alto": 2, "Medio": 1}.get(laderas, 0) + horas_fuego / 24 + f.max() / 100,
            "Incendio": NIVEL[n_fuego], "Índice máx.": round(float(f.max()), 0), "Hora más crítica": horas[k],
            "Horas en riesgo": horas_fuego, "Índice GFS sin modelo": round(float(f_gfs), 0),
            "Humedad mín. (%)": round(float(rh_h.min()), 0), "Viento máx. (m/s)": round(float(v_h.max()), 1),
            "T mín. (°C)": round(float(tmin_h.min()), 1),
            "Días para plantar": ", ".join(aptos) if aptos else "ninguno",
            "Lluvia total (mm)": None if ll is None else round(float(np.sum(ll)), 1),
            "Lluvia máx. 24 h (mm)": None if lluvia24 is None else round(lluvia24, 1),
            "Pendiente máx. (°)": round(pend, 0), "Laderas": laderas,
        })
        series[nombre] = pd.DataFrame({"Hora (Lima)": horas, "Índice de incendio": f, "T mín. (°C)": tmin_h,
                                       "Humedad (%)": rh_h, "Viento máx. (m/s)": v_h,
                                       "Lluvia (mm)": ll if ll is not None else np.nan})
    df = pd.DataFrame(filas).sort_values("Prioridad", ascending=False).reset_index(drop=True)
    return df, series, ffwi


def accion(fila):
    """La acción prioritaria para la quebrada, en una línea."""
    if fila["Incendio"] == "Alto":
        return "Reforzar el patrullaje y prohibir quemas de pastos."
    if fila.get("Laderas") == "Alto":
        return ("Lluvia fuerte en ladera: antes de la lluvia, limpiar zanjas de infiltración y reforzar barreras "
                "alrededor de los plantones; evitar el ingreso a la quebrada.")
    if fila["Incendio"] == "Medio":
        return "No realizar quemas y vigilar la quebrada en el pico de riesgo."
    if fila.get("Laderas") == "Medio":
        return "Revisar zanjas de infiltración, terrazas y barreras de los plantones antes de la lluvia."
    if fila["T mín. (°C)"] < 0:
        return "Proteger los plantones de la helada durante la noche."
    if fila["Días para plantar"] != "ninguno":
        return "Programar la plantación en los días aptos."
    return "Sin acciones urgentes; mantener la vigilancia habitual."


def lineas(fila):
    """Los cuatro datos del aviso: (tema, valor)."""
    pico = fila["Hora más crítica"]
    tmin = fila["T mín. (°C)"]
    return [
        ("Incendio", f"riesgo {fila['Incendio'].lower()}, índice máximo {fila['Índice máx.']:.0f}/100 "
                     f"({fmt_dia(pico)}, {pico.hour}:00)"),
        ("Helada", f"mínima {tmin:.1f} °C, " + ("riesgo para plantones" if tmin < 0 else "sin helada")),
        ("Humedad y viento", f"humedad mínima {fila['Humedad mín. (%)']:.0f} %, viento máximo "
                             f"{fila['Viento máx. (m/s)'] * 3.6:.0f} km/h"),
        ("Lluvia y laderas", "sin dato de lluvia" if fila.get("Laderas", "Sin dato") == "Sin dato" else
                             f"riesgo {fila['Laderas'].lower()}, hasta {fila['Lluvia máx. 24 h (mm)']:.0f} mm en 24 h "
                             f"sobre pendientes de {fila['Pendiente máx. (°)']:.0f}°"),
        ("Plantación", f"días aptos {fila['Días para plantar']}" if fila["Días para plantar"] != "ninguno"
                       else "sin días aptos en el periodo")]


def mensaje(fila, periodo=""):
    """Aviso en texto plano, sin emojis, para radio, WhatsApp o correo."""
    p = ["AVISO WILLAKUY · Parque Nacional Huascarán",
         f"Quebrada {fila['Quebrada']}" + (f" · {periodo}" if periodo else ""), ""]
    p += [f"{tema}: {valor}." for tema, valor in lineas(fila)]
    p += ["", f"Acción: {accion(fila)}", "Pronóstico a 3 km (GFS + modelo de IA). Umbrales orientativos."]
    return "\n".join(p)
