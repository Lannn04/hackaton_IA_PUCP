"""
Modelo de downscaling GFS (~27 km) -> WRF (3 km).

Este archivo es la ÚNICA definición del modelo: el notebook de entrenamiento lleva una
copia idéntica de este código y el producto lo importa para cargar models/modelo.pt.

El modelo final es un ensamble de dos piezas, mezcladas por variable:
  1. Una U-Net (varias semillas) que usa el relieve y una ventana del GFS centrada en t
     (horas t-3 ... t+3): el GFS ya trae las horas futuras, tanto en el test como en el
     pronóstico real de Open-Meteo.
  2. "Análogos": regresión ridge con kernel (Nyström) sobre el campo GFS completo.
     Reconoce situaciones del tiempo parecidas a las ya vistas; ayuda sobre todo en viento.

Uso en el producto:
    from modelo import Ensamble
    modelo = Ensamble.cargar()            # lee models/modelo.pt
    Y = modelo.predecir(X, times)         # X (H,17,13,4) horas consecutivas, times 'YYYYMMDDHH' UTC
    # Y: (H,70,35,4) = RH (%), T (K), U, V (m/s). Fila 0 = SUR.
"""
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OFFSETS = (-3, -2, -1, 0, 1, 2, 3)     # horas relativas a t que entran al modelo


# ---------------------------------------------------------------------------
# Ventanas temporales
# ---------------------------------------------------------------------------
def ventanas(X, times, offsets=OFFSETS):
    """(H,17,13,4) -> (H,K,17,13,4). Si falta una hora (hueco o borde), usa la hora t."""
    ts = [datetime.strptime(str(t), "%Y%m%d%H") for t in times]
    pos = {k: i for i, k in enumerate(ts)}
    idx = np.array([[pos.get(k + timedelta(hours=o), i) for o in offsets] for i, k in enumerate(ts)])
    return np.asarray(X, np.float32)[idx]


# ---------------------------------------------------------------------------
# Features estáticas y matriz de interpolación
# ---------------------------------------------------------------------------
def _suavizar(a, k):
    p = k // 2
    ap = np.pad(a, p, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(ap, (k, k)).mean(axis=(-1, -2))


def _z(a):
    return (a - a.mean()) / (a.std() + 1e-6)


def features_estaticas(dem, wrf_lats, wrf_lons):
    """Relieve, pendientes, posición topográfica y coordenadas: (7, 70, 35)."""
    dem = np.asarray(dem, np.float64)
    dy, dx = np.gradient(dem)                      # fila 0 = sur: dy > 0 sube hacia el norte
    lat, lon = np.meshgrid(wrf_lats, wrf_lons, indexing="ij")
    capas = [
        _z(dem), _z(dx), _z(dy),
        _z(dem - _suavizar(dem, 5)),               # cresta (+) o fondo de valle (-), escala ~15 km
        _z(dem - _suavizar(dem, 15)),              # lo mismo a escala ~45 km
        _z(lat), _z(lon),
    ]
    return np.stack(capas).astype(np.float32)


def matriz_bilineal(gfs_lats, gfs_lons, wrf_lats, wrf_lons):
    """Matriz (70*35, 17*13) que interpola de la grilla GFS (fila 0 = norte) a la WRF."""
    gfs_lats, gfs_lons = np.asarray(gfs_lats, float), np.asarray(gfs_lons, float)
    ny, nx = len(gfs_lats), len(gfs_lons)
    fi = (np.asarray(wrf_lats, float) - gfs_lats[0]) / (gfs_lats[1] - gfs_lats[0])
    fj = (np.asarray(wrf_lons, float) - gfs_lons[0]) / (gfs_lons[1] - gfs_lons[0])
    M = np.zeros((len(fi) * len(fj), ny * nx), np.float32)
    for r, y in enumerate(fi):
        i = min(max(int(np.floor(y)), 0), ny - 2)
        for c, x in enumerate(fj):
            j = min(max(int(np.floor(x)), 0), nx - 2)
            dy, dx = y - i, x - j
            fila = r * len(fj) + c
            M[fila, i * nx + j] = (1 - dy) * (1 - dx)
            M[fila, i * nx + j + 1] = (1 - dy) * dx
            M[fila, (i + 1) * nx + j] = dy * (1 - dx)
            M[fila, (i + 1) * nx + j + 1] = dy * dx
    return M


# ---------------------------------------------------------------------------
# Pieza 1: U-Net
# ---------------------------------------------------------------------------
class Bloque(nn.Module):
    """Bloque residual de dos convoluciones."""

    def __init__(self, ci, co, drop=0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, padding_mode="replicate"), nn.GroupNorm(8, co), nn.GELU(),
            nn.Dropout2d(drop),
            nn.Conv2d(co, co, 3, padding=1, padding_mode="replicate"), nn.GroupNorm(8, co))
        self.atajo = nn.Identity() if ci == co else nn.Conv2d(ci, co, 1)

    def forward(self, x):
        return F.gelu(self.net(x) + self.atajo(x))


class Downscaler(nn.Module):
    """
    1) Un codificador en la grilla GFS capta el contexto amplio.
    2) Se interpola a 3 km y se une con el relieve.
    3) Una U-Net pequeña genera el detalle: anomalía normalizada respecto de la climatología.
    """

    def __init__(self, w=48, k=len(OFFSETS)):
        super().__init__()
        c = 4 * k
        self.register_buffer("estaticas", torch.zeros(7, 70, 35))
        self.register_buffer("interp", torch.zeros(70 * 35, 17 * 13))
        self.mapa = nn.Parameter(torch.zeros(1, 8, 70, 35))          # sesgo local aprendido
        self.grueso = nn.Sequential(Bloque(c + 2, w), Bloque(w, w))
        self.e1 = Bloque(w + c + 7 + 8 + 2, w)
        self.e2 = Bloque(w, w * 2)
        self.e3 = Bloque(w * 2, w * 2)
        self.d2 = Bloque(w * 4, w * 2)
        self.d1 = Bloque(w * 3, w)
        self.salida = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(self.salida.weight)                            # arranca en la climatología
        nn.init.zeros_(self.salida.bias)

    def _a_fino(self, f):
        B, C = f.shape[:2]
        return (f.reshape(B, C, -1) @ self.interp.T).reshape(B, C, 70, 35)

    def forward(self, x, hora):                  # x: (B,K,17,13,4) normalizado; hora: (B,) UTC
        B, K = x.shape[:2]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, 4 * K, 17, 13)
        ang = 2 * np.pi * hora.float() / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None]
        contexto = self.grueso(torch.cat([x, hh.expand(B, 2, 17, 13)], 1))
        z = torch.cat([self._a_fino(contexto), self._a_fino(x),
                       self.estaticas.expand(B, -1, -1, -1), self.mapa.expand(B, -1, -1, -1),
                       hh.expand(B, 2, 70, 35)], 1)
        a = self.e1(z)                                                # 70x35
        b = self.e2(F.avg_pool2d(a, 2, ceil_mode=True))               # 35x18
        c = self.e3(F.avg_pool2d(b, 2, ceil_mode=True))               # 18x9
        b = self.d2(torch.cat([b, F.interpolate(c, size=b.shape[-2:], mode="nearest")], 1))
        a = self.d1(torch.cat([a, F.interpolate(b, size=a.shape[-2:], mode="nearest")], 1))
        return self.salida(a).permute(0, 2, 3, 1)                     # (B,70,35,4)


# ---------------------------------------------------------------------------
# Pieza 2: análogos (kernel ridge con Nyström sobre el campo GFS completo)
# ---------------------------------------------------------------------------
def pca(xf, P):
    """xf: (N,F) ventanas normalizadas y aplanadas. Devuelve media y P componentes (F,P)."""
    mu = xf.mean(0)
    _, _, Vh = torch.linalg.svd(xf - mu, full_matrices=False)
    return mu, Vh[:P].T.contiguous()


def rasgos_analogos(z, C, gamma, sd):
    """Similitud con cada situación de referencia + parte lineal + sesgo."""
    d2 = torch.cdist(z, C).pow(2)
    uno = torch.ones(len(z), 1, device=z.device, dtype=z.dtype)
    return torch.cat([torch.exp(-gamma * d2), z / sd, uno], 1)


def resolver_ridge(phi, A, peso, lam):
    """Ridge ponderada en float64. phi (N,R), A (N,D), peso (N,). Devuelve (R,D)."""
    phi, A, w = phi.double(), A.double(), peso.double()[:, None]
    G = phi.T @ (phi * w)
    G += lam * G.diagonal().mean() * torch.eye(len(G), device=G.device, dtype=G.dtype)
    return torch.linalg.solve(G, phi.T @ (A * w)).float()


def anomalias_analogos(a, xf, lote=512):
    out = []
    for s in range(0, len(xf), lote):
        z = (xf[s:s + lote] - a["mu"]) @ a["V"]
        out.append(rasgos_analogos(z, a["C"], a["gamma"], a["sd"]) @ a["W"].float())
    return torch.cat(out).reshape(-1, 70, 35, 4)


# ---------------------------------------------------------------------------
# Pieza 3: LightGBM por pixel (una fila por pixel y hora)
# ---------------------------------------------------------------------------
def contexto_gbm(static):
    """Relieve y matrices que necesitan los rasgos por pixel. static: dem y coordenadas de ambas grillas."""
    dem = np.asarray(static["dem"], np.float32)
    gy, gx = [g.astype(np.float32) / 3000 for g in np.gradient(dem)]          # pendiente por metro
    est = features_estaticas(dem, static["wrf_lats"], static["wrf_lons"]).reshape(7, -1).T
    return {"interp": matriz_bilineal(static["gfs_lats"], static["gfs_lons"], static["wrf_lats"], static["wrf_lons"]),
            "est": np.c_[est, dem.ravel()].astype(np.float32), "dz": (dem - _suavizar(dem, 9)).ravel().astype(np.float32),
            "gx": gx.ravel(), "gy": gy.ravel()}


def _es(tc):
    return 6.112 * np.exp(17.67 * tc / (tc + 243.5))                         # presión de vapor de saturación (hPa)


def rasgos_gbm(W, horas, ctx, clim, z8):
    """
    W (N,K,17,13,4) en unidades físicas, con t en el centro de la ventana. Devuelve (N*2450, 59):
    GFS interpolado al pixel (K horas x 4 variables), variables físicas (vapor de agua, temperatura
    corregida por altura, humedad recalculada, rapidez del viento, viento contra la pendiente),
    tendencia, climatología del pixel, relieve, hora y 8 componentes del campo regional.
    """
    N, K = W.shape[:2]
    c = K // 2
    G = np.einsum("pg,nkgv->nkpv", ctx["interp"], W.reshape(N, K, 221, 4)).astype(np.float32)
    g = G[:, c]
    tc = g[..., 1] - 273.15
    e = g[..., 0] / 100 * _es(tc)
    t_adj = tc - 0.0065 * ctx["dz"]
    rh_adj = np.clip(100 * e / _es(t_adj), 0, 150)
    h = np.asarray(horas)
    P = G.shape[2]
    cols = [G.transpose(0, 2, 1, 3).reshape(N, P, 4 * K),
            np.stack([e, t_adj, rh_adj, np.hypot(g[..., 2], g[..., 3]),
                      g[..., 2] * ctx["gx"] + g[..., 3] * ctx["gy"]], -1),
            G[:, -1] - G[:, 0],
            np.asarray(clim)[h].reshape(N, P, 4),
            np.broadcast_to(ctx["est"], (N, P, 8)),
            np.broadcast_to(np.stack([h, h % 6], -1)[:, None, :], (N, P, 2)),
            np.broadcast_to(np.asarray(z8)[:, None, :], (N, P, 8))]
    return np.concatenate(cols, -1).reshape(N * P, -1).astype(np.float32)


def ancla_gbm(F_, K):
    """Estimación física por pixel: RH recalculada por altura, T corregida por altura (K), U y V del GFS."""
    c = K // 2
    return np.stack([np.clip(F_[:, 4 * K + 2], 0, 100), F_[:, 4 * K + 1] + 273.15,
                     F_[:, 4 * c + 2], F_[:, 4 * c + 3]], -1)


# ---------------------------------------------------------------------------
# Ensamble final (lo que se guarda en models/modelo.pt y usa el producto)
# ---------------------------------------------------------------------------
PIEZAS = ("unet", "analogos", "gbm")


def recortar(Y):
    """La humedad relativa solo puede estar entre 0 y 100 %."""
    Y[..., 0] = np.clip(Y[..., 0], 0, 100)
    return Y


def base_bajo_rango(A, K):
    """A: anomalías normalizadas (N,70,35,4). Devuelve la media y los K patrones principales (EOF)."""
    A = torch.as_tensor(A).float().reshape(len(A), -1)
    mu = A.mean(0)
    _, _, Vh = torch.linalg.svd(A - mu, full_matrices=False)
    return {"mu": mu, "V": Vh[:K].contiguous()}


def proyectar(a, base):
    """Proyecta anomalías (N,70,35,4) sobre la base de bajo rango; sin base o sin pieza, las deja igual."""
    if a is None or base is None:
        return a
    f = a.reshape(len(a), -1) - base["mu"]
    return ((f @ base["V"].T) @ base["V"] + base["mu"]).reshape(a.shape)


def _pesos_desde(mezcla):
    """Formato nuevo: (3,4) pesos por pieza y variable. Formato v2: 4 pesos de la U-Net frente a análogos."""
    m = torch.as_tensor(mezcla, dtype=torch.float32)
    if m.ndim == 1:
        m = torch.stack([m, 1 - m, torch.zeros_like(m)])
    return m


class Ensamble:
    def __init__(self, stats, modelos=(), sel_cnn=None, analogos=None, mezcla=(1.0, 1.0, 1.0, 1.0),
                 ancho=48, offsets=OFFSETS, device="cpu", gbm=None, static=None, gbm_ancla=False, proyeccion=None):
        self.device = device
        # Prior de bajo rango (idea de GRASP, KDD '26): cada pieza se proyecta sobre los K patrones
        # principales de las anomalías WRF de entrenamiento, que guardan la correlación entre variables y píxeles.
        self.proyeccion = None if proyeccion is None else {
            k: torch.as_tensor(v).float().to(device) for k, v in proyeccion.items()}
        self.offsets = tuple(int(o) for o in offsets)
        self.sel_cnn = list(sel_cnn) if sel_cnn is not None else list(range(len(self.offsets)))
        self.ancho = ancho
        self.stats = {k: v.to(device) for k, v in stats.items()}
        self.modelos = [m.to(device).eval() for m in modelos]
        self.analogos = None if analogos is None else {
            k: (v.to(device) if torch.is_tensor(v) else v) for k, v in analogos.items()}
        self.gbm_txt = list(gbm) if gbm else None                  # modelos LightGBM como texto
        self.gbm_ancla = bool(gbm_ancla)                           # True: predicen la corrección sobre ancla_gbm
        self.gbm = None
        self.static = None if static is None else {k: np.asarray(v) for k, v in static.items()}
        if self.gbm_txt:
            import lightgbm as lgb
            self.gbm = [lgb.Booster(model_str=s) for s in self.gbm_txt]
            self.ctx = contexto_gbm(self.static)
        self.pesos = _pesos_desde(mezcla).to(device)

    @property
    def mezcla(self):
        return self.pesos

    @mezcla.setter
    def mezcla(self, valor):
        self.pesos = _pesos_desde(valor).to(self.device)

    def _anom_gbm(self, W, horas, x, bloque=96):
        a = self.analogos
        clim = self.stats["clim"].cpu().numpy().reshape(24, -1, 4)
        out = []
        for s in range(0, len(W), bloque):
            z8 = ((x[s:s + bloque].reshape(len(x[s:s + bloque]), -1) - a["mu"]) @ a["V"][:, :8]).cpu().numpy()
            hs = np.asarray(horas)[s:s + bloque]
            F_ = rasgos_gbm(np.asarray(W[s:s + bloque]), hs, self.ctx, clim, z8)
            p = np.stack([b.predict(F_, num_threads=0) for b in self.gbm], -1)
            if self.gbm_ancla:
                sd = self.stats["sd_y"].cpu().numpy()
                p = (ancla_gbm(F_, W.shape[1]) + p * sd - clim[hs].reshape(-1, 4)) / sd
            out.append(p.reshape(-1, 70, 35, 4))
        return torch.tensor(np.concatenate(out), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def anomalias(self, W, horas, lote=64):
        """Anomalías normalizadas de cada pieza: (unet, analogos, gbm), None si la pieza no existe."""
        s = self.stats
        x = (torch.as_tensor(np.asarray(W), dtype=torch.float32, device=self.device) - s["mu_x"]) / s["sd_x"]
        h = torch.as_tensor(np.asarray(horas), dtype=torch.long, device=self.device)
        cnn = None
        if self.modelos:
            xc = x[:, self.sel_cnn]
            cnn = torch.cat([sum(m(xc[i:i + lote], h[i:i + lote]) for m in self.modelos) / len(self.modelos)
                             for i in range(0, len(x), lote)])
        ana = anomalias_analogos(self.analogos, x.reshape(len(x), -1)) if self.analogos else None
        gbm = self._anom_gbm(W, horas, x) if self.gbm else None
        return tuple(proyectar(p, self.proyeccion) for p in (cnn, ana, gbm))

    def mezclar(self, *piezas):
        """Promedio ponderado por variable de las piezas disponibles."""
        total, peso = 0, 0
        for p, w in zip(piezas, self.pesos):
            if p is not None:
                total, peso = total + w * p, peso + w
        return total / torch.clamp(peso, min=1e-6)

    def a_fisico(self, anom, horas):
        h = torch.as_tensor(np.asarray(horas), dtype=torch.long, device=self.device)
        return recortar((self.stats["clim"][h] + anom * self.stats["sd_y"]).cpu().numpy())

    def predecir_ventanas(self, W, horas):
        return self.a_fisico(self.mezclar(*self.anomalias(W, horas)), horas)

    def predecir(self, X, times):
        """X: (H,17,13,4) horas consecutivas del GFS en unidades físicas. Devuelve (H,70,35,4)."""
        horas = [int(str(t)[-2:]) for t in times]
        return self.predecir_ventanas(ventanas(X, times, self.offsets), horas)

    def guardar(self, ruta):
        a = None
        if self.analogos:
            a = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in self.analogos.items()}
            a["W"] = a["W"].half()
        torch.save({"ancho": self.ancho, "offsets": list(self.offsets), "sel_cnn": self.sel_cnn,
                    "stats": {k: v.cpu() for k, v in self.stats.items()},
                    "modelos": [{k: v.cpu() for k, v in m.state_dict().items()} for m in self.modelos],
                    "analogos": a, "mezcla": self.pesos.cpu().tolist(), "gbm": self.gbm_txt, "gbm_ancla": self.gbm_ancla,
                    "proyeccion": None if self.proyeccion is None else {
                        "mu": self.proyeccion["mu"].cpu(), "V": self.proyeccion["V"].cpu()},
                    "static": None if self.static is None else {k: torch.tensor(v) for k, v in self.static.items()}},
                   ruta)

    @staticmethod
    def cargar(ruta=None, device="cpu"):
        ruta = ruta or Path(__file__).resolve().parent.parent / "models" / "modelo.pt"
        ck = torch.load(ruta, map_location=device, weights_only=True)
        modelos = []
        for estado in ck["modelos"]:
            m = Downscaler(ck["ancho"], len(ck["sel_cnn"]))
            m.load_state_dict(estado)
            modelos.append(m)
        a = ck["analogos"]
        if a is not None:
            a["W"] = a["W"].float()
        static = ck.get("static")
        return Ensamble(ck["stats"], modelos, ck["sel_cnn"], a, ck["mezcla"], ck["ancho"], ck["offsets"], device,
                        gbm=ck.get("gbm"), static=None if static is None else {k: v.numpy() for k, v in static.items()},
                        gbm_ancla=ck.get("gbm_ancla", False), proyeccion=ck.get("proyeccion"))
