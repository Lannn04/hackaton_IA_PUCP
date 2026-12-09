# Willakuy · Alerta para los queñuales del Huascarán

**Hackathon IA PUCP 2026 · Súper resolución meteorológica para la Cordillera Blanca**

Willakuy («avisar», en quechua) convierte el pronóstico global GFS de ~27 km en un pronóstico a **3 km** con inteligencia artificial y lo traduce en decisiones para quienes protegen los bosques de queñual (*Polylepis*) del Parque Nacional Huascarán:

- **¿Dónde patrullar?** Riesgo de incendio por quebrada (índice de Fosberg con temperatura, humedad y viento a 3 km).
- **¿Cuándo plantar?** Noches con helada y días aptos para plantar.
- **¿Dónde proteger las laderas?** Lluvia intensa sobre pendientes con hábitat de queñual joven.
- **¿Qué avisar?** Un mensaje listo para radio o WhatsApp y capas GeoJSON para QGIS.

| | |
|---|---|
| **Producto** | [https://willakuy.streamlit.app](https://willakuy.streamlit.app) · o en local, ver abajo |
| **Video pitch (≤ 5 min)** | [https://youtu.be/rQsfbaTOXf0](https://youtu.be/rQsfbaTOXf0) |
| **Score Kaggle (público)** | 0.48542 |
| **Equipo** | Alina Fernanda Castañeda Ramos · Gimena Anyeline Tenipuclla Flores |

**Usuarios:** guardaparques del SERNANP y equipos de restauración de queñuales. Más detalle en [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md).

---

## Cómo ejecutarlo en local

Necesitas Python 3.10 o superior. Desde la raíz del repositorio, en Windows (cmd):

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

En macOS o Linux, cambia la segunda línea por `source .venv/bin/activate`.

Se abre en `http://localhost:8501`. La primera carga tarda unos 30 segundos: baja el GFS de Open-Meteo y corre el modelo. Si no hay internet, usa un respaldo del GFS incluido en `app/recursos/`. En la barra lateral, **«Temporada seca 2024 (demo)»** muestra julio de 2024, cuando el riesgo de incendio es mayor.

**Variables opcionales** (como variables de entorno o en `.streamlit/secrets.toml`, que no se sube al repositorio):

| Variable | Para qué |
|---|---|
| `FIRMS_MAP_KEY` | Focos de calor activos de NASA FIRMS (clave gratuita). Sin ella, la app funciona sin esa capa. |
| `WILLAKUY_VIDEO` o `VIDEO_URL` | Link del video que abre el botón «Ver la presentación». |

---

## El modelo

Un ensamble entrenado **solo con la data oficial** de la competencia (`train.npz`, `static.npz`), que predice anomalías respecto de la climatología de WRF para `RH`, `T`, `U` y `V` en la grilla de 70 × 35 celdas de 3 km:

1. **U-Net** con el relieve (altura, pendientes, crestas y fondos de valle, coordenadas), la hora del día y una ventana centrada de 7 horas del GFS (t−3 … t+3), con pesos por mes para parecerse a la temporada del test. Promedio de 5 semillas.
2. **Análogos:** regresión kernel ridge (aproximación de Nyström) que busca situaciones del GFS parecidas en el entrenamiento.
3. **LightGBM por celda** con el GFS interpolado, variables físicas (vapor de agua, temperatura corregida por altura, viento contra la pendiente), la climatología de la celda, el relieve y la hora, más un ancla física.
4. **Mezcla** con pesos por variable elegidos en validación.

**Validación:** corte temporal, del 16 al 30 de junio de 2024 (nunca un split aleatorio). Métrica oficial: 1 − media(RMSE / RMSE de la climatología).

| Pieza | Score de validación |
|---|---|
| U-Net (ventana centrada, pesos por mes) | 0.3508 |
| Análogos | 0.3423 |
| LightGBM | 0.2868 |
| **Mezcla (modelo final)** | **0.3766** |

El modelo final se reentrena con todos los datos y se guarda en `models/modelo.pt`. **La app carga esos mismos pesos** (`app/modelo.py`, clase `Ensamble`).

### Reproducir la submission

`train/submission_notebook.ipynb` corre de principio a fin, en Kaggle con GPU (T4 o P100), en unos 45 a 60 minutos. Descarga la data de la competencia en `data/`, fija las semillas, valida, entrena el modelo final y genera `submission.csv` y `models/modelo.pt`. Corrido así, reproduce el `submission.csv` y los pesos de este repositorio; la app da exactamente las mismas predicciones.

```bash
pip install kaggle
kaggle competitions download -c hackathon-ia-pucp-2026
unzip hackathon-ia-pucp-2026.zip -d data/
```

**Experimento v5:** probamos un prior de bajo rango, que proyecta la predicción sobre los K patrones principales (EOF) de las anomalías reales de WRF, idea tomada de *GRASP: Manifold-Aware Structural Guidance for Generative Atmospheric Super-Resolution* (KDD 2026). Mejoró la validación de 0.3766 a 0.3799 (K = 200), pero en el leaderboard público dio 0.48417 frente a 0.48542, así que el modelo final es el de `submission_notebook.ipynb` (v3).

---

## Estructura

```text
├── README.md
├── REPORTE_PRODUCTO.md          ← las 6 preguntas del reporte
├── requirements.txt
├── .streamlit/config.toml       ← tema, fuentes y archivos estáticos de la app
├── train/
│   ├── submission_notebook.ipynb   ← notebook final reproducible, con salidas
│   └── submission.csv
├── models/
│   └── modelo.pt                ← pesos del ensamble final (los usa la app)
└── app/
    ├── app.py                   ← la app Streamlit (Willakuy)
    ├── modelo.py                ← arquitectura del ensamble y carga de pesos
    ├── riesgo.py                ← incendio, helada, plantación, lluvia en laderas y avisos
    ├── gfs_forecast.py          ← descarga del GFS (Open-Meteo) en el formato del modelo
    ├── recursos/                ← relieve, coordenadas y respaldo del GFS
    └── static/                  ← fuentes y fotos
```

## Fuentes de datos

- **Entrenamiento y submission:** solo la data oficial de la competencia (GFS 27 km y WRF 3 km).
- **Producto:** GFS de NOAA vía [Open-Meteo](https://open-meteo.com) (pronóstico y lluvia), focos de calor de [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov), mapa base © OpenStreetMap y CARTO, e imágenes satelitales de Esri World Imagery.
- La lluvia y los focos de calor son complementos externos: **no los predice nuestro modelo**. Los umbrales de alerta son orientativos y deben calibrarse con el SERNANP.

## Referencias

- Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
- *GRASP: Manifold-Aware Structural Guidance for Generative Atmospheric Super-Resolution.* KDD 2026.
