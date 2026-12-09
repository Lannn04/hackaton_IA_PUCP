# Reporte del producto · Willakuy

**Integrantes:** Alina Fernanda Castañeda Ramos, Gimena Anyeline Tenipuclla Flores
**Producto:** [https://willakuy.streamlit.app](https://willakuy.streamlit.app) · o en local, ver [README](README.md)
**Video pitch:** [https://youtu.be/rQsfbaTOXf0](https://youtu.be/rQsfbaTOXf0)

---

## 1. ¿Qué modelo o arquitectura usaron?

Un ensamble que predice la anomalía de WRF (3 km) respecto de su climatología horaria, a partir del GFS (27 km) y del relieve:

- **U-Net** con una ventana centrada de 7 horas del GFS (t−3 … t+3), relieve (altura, pendientes, crestas y valles, coordenadas) y hora del día, con pesos por mes para acercarse a la temporada del test. Promedio de 5 semillas.
- **Análogos:** kernel ridge con aproximación de Nyström sobre componentes principales del GFS, que reconstruye el campo fino a partir de situaciones parecidas del entrenamiento.
- **LightGBM por celda** con el GFS interpolado, variables físicas (vapor de agua, temperatura corregida por altura, viento contra la pendiente), climatología y relieve.
- **Mezcla** con pesos por variable elegidos en validación.

Validamos con un **corte temporal** (16–30 de junio de 2024), nunca con un split aleatorio, con la métrica oficial.

| | |
|---|---|
| Arquitectura | Ensamble U-Net (5 semillas) + análogos (kernel ridge) + LightGBM por celda |
| Parámetros / tamaño de los pesos | `models/modelo.pt`, 82 MB (pesos y estadísticas, sin estado del optimizador) |
| Score en el leaderboard público | **0.48542** (v3, modelo final) · 0.48417 (v5, experimento) |
| Score en tu validación local | 0.3766 (U-Net 0.3508 · análogos 0.3423 · LightGBM 0.2868) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | Pocos segundos en CPU; la primera carga de la app tarda ~30 s porque incluye la descarga del GFS |

## 2. ¿Para quién es y qué problema le resuelve?

Para los **guardaparques del Parque Nacional Huascarán (SERNANP)** y los **equipos de restauración de queñuales** (*Polylepis*). Cada semana deciden en qué quebrada patrullar primero, cuándo plantar y qué laderas proteger, pero hoy lo hacen con un pronóstico global de 27 km en el que una sola celda mezcla nevados, laderas y el valle. Con Willakuy ven, por quebrada y a 3 km, cuándo el aire seco y el viento convierten una quema de pastos en un incendio, qué noches habrá helada para los plantones y dónde la lluvia intensa cae sobre pendientes con queñual joven.

## 3. ¿Cuál es la propuesta de valor del producto?

**De un pronóstico global a una acción concreta por quebrada, en segundos:** a quién avisar, dónde patrullar, qué día plantar y qué laderas reforzar antes de la lluvia, con un mensaje listo para enviar por radio o WhatsApp. En la demo de julio de 2024, el GFS solo no marca ninguna hectárea de queñual en riesgo alto de incendio; con el modelo a 3 km, 10 de 12 quebradas aparecen en riesgo alto.

## 4. ¿Por qué tu producto es diferente a algo usual?

- No muestra el clima: **muestra decisiones**. Abre con una frase de qué hacer y cifras grandes (quebradas en riesgo, helada, humedad mínima, lluvia en laderas, días aptos para plantar).
- Está hecho para un ecosistema concreto: 12 quebradas del Huascarán, hábitat potencial del queñual entre 3 500 y 4 600 m y umbrales de incendio, helada y plantación pensados para *Polylepis*.
- El mapa es interactivo: al tocar una quebrada se acerca y muestra su imagen satelital, sus datos y la acción.
- Se integra con lo que el parque ya usa: exporta capas **GeoJSON para QGIS** y el aviso sale en texto plano para radio o WhatsApp.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. Descarga el pronóstico **GFS** de Open-Meteo para la grilla de la competencia (caché de 3 horas).
2. Lo pasa por **el mismo ensamble y los mismos pesos** de la submission (`models/modelo.pt`) y obtiene RH, T, U y V a 3 km, hora a hora, hasta 4 días.
3. Con esa salida calcula, por celda y por quebrada: índice de incendio de **Fosberg** (temperatura, humedad y viento), **helada** (temperatura mínima), **días aptos para plantar** (sin helada, humedad y viento moderados) y, cruzando con la pendiente del relieve, el riesgo de **lluvia en laderas**.
4. Ordena las quebradas por prioridad, genera la ficha y el aviso, y compara con lo que diría el GFS sin el modelo.

Complementos externos, que **no predice nuestro modelo**: la lluvia (GFS de Open-Meteo), los focos de calor activos (NASA FIRMS) y las imágenes satelitales (Esri World Imagery).

## 6. Limitaciones y próximos pasos

**Del modelo**
- El **viento** es la variable más difícil (score U 0.28 y V 0.20, frente a 0.50 de RH y T). Próximo paso: rasgos de exposición y orientación del relieve y una pérdida vectorial.
- Entrenamos con febrero–junio y el test es julio–agosto. Probamos una climatología reciente y pesos por mes; queda probar una climatología por mes y una validación progresiva (walk-forward) en varios bloques, porque hoy casi todas las decisiones se toman con la segunda mitad de junio.
- Faltan horas en la data: el 97,3 % de las ventanas de 7 horas del entrenamiento y el 98,5 % de las del test están completas; en el resto, la hora faltante se rellena con la hora central, igual en entrenamiento y en test.
- La U-Net se satura después de la época 18; guardar el mejor punto de validación evitaría entrenar de más.
- El experimento v5 (prior de bajo rango inspirado en GRASP, KDD 2026) mejoró la validación de 0.3766 a 0.3799 pero no el leaderboard (0.48417), así que no entra en el modelo final.

**Del producto**
- Los umbrales son orientativos: hay que calibrarlos con el SERNANP y con incendios y heladas registrados.
- El hábitat se estima por altitud y la pendiente sale del relieve a 3 km, que subestima las laderas locales; con un DEM de 30 m y un mapa de cobertura de *Polylepis* en QGIS se afinaría la alerta de laderas.
- Siguientes pasos: boletín semanal automático por WhatsApp o correo, más quebradas y otras áreas protegidas de los Andes.
