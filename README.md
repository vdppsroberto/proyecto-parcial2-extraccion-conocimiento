# Proyecto Parcial 2 · Extracción de Conocimiento en Bases de Datos

Universidad Tecnológica de Querétaro · Ingeniería en Desarrollo y Gestión de Software · IDGS 17

Alumno: Roberto Emmanuel Martínez Reséndiz (2022371164)
Docente: M.C.C. Emmanuel Martínez Hernández

Proyecto con tres bases de datos SQLite. En cada una se hacen tres fases, ETL con ruido, caracterización de variables y entrenamiento de tres modelos (Regresión Logística, XGBoost y Red Neuronal con backpropagation), y se contestan sus preguntas analíticas. El reporte completo está en [`reporte/Proyecto_Parcial_2.pdf`](reporte/Proyecto_Parcial_2.pdf).

## Bases de datos

| Base | Tablas | Objetivo | Script |
|---|---|---|---|
| `fintech_fraud.db` | clientes, comercios, transacciones | Detectar fraude en transacciones con tarjeta (`is_fraud`) | `fraude.py` |
| `ecommerce_churn_ltv.db` | usuarios, sesiones_web, ordenes_compra | Predecir el riesgo de abandono 0, 1 o 2 (`riesgo_abandono`) | `abandono.py` |
| `smart_grid_energy.db` | subestaciones, telemetria_clima, lecturas_medidores | Clasificar el estado de carga nominal, elevada o sobrecarga crítica | `red_electrica.py` |

Las bases pesan entre 200 y 410 MB, por eso no están en el repositorio. Para correr el proyecto hay que copiarlas a la carpeta `datos/`.

## Estructura

```
.
├── comun.py              funciones de limpieza, ruido, red neuronal por épocas y gráficas
├── fraude.py             base 1, preguntas A1, A2 y A3
├── abandono.py           base 2, preguntas B1, B2 y B3
├── red_electrica.py      base 3, preguntas C1, C2 y C3
├── datos/                aquí van las tres .db (no se suben)
├── graficas/             las 23 gráficas que generan los scripts
├── resultados/           un JSON por base con todos los números
├── reporte/              el PDF entregado
└── requirements.txt
```

## Cómo correrlo

Se probó con Python 3.14 en macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python fraude.py
python abandono.py
python red_electrica.py
```

En macOS XGBoost necesita OpenMP, si marca error al importarlo hay que instalarlo con `brew install libomp`.

Cada script tarda entre 1 y 2 minutos, imprime en la terminal los resultados de cada fase y guarda sus gráficas en `graficas/` y sus números en `resultados/`.

## Fase 1. ETL

Las tres bases traen errores a propósito y todos se tratan igual en `comun.py`:

- Registros duplicados, se quitan por su id.
- Valores falsos `-999`, `999999.9` y `-50`, se cambian por vacíos.
- Valores fuera de rango, por ejemplo voltajes fuera de 150 a 300 V o scores fuera de 300 a 850, se cambian por vacíos.
- Textos con espacios y minúsculas, por ejemplo `"  masivo "`, se dejan en un solo formato (`Masivo`).
- Los vacíos numéricos se llenan con la mediana de su grupo (segmento, categoría, subestación o zona).

Después se unen las tablas de cada base y se crean variables nuevas, como la hora y la madrugada en fraude, o la tasa de rebote, la duración promedio de sesión, los días de envío y la tasa de devoluciones por usuario en abandono.

**Ruido.** A las variables numéricas de entrenamiento se les suma ruido gaussiano N(0, σ²) con σ igual al 5 % de la desviación estándar de cada variable (`agregar_ruido` en `comun.py`). La validación y la prueba no llevan ruido.

## Fase 2. Caracterización de variables

Cada script imprime las medias por clase y genera gráficas de cómo cambia la variable objetivo según cada variable. En la red eléctrica la base no trae etiqueta, así que el estado de carga se arma con el consumo: nominal hasta el percentil 70 (146.3 kWh), elevada hasta el percentil 95 (199.9 kWh) y sobrecarga crítica arriba. El consumo no se usa como entrada.

## Fase 3. Entrenamiento, épocas y resultados

Muestra estratificada de cada base, 70 % entrenamiento, 15 % validación y 15 % prueba.

| Modelo | Configuración |
|---|---|
| Regresión Logística | `max_iter=300` |
| XGBoost | `n_estimators=1000`, `learning_rate=0.05`, `max_depth=6` |
| Red Neuronal | capas de 64 y 32 neuronas, backpropagation con `partial_fit` época por época, 100 épocas en fraude, 80 en abandono y 150 en red eléctrica. Se guarda `train_loss` y `val_loss` en cada época y se conservan los pesos de la mejor época |

| Base | Regresión Logística | XGBoost | Red Neuronal |
|---|---|---|---|
| Fraude (PR-AUC) | 0.212 | 0.204 | 0.207 |
| Abandono (Macro F1) | 0.852 | 0.868 | 0.868 |
| Red eléctrica (Macro F1) | 0.688 | 0.737 | 0.743 |

## Respuestas a las preguntas

**A1.** Ningún umbral logra 80 % de fraude capturado con menos de 1.5 % de legítimos bloqueados. Para llegar a 80 % de recall el umbral baja a 0.035 y se bloquea cerca del 55 % de legítimos. Con menos de 1.5 % de falsos positivos (umbral de 0.25 a 0.27) solo se captura entre 14 y 15 % del fraude. Los umbrales 0.65 y 0.82 capturan menos del 2 %.

**A2.** El PR-AUC no mejora al pasar de la Regresión Logística (0.212) a XGBoost (0.204) y la Red Neuronal (0.207). El riesgo crece de forma multiplicativa con monto alto (4.2 % a 10.2 %) y madrugada (hasta 21.4 % juntos), algo que la logística ya capta. La categoría MCC no cambia la tasa de fraude.

**A3.** La `val_loss` de la Red Neuronal es mínima en la época 6 y desde la época 7 sube mientras la `train_loss` sigue bajando, ahí empieza a aprenderse el ruido de etiquetas.

**B1.** Entre riesgo medio y alto, de las variables pedidas la que más separa es `dias_envio` (AUC 0.726), luego `duracion_promedio_sesion` (0.694), `tasa_rebote` (0.657) y `tasa_devoluciones` (0.564).

**B2.** Los primeros 5 componentes principales explican el 44.0 % de la varianza. Con solo esos 5, el Macro F1 de la Regresión Logística baja de 0.852 a 0.810 y el de XGBoost de 0.868 a 0.837.

**B3.** De los tres canales pedidos, `Paid_Search` tiene la mayor tasa de falsos negativos en abandono alto (15.4 %), frente a `Organico` (14.2 %) y `Social_Ads` (12.7 %).

**C1.** Con más de 30 °C en zonas industriales la Red Neuronal (150 épocas) detecta el 54.1 % de las sobrecargas críticas con 76.4 % de precisión, contra 48.8 % de recall en todas las lecturas.

**C2.** El componente que mejor separa carga nominal de elevada es PC4, con cargas de 0.68 en corriente, 0.52 en temperatura, 0.48 en factor de potencia y 0.19 en voltaje.

**C3.** Las 61 subestaciones de antes de 2005 tienen 4.83 % de eventos críticos y 14.46 % de error del modelo, y las 139 modernas 5.08 % y 14.08 %. No hay diferencia importante.
