# Pronóstico Probabilístico de Aportes Hídricos al SIN (2027) y Efecto ENOS

Pipeline reproducible en Python y tablero interactivo en Streamlit para analizar la sensibilidad de los **aportes hídricos al Sistema Interconectado Nacional (SIN) de Colombia** frente a **El Niño (ENOS)** y generar pronósticos probabilísticos (`P10`, `P50`, `P90`) por cuenca/río para **2027** utilizando exclusivamente fuentes públicas.

> **Aviso de alcance:** Este proyecto es un ejercicio técnico de planeación energética y ciencia de datos con fines analíticos y de portafolio. Las trayectorias futuras del índice ONI corresponden a escenarios de sensibilidad climática y no constituyen despacho oficial ni pronóstico operativo vinculante.

---

## 1. Motivación y enfoque de planeación energética

En el sistema eléctrico colombiano, la disponibilidad de recursos hídricos condiciona el balance hidrotérmico, los niveles de embalses y la exposición a escenarios de estrechez operativa. Modelar los aportes hídricos solo como un agregado nacional puntual (`GWh/día`) suele ocultar dinámicas relevantes para la planeación:

1. **Heterogeneidad por río/cuenca:** El acoplamiento entre anomalías oceánicas/atmosféricas y escorrentía varía entre cuencas y regímenes hidrológicos. Modelar por río/cuenca (`Values_Code` / `basin_id`) permite preservar rezagos propios antes de agregar resultados.
2. **Enfoque probabilístico (`P10`, `P50`, `P90`):** Para evaluar riesgo hidroclimatológico, la mediana (`P50`) es insuficiente por sí sola. Las colas bajas (`P10`) informan escenarios secos adversos, mientras que `P10–P90` comunica la dispersión de la trayectoria proyectada.
3. **Memoria hidrológica y rezagos ENOS:** Los efectos de El Niño sobre suelos, humedad antecedente y caudales presentan desfases temporales y persistencia tras el debilitamiento del forzamiento oceánico.

---

## 2. Fuentes de datos públicas

* **XM (`pydataxm`):** Series históricas diarias de aportes hídricos por río expresadas en energía (`GWh/día`). Las consultas se ejecutan en ventanas acotadas por lotes y se almacenan localmente en caché (`Parquet`) para evitar reconsultas innecesarias y respetar los límites de la API.
* **NOAA / Climate Prediction Center (CPC):** Serie histórica mensual del **Oceanic Niño Index (ONI, °C)** y referencias climáticas para construir trayectorias de escenarios exógenos hacia 2027.
* **IDEAM:** Contexto hidrometeorológico y seguimiento nacional de la evolución de ENOS en Colombia.

---

## 3. Arquitectura del proyecto

```text
aportes-hidricos-sin-2027/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── app.py                        # Tablero interactivo en Streamlit
├── main.py                       # Orquestador CLI (descarga, features, backtest, pronóstico)
├── data/
│   ├── external/
│   │   ├── oni_history.csv       # Serie histórica mensual de ONI (month_start, oni)
│   │   └── oni_scenarios_2027.csv# Escenarios mensuales de ONI para 2027
│   ├── raw_xm/                   # Caché local en Parquet (ignorado en Git)
│   └── processed/                # Salidas de backtest y pronóstico 2027 (ignorado en Git)
├── src/
│   ├── __init__.py
│   ├── download_xm.py            # Descarga por lotes con reintentos y caché Parquet
│   ├── features.py               # Agregación mensual, rezagos sin fuga temporal y ajuste GAM
│   ├── backtest.py               # Validación temporal rolling origin y métricas cuantílicas
│   └── forecast_2027.py          # Simulación recursiva por bootstrap para 2027
└── tests/
    └── test_features.py          # Pruebas unitarias de integridad temporal (sin data leakage)
```

### Flujo de módulos

* **`src/download_xm.py` (`XMBatchDownloader`):** Divide rangos de fechas en bloques diarios cortos (p. ej., 28 días), aplica pausas y reintentos ante fallos transitorios de red/API, y guarda cada lote en formato `Parquet`.
* **`src/features.py` (`build_monthly_features`, `fit_basin_gam`):** Agrega los aportes diarios a promedio mensual (`aporte_gwh_dia`) por río/cuenca para evitar distorsiones por número de días del mes. Construye armónicos estacionales (`sin_1`, `cos_1`), rezagos de aportes (`lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12`), media móvil rezagada (`aporte_roll_3m`), rezagos y variación de `ONI` (`oni_lag_1`..`lag_12`, `oni_diff_1m`), e interacciones estacional-ENOS (`oni_x_sin1`). Ajusta un **Modelo Aditivo Generalizado (GAM)** (`pygam`) con términos suaves (`s`) e interacción tensorial (`te`) como alternativa interpretable frente a modelos basados en árboles.
* **`src/backtest.py` (`rolling_backtest_basin`):** Ejecuta validación temporal hacia adelante (*rolling origin*) en ventanas de horizonte fijo sin división aleatoria, generando réplicas *bootstrap* de residuales para evaluar error puntual y calibración de intervalos.
* **`src/forecast_2027.py` (`forecast_2027_basin`):** Proyecta recursivamente los 12 meses de 2027 (`2027-01` a `2027-12`) condicionado a cada escenario de `ONI` y calcula `p10_gwh_dia`, `p50_gwh_dia` y `p90_gwh_dia`.
* **`main.py`:** Punto de entrada por línea de comandos para ejecutar el pipeline de principio a fin y exportar resultados por escenario y agregado nacional aproximado.

---

## 4. Validación temporal (*backtest*) y métricas

Para evitar *data leakage* en series temporales hidrológicas y climáticas, el modelo se evalúa mediante **validación temporal *rolling***:

* Se entrena exclusivamente con datos hasta un punto de corte histórico y se evalúa en el bloque temporal posterior (`horizon_months = 12` en la configuración base).
* En cada paso recursivo, las predicciones rezagadas de aportes se actualizan con la trayectoria simulada (y los residuales muestreados por *bootstrap* se acotan a valores no negativos).

### Métricas reportadas

* **MAE y RMSE (`P50`):** Error absoluto medio y raíz del error cuadrático medio de la mediana pronosticada frente al valor observado (`GWh/día`).
* **Cobertura empírica `P10–P90` (%):** Porcentaje de observaciones reales que caen dentro del intervalo intercuantílico pronosticado (referencia teórica del 80% si los intervalos están bien calibrados).
* **Pinball loss (`q = 0.10` y `q = 0.90`):** Pérdida cuantílica para evaluar la calidad de las colas inferior y superior.

---

## 5. Escenarios climáticos de ONI para 2027

El pronóstico de 2027 se condiciona a trayectorias mensuales exógenas de `ONI` (°C) definidas en `data/external/oni_scenarios_2027.csv`:

* **`el_nino_persistente`:** Escenario de mayor persistencia de anomalías cálidas en el Pacífico ecuatorial durante 2027, útil para evaluar estrés hídrico prolongado.
* **`transicion_base`:** Escenario base de evolución gradual desde condiciones cálidas hacia neutralidad a lo largo del año.
* **`transicion_rapida`:** Escenario de disipación más acelerada del calentamiento y retorno temprano a rangos neutrales/ligeramente negativos.

Puedes editar o añadir escenarios en `data/external/oni_scenarios_2027.csv` manteniendo las columnas `month_start,scenario,oni`.

---

## 6. App interactiva en Streamlit (`app.py`)

La aplicación `app.py` lee los artefactos generados en `data/processed/` y `data/external/oni_scenarios_2027.csv` para ofrecer:

* Filtros por **río/cuenca**, **escenario ONI** y **cuantil comparativo** (`P10`, `P50`, `P90`).
* Tarjetas de resumen (`KPIs`) con promedio anual `P50`, mínimo mensual `P10` y máximo mensual `P90`.
* Gráfica de banda cuantílica (`P10`, `P50`, `P90`) para el río y escenario seleccionados.
* Gráfica comparativa multi-escenario en una misma serie temporal para analizar sensibilidad a El Niño.
* Visualización de las trayectorias exógenas de `ONI` por escenario.
* Tabla mensual y **descarga directa en CSV** del pronóstico filtrado.
* Resumen de métricas históricas del *backtest* (`MAE`, `RMSE` y cobertura `P10–P90`).

---

## 7. Limitaciones y líneas de mejora

* **Equivalentes energéticos frente a caudales físicos:** Los aportes reportados por XM están en unidades energéticas (`GWh/día`), sujetas a equivalentes energéticos y actualizaciones metodológicas del sector; complementar con series hidrometeorológicas de IDEAM (precipitación/caudal) enriquece la interpretación física.
* **Incertidumbre exógena de ONI:** En pronósticos de hasta 12 meses, la incertidumbre del índice climático futuro se trata mediante escenarios discretos de `ONI`, no como una distribución conjunta propagada desde ensambles climáticos globales.
* **Propagación recursiva de errores:** En horizontes de varios meses, el pronóstico recursivo acumula error y la muestra de residuales históricos asume homocedasticidad aproximada; incorporar varianza dependiente del régimen o contrastar frente a un *benchmark* cuantílico (p. ej., Gradient Boosting cuantílico) son mejoras naturales.
* **Agregación nacional:** Sumar cuantiles por cuenca (`p10`, `p50`, `p90`) ofrece una aproximación rápida del agregado, pero no equivale exactamente a la convolución completa de distribuciones conjuntas entre cuencas correlacionadas.

---

## 8. Instalación y ejecución

### Requisitos e instalación

```bash
git clone <URL_DE_TU_REPOSITORIO>
cd aportes-hidricos-sin-2027
python -m venv .venv
source .venv/bin/activate  # En Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Ejecutar pruebas unitarias

```bash
pytest
```

### Ejecutar el pipeline completo (`main.py`)

```bash
python main.py \
  --metric-id <METRIC_ID_APORTES_RIO_XM> \
  --entity Rio \
  --start-date 2015-01-01 \
  --end-date 2026-11-30 \
  --oni-history-csv data/external/oni_history.csv \
  --oni-2027-csv data/external/oni_scenarios_2027.csv \
  --output-dir data/processed \
  --n-boot 250
```

### Lanzar la app en Streamlit

```bash
streamlit run app.py
```

---

## 9. Licencia

Este proyecto se distribuye bajo la licencia indicada en el archivo `LICENSE`.