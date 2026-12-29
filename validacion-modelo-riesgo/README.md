# Validación independiente de un modelo de riesgo de crédito

**Resultado:** repliqué desde los datos fuente un scorecard de admisión para préstamos a 36 meses y obtuve el **100% de los puntajes idénticos** y el mismo Gini que reportó el equipo desarrollador (0.327 en prueba). Fuera de tiempo, el modelo **sigue ordenando bien** (Gini 0.32 en 2013 y 0.35 en 2014), pero **su PD se queda corta**: en 2014 espera 13.6% de default y se observa 18.9%, con los 8 rangos de puntaje subestimados. La opinión es **apto para admisión con observaciones** y 6 recomendaciones, 3 de criticidad alta.

![Backtesting por rango de puntaje](reports/figuras/backtesting_rangos.png)

## Para quién es este proyecto

Un equipo de **validación de modelos** o de **riesgo de modelo** que tiene que dar una opinión independiente sobre un modelo antes de aprobar su uso, y dejar las observaciones registradas para su seguimiento.

- [Informe de validación](docs/informe_validacion.md): opinión, resultados por área y recomendaciones
- [Marco normativo](docs/marco_normativo.md): qué responde cada prueba de la norma SBS de riesgo de modelo, de SR 11-7 (hoy SR 26-2) y de IFRS 9
- [Notebook completo](notebooks/validacion_modelo.ipynb) ([versión HTML para leer en el navegador](reports/validacion_modelo.html))

## Datos

Base pública de **Lending Club** con 396,030 préstamos personales de Estados Unidos (2007 a 2016). Uso los 301,558 individuales a 36 meses. El default es un crédito castigado. La base solo trae créditos ya terminados, lo que es en sí uno de los hallazgos. Los datos no se suben al repositorio: corre `src/descargar_datos.py`.

## Cómo está armado

Para que la validación sea independiente, el proyecto separa dos roles:

1. **Equipo desarrollador** (`src/desarrollo/`, rol simulado): construye el scorecard con créditos de 2010 a 2012 (tramos, WoE, regresión logística y escala de puntaje) y entrega un paquete con la especificación, la muestra puntuada y sus métricas.
2. **Validación** (`src/validacion/`): con otro código y otra herramienta, revisa todo desde el archivo original.

## Qué hice como validadora

1. **Datos:** reconstruí la muestra de desarrollo desde la fuente (mismos 53,137 créditos), revisé la definición de default, los faltantes por año y la cobertura de las cosechas.
2. **Réplica completa:** rearmé las variables en SQL (DuckDB), apliqué la especificación y comparé crédito por crédito. Además, re-estimé los WoE y los coeficientes con una regresión logística programada desde cero.
3. **Metodología:** monotonía de los tramos, signos, significancia, correlaciones, un **retador** de gradient boosting y el mismo modelo **sin la calificación externa**.
4. **Discriminación fuera de tiempo:** Gini y KS con intervalos bootstrap en 2013, 2014 y por trimestre.
5. **Backtesting:** tasa observada frente a PD esperada por rango de puntaje y por segmento, con prueba binomial, intervalo de Jeffreys y Hosmer-Lemeshow.
6. **Estabilidad:** PSI del puntaje y CSI de cada variable.
7. **Implementación:** el puntaje queda como SQL ejecutable y reproduce todos los puntajes.
8. **Informe y registro:** opinión por área y 6 recomendaciones con criticidad, responsable, plazo y evidencia.

## Resultados

| Prueba | Resultado |
| --- | --- |
| Réplica | 100% de puntajes idénticos en 53,137 créditos; Gini y KS iguales a lo reportado (diferencia 0.000); coeficientes re-estimados a menos de 0.04 |
| Discriminación | Gini 0.327 en prueba, 0.316 en 2013 y 0.354 en 2014 (verde) |
| Retador | Gradient boosting con Gini 0.31 en 2013: el scorecard no deja poder sin usar |
| Calibración 2013 | PD 13.5% frente a 12.2% observado: conservadora |
| Calibración 2014 | PD 13.6% frente a 18.9% observado: los 8 rangos subestiman (rojo) |
| Estabilidad | PSI del puntaje 0.03 (verde); la variable hipotecas tiene CSI 3.9 (rojo) |
| Dependencia externa | Sin el grado de Lending Club, el Gini de 2013 baja de 0.32 a 0.24 |

![Estabilidad de cada variable](reports/figuras/estabilidad_csi.png)

## Hallazgos que vale la pena destacar

- **Una variable que mide la fecha, no el riesgo:** hipotecas falta en todo 2010 y 2011 y nunca falta desde 2013. En el entrenamiento, su tramo "Sin dato" (43% de los casos) separa cosechas antiguas de nuevas.
- **La base no trae créditos vigentes:** por eso las cosechas de 2015 y 2016 parecen mejores, y el alza de 2014 puede ser real o un efecto de la base. Antes de recalibrar, hay que pedir la cartera completa.
- **Ordenar bien no es estimar bien:** el Gini se mantiene, pero la PD no sirve para precio ni provisiones sin recalibrar.

## Limitaciones

- El equipo desarrollador es un rol simulado; los datos y los resultados de la validación son reales.
- La base no tiene historial de pagos: el default es "castigado al final del crédito", no una ventana fija de 12 meses.
- Los créditos son de Estados Unidos; el marco normativo se usa como guía de qué revisar, no como evaluación de cumplimiento de una entidad.

## Cómo correrlo

```bash
pip install -r requirements.txt
python src/descargar_datos.py
python src/desarrollo/modelo_admision.py      # paquete del equipo desarrollador
python src/validacion/correr_validacion.py    # validación (unos 30 segundos)
pytest tests
```

## Estructura

```
validacion-modelo-riesgo/
├── src/
│   ├── desarrollo/modelo_admision.py   # rol del equipo desarrollador
│   ├── validacion/
│   │   ├── replica.py                  # base y puntaje en SQL, re-estimación propia
│   │   ├── pruebas.py                  # Gini, KS, backtesting, Hosmer-Lemeshow, PSI
│   │   └── correr_validacion.py        # corre todo y arma tablas, figuras y recomendaciones
│   └── descargar_datos.py
├── entrega_desarrollo/                 # especificación, muestra puntuada y métricas reportadas
├── docs/                               # informe de validación y marco normativo
├── tablas/                             # resultados, registro de recomendaciones y puntaje.sql
├── notebooks/ · reports/ · tests/
```

**Herramientas:** Python (pandas, NumPy, SciPy, scikit-learn, Matplotlib) · SQL con DuckDB · validación de modelos de riesgo de crédito
