# Informe de validación independiente

**Modelo:** scorecard de admisión para préstamos de consumo a 36 meses (versión 1.0)
**Uso declarado:** aprobar o rechazar solicitudes y asignar una PD de originación
**Fecha del informe:** 29 de diciembre de 2026
**Tipo de validación:** validación del desarrollo con réplica completa, prueba de la implementación y prueba de uso

> Proyecto de portafolio con datos públicos de Lending Club. El equipo desarrollador y el modelo son un caso construido para el ejercicio; los datos, las pruebas y los hallazgos son reales.

## 1. Opinión global

**Apto para ordenar solicitudes, con observaciones. No apto, por ahora, para usar su PD como estimación de pérdida.**

| Área | Resultado | Semáforo |
| --- | --- | --- |
| Datos | La base no trae créditos vigentes, y la variable hipotecas falta por completo en las cosechas antiguas | Rojo |
| Metodología | Construcción correcta y signos coherentes; depende del grado de Lending Club y tiene una variable no significativa | Ámbar |
| Réplica e implementación | Réplica exacta desde los datos fuente; el motor en SQL reproduce el 100% de los puntajes | Verde |
| Discriminación | Gini estable fuera de tiempo (0.32 en 2013 y 0.35 en 2014, frente a 0.33 en la prueba de desarrollo) | Verde |
| Calibración | Conservadora en 2013 y subestima el default en 2014 en los 8 rangos | Rojo |
| Estabilidad | PSI del puntaje de 0.03; una variable muy inestable (hipotecas) | Ámbar |
| Uso | Correcto para admisión; no corresponde usarlo para provisiones sin adaptarlo | Ámbar |

Criterios del semáforo, fijados antes de ver los resultados: PSI y CSI verde menor a 0.10 y rojo desde 0.25; caída relativa de Gini verde menor a 10% y rojo desde 20%; diferencia de Gini en la réplica aceptable hasta 0.005; calibración roja si la prueba binomial rechaza en más de la mitad de los rangos.

## 2. Datos

- **Reconciliación:** de 396,030 créditos de la fuente, 301,558 son individuales a 36 meses. Con el periodo declarado (2010 a 2012) se reconstruyen exactamente los 53,137 créditos entregados, con los mismos identificadores.
- **Definición de default:** crédito castigado (*Charged Off*). La fuente solo trae créditos **terminados**: 318,357 pagados y 77,673 castigados, ningún vigente. En las cosechas de 2015 y 2016 la tasa de default cae por esa razón, y en 2014 puede estar inflada.
- **Variable hipotecas:** falta en el 100% de los créditos de 2010 y 2011 y en el 14% de 2012, es decir, en el 43% del entrenamiento. Desde 2013 nunca falta. Su tramo "Sin dato" mide en qué año se desembolsó el crédito, no el riesgo del cliente.

## 3. Metodología

- Tramos con WoE monótono en las 5 variables numéricas y signos coherentes en las 8 variables: más riesgo, menos puntaje.
- Correlación máxima entre variables transformadas de 0.49 (grado y uso de línea revolvente): no hay colinealidad grave.
- **Vivienda no es significativa** (z = −0.32, p = 0.75) y aporta poco (IV 0.020).
- **Dependencia del grado de Lending Club:** es la variable con más poder (IV 0.17). Sin ella, el Gini de 2013 baja de 0.32 a 0.24. El modelo hereda el riesgo de una calificación externa que el banco no controla.
- **Retador:** un gradient boosting con las mismas variables logra Gini 0.33 en la prueba y 0.31 en 2013. El scorecard no deja poder de discriminación relevante sin usar.

## 4. Réplica e implementación

- La réplica no reutiliza el código del desarrollador: reconstruye la base y las variables en SQL (DuckDB) desde el archivo original y aplica la especificación entregada.
- **Puntajes:** 100% idénticos en los 53,137 créditos, con diferencia máxima de 0.00 puntos.
- **Re-estimación independiente** (máxima verosimilitud propia, con los mismos tramos): WoE iguales (diferencia máxima de 0.0000005) y coeficientes con diferencia máxima de 0.038, en la variable no significativa.
- **Gini y KS replicados:** iguales a los reportados (Gini 0.301 en entrenamiento y 0.327 en prueba; KS 0.216 y 0.244).
- El motor de cálculo queda en `tablas/puntaje.sql`, listo para comparar con el sistema que lo ejecute.

## 5. Desempeño

### Discriminación

| Muestra | Créditos | Gini (IC 95%) | KS | Caída frente al desarrollo |
| --- | --- | --- | --- | --- |
| Prueba (desarrollo) | 15,942 | 0.327 (0.301 a 0.354) | 0.244 | — |
| Fuera de tiempo 2013 | 80,366 | 0.316 (0.305 a 0.326) | 0.230 | 3% |
| Fuera de tiempo 2014 | 75,942 | 0.354 (0.344 a 0.364) | 0.259 | Sube 8% |

### Calibración (backtesting por rango de puntaje)

| Muestra | PD media | Default observado | Rangos que subestiman | Hosmer-Lemeshow |
| --- | --- | --- | --- | --- |
| Prueba (desarrollo) | 12.4% | 12.4% | 0 de 8 | p = 0.45 |
| Fuera de tiempo 2013 | 13.5% | 12.2% | 0 de 8 (los 8 sobrestiman) | p < 0.001 |
| Fuera de tiempo 2014 | 13.6% | 18.9% | 8 de 8 | p < 0.001 |

Prueba binomial de una cola por rango (α = 5%) e intervalo de Jeffreys para la tasa observada.

**Por segmento (2013):** se subestiman mejoras del hogar (PD 9.6%, observado 11.1%), compras grandes (8.1% frente a 10.8%) y el grado D (19.8% frente a 20.6%).

### Estabilidad

- PSI del puntaje: 0.031 en 2013 y 0.033 en 2014 (verde).
- CSI: hipotecas 3.9 (rojo, por el tramo "Sin dato" que deja de existir), propósito 0.11 (ámbar), el resto debajo de 0.10.

## 6. Uso

- Para **admisión** el modelo ordena bien y su puntaje es estable.
- La **PD no debe usarse** para precio, límites ni provisiones hasta recalibrarla (hallazgo R-01).
- Para **provisiones bajo IFRS 9** no basta: es una PD de originación sobre toda la vida del crédito, sin versión a 12 meses, sin información prospectiva y sin medir el aumento significativo de riesgo. Ver [marco normativo](marco_normativo.md).

## 7. Recomendaciones

| Id | Criticidad | Hallazgo | Recomendación | Responsable | Plazo |
| --- | --- | --- | --- | --- | --- |
| R-01 | Alta | En 2014 la PD media fue 13.6% y el default 18.9%; los 8 rangos subestiman | Recalibrar la PD con cosechas recientes y confirmar con la cartera completa si el alza es real | Científico de datos dueño del modelo | 30 días |
| R-02 | Alta | La base solo trae créditos terminados | Pedir la cartera completa con vigentes y medir default con una ventana fija | Product owner y equipo de datos | 30 días |
| R-03 | Alta | Hipotecas falta en el 43% del entrenamiento y su tramo "Sin dato" mide la cosecha | Reestimar sin ese tramo o retirar la variable | Científico de datos dueño del modelo | 60 días |
| R-04 | Media | El modelo depende del grado de Lending Club | Documentar la dependencia y vigilar la distribución del grado | Product owner del modelo | 60 días |
| R-05 | Baja | Vivienda no es significativa | Evaluar retirarla en la próxima versión | Científico de datos dueño del modelo | 90 días |
| R-06 | Media | Cambió la mezcla por propósito y dos propósitos se subestiman | Sumar al seguimiento la calibración por propósito y grado, con umbrales | Equipo de seguimiento | 90 días |

Cada recomendación queda en `tablas/registro_recomendaciones.csv` con su responsable, plazo, estado y la tabla que sirve de evidencia, para hacerle seguimiento hasta cerrarla.

## 8. Limitaciones de esta validación

- Sin créditos vigentes no se puede separar el deterioro real de 2014 del efecto de la base.
- Los datos de Lending Club no tienen el historial de pagos, así que el default es "castigado al final", no una ventana fija de 12 meses.
- El rol del equipo desarrollador es un caso construido para el ejercicio.
