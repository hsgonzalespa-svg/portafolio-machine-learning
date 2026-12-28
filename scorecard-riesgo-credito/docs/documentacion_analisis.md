# Documentación del análisis: scorecard de riesgo de crédito

## Objetivo

Construir un puntaje de originación que ordene a los solicitantes por riesgo de caer en mora grave (90 días o más en 2 años), que el área de riesgos pueda explicar tramo por tramo, y convertirlo en una política de aprobación con su monitoreo.

## Datos y limpieza

| Problema | Qué hice | Por qué |
| --- | --- | --- |
| Códigos 96 y 98 en los conteos de atraso (269 filas, 54% de mora) | Tramo propio "Código 96/98" | No son conteos reales; mezclarlos con "más de 1 atraso" distorsiona el WoE |
| Cuando falta el ingreso (20%), DebtRatio guarda un monto de deuda | Tramo "Sin ingreso declarado" en deuda sobre ingreso | Mezclar montos con ratios crea tramos sin sentido |
| Ingreso y dependientes con nulos | Tramo "Sin dato" | El nulo trae información: quien no declara ingreso tiene 5.5% de mora, menos que el promedio |
| Una fila con edad 0 | Se elimina | Dato imposible |
| 609 filas idénticas | Se quedan | Sin ID de cliente no se sabe si son la misma persona; son el 0.4% |

Partición estratificada 70/30 con semilla 42. Todo (tramos, WoE, selección, modelo) se aprende con el 70%; el 30% solo se usa para evaluar.

## Binning monótono

Algoritmo propio (`binning_monotono` en `src/scorecard.py`):

1. Valores especiales y nulos a tramos aparte.
2. Hasta 20 tramos iniciales por cuantiles (o un tramo por valor si hay pocos valores, como en los conteos).
3. El sentido esperado sale de la correlación de Spearman con la mora.
4. Se unen tramos vecinos, de a dos, mientras haya una inversión de la tendencia, un tramo con menos de 3% de los clientes o más de 6 tramos. Primero se corrige la inversión más grande; después los tramos chicos; al final se unen los tramos más parecidos.
5. WoE = ln(% buenos / % malos), con un suavizado de 0.5 para que un tramo sin malos no dé infinito. IV = Σ (% buenos − % malos) × WoE.

## Selección de variables

- IV menor a 0.02: fuera (ninguna variable cayó aquí).
- Correlación de WoE mayor a 0.6 con una variable de más IV: fuera (ninguna).
- En la logística, se saca de a una la variable con coeficiente de signo contrario (todas deben ser negativas con esta definición de WoE) o con valor p de Wald mayor a 0.05:
  - Líneas y créditos abiertos: signo contrario (+0.078). Sola dice "pocas líneas, más riesgo", pero junto a edad y uso de líneas ese efecto ya está explicado.
  - Ingreso mensual: valor p 0.57 una vez que está deuda sobre ingreso.

## Escala del puntaje

- Factor = PDO / ln(2) = 20 / 0.693 = 28.85
- Offset = 600 − 28.85 × ln(50) = 487.1
- Puntos de un tramo = −(coeficiente × WoE + intercepto / n) × factor + offset / n, redondeado
- Rango: 395 a 625 puntos. La probabilidad de ser malo se recupera como 1 / (1 + e^((puntaje − offset) / factor)).

## Validación

| Métrica | Entrenamiento | Prueba |
| --- | --- | --- |
| AUC | 0.855 | 0.854 |
| Gini | 0.709 | 0.708 (IC 95% bootstrap 0.70 a 0.72) |
| KS | 0.552 | 0.554 |

Comparación: HistGradientBoosting (300 iteraciones, tasa 0.05) sobre las variables originales llega a Gini 0.730 en prueba. La diferencia de 2 puntos es el costo de la interpretabilidad.

Calibración por decil de puntaje: la mora observada sigue a la esperada en todos los deciles (tabla `tablas/bandas_puntaje.csv`).

## Puntos de corte

- Supuesto: un buen cliente deja 1 unidad de margen y uno malo cuesta 8. Aprobar conviene si la probabilidad de ser malo es menor a 1/9.
- Corte que maximiza la ganancia en prueba: 545 (aprobación 88%, mora de aprobados 3.2%).
- Sensibilidad: pérdida 5 → corte 540; pérdida 12 → corte 565.
- Por segmento: recalibré la mora contra el puntaje dentro de cada segmento (logística de una variable) y busqué el puntaje donde llega a 1/9. La mayor diferencia con el corte general es de 3 puntos (sin ingreso declarado), así que un corte único es justo.

## Monitoreo

PSI = Σ (% actual − % esperado) × ln(% actual / % esperado), con deciles del puntaje de desarrollo; para cada variable, con los mismos tramos del scorecard. Umbrales: menos de 0.10 estable, 0.10 a 0.25 vigilar, más de 0.25 alerta.

| Población | PSI del puntaje | Variable que más se movió |
| --- | --- | --- |
| Prueba (30%) | 0.0005 | Deuda sobre ingreso (0.0004) |
| Solicitudes nuevas (cs-test, 101,503) | 0.0001 | Deuda sobre ingreso (0.0002) |
| Escenario de captación (simulado) | 0.134 · vigilar | Edad (0.250 · alerta) |

El escenario remuestrea clientes reales de prueba con el triple de peso para menores de 35 y el doble para quienes usan más del 70% de sus líneas. Ahí el puntaje sigue ordenando (Gini 0.70) y calibrado (mora real 10.3% vs 10.0% esperada), pero con el mismo corte la aprobación cae a 76% y la mora de aprobados sube a 4.0%.

## Implementación

`a_sql` genera una consulta con un `CASE` por variable (`sql/puntaje.sql`). `entrenar.py` la corre en SQLite con 5,000 solicitudes de prueba y comprueba que el puntaje coincide exactamente con Python.

## Limitaciones y próximos pasos

- Sin fecha de solicitud: no hay validación fuera de tiempo; con datos reales, separaría por cosechas.
- Sin rechazados: no hay reject inference (por ejemplo, parceling o aumentación).
- Sin montos: la ganancia por cliente es un supuesto; con montos y pérdida dada el incumplimiento se puede pasar a pérdida esperada (PD × LGD × EAD).
- El escenario de monitoreo es simulado para mostrar la respuesta del PSI.
