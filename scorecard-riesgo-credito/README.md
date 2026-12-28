# Scorecard de riesgo de crédito: a quién aprobar y cómo vigilarlo

**Resultado:** un scorecard de originación de **8 variables**, explicable tramo por tramo, separa a buenos y malos pagadores con **Gini 0.71 y KS 0.55** en prueba (IC 95% del Gini: 0.70 a 0.72). Con un corte en **545 puntos** se aprueba el **88%** de las solicitudes y la mora de los aprobados baja de **6.7% a 3.2%**, evitando el 58% de los malos. Un gradient boosting sobre los mismos datos gana solo 2 puntos de Gini, así que el scorecard pierde poco y a cambio se puede explicar, auditar y correr en SQL. El monitoreo con **PSI** detecta un cambio en la población que llega antes de que se vea en la mora.

![Aprobación vs. mora según el corte](reports/figuras/aprobacion_vs_mora.png)

## Para quién es este proyecto

Un equipo de riesgos de crédito de un banco o financiera que necesita **decidir a qué solicitantes aprobar** con un modelo que el comité de riesgos y el regulador puedan entender, y **vigilar que siga funcionando** cuando cambia la población que llega.

- [Notebook completo](notebooks/scorecard_riesgo_credito.ipynb) ([versión HTML para leer en el navegador](reports/scorecard_riesgo_credito.html))
- [Documentación del análisis](docs/documentacion_analisis.md): decisiones de método, supuestos y limitaciones
- [Tabla de puntaje](tablas/tabla_puntaje.csv) y [scorecard en SQL](sql/puntaje.sql), listo para el motor de decisión

## Datos

**Give Me Some Credit** (Kaggle, 2011): 150,000 personas con su uso de líneas de crédito, atrasos previos, deuda sobre ingreso, ingreso, edad, créditos hipotecarios y dependientes. `malo` = tuvo un atraso de 90 días o más en los 2 años siguientes (6.7% de mora). Incluye además 101,503 solicitudes sin etiqueta que uso para el monitoreo. Los datos no se suben al repositorio: corre `src/descargar_datos.py`.

## Qué hice

1. **Calidad de datos:** los conteos de atraso traen códigos de relleno (96 y 98) con 54% de mora, y cuando falta el ingreso la columna de deuda sobre ingreso guarda un monto y no un ratio. Ambos van en tramos propios en vez de mezclarse con datos reales.
2. **Binning monótono** propio: tramos con tasa de malos siempre en el mismo sentido, al menos 3% de los clientes por tramo y como máximo 6 tramos; nulos y códigos aparte.
3. **WoE y valor de información (IV)** por variable, calculados solo con el 70% de entrenamiento.
4. **Selección de variables:** IV mínimo, correlación entre WoE y una regresión logística que saca, de a una, las variables con signo contrario o sin aporte (valor p).
5. **Tabla de puntaje** con la escala clásica: 600 puntos = 50 buenos por cada malo y 20 puntos duplican los odds.
6. **Validación** en un 30% de prueba intacto: Gini, KS, IC bootstrap, calibración por decil y comparación con gradient boosting.
7. **Puntos de corte** con un supuesto de ganancia y pérdida, su sensibilidad y una revisión de si cada segmento (edad, ingreso declarado) necesita un corte propio.
8. **Monitoreo con PSI** del puntaje y de cada variable en tres poblaciones, incluido un escenario de cambio.
9. **Exportar a SQL:** el scorecard se genera como una consulta con un `CASE` por variable, y una prueba comprueba que da el mismo puntaje que Python.

## Resultados

| Pregunta | Resultado |
| --- | --- |
| Poder de separación (prueba) | Gini 0.71 (IC 0.70 a 0.72) · KS 0.55 · AUC 0.85; en entrenamiento, Gini 0.71: no hay sobreajuste |
| Frente a una caja negra | Gradient boosting: Gini 0.73. El scorecard pierde 2 puntos y gana explicación tramo por tramo |
| Variables del scorecard | Uso de líneas revolventes, atrasos de 30-59, 60-89 y 90+ días, edad, deuda sobre ingreso, créditos hipotecarios y dependientes |
| Variables excluidas | Líneas y créditos abiertos (su signo se invierte junto a las demás) e ingreso mensual (no aporta, valor p 0.57) |
| Calibración | La mora observada por decil sigue a la que promete la escala (de 33% esperada y 36% real en el peor decil a 1% y 0.5% en el mejor) |
| Corte elegido (545) | Aprueba 88% · mora de aprobados 3.2% (vs 6.7%) · evita 58% de los malos · rechaza 8% de los buenos |
| Ganancia por 1,000 solicitudes | De 398 aprobando a todos a 629 con el corte (supuesto: un bueno deja 1, un malo cuesta 8) |
| Sensibilidad del corte | Si un malo cuesta 5, el corte baja a 540; si cuesta 12, sube a 565 |
| Corte por segmento | A igual puntaje la mora es la misma en todos los segmentos: el corte propio de cada uno queda a menos de 3 puntos del general |
| Monitoreo | Población nueva: PSI 0.0001 (estable). Escenario de captación: PSI 0.13 (vigilar) y edad 0.25 (alerta), antes de que suba la mora |
| SQL | El puntaje en SQL coincide con Python en las 5,000 solicitudes probadas |

![Tasa de malos por tramo](reports/figuras/tasa_malos_por_tramo.png)

![Monitoreo con PSI en el escenario de captación](reports/figuras/monitoreo_psi.png)

## Decisiones que vale la pena destacar

- **Monotonía obligatoria:** un tramo que premia más uso de la tarjeta sería imposible de defender ante el comité, aunque mejore el Gini en una décima.
- **Signos que tienen sentido:** si una variable invierte su signo junto a las demás, sale del modelo en vez de quedarse con una lógica al revés.
- **El corte es una decisión de negocio:** lo fija la relación entre lo que deja un buen cliente y lo que cuesta uno malo, y por eso muestro cómo cambia con ese supuesto.
- **Un solo corte, comprobado:** antes de usar el mismo corte para todos, verifiqué que el puntaje esté igual de bien calibrado en cada segmento.
- **Monitoreo que avisa antes:** la mora tarda meses en verse; el PSI avisa el mismo mes en que cambia la población.

## Limitaciones

- Los datos son de un concurso y no traen fecha de solicitud: no hay validación fuera de tiempo.
- No hay datos de los rechazados, así que no hay *reject inference*.
- No hay montos ni pérdida real por cliente: la ganancia usa un supuesto de 1 a 8, con su sensibilidad.
- El escenario de monitoreo es simulado (clientes reales remuestreados), para mostrar cómo responde el PSI.

## Cómo correrlo

```bash
pip install -r requirements.txt
python src/descargar_datos.py     # baja los datos y comprueba que sean los originales
python src/entrenar.py            # arma el scorecard y guarda tablas, figuras y SQL (unos 20 segundos)
pytest tests                      # binning, puntaje, PSI y SQL
```

## Estructura

```
scorecard-riesgo-credito/
├── src/
│   ├── scorecard.py          # binning, WoE, IV, logística, puntaje, cortes, PSI y exportar a SQL
│   ├── entrenar.py           # corre todo y guarda los resultados
│   └── descargar_datos.py
├── notebooks/                # análisis explicado paso a paso
├── tablas/                   # IV, tramos, tabla de puntaje, cortes, monitoreo y métricas
├── sql/puntaje.sql           # el scorecard como consulta SQL
├── reports/                  # notebook en HTML y figuras
├── docs/documentacion_analisis.md
└── tests/
```

**Herramientas:** Python (pandas, NumPy, scikit-learn, SciPy, Matplotlib) · SQL
