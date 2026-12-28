# Impacto incremental de campañas: a quién le cambia la decisión un correo

**Resultado:** con un experimento de 64,000 clientes y grupo control, el correo de productos de hombre sube el gasto en **0.77 dólares por cliente (+118%)** y funciona parecido en casi todos, así que conviene mandarlo a toda la base: deja **318 dólares más por cada 1,000 clientes**. El correo de mujer solo le cambia la decisión a quienes ya compraban productos de mujer: con presupuesto para la mitad de la base, ordenar por **uplift** logra el **84% de las visitas extra**, frente a 63% con el modelo de respuesta habitual y 54% al azar.

![Cuánto del efecto se logra contactando a una parte](reports/figuras/presupuesto_correo_mujer.png)

## Para quién es este proyecto

Un equipo de CRM, Personalización o Marketing que necesita decidir **a quién mandarle cada campaña** y medir lo que la campaña **agrega**, no lo que habría pasado igual. Es el paso siguiente a un modelo de propensión:

- [Notebook completo](notebooks/uplift_campanas.ipynb) ([versión HTML para leer en el navegador](reports/uplift_campanas.html))
- [Documentación del análisis](docs/documentacion_analisis.md): método, supuestos y limitaciones

## Datos

Experimento de correo de **Kevin Hillstrom (MineThatData, 2008)**: 64,000 clientes de un retailer repartidos al azar en tres grupos del mismo tamaño (correo de productos de hombre, correo de productos de mujer y sin correo). Para cada cliente: meses desde su última compra, gasto del último año, si compró productos de hombre o de mujer, si es cliente nuevo, zona y canal; y si visitó la web, compró y cuánto gastó en las 2 semanas siguientes. Los montos están en dólares. Los datos no se suben al repositorio: corre `src/descargar_datos.py`.

## Qué hice

1. **Validez del experimento:** diferencias estandarizadas entre grupos (todas menores a 0.014).
2. **Impacto promedio** de cada correo en visitas, compras y gasto, con intervalos de 95%.
3. **Modelos de uplift:** un modelo con el grupo como variable (S-learner), dos modelos de gradient boosting (T-learner) y dos regresiones logísticas, comparados con un **modelo de respuesta** y con el azar.
4. **Evaluación con curvas Qini** en 5 particiones distintas de entrenamiento (60%) y prueba (40%), y efecto real por decil.
5. **Perfil de los persuadibles:** quiénes cambian su decisión con cada correo.
6. **Presupuesto limitado:** cuánto del efecto se logra mandando el correo a una parte de la base.
7. **Valor en dinero de cada política**, estimado sin sesgo con el experimento (ponderando por la probabilidad de cada grupo) y con intervalos bootstrap.

## Resultados

| Pregunta | Resultado |
| --- | --- |
| ¿El experimento es válido? | Sí: la mayor diferencia estandarizada entre grupos es 0.014 (umbral 0.1) |
| Correo de hombre | +7.7 visitas por cada 100 clientes (+72%) y +0.77 dólares de gasto por cliente (IC 0.49 a 1.05) |
| Correo de mujer | +4.5 visitas por cada 100 (+43%) y +0.42 dólares por cliente (IC 0.17 a 0.68) |
| ¿Sirve el uplift? (Qini, 5 particiones) | Correo de mujer: 0.17 con uplift frente a 0.10 con el modelo de respuesta. Correo de hombre: ningún enfoque se separa del azar (menos de 0.05) |
| ¿Quiénes cambian con el correo de mujer? | Quienes ya compraban de mujer y gastaron más: +6.7 a +8.1 visitas por cada 100. A quienes solo compraban de hombre casi no les cambia nada (+0.4 a +1.8) |
| Presupuesto para el 50% | Uplift logra 84% del efecto · modelo de respuesta 63% · azar 54% |
| Dinero (margen 40%, 0.05 por correo) | Correo de hombre a todos: +318 dólares por cada 1,000 clientes frente a no mandar nada. El modelo que elige el mejor correo por cliente llega a lo mismo |

![Efecto real por decil](reports/figuras/uplift_por_decil.png)

## Decisiones que vale la pena destacar

- **Medir con grupo control:** el modelo de respuesta premia a quienes iban a visitar igual; el uplift busca a quienes cambian.
- **Entrenar con visitas, evaluar en dinero:** solo el 0.9% compra, así que los modelos usan las visitas (16 veces más casos) y el dinero se mide al final.
- **Evaluar sin sesgo:** como el reparto fue al azar, el valor de cualquier política se estima con los clientes cuyo grupo real coincide con el que la política les daría.
- **Decir cuándo no hace falta un modelo:** el correo de hombre funciona en casi todos; mandarlo a toda la base es la mejor regla, y el modelo lo confirma.

## Limitaciones

- Un solo retailer y una campaña de 2 semanas.
- El gasto es escaso (0.9% compra): el efecto en dinero por cliente es ruidoso, y con costos por correo más altos el modelo no supera a las reglas simples.
- El margen de 40% y el costo de 0.05 dólares por correo son supuestos.

## Cómo correrlo

```bash
pip install -r requirements.txt
python src/descargar_datos.py
python src/correr.py              # tablas y figuras (unos 20 segundos)
pytest tests
```

## Estructura

```
uplift-campanas/
├── src/
│   ├── uplift.py             # balance, impacto, modelos de uplift, Qini y valor de políticas
│   ├── correr.py             # corre todo y guarda tablas y figuras
│   └── descargar_datos.py
├── notebooks/                # análisis explicado paso a paso
├── tablas/                   # impacto, Qini, deciles, persuadibles, presupuesto y valor
├── reports/                  # notebook en HTML y figuras
├── docs/documentacion_analisis.md
└── tests/
```

**Herramientas:** Python (pandas, NumPy, scikit-learn, Matplotlib) · inferencia causal con experimentos
