# Documentación del análisis: impacto incremental de campañas

## Objetivo

Decidir a quién mandar cada campaña según lo que la campaña cambia (uplift), no según quién compra más, y medir cuánto vale esa decisión.

## Diseño

- Experimento aleatorio con tres grupos de ~21,300 clientes: correo de hombre, correo de mujer y sin correo.
- Balance: diferencia estandarizada de medias de cada variable contra el control (máximo 0.014; umbral usual 0.1).
- Impacto promedio: diferencia de medias con error estándar de dos muestras e intervalo normal de 95%.

## Modelos

- **S-learner:** un gradient boosting (HistGradientBoosting, profundidad 3, hoja mínima de 200, 150 iteraciones) con el grupo como variable; uplift = P(visita | correo) − P(visita | sin correo).
- **T-learner:** un modelo para los que recibieron el correo y otro para el control; uplift = diferencia. Con gradient boosting y con regresión logística.
- **Modelo de respuesta:** P(visita | correo), entrenado solo con quienes recibieron el correo. Es lo que se usa cuando no hay grupo control.
- Objetivo de entrenamiento: visita (14.7% de casos). Compra (0.9%) y gasto se usan para evaluar.

## Evaluación

- **Curva Qini:** al contactar a los primeros k clientes según el puntaje, visitas de los tratados − visitas del control × (tratados / control) entre esos k.
- **Coeficiente Qini:** área entre la curva y la recta del azar, dividida por el efecto total. Se promedia en 5 particiones 60/40 estratificadas por grupo.
- **Efecto real por decil:** tasa de visita de tratados − control dentro de cada decil de puntaje, en prueba.

## Valor de una política

Para una política π que asigna un grupo a cada cliente, el valor por cliente es el promedio de (margen × gasto − costo si recibe correo) × 1[grupo real = π(x)] / (1/3). Es insesgado porque el grupo se asignó al azar con probabilidad 1/3. Intervalos con 500 remuestreos bootstrap.

La política del modelo elige, para cada cliente, el grupo con mayor margen esperado: 40% × P(visita | grupo) × tasa de compra por visita del grupo × ticket promedio − costo del correo.

## Supuestos

- Margen bruto de 40% sobre el gasto y costo de 0.05 dólares por correo (para pasar a dinero; con 0.25, 0.50 y 1.00 en la tabla de sensibilidad).
- Ticket promedio y tasa de compra por visita, estimados en entrenamiento.

## Limitaciones

- Una campaña de 2 semanas de un solo retailer, de 2008.
- Pocas compras: el efecto en dinero por cliente es ruidoso; el modelo no mejora a la regla "correo de hombre a todos" en dinero.
- El uplift se modela sobre visitas; el efecto sobre compras se asume proporcional.
