# Marco normativo: a qué responde cada prueba

Fuentes oficiales revisadas el 29 de diciembre de 2026. Los artículos y párrafos se citan resumidos; para un uso formal, leer el texto completo en la fuente.

## Perú: Reglamento de Gestión de Riesgos de Modelo (SBS)

**Resolución SBS N° 00053-2023**, del 6 de enero de 2023, publicada en El Peruano el 11 de enero de 2023. La **Resolución SBS N° 03884-2024** (12 de noviembre de 2024) cambió el calendario: para modelos de riesgo de crédito, los de mayor nivel de riesgo desde el 30 de junio de 2024 y los demás desde el 31 de mayo de 2025.

| Qué pide la norma | Artículo | Dónde está en este proyecto |
| --- | --- | --- |
| Definición de modelo y de riesgo de modelo | Art. 2 (lit. k) y Art. 3.1 | Ficha del modelo en el informe |
| Inventario de modelos actualizado | Art. 5 | Ficha del modelo (nombre, uso, versión, responsables) |
| Categorizar el modelo por su riesgo: al menos materialidad, uso y complejidad | Art. 6 | El modelo decide la admisión: se trata como de mayor riesgo y por eso lleva réplica completa |
| Actuar ante las debilidades detectadas y mitigar mientras se corrigen | Art. 7 | Recomendaciones con responsable y plazo; uso condicionado de la PD |
| Validación independiente de quienes desarrollan, implementan y usan el modelo | Art. 12.3 | La réplica no reutiliza el código del desarrollador |
| Documentación de desarrollo, implementación, validación y seguimiento, con historial de versiones | Art. 15 | Paquete de entrega (`entrega_desarrollo/`), informe y registro de recomendaciones |
| Desarrollo con propósito, supuestos, calidad de datos y sensibilidad | Art. 16 | Revisión de datos y de metodología del informe |
| Validación inicial antes de aprobar el uso | Art. 20.2 | Este informe |
| Revisión de datos, metodología, variables, indicadores, sensibilidad, benchmark, backtesting y, en los modelos de mayor riesgo, réplica completa | Art. 20.2.1 | Réplica completa, retador de gradient boosting, prueba sin el grado y backtesting por rango y segmento |
| Prueba de la implementación (motor de cálculo) | Art. 20.2.2 | Puntaje en SQL que reproduce el 100% de los puntajes |
| Validación del uso; profundidad y frecuencia según la categoría | Art. 20.3 | Sección de uso del informe |
| Priorizar las debilidades y fijar plazos | Art. 20.4 | Criticidad alta, media o baja con plazo de 30, 60 o 90 días |
| Seguimiento con indicadores, umbrales y alertas; informes al menos anuales | Arts. 21 y 22 | Semáforos de Gini, PSI, CSI y calibración, listos para repetirse |

Fuentes: [Resolución SBS N° 00053-2023 en El Peruano](https://busquedas.elperuano.pe/dispositivo/NL/2141173-1) y [Resolución SBS N° 03884-2024 en El Peruano](https://busquedas.elperuano.pe/dispositivo/NL/2343661-1).

## Estados Unidos: SR 11-7 y su reemplazo, SR 26-2

**SR 11-7**, *Supervisory Guidance on Model Risk Management*, de la Reserva Federal y la OCC (4 de abril de 2011), fue durante 15 años la referencia del sector. El **17 de abril de 2026** la Reserva Federal, la OCC y la FDIC publicaron **SR 26-2**, *Revised Guidance on Model Risk Management*, que reemplaza a SR 11-7. SR 26-2 mantiene la idea central, pide un enfoque según el riesgo de cada modelo, no fija una frecuencia de revisión y deja fuera la IA generativa.

| Elemento de SR 11-7 | Dónde está en este proyecto |
| --- | --- |
| Solidez conceptual: diseño, datos, variables y evidencia del desarrollo | Datos y metodología |
| Seguimiento continuo, con verificación del proceso y comparación con modelos alternativos | Réplica en SQL, retador y estabilidad (PSI y CSI) |
| Análisis de resultados, con backtesting fuera de la muestra de desarrollo | Backtesting por rango y segmento en 2013 y 2014 |
| *Effective challenge*: revisión crítica por personas independientes del desarrollo y del uso | Réplica independiente y opinión con hallazgos |
| Documentación suficiente para que alguien ajeno entienda el modelo y sus límites | Informe, especificación y registro de recomendaciones |

Fuentes: [SR 11-7](https://www.federalreserve.gov/supervisionreg/srletters/sr1107.htm) y [SR 26-2](https://federalreserve.gov/supervisionreg/srletters/SR2602.htm).

## IFRS 9: qué le faltaría al modelo para usarse en provisiones

| Párrafo | Qué pide | Situación de este modelo |
| --- | --- | --- |
| 5.5.5 | Provisión por la pérdida esperada a 12 meses si el riesgo no aumentó de forma significativa | El modelo da una PD de originación sobre toda la vida del crédito; falta una PD a 12 meses |
| 5.5.3 | Pérdida esperada de toda la vida del crédito si el riesgo aumentó de forma significativa | La PD de vida existe solo al originar; falta actualizarla en el tiempo |
| 5.5.9 | Medir el aumento significativo comparando el riesgo de default actual con el del origen | No hay comportamiento de pago en los datos para medirlo |
| 5.5.11 | Presunción refutable de aumento significativo con más de 30 días de atraso | La base no trae días de atraso |
| 5.5.17 | Pérdida esperada no sesgada, ponderada por escenarios, con valor del dinero en el tiempo e información prospectiva razonable | La PD no incluye escenarios macroeconómicos, y en 2014 está sesgada a la baja |

En la práctica, la pérdida esperada se calcula con la PD, la pérdida dado el default y la exposición; este proyecto valida solo la PD.

Fuente: [IFRS 9, texto publicado por la IFRS Foundation](https://www.ifrs.org/content/dam/ifrs/publications/html-standards/english/2023/issued/ifrs9.html).
