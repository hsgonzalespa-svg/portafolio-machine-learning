# Preguntas de entrevista: segmentación, propensión y decisión de campaña

**1. ¿Cuál era el problema de negocio?**
Una campaña piloto contactó a todos los clientes y perdió dinero: costó 3 por contacto, cada respuesta traía 11 y solo respondió el 15%. Había que decidir a quién contactar para que la siguiente campaña fuera rentable. De ahí sale el umbral: un cliente vale la pena si tiene más de 3/11 = 27% de probabilidad de responder.

**2. ¿Por qué hiciste una segmentación y además un modelo supervisado?**
Responden preguntas distintas. La segmentación describe a los clientes para la estrategia y la comunicación (quiénes son, qué compran, por dónde). El modelo decide a nivel de cliente. Lo comprobé: ni el mejor segmento llega al 27% de respuesta, y agregar el segmento al modelo no mejoró la predicción.

**3. ¿Cómo elegiste el número de segmentos?**
Comparé K-means, jerárquico y mezcla gaussiana con silueta, Davies-Bouldin y BIC, y medí la estabilidad re-entrenando en 50 muestras bootstrap. La silueta prefería 2, pero 2 grupos solo separan gasto alto y bajo. Con 4 la asignación casi no cambia entre muestras (ARI 0.94) y los grupos se entienden; con 5 o más se vuelven inestables. Me quedé con 4.

**4. ¿Qué es la validación cruzada anidada y por qué la usaste?**
Tiene dos bucles: el interno elige hiperparámetros y el externo mide el desempeño con datos que la búsqueda no vio. Si elijo y mido con los mismos pliegues, el resultado sale optimista, porque elegí lo que mejor le fue justo a esos datos.

**5. ¿Cómo evitaste la fuga de información?**
Quité los 182 clientes duplicados antes de separar los datos, separé la prueba al inicio y metí todo el preprocesamiento en pipelines, así la imputación, el escalado y hasta la segmentación se ajustan solo con el entrenamiento de cada pliegue. Además probé el modelo sin la recencia, porque no sé si se midió después de la campaña.

**6. ¿Por qué PR-AUC y no exactitud?**
Con 15% de positivos, decir “nadie responde” da 85% de exactitud y no sirve para nada. Como la campaña contacta solo a los primeros de la lista, lo que importa es la precisión arriba del ranking, y eso mide la PR-AUC.

**7. ¿Qué aportó el feature engineering?**
Lo medí con una ablación: mismo modelo y mismos pliegues, solo cambian las variables. Las variables creadas subieron la PR-AUC en 0.044 y ganaron en 80% de los pliegues. Las que más ayudaron fueron las de proporción: qué parte compra por catálogo o en tienda, qué parte de su canasta es carne, ingreso por persona.

**8. ¿Por qué calibraste el modelo?**
Porque la decisión usa la probabilidad: contacto si p es mayor a 27%. Si el modelo dice 30% y en realidad responde 20%, pierdo plata en cada contacto. LightGBM subestimaba un poco y la calibración sigmoide lo corrigió.

**9. En la prueba la logística salió mejor que LightGBM. ¿Por qué no la elegiste?**
La diferencia no es significativa: el intervalo bootstrap incluye el cero, con solo 63 respuestas en prueba. Y cambiar de modelo después de ver la prueba es usarla para elegir, que es justo lo que la prueba debe evitar. En la práctica, la logística sería un buen modelo de contraste o una primera versión más fácil de explicar.

**10. ¿Qué explica que un cliente responda?**
Según SHAP, y confirmado con importancia por permutación: haber comprado hace poco, ser cliente antiguo, haber aceptado campañas antes y comprar por catálogo o web en lugar de tienda. La campaña funciona como premio a la relación, no como gancho para clientes nuevos.

**11. ¿Cuánto gana la empresa con el modelo?**
En la prueba, contactar a todos pierde 1,318 por cada 1,000 clientes; el modelo gana 578, con un intervalo de 342 a 833. Contacta al 17% de la base y capta el 65% de las respuestas. La tabla de sensibilidad muestra que gana frente a contactar a todos con cualquier costo e ingreso razonables.

**12. ¿Cuál es la principal limitación?**
El modelo predice quién acepta la oferta, no quién compra gracias a ella. Algunos habrían comprado igual. Lo siguiente sería lanzar la campaña con un grupo de control al azar y entrenar un modelo de uplift para contactar solo a quien cambia su comportamiento.

**13. ¿Cómo lo pondrías en producción?**
Puntuaría a la base antes de cada campaña, contactaría a los que superan el umbral dejando un grupo de control, reentrenaría con los resultados y vigilaría la calibración por segmento y la tasa de respuesta de los contactados con cartas de control.
