-- Scorecard de riesgo de crédito generado por src/scorecard.py
WITH puntos AS (
  SELECT id,
    CASE WHEN uso_lineas_revolventes IS NULL THEN 60
         WHEN uso_lineas_revolventes <= 0.272858571 THEN 92
         WHEN uso_lineas_revolventes <= 0.44515351 THEN 75
         WHEN uso_lineas_revolventes <= 0.700331051 THEN 64
         WHEN uso_lineas_revolventes <= 0.853146853 THEN 55
         WHEN uso_lineas_revolventes <= 0.981132075 THEN 49
         ELSE 44
    END AS pts_uso_lineas_revolventes,
    CASE WHEN atrasos_90_mas IS NULL THEN 35
         WHEN atrasos_90_mas IN (96, 98) THEN 27
         WHEN atrasos_90_mas <= 0.0 THEN 76
         ELSE 35
    END AS pts_atrasos_90_mas,
    CASE WHEN atrasos_30_59 IS NULL THEN 50
         WHEN atrasos_30_59 IN (96, 98) THEN 30
         WHEN atrasos_30_59 <= 0.0 THEN 78
         WHEN atrasos_30_59 <= 1.0 THEN 57
         ELSE 43
    END AS pts_atrasos_30_59,
    CASE WHEN atrasos_60_89 IS NULL THEN 47
         WHEN atrasos_60_89 IN (96, 98) THEN 38
         WHEN atrasos_60_89 <= 0.0 THEN 74
         ELSE 47
    END AS pts_atrasos_60_89,
    CASE WHEN edad IS NULL THEN 70
         WHEN edad <= 33.0 THEN 63
         WHEN edad <= 41.0 THEN 66
         WHEN edad <= 54.0 THEN 68
         WHEN edad <= 58.0 THEN 72
         WHEN edad <= 63.0 THEN 75
         ELSE 82
    END AS pts_edad,
    CASE WHEN ingreso_mensual IS NULL THEN 76
         WHEN ratio_deuda_ingreso IS NULL THEN 76
         WHEN ratio_deuda_ingreso <= 0.022078734 THEN 77
         WHEN ratio_deuda_ingreso <= 0.396400313 THEN 73
         WHEN ratio_deuda_ingreso <= 0.483914209 THEN 69
         WHEN ratio_deuda_ingreso <= 0.543220162 THEN 66
         WHEN ratio_deuda_ingreso <= 0.629585651 THEN 61
         ELSE 57
    END AS pts_ratio_deuda_ingreso,
    CASE WHEN creditos_hipotecarios IS NULL THEN 70
         WHEN creditos_hipotecarios <= 0.0 THEN 68
         ELSE 72
    END AS pts_creditos_hipotecarios,
    CASE WHEN dependientes IS NULL THEN 74
         WHEN dependientes <= 0.0 THEN 71
         WHEN dependientes <= 1.0 THEN 70
         WHEN dependientes <= 2.0 THEN 69
         ELSE 68
    END AS pts_dependientes
  FROM solicitudes
)
SELECT id, pts_uso_lineas_revolventes + pts_atrasos_90_mas + pts_atrasos_30_59 + pts_atrasos_60_89 + pts_edad + pts_ratio_deuda_ingreso + pts_creditos_hipotecarios + pts_dependientes AS puntaje
FROM puntos;
