"""Métricas de pronóstico con máscara de objetivos válidos.

Todas las funciones reciben arreglos (n, H): y real, yhat (media/puntual), q (cuantil), mask (True = objetivo válido),
más `ruta` (n,) con el índice de ruta de cada fila y `s` (n,) con la escala s_r de cada fila. Los objetivos con
mask=False no entran en ninguna métrica.

- MAE y RMSE: en unidades originales (pasajeros).
- MASE: MAE de la ruta / MAE dentro de muestra del ingenuo con rezago 7 en entrenamiento (`escala_mase[ruta]`). La MASE
  agregada es el promedio de las MASE por ruta (rutas con al menos un dato válido).
- Sesgo: media de (ŷ - y) (positivo = sobreestima).
- Cobertura del P90: fracción de objetivos válidos con y <= q.
- Pinball (pérdida cuantílica) de nivel tau: mean(max(tau·e, (tau-1)·e)), e = y - q; también la versión escalada por s_r
  (pinball / s_r), comparable entre rutas de distinto tamaño.
"""
import numpy as np


def pinball(y, q, tau):
    """Pérdida cuantílica elemento a elemento."""
    e = y - q
    return np.maximum(tau * e, (tau - 1.0) * e)


def _basicas(y, yhat, q, mask, s, tau):
    """Métricas de un subconjunto (sin MASE). Devuelve dict con n y NaN si no hay datos válidos."""
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "MAE": np.nan, "RMSE": np.nan, "sesgo": np.nan, "cobertura_p90": np.nan, "pinball": np.nan,
                "pinball_escalado": np.nan}
    e = (y - yhat)[mask]
    pb = pinball(y, q, tau)
    sb = np.broadcast_to(s[:, None], y.shape)
    return {"n": n, "MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "sesgo": float(-e.mean()),
            "cobertura_p90": float((y <= q)[mask].mean()), "pinball": float(pb[mask].mean()),
            "pinball_escalado": float((pb / sb)[mask].mean())}


def metricas(y, yhat, q, mask, ruta, s, escala_mase, tau=0.9):
    """Métricas agregadas y por ruta. Devuelve (agregado, {índice_ruta: métricas})."""
    y, yhat, q, mask = (np.asarray(a) for a in (y, yhat, q, mask))
    mask = mask.astype(bool)
    por_ruta = {}
    for r in np.unique(ruta):
        f = ruta == r
        m = _basicas(y[f], yhat[f], q[f], mask[f], s[f], tau)
        m["MASE"] = float(m["MAE"] / escala_mase[r]) if m["n"] and escala_mase[r] > 0 else np.nan
        por_ruta[int(r)] = m
    agg = _basicas(y, yhat, q, mask, s, tau)
    mases = [m["MASE"] for m in por_ruta.values() if not np.isnan(m["MASE"])]
    agg["MASE"] = float(np.mean(mases)) if mases else np.nan
    return agg, por_ruta


def metricas_completas(y, yhat, q, mask, ruta, s, escala_mase, nombres_rutas, bloques, tau=0.9):
    """Diccionario con métricas agregadas, por ruta, por bloque de horizonte y por cada h (1-based).

    bloques: lista de [h_inicial, h_final] (1-based, inclusivo), p. ej. [[1, 7], [8, 14], [15, 30]].
    """
    agg, por_ruta = metricas(y, yhat, q, mask, ruta, s, escala_mase, tau)
    out = {"agregado": agg, "por_ruta": {nombres_rutas[r]: m for r, m in por_ruta.items()}, "por_bloque": {},
           "por_h": {}}
    for a, b in bloques:
        sl = slice(a - 1, b)
        out["por_bloque"][f"{a}-{b}"] = metricas(y[:, sl], yhat[:, sl], q[:, sl], mask[:, sl], ruta, s, escala_mase, tau)[0]
    for h in range(y.shape[1]):
        sl = slice(h, h + 1)
        out["por_h"][str(h + 1)] = metricas(y[:, sl], yhat[:, sl], q[:, sl], mask[:, sl], ruta, s, escala_mase, tau)[0]
    return out
