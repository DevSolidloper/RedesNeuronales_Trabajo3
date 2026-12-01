"""Ejecución de tareas en varios procesos (spawn, compatible con Windows) y tarea genérica de entrenamiento."""
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import entrenar


def correr_tarea(t):
    """Entrena/evalúa un modelo. t = {'cfg', 'modelo', 'particiones' (opcional), 'id' (opcional)}. Devuelve datos ligeros."""
    t0 = time.perf_counter()
    try:
        out = entrenar.ejecutar(t["cfg"], t["modelo"], etiqueta="tarea", guardar=False, verbose=False,
                                particiones=t.get("particiones"), prefijo_log=t.get("id", ""))
    except Exception as e:  # noqa: BLE001  (una configuración que falla no debe tumbar toda la búsqueda)
        return {"error": f"{type(e).__name__}: {e}", "pared_s": time.perf_counter() - t0}
    return {"info": out["info"], "metricas": out["metricas"], "tiempos": out["tiempos"], "historia": out["historia"],
            "pared_s": time.perf_counter() - t0}


def _linea(etq, k, n, r):
    if "error" in r:
        return f"  [{etq}] terminada {k}/{n}: ERROR {r['error']}"
    v = r["metricas"].get("validacion", {}).get("agregado", {}).get("MASE", float("nan"))
    ep = r["info"].get("epoca_elegida")
    return f"  [{etq}] terminada {k}/{n}: MASE val {v:.4f}" + (f", época elegida {ep}" if ep else "") + f" ({r['pared_s']:.0f} s)"


def mapear(tareas, n_procesos):
    """Aplica `correr_tarea` a cada tarea y devuelve los resultados en el orden original (1 = en el proceso actual).

    Escribe (con flush) una línea por tarea al terminarla; las tareas con 'id' escriben además el avance por épocas.
    """
    tareas = list(tareas)
    n = len(tareas)
    if n_procesos <= 1 or n <= 1:
        res = []
        for k, t in enumerate(tareas, 1):
            res.append(correr_tarea(t))
            print(_linea(t.get("id", "tarea"), k, n, res[-1]), flush=True)
        return res
    res = [None] * n
    with ProcessPoolExecutor(min(n_procesos, n), mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(correr_tarea, t): i for i, t in enumerate(tareas)}
        for k, f in enumerate(as_completed(futs), 1):
            i = futs[f]
            res[i] = f.result()
            print(_linea(tareas[i].get("id", "tarea"), k, n, res[i]), flush=True)
    return res
