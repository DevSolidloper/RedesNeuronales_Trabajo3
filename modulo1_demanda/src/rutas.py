"""Selección de rutas del Módulo 1 (pares ida/vuelta con mayor demanda)."""
import pandas as pd


def ruta_id(origen, destino):
    return f"{origen}-{destino}"


def seleccionar_pares(resumen, top_n, rutas_primer_mes=None, rutas_ultimo_mes=None):
    """Selecciona los `top_n` pares ida/vuelta por pasajeros totales (suma de ambos sentidos).

    resumen: DataFrame con columnas origen, destino, pasajeros (total en el periodo por ruta).
    rutas_primer_mes / rutas_ultimo_mes: conjuntos de ruta_id con datos en el primer / último mes
        del periodo. Si se pasan, ambos sentidos del par deben estar en ambos conjuntos.
    Devuelve un DataFrame con una fila por ruta (2 por par): ruta_id, origen, destino, par_id,
    pasajeros_ruta, pasajeros_par, rango_par.
    """
    r = resumen.copy()
    r = r[r["origen"] != r["destino"]]
    r["ruta_id"] = [ruta_id(o, d) for o, d in zip(r["origen"], r["destino"])]
    pas = r.set_index("ruta_id")["pasajeros"]

    pares = []
    for rid, o, d in zip(r["ruta_id"], r["origen"], r["destino"]):
        if o >= d:  # cada par se considera una sola vez, con origen < destino
            continue
        inversa = ruta_id(d, o)
        if inversa not in pas.index:
            continue  # sin sentido de vuelta
        if rutas_primer_mes is not None and not ({rid, inversa} <= rutas_primer_mes):
            continue
        if rutas_ultimo_mes is not None and not ({rid, inversa} <= rutas_ultimo_mes):
            continue
        pares.append({"par_id": f"{o}<->{d}", "a": o, "b": d, "pasajeros_par": pas[rid] + pas[inversa]})
    pares = pd.DataFrame(pares).sort_values("pasajeros_par", ascending=False).head(top_n).reset_index(drop=True)

    filas = []
    for rango, p in enumerate(pares.itertuples(), start=1):
        for o, d in ((p.a, p.b), (p.b, p.a)):
            rid = ruta_id(o, d)
            filas.append({"ruta_id": rid, "origen": o, "destino": d, "par_id": p.par_id,
                          "pasajeros_ruta": pas[rid], "pasajeros_par": p.pasajeros_par, "rango_par": rango})
    return pd.DataFrame(filas)


def rutas_desde_lista(lista, resumen):
    """Rutas manuales ("origen-destino"); el par_id agrupa cada ruta con su inversa si también está en la lista."""
    pas = resumen.assign(ruta_id=[ruta_id(o, d) for o, d in zip(resumen["origen"], resumen["destino"])]) \
        .set_index("ruta_id")["pasajeros"]
    filas, vistos = [], set()
    for rid in lista:
        o, d = rid.split("-")
        a, b = sorted([o, d])
        par = f"{a}<->{b}"
        vistos.add(par)
        filas.append({"ruta_id": rid, "origen": o, "destino": d, "par_id": par,
                      "pasajeros_ruta": float(pas.get(rid, float("nan"))), "pasajeros_par": float("nan"),
                      "rango_par": len(vistos)})
    return pd.DataFrame(filas)
