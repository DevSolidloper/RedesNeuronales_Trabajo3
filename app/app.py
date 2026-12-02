"""Aplicación web del Trabajo 3: pronóstico y operación (M1), conducción distractiva (M2) y recomendación (M3).

Usa solo modelos y resultados guardados (no reentrena). Se levanta con:  streamlit run app/app.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import yaml
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
M2_SRC = RAIZ / "modulo2_conduccion" / "src"
for p in (str(RAIZ), str(M2_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.configuracion import cargar_con_sets, cargar_yaml  # noqa: E402

st.set_page_config(page_title="Transporte inteligente — Trabajo 3", page_icon="🚌", layout="wide")


def _modulo(nombre, archivo):
    """Importa un archivo .py por su ruta (evita choques de nombres entre los src/ de cada módulo)."""
    spec = importlib.util.spec_from_file_location(nombre, archivo)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ============================================================================== encabezado y enlaces
st.title("🚌 Sistema inteligente para una empresa de transporte")
st.caption("Pronóstico de demanda y operación · Detección de conducción distractiva · Recomendación de destinos — "
           "Redes neuronales y algoritmos bioinspirados, Universidad Nacional de Colombia, 2026-02")
enl = cargar_yaml(RAIZ / "app" / "enlaces.yaml")
with st.expander("ℹ️ Cómo usar la aplicación y enlaces del proyecto", expanded=False):
    st.markdown(
        "- **Demanda y operación:** elija una ruta y vea cuántos pasajeros se esperan en 30 días, y cuántos vehículos y conductores hacen falta.\n"
        "- **Conducción distractiva:** suba una foto del conductor y vea qué comportamiento detecta el modelo y si dispara una alerta.\n"
        "- **Recomendación:** elija un cliente o cree un perfil nuevo y vea los destinos sugeridos.")
    c = st.columns(4)
    for col, (titulo, url) in zip(c, [("📄 Reporte técnico", enl.get("reporte")), ("🎬 Video promocional", enl.get("video_promocional")),
                                      ("💻 Repositorio", enl.get("repositorio"))]):
        if url:
            col.link_button(titulo, url)
        else:
            col.button(f"{titulo} (pendiente)", disabled=True)
    vids = enl.get("videos_individuales") or {}
    if isinstance(vids, str):
        c[3].link_button("👤 Videos individuales", vids)
    elif vids:
        c[3].markdown("**Videos individuales**\n" + "\n".join(f"- [{k}]({v})" for k, v in vids.items()))
    else:
        c[3].button("👤 Videos individuales (pendiente)", disabled=True)

tab1, tab2, tab3 = st.tabs(["📈 Demanda y operación", "🚗 Conducción distractiva", "✈️ Recomendación de destinos"])

# ============================================================================== M1
with tab1:
    M1 = RAIZ / "modulo1_demanda"

    @st.cache_data
    def datos_m1():
        res, proc = M1 / "resultados", M1 / "data" / "processed"
        return (pd.read_csv(res / "pronostico_app.csv"), pd.read_csv(proc / "m1_rutas_seleccionadas.csv"),
                pd.read_csv(proc / "m1_diario_detalle.csv"))

    if not (M1 / "resultados" / "pronostico_app.csv").exists():
        st.warning("Falta `modulo1_demanda/resultados/pronostico_app.csv`. Ejecute `python modulo1_demanda/src/negocio.py`.")
    else:
        op = _modulo("m1_operacion", M1 / "src" / "operacion.py")
        pron, rutas, detalle = datos_m1()
        cfg_op = cargar_yaml(M1 / "configs" / "operacion.yaml")
        red, ref = pron["modelo_red"].iloc[0], pron["modelo_ref"].iloc[0]
        st.subheader("Pronóstico de pasajeros a 30 días")
        nombres = pron.drop_duplicates("ruta").set_index("ruta")["nombre"].to_dict()
        izq, der = st.columns([1, 2.4])
        with izq:
            ruta_sel = st.selectbox("Ruta", list(nombres), format_func=lambda r: nombres[r])
            cuantil = st.radio("Dimensionar con", ["Cuantil alto (P90)", "Pronóstico puntual"], help="El P90 deja holgura: la demanda real queda por debajo 9 de cada 10 días.")
            ocup = st.slider("Ocupación objetivo", 0.50, 1.00, float(cfg_op["ocupacion_objetivo"]), 0.05)
            horas = st.slider("Horas de operación al día", 8, 24, int(cfg_op["horas_operacion"]))
            aus = st.slider("Ausentismo de conductores", 0.0, 0.30, float(cfg_op["conductores"]["ausentismo"]), 0.01)
        col = "q90" if cuantil.startswith("Cuantil") else "yhat"
        d = pron[pron["ruta"] == ruta_sel].sort_values("fecha")
        with der:
            fig, ax = plt.subplots(figsize=(9, 3.4))
            f = pd.to_datetime(d["fecha"])
            ax.fill_between(f, d["yhat"], d["q90"], alpha=0.25, color="#1f77b4", label="banda hasta el P90")
            ax.plot(f, d["yhat"], color="#1f77b4", label=f"pronóstico puntual ({red.upper()})")
            ax.plot(f, d["yhat_ref"], color="#7f7f7f", ls=":", label=f"referencia ({ref.upper()})")
            if d["y"].notna().any():
                ax.plot(f, d["y"], color="black", lw=1, marker=".", label="demanda real (para contrastar)")
            ax.set_ylabel("pasajeros por día"); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
            ax.set_title(f"{nombres[ruta_sel]} — pronóstico hecho el {d['origen'].iloc[0]}", fontsize=10)
            fig.autofmt_xdate(); fig.tight_layout()
            st.pyplot(fig); plt.close(fig)

        # flota y conductores del par (ida y vuelta comparten vehículos)
        par = rutas.set_index("ruta_id").loc[ruta_sel, "par_id"]
        ida, vuelta = [x for x in op.pares(rutas) if x[0] == par][0][1:]
        cfg2 = json.loads(json.dumps(cfg_op))
        cfg2["ocupacion_objetivo"], cfg2["horas_operacion"] = ocup, horas
        cfg2["conductores"]["ausentismo"] = aus
        p = op.parametros_par(cfg2, par, ida, vuelta, op.capacidad_por_ruta(detalle, cfg_op["capacidad_por_clase"]))
        di, dv = pron[pron["ruta"] == ida].sort_values("fecha"), pron[pron["ruta"] == vuelta].sort_values("fecha")
        dim = op.dimensionar(di[col].to_numpy(), dv[col].to_numpy(), p)
        st.subheader(f"Flota y conductores para {nombres[ida].replace(' → ', ' ↔ ')}")
        k = st.columns(4)
        k[0].metric("Vehículos (día más exigente)", int(np.nanmax(dim["vehiculos"])))
        k[1].metric("Conductores (día más exigente)", int(np.nanmax(dim["conductores"])))
        k[2].metric("Despachos por día (promedio)", f"{np.nanmean(dim['despachos_ida'] + dim['despachos_vuelta']):.0f}")
        k[3].metric("Vueltas por vehículo y día", p["vueltas"])
        fig, ax = plt.subplots(figsize=(11, 2.8))
        f = pd.to_datetime(di["fecha"])
        ax.step(f, dim["vehiculos"], where="mid", label="vehículos", color="#1f77b4")
        ax.step(f, dim["conductores"], where="mid", label="conductores", color="#d62728")
        ax.grid(alpha=0.3); ax.legend(fontsize=8); fig.autofmt_xdate(); fig.tight_layout()
        st.pyplot(fig); plt.close(fig)
        tabla = pd.DataFrame({"fecha": di["fecha"].to_numpy(), "pasajeros ida": di[col].round(0).to_numpy(), "pasajeros vuelta": dv[col].round(0).to_numpy(),
                              "despachos ida": dim["despachos_ida"], "despachos vuelta": dim["despachos_vuelta"],
                              "vehículos": dim["vehiculos"], "conductores": dim["conductores"]})
        with st.expander("Ver la tabla día por día y los supuestos"):
            st.dataframe(tabla, hide_index=True)
            st.caption(f"Sillas por despacho: {p['cap_ida']:.1f} (ida) y {p['cap_vuelta']:.1f} (vuelta), según las clases de vehículo observadas en la ruta. "
                       f"Tiempo por trayecto: {p['t_trayecto']:.1f} h (viaje + terminal). Jornada: {p['jornada_diaria']:.0f} h diarias y {p['jornada_semanal']:.0f} h semanales. "
                       "Las capacidades, tiempos y costos son supuestos editables en `modulo1_demanda/configs/operacion.yaml`.")

# ============================================================================== M2
with tab2:
    M2 = RAIZ / "modulo2_conduccion"

    @st.cache_resource
    def recursos_m2():
        import inferencia
        cfg = cargar_con_sets(M2 / "configs" / "modelos.yaml", [])
        modelo, ck = inferencia.cargar_modelo(cfg)
        return inferencia, cfg, modelo, ck

    try:
        inf, cfg_m2, modelo_m2, ck = recursos_m2()
        clases = ck["clases"]
        nombres_c = {"conduccion_segura": "Conducción segura", "giro": "Giro", "escribir_telefono": "Escribir en el teléfono",
                     "hablar_telefono": "Hablar por teléfono", "otros": "Otros comportamientos riesgosos"}
        con_alerta = cfg_m2["alertas"]["clases_con_alerta"]
        st.subheader("¿El conductor va distraído?")
        a, b = st.columns([1, 2])
        with a:
            archivo = st.file_uploader("Suba una imagen del conductor", type=["jpg", "jpeg", "png", "bmp"])
            part = pd.read_csv(M2 / "data" / "processed" / "m2_particion.csv")
            inv = pd.read_csv(M2 / "data" / "processed" / "m2_inventario.csv", usecols=["id", "ruta_procesada"])
            ejemplos = part[part["particion"] == "prueba"].merge(inv, on="id").sample(40, random_state=3).sort_values("id")
            ej = st.selectbox("…o elija una imagen de ejemplo del conjunto de prueba", ["(ninguna)"] + ejemplos["id"].tolist())
            umbral = st.slider("Umbral de alerta", 0.05, 0.95, float(inf.umbral_alerta(cfg_m2)), 0.05,
                               help="Se alerta cuando la probabilidad conjunta de las clases distractoras supera este valor.")
            st.caption("Con alerta: " + ", ".join(nombres_c[c].lower() for c in con_alerta) + ". Sin alerta: conducción segura y giro.")
        im = None
        if archivo is not None:
            im = Image.open(archivo)
        elif ej != "(ninguna)":
            im = Image.open(M2 / "data" / "processed" / ejemplos.set_index("id").loc[ej, "ruta_procesada"])
        with b:
            if im is None:
                st.info("Suba una imagen o elija un ejemplo para ver la clasificación.")
            else:
                arr, x = inf.preparar(im, ck)
                proba, cam, c = inf.grad_cam(modelo_m2, ck["modelo"], x)
                p_al = float(inf.prob_alerta(proba, clases, con_alerta))
                c1, c2 = st.columns(2)
                c1.image(arr, caption="Imagen tal como entra al modelo", width=300)
                c2.image(inf.superponer(arr, cam), caption="Grad-CAM: regiones en las que se apoya la decisión", width=300)
                st.markdown(f"### Clase asignada: **{nombres_c[clases[c]]}** ({proba[c]:.0%})")
                if p_al >= umbral:
                    st.error(f"🚨 ALERTA — probabilidad de distracción {p_al:.0%} (umbral {umbral:.0%})")
                else:
                    st.success(f"✅ Sin alerta — probabilidad de distracción {p_al:.0%} (umbral {umbral:.0%})")
                st.bar_chart(pd.DataFrame({"probabilidad": proba}, index=[nombres_c[k] for k in clases]), horizontal=True)
        with st.expander("Desempeño del modelo y efecto del umbral"):
            ev = M2 / "resultados" / "modelos" / "evaluacion_final.json"
            if ev.exists():
                e = json.loads(ev.read_text(encoding="utf-8"))
                st.write(f"Modelo: **{e['modelo']}** · exactitud en prueba {e['prueba']['exactitud']:.3f} · F1 macro {e['prueba']['f1_macro']:.3f}. "
                         "El modelo se evalúa con conductores y sesiones que no vio al entrenar; no es apto para decisiones disciplinarias automáticas.")
            f_al = M2 / "resultados" / "modelos" / "alertas_umbrales.csv"
            if f_al.exists():
                st.dataframe(pd.read_csv(f_al), hide_index=True)
            for n in ("m2_alertas_umbral.png", "m2_matriz_confusion.png"):
                if (M2 / "figures" / n).exists():
                    st.image(str(M2 / "figures" / n), width=620)
    except Exception as exc:  # noqa: BLE001
        st.error(f"No se pudo cargar el Módulo 2: {exc}")

# ============================================================================== M3
with tab3:
    @st.cache_resource
    def recursos_m3():
        from modulo3_recomendacion.src.entrenar import cargar_dataset_procesado, construir_diccionarios_split
        from modulo3_recomendacion.src.evaluar import cargar_modelo_final
        cfg_dat = cargar_con_sets(RAIZ / "modulo3_recomendacion" / "configs" / "datos.yaml", [])
        inter, destinos, usuarios, X_user, X_dest, meta = cargar_dataset_procesado(cfg_dat)
        vistos_train, _, _ = construir_diccionarios_split(inter)
        models_dir, res_dir = RAIZ / cfg_dat["rutas"]["models_dir"], RAIZ / cfg_dat["rutas"]["resultados_dir"]
        modelo, _ = cargar_modelo_final(models_dir, meta)
        scores = np.load(models_dir / "red_hibrida_scores.npy")
        ev = json.loads((res_dir / "evaluacion_negocio.json").read_text(encoding="utf-8"))
        sem = json.loads((res_dir / "resumen_semillas.json").read_text(encoding="utf-8"))
        media_rating = float(inter.loc[inter["split"] == "train", "Rating"].mean()) / 5.0
        return destinos, usuarios, X_user, X_dest, meta, vistos_train, modelo, scores, ev, sem, media_rating

    def tabla_recs(sc, destinos, top_k, excluir=(), unicos=True):
        sc = np.array(sc, dtype=float)
        sc[list(excluir)] = -np.inf
        filas, nombres_vistos = [], set()
        for d in np.argsort(-sc):
            if np.isinf(sc[d]):
                continue
            nom = str(destinos.iloc[d]["Name"])
            if unicos and nom in nombres_vistos:
                continue
            nombres_vistos.add(nom)
            filas.append({"#": len(filas) + 1, "Destino": nom, "Tipo": str(destinos.iloc[d]["Type"]), "Estado": str(destinos.iloc[d]["State"]),
                          "Mejor época": str(destinos.iloc[d]["BestTimeToVisit"]), "Afinidad": round(float(sc[d]), 3)})
            if len(filas) >= top_k:
                break
        return pd.DataFrame(filas)

    try:
        destinos, usuarios, X_user, X_dest, meta, vistos_train, modelo, scores_nn, ev, sem, media_rating = recursos_m3()
        st.subheader("Destinos sugeridos para cada cliente")
        modo = st.radio("¿Para quién?", ["Cliente existente", "Cliente nuevo (sin historial)"], horizontal=True)
        top_k = st.slider("Cantidad de destinos a recomendar (K)", 1, 15, 5)
        unicos = st.checkbox("Mostrar cada destino una sola vez", value=True,
                             help="El catálogo tiene 1.000 registros pero solo 5 nombres de destino distintos; sin esta opción aparecen repetidos.")
        if modo == "Cliente existente":
            op_u = {int(r.UserID): f"{int(r.UserID)} — {r.Name} ({r.Preferences})" for r in usuarios.itertuples(index=False)}
            uid = st.selectbox("Cliente", list(op_u), format_func=lambda u: op_u[u])
            u_idx = meta["user_to_idx"][str(uid)]
            u = usuarios.iloc[u_idx]
            a, b = st.columns([1, 1.6])
            with a:
                st.markdown(f"**{u['Name']}** · prefiere {u['Preferences']} · {int(u['NumberOfAdults'])} adultos, {int(u['NumberOfChildren'])} niños")
                hist = sorted(vistos_train.get(u_idx, set()))
                st.markdown("**Historial:**" if hist else "_Sin historial de visitas._")
                for d in hist:
                    st.markdown(f"- {destinos.iloc[d]['Name']} ({destinos.iloc[d]['Type']}, {destinos.iloc[d]['State']})")
            with b:
                st.dataframe(tabla_recs(scores_nn[u_idx], destinos, top_k, excluir=hist, unicos=unicos), hide_index=True)
        else:
            cols_u = meta["cols_user"]
            c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
            prefs = c1.multiselect("Preferencias de viaje", meta["tokens_preferencias"], default=meta["tokens_preferencias"][:1])
            genero = c2.selectbox("Género", [c.replace("gender_", "") for c in cols_u if c.startswith("gender_")])
            adultos = c3.number_input("Adultos", 1, 6, 2)
            ninos = c4.number_input("Niños", 0, 6, 0)
            x = np.zeros((1, len(cols_u)), dtype=np.float32)
            for t in prefs:
                x[0, cols_u.index(f"pref_{t}")] = 1.0
            x[0, cols_u.index(f"gender_{genero}")] = 1.0
            ad, ni = usuarios["NumberOfAdults"].to_numpy(float), usuarios["NumberOfChildren"].to_numpy(float)
            x[0, cols_u.index("adults_z")] = (adultos - ad.mean()) / max(ad.std(), 1e-6)
            x[0, cols_u.index("children_z")] = (ninos - ni.mean()) / max(ni.std(), 1e-6)
            x[0, cols_u.index("mean_rating_norm")] = media_rating          # sin historial: calificación media global; log_n_train = 0
            if not prefs:
                st.info("Elija al menos una preferencia.")
            else:
                sc = modelo.predecir_matriz_completa(torch.tensor(x), torch.tensor(X_dest, dtype=torch.float32), solo_contenido_usuario=True)[0]
                st.dataframe(tabla_recs(sc, destinos, top_k, unicos=unicos), hide_index=True)
                st.caption("Para un cliente nuevo la red usa solo sus preferencias, género y composición del grupo (sin identidad ni historial).")
        with st.expander("Desempeño del recomendador"):
            k10 = {m: v["@10"] for m, v in ev["comparacion_test"].items()}
            st.dataframe(pd.DataFrame(k10).T[["precision", "recall", "ndcg", "cobertura", "gini_concentracion"]].round(4))
            e = sem["estadisticas"]["ndcg_test@10"]
            st.caption(f"Red neuronal en {sem['n_semillas']} semillas: NDCG@10 = {e['media']:.4f} ± {e['std']:.4f} ({sem['n_parametros']:,} parámetros). "
                       "Con 324 usuarios de prueba y un catálogo de 1.000 registros, las diferencias entre modelos equivalen a uno o dos aciertos "
                       "y no son concluyentes; los datos son sintéticos.")
            fd = RAIZ / "modulo3_recomendacion" / "figures"
            g = st.columns(2)
            for col_, n in zip(g, ("m3_metricas_por_k.png", "m3_cobertura_concentracion.png")):
                if (fd / n).exists():
                    col_.image(str(fd / n))
    except Exception as exc:  # noqa: BLE001
        st.error(f"No se pudo cargar el Módulo 3: {exc}")
