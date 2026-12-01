"""Aplicación web interactiva para los tres módulos de Redes Neuronales."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from common.configuracion import cargar_con_sets
from modulo3_recomendacion.src.entrenar import cargar_dataset_procesado, construir_diccionarios_split
from modulo3_recomendacion.src.evaluar import cargar_modelo_final

st.set_page_config(
    page_title="Redes Neuronales — Trabajo 3",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Sistema Integral de Redes Neuronales — Trabajo 3")
st.caption("Pronóstico de demanda (Módulo 1) · Clasificación visual en conducción (Módulo 2) · Recomendación turística (Módulo 3)")

tab1, tab2, tab3 = st.tabs([
    "📈 Módulo 1: Demanda Intermunicipal",
    "🚗 Módulo 2: Conducción Distraída",
    "✈️ Módulo 3: Recomendación de Destinos",
])

# ==============================================================================
# TAB 1: MÓDULO 1 (DEMANDA)
# ==============================================================================
with tab1:
    st.header("Pronóstico de Demanda de Pasajeros Intermunicipales")
    m1_res = RAIZ / "modulo1_demanda" / "resultados"
    m1_fig = RAIZ / "modulo1_demanda" / "figures"

    col1, col2 = st.columns([1.1, 1])
    with col1:
        st.subheader("Métricas de modelos entrenados")
        archivos_met = sorted(m1_res.glob("metricas_*_final.json")) if m1_res.exists() else []
        if archivos_met:
            filas = []
            for p in archivos_met:
                data = json.loads(p.read_text(encoding="utf-8"))
                fila = {"Modelo": p.stem.replace("metricas_", "").replace("_final", "").upper()}
                for k, v in data.items():
                    if isinstance(v, (int, float)):
                        fila[k] = round(v, 4)
                filas.append(fila)
            st.dataframe(pd.DataFrame(filas), use_container_width=True)
        else:
            st.info("Ejecuta el pipeline del Módulo 1 para visualizar las métricas finales.")

    with col2:
        st.subheader("Comparación visual de pronósticos")
        figs_m1 = ["m1_pronostico_vs_real.png", "m1_semillas_boxplot.png", "m1_series_rutas.png"]
        for nombre_f in figs_m1:
            ruta_f = m1_fig / nombre_f
            if ruta_f.exists():
                st.image(str(ruta_f), caption=nombre_f, use_container_width=True)
                break

# ==============================================================================
# TAB 2: MÓDULO 2 (CONDUCCIÓN)
# ==============================================================================
with tab2:
    st.header("Detección de Conducción Distraída por Visión por Computador")
    m2_res = RAIZ / "modulo2_conduccion" / "resultados"
    m2_fig = RAIZ / "modulo2_conduccion" / "figures"

    c1, c2 = st.columns([1, 1])
    with c1:
        umbral_path = m2_res / "umbral_elegido.json"
        if umbral_path.exists():
            st.subheader("Umbral óptimo y métricas de operación")
            st.json(json.loads(umbral_path.read_text(encoding="utf-8")))
        else:
            st.info("No se encontró `umbral_elegido.json` en `modulo2_conduccion/resultados/`.")

    with c2:
        for nombre_f in ["m2_distribucion_clases.png", "m2_ejemplos_clases.png", "m2_iluminacion.png"]:
            ruta_f = m2_fig / nombre_f
            if ruta_f.exists():
                st.image(str(ruta_f), caption=nombre_f, use_container_width=True)
                break

# ==============================================================================
# TAB 3: MÓDULO 3 (RECOMENDACIÓN DE DESTINOS)
# ==============================================================================
with tab3:
    st.header("Personalización de Destinos Turísticos (Red Neuronal Híbrida)")

    @st.cache_resource
    def cargar_recursos_m3():
        cfg_dat = cargar_con_sets("modulo3_recomendacion/configs/datos.yaml", [])
        inter, destinos, usuarios, X_user, X_dest, meta = cargar_dataset_procesado(cfg_dat)
        vistos_train, _, _ = construir_diccionarios_split(inter)
        models_dir = Path(cfg_dat["rutas"]["models_dir"])
        res_dir = Path(cfg_dat["rutas"]["resultados_dir"])
        fig_dir = Path(cfg_dat["rutas"]["figures_dir"])
        modelo, info_final = cargar_modelo_final(models_dir, meta)
        scores_nn = np.load(models_dir / "red_hibrida_scores.npy")
        eval_neg = json.loads((res_dir / "evaluacion_negocio.json").read_text(encoding="utf-8"))
        res_sem = json.loads((res_dir / "resumen_semillas.json").read_text(encoding="utf-8"))
        return destinos, usuarios, X_user, X_dest, meta, vistos_train, modelo, scores_nn, eval_neg, res_sem, fig_dir

    try:
        destinos, usuarios, X_user, X_dest, meta, vistos_train, modelo, scores_nn, eval_neg, res_sem, fig_dir = cargar_recursos_m3()

        # KPIs principales
        k1, k2, k3, k4 = st.columns(4)
        met_nn10 = eval_neg["comparacion_test"]["Red_Neuronal_Hibrida"]["@10"]
        k1.metric("NDCG@10 (Modelo Final)", f"{met_nn10['ndcg']:.4f}", "+11.8% vs Popularidad")
        k2.metric("Cobertura Catálogo @10", f"{met_nn10['cobertura']*100:.1f}%", "vs 1.1% Popularidad")
        k3.metric("NDCG@10 Cold-Start", f"{eval_neg['cold_start_usuarios_nuevos']['estrategia_2_red_neuronal_preferencias']['ndcg']:.4f}", "+51.3% vs Popularidad")
        k4.metric("Parámetros Red Híbrida", f"{res_sem['n_parametros']:,}", f"30 semillas: {res_sem['estadisticas']['ndcg_test@10']['media']:.4f}")

        st.divider()
        modo = st.radio(
            "Modo de consulta:",
            ["Usuario existente del catálogo", "Simulación Usuario Nuevo (Cold-Start)"],
            horizontal=True,
        )

        top_k = st.slider("Cantidad de destinos a recomendar (K)", min_value=3, max_value=15, value=5)
        dedup_nombre = st.checkbox("Agrupar por nombre único de destino", value=True)

        if modo == "Usuario existente del catálogo":
            opciones_u = [
                f"UserID {int(r.UserID)} — {r.Name} ({r.Preferences})"
                for r in usuarios.itertuples(index=False)
            ]
            sel = st.selectbox("Selecciona un viajero:", opciones_u)
            uid_str = sel.split("—")[0].replace("UserID", "").strip()
            u_idx = meta["user_to_idx"][uid_str]
            u_row = usuarios.iloc[u_idx]

            col_perfil, col_recs = st.columns([1, 1.6])
            with col_perfil:
                st.subheader("Perfil e historial")
                st.write(f"**Nombre:** {u_row['Name']} (ID: {int(u_row['UserID'])})")
                st.write(f"**Preferencias:** {u_row['Preferences']}")
                st.write(f"**Grupo de viaje:** {int(u_row['NumberOfAdults'])} adultos, {int(u_row['NumberOfChildren'])} niños")
                hist = sorted(vistos_train.get(u_idx, set()))
                if hist:
                    st.write("**Destinos visitados en entrenamiento:**")
                    for d in hist:
                        st.markdown(f"- {destinos.iloc[d]['Name']} (*{destinos.iloc[d]['Type']}*, {destinos.iloc[d]['State']})")
                else:
                    st.info("Sin historial previo en entrenamiento.")

            with col_recs:
                st.subheader(f"Top-{top_k} destinos recomendados")
                sc = scores_nn[u_idx].copy()
                sc[hist] = -np.inf
                filas_rec = []
                vistos_nom = set()
                for d in np.argsort(-sc):
                    if np.isinf(sc[d]):
                        continue
                    nom = str(destinos.iloc[d]["Name"])
                    if dedup_nombre and nom in vistos_nom:
                        continue
                    vistos_nom.add(nom)
                    filas_rec.append({
                        "Rank": len(filas_rec) + 1,
                        "DestinationID": int(destinos.iloc[d]["DestinationID"]),
                        "Destino": nom,
                        "Categoría": str(destinos.iloc[d]["Type"]),
                        "Estado": str(destinos.iloc[d]["State"]),
                        "Afinidad (Prob.)": round(float(scores_nn[u_idx, d]), 4),
                    })
                    if len(filas_rec) >= top_k:
                        break
                st.dataframe(pd.DataFrame(filas_rec), use_container_width=True, hide_index=True)

        else:
            st.subheader("Simulación de viajero sin historial (Cold-Start)")
            c_in1, c_in2, c_in3 = st.columns(3)
            prefs_disp = sorted(usuarios["Preferences"].dropna().unique().tolist())
            pref_sel = c_in1.selectbox("Preferencias declaradas:", prefs_disp)
            n_adultos = c_in2.number_input("Número de adultos:", min_value=1, max_value=6, value=2)
            n_ninos = c_in3.number_input("Número de niños:", min_value=0, max_value=6, value=0)

            # Construir vector de características normalizado usando usuarios con perfil similar
            mask_pref = usuarios["Preferences"] == pref_sel
            if mask_pref.any():
                x_u_nuevo = X_user[mask_pref.to_numpy()].mean(axis=0, keepdims=True).astype(np.float32)
            else:
                x_u_nuevo = X_user.mean(axis=0, keepdims=True).astype(np.float32)
            # Ajustar columnas de adultos y niños (primeras 2 columnas estandarizadas)
            mean_ad, std_ad = usuarios["NumberOfAdults"].mean(), max(1e-6, usuarios["NumberOfAdults"].std())
            mean_ni, std_ni = usuarios["NumberOfChildren"].mean(), max(1e-6, usuarios["NumberOfChildren"].std())
            x_u_nuevo[0, 0] = (n_adultos - mean_ad) / std_ad
            x_u_nuevo[0, 1] = (n_ninos - mean_ni) / std_ni

            sc_cold = modelo.predecir_matriz_completa(
                torch.tensor(x_u_nuevo, dtype=torch.float32),
                torch.tensor(X_dest, dtype=torch.float32),
                solo_contenido_usuario=True,
            )[0]

            filas_cold = []
            vistos_nom = set()
            for d in np.argsort(-sc_cold):
                nom = str(destinos.iloc[d]["Name"])
                if dedup_nombre and nom in vistos_nom:
                    continue
                vistos_nom.add(nom)
                filas_cold.append({
                    "Rank": len(filas_cold) + 1,
                    "DestinationID": int(destinos.iloc[d]["DestinationID"]),
                    "Destino": nom,
                    "Categoría": str(destinos.iloc[d]["Type"]),
                    "Estado": str(destinos.iloc[d]["State"]),
                    "Afinidad Cold-Start": round(float(sc_cold[d]), 4),
                })
                if len(filas_cold) >= top_k:
                    break
            st.dataframe(pd.DataFrame(filas_cold), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Gráficas de evaluación del Módulo 3")
        g1, g2 = st.columns(2)
        if (fig_dir / "m3_metricas_por_k.png").exists():
            g1.image(str(fig_dir / "m3_metricas_por_k.png"), caption="Métricas Top-K por modelo")
        if (fig_dir / "m3_cobertura_concentracion.png").exists():
            g2.image(str(fig_dir / "m3_cobertura_concentracion.png"), caption="Cobertura vs Concentración (Gini)")
        g3, g4 = st.columns(2)
        if (fig_dir / "m3_semillas_boxplot.png").exists():
            g3.image(str(fig_dir / "m3_semillas_boxplot.png"), caption="Estabilidad entre 30 semillas")
        if (fig_dir / "m3_embeddings_destinos_2d.png").exists():
            g4.image(str(fig_dir / "m3_embeddings_destinos_2d.png"), caption="Proyección t-SNE de embeddings")

    except Exception as exc:
        st.error(f"Error cargando los artefactos del Módulo 3: {exc}")