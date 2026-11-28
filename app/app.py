"""App de demostración: riesgo de mora temprana de una solicitud MYPE.

Responsable: integrante 1.
Ejecutar desde la raíz del repo:  streamlit run app/app.py

Usa el pipeline guardado por el notebook 04 (models/modelo_mora.joblib) y el
umbral de models/config.json. No reentrena nada: solo carga y predice.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.append(str(RAIZ))
from src.datos import cargar_datos, separar  # noqa: E402

st.set_page_config(page_title="Riesgo de mora MYPE", page_icon="📊", layout="centered")


@st.cache_resource
def cargar_modelo():
    modelo = joblib.load(RAIZ / "models" / "modelo_mora.joblib")
    config = json.loads((RAIZ / "models" / "config.json").read_text(encoding="utf-8"))
    return modelo, config


@st.cache_data
def valores_de_referencia():
    """Opciones de cada categórica y mediana/moda de train para los campos no mostrados."""
    X_train = separar(cargar_datos())["train"]["X"]
    defaults, opciones = {}, {}
    for col in X_train.columns:
        if pd.api.types.is_numeric_dtype(X_train[col]):
            defaults[col] = float(X_train[col].median())
        else:
            opciones[col] = sorted(X_train[col].dropna().unique().tolist())
            defaults[col] = X_train[col].mode().iloc[0]
    return defaults, opciones


modelo, config = cargar_modelo()
defaults, opciones = valores_de_referencia()
UMBRAL = config["umbral"]

st.title("Riesgo de mora temprana")
st.caption("Apoyo al comité de créditos · probabilidad de superar 30 días de atraso en los primeros 6 meses. "
           f"Modelo: {config['version']} · umbral {UMBRAL:.2f}. Datos sintéticos: uso académico.")

if config["version"] != "final-TF1":
    st.warning("Se está usando el modelo provisional. Volver a cargar la app cuando esté el modelo final.")

with st.form("solicitud"):
    st.subheader("Cliente y negocio")
    c1, c2 = st.columns(2)
    edad = c1.number_input("Edad", 18, 80, int(defaults["edad"]))
    region = c2.selectbox("Región", opciones["region"])
    rubro = c1.selectbox("Rubro", opciones["rubro"])
    canal = c2.selectbox("Canal de captación", opciones["canal_captacion"])
    antig = c1.number_input("Antigüedad del negocio (meses)", 0, 600, int(defaults["antiguedad_negocio_meses"]))
    previos = c2.number_input("Créditos previos en la entidad", 0, 20, 0)
    ingreso = c1.number_input("Ingreso mensual declarado (S/)", 0.0, 200000.0, defaults["ingreso_mensual_declarado"], step=100.0)
    gasto = c2.number_input("Gasto mensual declarado (S/)", 0.0, 200000.0, defaults["gasto_mensual_declarado"], step=100.0)

    st.subheader("Historial en el sistema financiero")
    c3, c4 = st.columns(2)
    sin_historial = c3.checkbox("Sin historial crediticio")
    score = c4.number_input("Score de buró", 300, 950, int(defaults["score_buro"]), disabled=sin_historial)
    calif = c3.selectbox("Calificación SBS", opciones["calificacion_sbs"],
                         index=opciones["calificacion_sbs"].index("Normal"))
    atraso = c4.number_input("Máx. días de atraso (12 meses)", 0, 365, 0)
    entidades = c3.number_input("Entidades con deuda", 0, 20, int(defaults["num_entidades_sistema"]))
    deuda = c4.number_input("Deuda total en el sistema (S/)", 0.0, 1_000_000.0, defaults["deuda_total_sistema"], step=500.0)
    consultas = c3.number_input("Consultas al buró (6 meses)", 0, 50, int(defaults["num_consultas_buro_6m"]))

    st.subheader("Solicitud")
    c5, c6 = st.columns(2)
    monto = c5.number_input("Monto solicitado (S/)", 500.0, 60000.0, defaults["monto_solicitado"], step=500.0)
    garantia = c6.selectbox("¿Tiene garantía?", opciones["tiene_garantia"])

    enviado = st.form_submit_button("Estimar riesgo", type="primary")

if enviado:
    if calif == "Sin historial":
        sin_historial = True
    fila = dict(defaults)  # campos no mostrados: mediana o moda de train
    fila.update({
        "edad": edad, "region": region, "rubro": rubro, "canal_captacion": canal,
        "antiguedad_negocio_meses": antig, "num_creditos_previos_entidad": previos,
        "cliente_recurrente": "Si" if previos > 0 else "No",
        "ingreso_mensual_declarado": ingreso, "gasto_mensual_declarado": gasto,
        "score_buro": np.nan if sin_historial else score,
        "calificacion_sbs": "Sin historial" if sin_historial else calif,
        "max_dias_atraso_12m": atraso, "num_entidades_sistema": entidades,
        "deuda_total_sistema": deuda, "num_consultas_buro_6m": consultas,
        "monto_solicitado": monto, "tiene_garantia": garantia,
    })
    for col in fila:  # indicadores de faltante: 0 salvo el score sin historial
        if col.endswith("_faltante"):
            fila[col] = 0
    if "score_buro_faltante" in fila:
        fila["score_buro_faltante"] = int(sin_historial)

    entrada = pd.DataFrame([fila])[config["columnas"]]
    proba = float(modelo.predict_proba(entrada)[:, 1][0])

    st.divider()
    st.metric("Probabilidad estimada de mora", f"{proba:.1%}")
    if proba >= UMBRAL:
        st.error(f"Riesgo alto (≥ {UMBRAL:.0%}): derivar a revisión del comité "
                 "(ajustar monto o plazo, pedir garantía o evaluar con más detalle).")
    else:
        st.success(f"Riesgo bajo (< {UMBRAL:.0%}): continuar con la evaluación habitual.")
    st.caption("La decisión final es del comité de créditos. El modelo es un apoyo, no reemplaza su criterio.")
