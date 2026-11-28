"""Limpieza reutilizable del dataset crudo (versión script del notebook 02).

Reproduce exactamente la sección 4.10 del notebook 02: mismas funciones, mismas
reglas y mismo orden. Solo se reorganizó para usarla fuera del notebook.

Uso:
    from src.limpieza import limpiar
    df_limpio = limpiar(pd.read_csv("data/raw/creditos_mype.csv"))

Desde la raíz del repo, para regenerar el CSV limpio y verificarlo:
    python -m src.limpieza

Nada de aquí aprende de los datos (sin medianas ni modas): la imputación, el
escalado y la codificación siguen dentro del pipeline del modelo, ajustados
solo con train.
"""
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RUTA_CRUDO = RAIZ / "data" / "raw" / "creditos_mype.csv"
RUTA_LIMPIO = RAIZ / "data" / "processed" / "creditos_limpio.csv"

# --- Constantes del notebook 02 ----------------------------------------------
TARGET = "mora_30d_6m"
FECHAS = ["fecha_solicitud", "fecha_desembolso"]
IDS = ["id_credito", "id_cliente"]
ENTEROS = [
    "edad", "num_dependientes", "antiguedad_negocio_meses",
    "num_creditos_previos_entidad", "max_dias_atraso_12m",
    "num_entidades_sistema", "num_consultas_buro_6m", "plazo_meses",
    "num_gestiones_cobranza", TARGET,
]
REALES = [
    "ingreso_mensual_declarado", "gasto_mensual_declarado", "score_buro",
    "deuda_total_sistema", "monto_solicitado", "monto_aprobado",
    "tasa_interes_anual", "cuota_mensual",
]
MAPAS = {
    "region": {
        "lima": "Lima", "lima metropolitana": "Lima", "piura": "Piura",
        "arequipa": "Arequipa", "la libertad": "La Libertad", "junin": "Junin",
        "cusco": "Cusco", "cuzco": "Cusco", "lambayeque": "Lambayeque",
        "puno": "Puno", "loreto": "Loreto",
    },
    "rubro": {
        "comercio": "Comercio", "comerc.": "Comercio", "servicio": "Servicios",
        "servicios": "Servicios", "agro": "Agropecuario", "agropecuario": "Agropecuario",
        "produccion": "Produccion", "transporte": "Transporte",
    },
    "sexo": {"f": "Femenino", "femenino": "Femenino", "m": "Masculino", "masculino": "Masculino"},
}
FUGA_CONFIRMADA = ["num_gestiones_cobranza", "estado_credito_corte"]
CONDICIONES_FINALES = ["monto_aprobado", "plazo_meses", "tasa_interes_anual", "cuota_mensual"]
EXCLUIR_SALIDA = FUGA_CONFIRMADA + CONDICIONES_FINALES
COLS_INDICADOR = ["score_buro", "antiguedad_negocio_meses", "ingreso_mensual_declarado",
                  "gasto_mensual_declarado", "nivel_educativo", "telefono_verificado"]


def categoricas(datos):
    """Columnas de texto que no son ids, fechas ni numéricas (igual que en el 02)."""
    return [c for c in datos.columns if c not in IDS + FECHAS + ENTEROS + REALES]


# --- 4.1 Tipos ---------------------------------------------------------------
def convertir_fecha(serie):
    texto = serie.astype("string").str.strip()
    iso = pd.to_datetime(texto.where(texto.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)),
                         format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(texto.where(texto.str.fullmatch(r"\d{2}/\d{2}/\d{4}", na=False)),
                         format="%d/%m/%Y", errors="coerce")
    return iso.fillna(dmy)


def convertir_tipos(datos):
    salida = datos.copy(deep=True)
    for col in FECHAS:
        salida[col] = convertir_fecha(salida[col])
    texto = salida["ingreso_mensual_declarado"].astype("string").str.strip()
    moneda = texto.str.fullmatch(r"S/\s*\d{1,3}(?:,\d{3})*\.\d{2}", na=False)
    texto.loc[moneda] = (texto.loc[moneda].str.replace("S/", "", regex=False)
                         .str.replace(",", "", regex=False).str.strip())
    salida["ingreso_mensual_declarado"] = texto
    for col in ENTEROS + REALES:
        valores = pd.to_numeric(salida[col], errors="coerce")
        if col in ENTEROS:
            if (valores.notna() & valores.mod(1).ne(0)).any():
                raise ValueError(f"{col}: hay valores fraccionarios; revisar sin redondear.")
            salida[col] = valores.astype("Int64")
        else:
            salida[col] = valores.astype("float64")
    for col in IDS + categoricas(datos):
        salida[col] = salida[col].astype("string")
    return salida


# --- 4.3 Categorías ----------------------------------------------------------
def clave_categoria(valor):
    if pd.isna(valor):
        return pd.NA
    texto = unicodedata.normalize("NFKD", str(valor).strip().casefold())
    return " ".join("".join(c for c in texto if not unicodedata.combining(c)).split())


def unificar_categorias(datos):
    salida = datos.copy(deep=True)
    for col in categoricas(datos):
        salida[col] = salida[col].str.strip().replace("", pd.NA)
    for col, mapa in MAPAS.items():
        claves = salida[col].map(clave_categoria)
        desconocidas = salida.loc[salida[col].notna() & ~claves.isin(mapa), col].unique()
        if len(desconocidas):
            raise ValueError(f"Categorías no documentadas en {col}: {desconocidas}")
        salida[col] = claves.map(mapa).astype("string")
    return salida


# --- 4.5 Valores imposibles --------------------------------------------------
def mascaras_invalidos(datos):
    reglas = {
        "edad": ~datos["edad"].between(18, 120),
        "antiguedad_negocio_meses": datos["antiguedad_negocio_meses"].lt(0),
        "plazo_meses": datos["plazo_meses"].le(0),
        "score_buro": ~datos["score_buro"].between(300, 950),
        "tasa_interes_anual": datos["tasa_interes_anual"].le(0),
    }
    for col in ["ingreso_mensual_declarado", "monto_solicitado", "monto_aprobado", "cuota_mensual"]:
        reglas[col] = datos[col].le(0)
    for col in ["gasto_mensual_declarado", "deuda_total_sistema", "num_dependientes",
                "num_creditos_previos_entidad", "max_dias_atraso_12m", "num_entidades_sistema",
                "num_consultas_buro_6m", "num_gestiones_cobranza"]:
        reglas[col] = datos[col].lt(0)
    return {col: (mascara & datos[col].notna()).fillna(False) for col, mascara in reglas.items()}


# --- 4.10 Limpieza completa --------------------------------------------------
def limpiar_con_auditoria(datos):
    """Igual que limpiar() del notebook 02: devuelve (salida, corregido, bitácora)."""
    bitacora = [{"accion": "eliminar_copias_exactas", "variable": "fila_completa",
                 "cantidad": int(datos.duplicated().sum())}]
    salida = datos.drop_duplicates(keep="first").copy(deep=True)
    if salida[IDS].isna().any().any() or salida["id_credito"].duplicated().any():
        raise ValueError("Identificadores ausentes o versiones diferentes de un crédito.")
    originales = salida.copy(deep=True)
    salida = convertir_tipos(salida)
    if (originales.notna() & salida.isna()).any().any():
        raise ValueError("La conversión creó nulos no documentados: revisar la entrada.")
    if not salida[TARGET].isin([0, 1]).all():
        raise ValueError("El objetivo debe ser observado y binario; no se imputa.")
    antes_categorias = salida.copy(deep=True)
    salida = unificar_categorias(salida)
    for col in MAPAS:
        bitacora.append({"accion": "unificar_categoria", "variable": col,
                         "cantidad": int(antes_categorias[col].ne(salida[col]).fillna(False).sum())})
    fraccion = salida["tasa_interes_anual"].between(0, 1, inclusive="neither")
    salida.loc[fraccion, "tasa_interes_anual"] = (salida.loc[fraccion, "tasa_interes_anual"] * 100).round(6)
    bitacora.append({"accion": "convertir_fraccion_a_porcentaje", "variable": "tasa_interes_anual",
                     "cantidad": int(fraccion.sum())})
    for col, mascara in mascaras_invalidos(salida).items():
        if mascara.any():
            bitacora.append({"accion": "marcar_invalido_como_nulo", "variable": col,
                             "cantidad": int(mascara.sum())})
            salida.loc[mascara, col] = pd.NA if col in ENTEROS else np.nan
    for col in COLS_INDICADOR:
        salida[f"{col}_faltante"] = salida[col].isna().astype("int64")
    corregido = salida.copy(deep=True)
    for col in EXCLUIR_SALIDA:
        bitacora.append({"accion": "excluir_columna", "variable": col, "cantidad": len(salida)})
    salida = salida.drop(columns=EXCLUIR_SALIDA).reset_index(drop=True)
    return salida, corregido.reset_index(drop=True), pd.DataFrame(bitacora)


def limpiar(datos):
    """Devuelve solo el dataset limpio (lo que se guarda en creditos_limpio.csv)."""
    salida, _, _ = limpiar_con_auditoria(datos)
    return salida


def guardar(datos, ruta=RUTA_LIMPIO):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    datos.to_csv(ruta, index=False, encoding="utf-8", date_format="%Y-%m-%d")


# --- Ejecución directa: regenerar y verificar contra el notebook 02 ----------
if __name__ == "__main__":
    limpio = limpiar(pd.read_csv(RUTA_CRUDO))
    print(f"Limpieza: {len(limpio):,} créditos y {limpio.shape[1]} columnas")

    if RUTA_LIMPIO.is_file():
        esperado = pd.read_csv(RUTA_LIMPIO)
        temporal = RUTA_LIMPIO.with_name("_verificacion.csv")
        guardar(limpio, temporal)
        nuevo = pd.read_csv(temporal)
        temporal.unlink()
        pd.testing.assert_frame_equal(nuevo, esperado)
        print("OK: coincide exactamente con el CSV generado por el notebook 02.")
    else:
        guardar(limpio)
        print(f"Guardado: {RUTA_LIMPIO.relative_to(RAIZ)}")
