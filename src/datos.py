"""Carga de datos, cortes temporales y preprocesamiento comunes a todo el TF1.

Todos los notebooks del TF1 importan desde aquí, para usar exactamente
los mismos datos, cortes y preprocesamiento que el TP1.

Uso desde un notebook en notebooks/:
    import sys; sys.path.append("..")
    from src.datos import cargar_datos, separar, construir_preprocesador
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
RUTA_LIMPIO = RAIZ / "data" / "processed" / "creditos_limpio.csv"
RUTA_MODELOS = RAIZ / "models"

RANDOM_STATE = 42
TARGET = "mora_30d_6m"
COLS_ID = ["id_credito", "id_cliente"]
COLS_FECHA = ["fecha_solicitud", "fecha_desembolso"]
COLS_EXCLUIR = COLS_ID + COLS_FECHA + [TARGET]

# Mismos cortes que el TP1
CORTE_VAL = "2024-04-01"    # validation: 2024Q2 - 2024Q3
CORTE_TEST = "2024-10-01"   # test: 2024Q4


def cargar_datos(ruta=RUTA_LIMPIO):
    """Lee el CSV limpio (salida del notebook 02) con las fechas convertidas."""
    return pd.read_csv(ruta, parse_dates=COLS_FECHA)


def separar(df):
    """Devuelve un dict con X, y, fechas y clientes de train, val y test."""
    X = df.drop(columns=COLS_EXCLUIR)
    y = df[TARGET]
    fechas = df["fecha_desembolso"]
    mascaras = {
        "train": fechas < CORTE_VAL,
        "val": (fechas >= CORTE_VAL) & (fechas < CORTE_TEST),
        "test": fechas >= CORTE_TEST,
    }
    salida = {}
    for nombre, m in mascaras.items():
        salida[nombre] = {
            "X": X[m],
            "y": y[m],
            "fechas": fechas[m],
            "clientes": df.loc[m, "id_cliente"],
        }
    return salida


def columnas_por_tipo(X):
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    return num_cols, cat_cols


def construir_preprocesador(X, add_indicator=False):
    """Mismo preprocesamiento del TP1 (mediana + escalado, moda + one-hot)."""
    num_cols, cat_cols = columnas_por_tipo(X)
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=add_indicator)),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(sparse_threshold=0, transformers=[
        ("num", numeric, num_cols),
        ("cat", categorical, cat_cols),
    ])
