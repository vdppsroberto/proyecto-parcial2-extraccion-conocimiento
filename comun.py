import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier

AUTOR = "Roberto Emmanuel Martínez Reséndiz"
RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "datos"
GRAFICAS = RAIZ / "graficas"
RESULTADOS = RAIZ / "resultados"
GRAFICAS.mkdir(exist_ok=True)
RESULTADOS.mkdir(exist_ok=True)
CENTINELAS = [-999.0, 999999.9, -50.0]
SEMILLA = 42

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)


def leer(base, tabla):
    con = sqlite3.connect("file:%s?mode=ro" % (DATOS / base), uri=True)
    df = pd.read_sql("SELECT * FROM %s" % tabla, con)
    con.close()
    return df


def texto(serie, vacio="Desconocido"):
    limpio = serie.astype("string").str.strip()
    limpio = limpio.str.replace("_", " ").str.title().str.replace(" ", "_")
    return limpio.fillna(vacio)


def numero(serie, minimo=None, maximo=None):
    valores = pd.to_numeric(serie, errors="coerce")
    valores = valores.mask(valores.isin(CENTINELAS))
    if minimo is not None:
        valores = valores.mask(valores < minimo)
    if maximo is not None:
        valores = valores.mask(valores > maximo)
    return valores


def resumen_sucio(df, nombre):
    sucio = {}
    for col in df.columns:
        datos = {"vacios": int(df[col].isna().sum())}
        if df[col].dtype.kind in "if":
            datos["centinelas"] = int(df[col].isin(CENTINELAS).sum())
        else:
            texto_col = df[col].dropna().astype(str)
            datos["mal_escritos"] = int((texto_col != texto_col.str.strip()).sum())
            datos["centinelas"] = int(texto_col.isin([str(c) for c in CENTINELAS]).sum())
        sucio[col] = datos
    print("Problemas en", nombre)
    print(pd.DataFrame(sucio).T)
    return sucio


def agregar_ruido(df, columnas, proporcion=0.05, semilla=SEMILLA):
    rng = np.random.default_rng(semilla)
    copia = df.copy()
    varianzas = {}
    for col in columnas:
        sigma = proporcion * copia[col].std()
        varianzas[col] = float(sigma ** 2)
        copia[col] = copia[col] + rng.normal(0, sigma, len(copia))
    return copia, varianzas


def red_por_epocas(X_ent, y_ent, X_val, y_val, epocas, capas=(64, 32), semilla=SEMILLA):
    clases = np.unique(y_ent)
    red = MLPClassifier(hidden_layer_sizes=capas, learning_rate_init=0.001, batch_size=512,
                        alpha=1e-4, random_state=semilla)
    perdida_ent, perdida_val = [], []
    mejor, mejor_epoca, mejor_estado = np.inf, 0, None
    for epoca in range(1, epocas + 1):
        red.partial_fit(X_ent, y_ent, classes=clases)
        perdida_ent.append(log_loss(y_ent, red.predict_proba(X_ent), labels=clases))
        val = log_loss(y_val, red.predict_proba(X_val), labels=clases)
        perdida_val.append(val)
        if val < mejor:
            mejor, mejor_epoca = val, epoca
            mejor_estado = ([c.copy() for c in red.coefs_], [b.copy() for b in red.intercepts_])
    red.coefs_, red.intercepts_ = mejor_estado
    return red, perdida_ent, perdida_val, mejor_epoca


def curva_perdida(perdida_ent, perdida_val, mejor_epoca, titulo, archivo):
    fig, eje = plt.subplots(figsize=(9, 4.5))
    epocas = range(1, len(perdida_ent) + 1)
    eje.plot(epocas, perdida_ent, label="train_loss", color="#4C72B0")
    eje.plot(epocas, perdida_val, label="val_loss", color="#DD8452")
    eje.axvline(mejor_epoca, color="gray", linestyle="--", label="Mejor época (%d)" % mejor_epoca)
    eje.set_xlabel("Época")
    eje.set_ylabel("Pérdida (log loss)")
    eje.set_title(titulo)
    eje.legend()
    guardar(fig, archivo)


def guardar(fig, archivo):
    fig.tight_layout()
    fig.savefig(GRAFICAS / archivo, dpi=150)
    plt.close(fig)


def guardar_resultados(nombre, datos):
    with open(RESULTADOS / (nombre + ".json"), "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2, default=float)
