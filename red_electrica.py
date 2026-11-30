import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from comun import (AUTOR, SEMILLA, agregar_ruido, curva_perdida, guardar, guardar_resultados, leer, numero,
                   red_por_epocas, resumen_sucio, texto)

BASE = "smart_grid_energy.db"
MUESTRA = 400000
CLASES = ["Nominal (0)", "Elevada (1)", "Crítica (2)"]
INDUSTRIALES = ["Norte_Industrial", "Bajio_Manufactura"]
inicio = time.time()
print("Autor:", AUTOR)

sub = leer(BASE, "subestaciones")
clima = leer(BASE, "telemetria_clima")
lect = leer(BASE, "lecturas_medidores")
resultado = {"filas_originales": {"subestaciones": len(sub), "telemetria_clima": len(clima), "lecturas_medidores": len(lect)}}
resultado["sucio"] = {
    "subestaciones": resumen_sucio(sub, "subestaciones"),
    "telemetria_clima": resumen_sucio(clima, "telemetria_clima"),
    "lecturas_medidores": resumen_sucio(lect, "lecturas_medidores"),
}
voltaje_crudo = pd.to_numeric(lect["voltaje_v"], errors="coerce")

dup = {"telemetria_clima": int(clima["clima_id"].duplicated().sum()), "lecturas_medidores": int(lect["lectura_id"].duplicated().sum())}
clima = clima.drop_duplicates(subset="clima_id")
lect = lect.drop_duplicates(subset="lectura_id")
resultado["duplicados_quitados"] = dup
print("Duplicados quitados:", dup)

sub["zona"] = texto(sub["zona"])
clima["zona"] = texto(clima["zona"], vacio=None)
clima["temperatura_c"] = numero(clima["temperatura_c"], minimo=-30, maximo=60)
clima["humedad_pct"] = numero(clima["humedad_pct"], minimo=0, maximo=100)
sin_zona_clima = int(clima["zona"].isna().sum())
clima = clima.dropna(subset=["zona"])
clima = clima.groupby(["zona", "hora_idx"], as_index=False)[["temperatura_c", "humedad_pct", "velocidad_viento"]].mean()
resultado["clima_sin_zona_quitados"] = sin_zona_clima

zona_sub = sub.set_index("substation_id")["zona"]
lect["zona"] = texto(lect["zona"], vacio=None)
zonas_vacias = int(lect["zona"].isna().sum())
lect["zona"] = lect["zona"].fillna(lect["substation_id"].map(zona_sub))
resultado["zonas_recuperadas"] = zonas_vacias
lect["voltaje_v"] = numero(lect["voltaje_v"], minimo=150, maximo=300)
lect["corriente_a"] = numero(lect["corriente_a"], minimo=0, maximo=1000)
lect["factor_potencia"] = numero(lect["factor_potencia"], minimo=0, maximo=1)
imputados = {}
for col in ["voltaje_v", "corriente_a", "factor_potencia"]:
    imputados[col] = int(lect[col].isna().sum())
    lect[col] = lect.groupby("substation_id")[col].transform(lambda s: s.fillna(s.median()))
resultado["imputados_lecturas"] = imputados

df = lect.merge(sub[["substation_id", "capacidad_mw", "anio_instalacion"]], on="substation_id", how="left")
df = df.merge(clima, on=["zona", "hora_idx"], how="left")
imputados_clima = {c: int(df[c].isna().sum()) for c in ["temperatura_c", "humedad_pct", "velocidad_viento"]}
df["hora_dia"] = df["hora_idx"] % 24
for col in ["temperatura_c", "humedad_pct", "velocidad_viento"]:
    df[col] = df.groupby(["zona", "hora_dia"])[col].transform(lambda s: s.fillna(s.median()))
resultado["imputados_clima"] = imputados_clima
df["antiguedad_anios"] = 2026 - df["anio_instalacion"]
df["antes_2005"] = (df["anio_instalacion"] < 2005).astype(int)

p70, p95 = df["consumo_kwh"].quantile([0.70, 0.95])
df["estado_carga"] = np.select([df["consumo_kwh"] > p95, df["consumo_kwh"] > p70], [2, 1], 0)
resultado["cortes_consumo"] = {"p70": float(p70), "p95": float(p95)}
resultado["filas_limpias"] = len(df)
resultado["clases"] = df["estado_carga"].value_counts().sort_index().to_dict()
print("Lecturas limpias:", len(df), "cortes de consumo p70 y p95:", round(p70, 2), round(p95, 2))

fig, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
ejes[0].hist(voltaje_crudo.dropna(), bins=60, color="#C44E52")
ejes[0].set_yscale("log")
ejes[0].set_title("Voltaje antes del ETL")
ejes[0].set_xlabel("Volts")
ejes[0].set_ylabel("Lecturas (escala log)")
ejes[1].hist(df["voltaje_v"], bins=60, color="#4C72B0")
ejes[1].set_title("Voltaje después del ETL")
ejes[1].set_xlabel("Volts")
ejes[1].set_ylabel("Lecturas")
guardar(fig, "red-1-etl-voltaje.png")

numericas = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c", "humedad_pct", "velocidad_viento",
             "capacidad_mw", "antiguedad_anios", "hora_dia"]
categoricas = ["zona"]
resultado["medias_por_clase"] = df.groupby("estado_carga")[numericas].mean().round(3).to_dict()
resultado["clase_por_zona"] = pd.crosstab(df["zona"], df["estado_carga"], normalize="index").round(4).to_dict()
print(df.groupby("estado_carga")[numericas].mean().round(2).T)

fig, ejes = plt.subplots(2, 2, figsize=(13, 8))
ejes[0, 0].hist(df["consumo_kwh"], bins=80, color="#8C8C8C")
ejes[0, 0].axvline(p70, color="#DD8452", linestyle="--", label="p70 = %.0f kWh" % p70)
ejes[0, 0].axvline(p95, color="#C44E52", linestyle="--", label="p95 = %.0f kWh" % p95)
ejes[0, 0].set_title("Consumo y cortes de las tres clases")
ejes[0, 0].set_xlabel("kWh")
ejes[0, 0].legend()
pd.crosstab(df["zona"], df["estado_carga"], normalize="index").mul(100).plot(kind="bar", stacked=True, ax=ejes[0, 1], rot=20,
                                                                              color=["#55A868", "#DD8452", "#C44E52"])
ejes[0, 1].set_title("Estado de carga por zona")
ejes[0, 1].set_ylabel("%")
ejes[0, 1].legend(CLASES, fontsize=8)
muestra_graf = df.sample(200000, random_state=SEMILLA)
sns.boxplot(data=muestra_graf, x="estado_carga", y="corriente_a", ax=ejes[1, 0], showfliers=False, hue="estado_carga", legend=False, palette="Set2")
ejes[1, 0].set_xticks([0, 1, 2], CLASES)
ejes[1, 0].set_xlabel("")
ejes[1, 0].set_title("Corriente por estado de carga")
sns.boxplot(data=muestra_graf, x="estado_carga", y="temperatura_c", ax=ejes[1, 1], showfliers=False, hue="estado_carga", legend=False, palette="Set2")
ejes[1, 1].set_xticks([0, 1, 2], CLASES)
ejes[1, 1].set_xlabel("")
ejes[1, 1].set_title("Temperatura por estado de carga")
guardar(fig, "red-2-caracterizacion.png")

muestra, _ = train_test_split(df, train_size=MUESTRA, stratify=df["estado_carga"], random_state=SEMILLA)
X = pd.get_dummies(muestra[numericas + categoricas], columns=categoricas, dtype=float)
y = muestra["estado_carga"].to_numpy()
info = muestra[["zona", "temperatura_c", "antes_2005"]].reset_index(drop=True)
indices = np.arange(len(muestra))
i_ent, i_tmp = train_test_split(indices, test_size=0.3, stratify=y, random_state=SEMILLA)
i_val, i_pru = train_test_split(i_tmp, test_size=0.5, stratify=y[i_tmp], random_state=SEMILLA)
X_ent, X_val, X_pru = X.iloc[i_ent], X.iloc[i_val], X.iloc[i_pru]
y_ent, y_val, y_pru = y[i_ent], y[i_val], y[i_pru]
info_pru = info.iloc[i_pru].reset_index(drop=True)
ruidosas = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c", "humedad_pct", "velocidad_viento"]
X_ent, varianzas = agregar_ruido(X_ent, ruidosas)
resultado["ruido_varianzas"] = varianzas
resultado["tamanos"] = {"entrenamiento": len(X_ent), "validacion": len(X_val), "prueba": len(X_pru)}
escala = StandardScaler().fit(X_ent)
E_ent, E_val, E_pru = escala.transform(X_ent), escala.transform(X_val), escala.transform(X_pru)

logistica = LogisticRegression(max_iter=300, random_state=SEMILLA).fit(E_ent, y_ent)
xgb = XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=6, subsample=0.9, colsample_bytree=0.9,
                    tree_method="hist", objective="multi:softprob", eval_metric="mlogloss", random_state=SEMILLA, n_jobs=-1)
xgb.fit(X_ent, y_ent, eval_set=[(X_ent, y_ent), (X_val, y_val)], verbose=False)
historia = xgb.evals_result()
mejor_arbol = int(np.argmin(historia["validation_1"]["mlogloss"])) + 1
red, p_ent, p_val, mejor_epoca = red_por_epocas(E_ent, y_ent, E_val, y_val, epocas=150)
curva_perdida(p_ent, p_val, mejor_epoca, "Red neuronal en red eléctrica: train_loss contra val_loss (150 épocas)", "red-3-red-perdida.png")
print("Iteraciones logistica:", int(logistica.n_iter_[0]), "mejor arbol:", mejor_arbol, "mejor epoca red:", mejor_epoca)

predicciones = {
    "Regresión logística": logistica.predict(E_pru),
    "XGBoost": xgb.predict(X_pru),
    "Red neuronal": red.predict(E_pru),
}
metricas = {}
for n, p in predicciones.items():
    metricas[n] = {"accuracy": accuracy_score(y_pru, p), "macro_f1": f1_score(y_pru, p, average="macro"),
                   "recall_critica": recall_score(y_pru, p, labels=[2], average=None)[0],
                   "precision_critica": precision_score(y_pru, p, labels=[2], average=None, zero_division=0)[0]}
resultado["metricas"] = metricas
print(pd.DataFrame(metricas).T.round(4))
fig, ejes = plt.subplots(1, 3, figsize=(16, 4.5))
for eje, (nombre, p) in zip(ejes, predicciones.items()):
    sns.heatmap(confusion_matrix(y_pru, p), annot=True, fmt="d", cmap="Blues", cbar=False, ax=eje, xticklabels=CLASES, yticklabels=CLASES)
    eje.set_title("%s (macro F1 %.3f)" % (nombre, metricas[nombre]["macro_f1"]))
    eje.set_xlabel("Predicción")
    eje.set_ylabel("Real")
guardar(fig, "red-4-matrices.png")

pred_red = predicciones["Red neuronal"]
caliente = (info_pru["temperatura_c"] > 30) & info_pru["zona"].isin(INDUSTRIALES)
c1 = {}
for nombre_grupo, mascara in [("Calor > 30 C en zona industrial", caliente.to_numpy()), ("Todas las lecturas de prueba", np.ones(len(y_pru), bool))]:
    yt, yp = y_pru[mascara], pred_red[mascara]
    c1[nombre_grupo] = {"lecturas": int(mascara.sum()), "criticas_reales": int((yt == 2).sum()),
                        "recall": float(recall_score(yt, yp, labels=[2], average=None)[0]),
                        "precision": float(precision_score(yt, yp, labels=[2], average=None, zero_division=0)[0])}
resultado["c1"] = c1
print("C1:", c1)
fig, eje = plt.subplots(figsize=(6, 5))
sns.heatmap(confusion_matrix(y_pru[caliente.to_numpy()], pred_red[caliente.to_numpy()], labels=[0, 1, 2]), annot=True, fmt="d",
            cmap="Reds", cbar=False, ax=eje, xticklabels=CLASES, yticklabels=CLASES)
eje.set_title("Red neuronal con más de 30 °C en zonas industriales")
eje.set_xlabel("Predicción")
eje.set_ylabel("Real")
guardar(fig, "red-5-c1-calor.png")

fisicas = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c"]
dos = df[df["estado_carga"].isin([0, 1])].sample(300000, random_state=SEMILLA)
Z = StandardScaler().fit_transform(dos[fisicas])
pca = PCA(n_components=4, random_state=SEMILLA).fit(Z)
cargas = pd.DataFrame(pca.components_.T, index=fisicas, columns=["PC%d" % (i + 1) for i in range(4)])
puntajes = pca.transform(Z)
separa = {}
for i in range(4):
    a = puntajes[dos["estado_carga"].to_numpy() == 0, i]
    b = puntajes[dos["estado_carga"].to_numpy() == 1, i]
    separa["PC%d" % (i + 1)] = float(abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2))
resultado["c2_varianza"] = pca.explained_variance_ratio_.round(4).tolist()
resultado["c2_cargas"] = cargas.round(4).to_dict()
resultado["c2_separacion_d"] = separa
print("C2 cargas:")
print(cargas.round(3))
print("C2 separacion (d de Cohen) por componente:", {k: round(v, 3) for k, v in separa.items()})
fig, ejes = plt.subplots(1, 2, figsize=(14, 4.8))
sns.heatmap(cargas, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ejes[0])
ejes[0].set_title("Cargas (loadings) del PCA")
pc = max(separa, key=separa.get)
k = int(pc[2:]) - 1
for clase, color, nombre in [(0, "#55A868", "Nominal"), (1, "#DD8452", "Elevada")]:
    ejes[1].hist(puntajes[dos["estado_carga"].to_numpy() == clase, k], bins=60, alpha=0.6, color=color, label=nombre, density=True)
ejes[1].set_title("Carga nominal contra elevada en %s" % pc)
ejes[1].set_xlabel(pc)
ejes[1].legend()
guardar(fig, "red-6-c2-pca.png")

mejor = max(metricas, key=lambda n: metricas[n]["macro_f1"])
error = predicciones[mejor] != y_pru
c3 = {}
for etiqueta, valor in [("Antes de 2005", 1), ("2005 o después", 0)]:
    m_pru = info_pru["antes_2005"].to_numpy() == valor
    m_todo = df["antes_2005"] == valor
    c3[etiqueta] = {"subestaciones": int(sub[(sub["anio_instalacion"] < 2005) == bool(valor)].shape[0]),
                    "lecturas": int(m_todo.sum()), "tasa_criticos": float((df.loc[m_todo, "estado_carga"] == 2).mean()),
                    "tasa_error_modelo": float(error[m_pru].mean())}
resultado["c3_modelo"] = mejor
resultado["c3"] = c3
print("C3 con", mejor, c3)
fig, ejes = plt.subplots(1, 2, figsize=(11, 4.3))
nombres = list(c3)
ejes[0].bar(nombres, [c3[n]["tasa_criticos"] * 100 for n in nombres], color=["#C44E52", "#4C72B0"])
ejes[0].set_title("Eventos críticos por antigüedad")
ejes[0].set_ylabel("% de lecturas en sobrecarga crítica")
ejes[1].bar(nombres, [c3[n]["tasa_error_modelo"] * 100 for n in nombres], color=["#C44E52", "#4C72B0"])
ejes[1].set_title("Error de clasificación (%s)" % mejor)
ejes[1].set_ylabel("% de lecturas mal clasificadas")
for eje, campo in [(ejes[0], "tasa_criticos"), (ejes[1], "tasa_error_modelo")]:
    for i, n in enumerate(nombres):
        eje.text(i, c3[n][campo] * 100, "%.2f%%" % (c3[n][campo] * 100), ha="center", va="bottom")
guardar(fig, "red-7-c3-antiguedad.png")

resultado["iteraciones_logistica"] = int(logistica.n_iter_[0])
resultado["xgb_mejor_arbol"] = mejor_arbol
resultado["red_mejor_epoca"] = mejor_epoca
resultado["red_perdidas"] = {"train": p_ent, "val": p_val}
guardar_resultados("red_electrica", resultado)
print("Tiempo total (min):", round((time.time() - inicio) / 60, 1))
