import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from comun import (AUTOR, SEMILLA, agregar_ruido, curva_perdida, guardar, guardar_resultados, leer, numero,
                   red_por_epocas, resumen_sucio, texto)

BASE = "ecommerce_churn_ltv.db"
MUESTRA = 300000
CLASES = ["Bajo (0)", "Medio (1)", "Alto (2)"]
inicio = time.time()
print("Autor:", AUTOR)

usuarios = leer(BASE, "usuarios")
sesiones = leer(BASE, "sesiones_web")
ordenes = leer(BASE, "ordenes_compra")
resultado = {"filas_originales": {"usuarios": len(usuarios), "sesiones_web": len(sesiones), "ordenes_compra": len(ordenes)}}
resultado["sucio"] = {
    "usuarios": resumen_sucio(usuarios, "usuarios"),
    "sesiones_web": resumen_sucio(sesiones, "sesiones_web"),
    "ordenes_compra": resumen_sucio(ordenes, "ordenes_compra"),
}
duracion_cruda = pd.to_numeric(sesiones["duracion_seg"], errors="coerce")

dup = {"usuarios": int(usuarios["user_id"].duplicated().sum()), "sesiones_web": int(sesiones["session_id"].duplicated().sum()),
       "ordenes_compra": int(ordenes["order_id"].duplicated().sum())}
usuarios = usuarios.drop_duplicates(subset="user_id")
sesiones = sesiones.drop_duplicates(subset="session_id")
ordenes = ordenes.drop_duplicates(subset="order_id")
resultado["duplicados_quitados"] = dup
print("Duplicados quitados:", dup)

usuarios["canal_adquisicion"] = texto(usuarios["canal_adquisicion"])
usuarios["edad"] = numero(usuarios["edad"], minimo=15, maximo=100)
usuarios["edad"] = usuarios["edad"].fillna(usuarios["edad"].median())
sesiones["duracion_seg"] = numero(sesiones["duracion_seg"], minimo=1, maximo=7200)
sesiones["paginas_vistas"] = numero(sesiones["paginas_vistas"], minimo=1, maximo=200)
sesiones["dispositivo_os"] = texto(sesiones["dispositivo_os"])
ordenes["total_pagado"] = numero(ordenes["total_pagado"], minimo=0.01)
ordenes["calificacion_estrellas"] = numero(ordenes["calificacion_estrellas"], minimo=1, maximo=5)

ag_ses = sesiones.groupby("user_id").agg(
    num_sesiones=("session_id", "count"),
    duracion_promedio_sesion=("duracion_seg", "mean"),
    paginas_promedio=("paginas_vistas", "mean"),
    tasa_rebote=("rebote", "mean"),
)
ag_ord = ordenes.groupby("user_id").agg(
    num_ordenes=("order_id", "count"),
    gasto_total=("total_pagado", "sum"),
    ticket_promedio=("total_pagado", "mean"),
    dias_envio=("dias_envio", "mean"),
    tasa_devoluciones=("devuelto", "mean"),
    calificacion_promedio=("calificacion_estrellas", "mean"),
)
df = usuarios.merge(ag_ses, on="user_id", how="left").merge(ag_ord, on="user_id", how="left")
df["sin_sesiones"] = df["num_sesiones"].isna().astype(int)
df["sin_ordenes"] = df["num_ordenes"].isna().astype(int)
for col in ["num_sesiones", "num_ordenes", "gasto_total"]:
    df[col] = df[col].fillna(0)
for col in ["duracion_promedio_sesion", "paginas_promedio", "tasa_rebote", "ticket_promedio", "dias_envio",
            "tasa_devoluciones", "calificacion_promedio"]:
    df[col] = df[col].fillna(df[col].median())
print("Usuarios limpios:", len(df), "sin sesiones:", int(df["sin_sesiones"].sum()), "sin ordenes:", int(df["sin_ordenes"].sum()))
resultado["filas_limpias"] = len(df)
resultado["clases"] = df["riesgo_abandono"].value_counts().sort_index().to_dict()
resultado["sin_sesiones"] = int(df["sin_sesiones"].sum())
resultado["sin_ordenes"] = int(df["sin_ordenes"].sum())

fig, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
ejes[0].hist(duracion_cruda.dropna(), bins=60, color="#C44E52")
ejes[0].set_yscale("log")
ejes[0].set_title("Duración de sesión antes del ETL")
ejes[0].set_xlabel("Segundos")
ejes[0].set_ylabel("Sesiones (escala log)")
ejes[1].hist(sesiones["duracion_seg"].dropna(), bins=60, color="#4C72B0")
ejes[1].set_title("Duración de sesión después del ETL")
ejes[1].set_xlabel("Segundos")
ejes[1].set_ylabel("Sesiones")
guardar(fig, "abandono-1-etl-duracion.png")

numericas = ["edad", "suscripcion_prime", "num_sesiones", "duracion_promedio_sesion", "paginas_promedio", "tasa_rebote",
             "num_ordenes", "gasto_total", "ticket_promedio", "dias_envio", "tasa_devoluciones", "calificacion_promedio",
             "sin_sesiones", "sin_ordenes"]
categoricas = ["canal_adquisicion"]
medias = df.groupby("riesgo_abandono")[numericas].mean()
resultado["medias_por_clase"] = medias.round(3).to_dict()
resultado["clase_por_canal"] = pd.crosstab(df["canal_adquisicion"], df["riesgo_abandono"], normalize="index").round(4).to_dict()
print(medias.round(3).T)

clave = ["tasa_rebote", "duracion_promedio_sesion", "dias_envio", "tasa_devoluciones"]
fig, ejes = plt.subplots(1, 4, figsize=(16, 4.3))
muestra_graf = df.sample(150000, random_state=SEMILLA)
for eje, col in zip(ejes, clave):
    sns.boxplot(data=muestra_graf, x="riesgo_abandono", y=col, ax=eje, showfliers=False, hue="riesgo_abandono", legend=False, palette="Set2")
    eje.set_xticks([0, 1, 2], CLASES)
    eje.set_xlabel("")
    eje.set_title(col)
guardar(fig, "abandono-2-caracterizacion.png")

muestra, _ = train_test_split(df, train_size=MUESTRA, stratify=df["riesgo_abandono"], random_state=SEMILLA)
X = pd.get_dummies(muestra[numericas + categoricas], columns=categoricas, dtype=float)
y = muestra["riesgo_abandono"].to_numpy()
canal = muestra["canal_adquisicion"].to_numpy()
X_ent, X_tmp, y_ent, y_tmp, c_ent, c_tmp = train_test_split(X, y, canal, test_size=0.3, stratify=y, random_state=SEMILLA)
X_val, X_pru, y_val, y_pru, c_val, c_pru = train_test_split(X_tmp, y_tmp, c_tmp, test_size=0.5, stratify=y_tmp, random_state=SEMILLA)
ruidosas = [c for c in numericas if not c.startswith("sin_") and c != "suscripcion_prime"]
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
red, p_ent, p_val, mejor_epoca = red_por_epocas(E_ent, y_ent, E_val, y_val, epocas=80)
curva_perdida(p_ent, p_val, mejor_epoca, "Red neuronal en abandono: train_loss contra val_loss", "abandono-3-red-perdida.png")
print("Iteraciones logistica:", int(logistica.n_iter_[0]), "mejor arbol:", mejor_arbol, "mejor epoca red:", mejor_epoca)

predicciones = {
    "Regresión logística": logistica.predict(E_pru),
    "XGBoost": xgb.predict(X_pru),
    "Red neuronal": red.predict(E_pru),
}
metricas = {n: {"accuracy": accuracy_score(y_pru, p), "macro_f1": f1_score(y_pru, p, average="macro"),
                "f1_por_clase": f1_score(y_pru, p, average=None).round(4).tolist()} for n, p in predicciones.items()}
resultado["metricas"] = metricas
print(pd.DataFrame({n: {k: v for k, v in m.items() if k != "f1_por_clase"} for n, m in metricas.items()}).T.round(4))
fig, ejes = plt.subplots(1, 3, figsize=(16, 4.5))
for eje, (nombre, p) in zip(ejes, predicciones.items()):
    sns.heatmap(confusion_matrix(y_pru, p), annot=True, fmt="d", cmap="Blues", cbar=False, ax=eje, xticklabels=CLASES, yticklabels=CLASES)
    eje.set_title("%s (macro F1 %.3f)" % (nombre, metricas[nombre]["macro_f1"]))
    eje.set_xlabel("Predicción")
    eje.set_ylabel("Real")
guardar(fig, "abandono-4-matrices.png")

transicion = df[df["riesgo_abandono"].isin([1, 2])]
y_t = (transicion["riesgo_abandono"] == 2).astype(int)
discrimina = {}
for col in numericas:
    auc = roc_auc_score(y_t, transicion[col])
    discrimina[col] = {"auc": round(float(max(auc, 1 - auc)), 4),
                       "media_medio": round(float(transicion.loc[y_t == 0, col].mean()), 4),
                       "media_alto": round(float(transicion.loc[y_t == 1, col].mean()), 4)}
discrimina = dict(sorted(discrimina.items(), key=lambda kv: -kv[1]["auc"]))
resultado["b1_medio_contra_alto"] = discrimina
print("B1 poder para separar Medio de Alto (AUC de una sola variable):")
print(pd.DataFrame(discrimina).T.head(10))
importancia = pd.Series(xgb.get_booster().get_score(importance_type="gain")).sort_values(ascending=False).head(12)
resultado["importancia_xgb"] = importancia.round(2).to_dict()
fig, ejes = plt.subplots(1, 2, figsize=(15, 5))
pd.Series({k: v["auc"] for k, v in discrimina.items()}).head(10).sort_values().plot(kind="barh", ax=ejes[0], color="#8172B3")
ejes[0].axvline(0.5, color="gray", linestyle=":")
ejes[0].set_xlim(0.45, max(0.75, max(v["auc"] for v in discrimina.values()) + 0.02))
ejes[0].set_title("Qué tan bien separa cada variable Medio (1) de Alto (2)")
ejes[0].set_xlabel("AUC de la variable sola")
importancia.sort_values().plot(kind="barh", ax=ejes[1], color="#55A868")
ejes[1].set_title("Importancia en XGBoost (ganancia)")
guardar(fig, "abandono-5-b1-variables.png")

pca = PCA(n_components=min(E_ent.shape[1], 15), random_state=SEMILLA).fit(E_ent)
varianza = pca.explained_variance_ratio_
resultado["pca_varianza"] = varianza.round(4).tolist()
resultado["pca_5_acumulada"] = float(varianza[:5].sum())
pca5 = PCA(n_components=5, random_state=SEMILLA).fit(E_ent)
P_ent, P_pru = pca5.transform(E_ent), pca5.transform(E_pru)
log_pca = LogisticRegression(max_iter=300, random_state=SEMILLA).fit(P_ent, y_ent)
xgb_pca = XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=6, tree_method="hist", objective="multi:softprob",
                        random_state=SEMILLA, n_jobs=-1).fit(P_ent, y_ent)
f1_pca = {"Regresión logística": f1_score(y_pru, log_pca.predict(P_pru), average="macro"),
          "XGBoost": f1_score(y_pru, xgb_pca.predict(P_pru), average="macro")}
resultado["b2_f1_pca5"] = f1_pca
resultado["b2_f1_completo"] = {n: metricas[n]["macro_f1"] for n in f1_pca}
print("B2 varianza 5 componentes:", round(varianza[:5].sum(), 4), "F1 con PCA5:", f1_pca)
fig, ejes = plt.subplots(1, 2, figsize=(14, 4.5))
ejes[0].bar(range(1, len(varianza) + 1), varianza * 100, color="#4C72B0", label="Cada componente")
ejes[0].plot(range(1, len(varianza) + 1), np.cumsum(varianza) * 100, color="#C44E52", marker="o", label="Acumulada")
ejes[0].axvline(5.5, color="gray", linestyle="--")
ejes[0].set_xlabel("Componente principal")
ejes[0].set_ylabel("% de varianza")
ejes[0].set_title("Varianza explicada por PCA")
ejes[0].legend()
comp = pd.DataFrame({"Todas las variables": [metricas[n]["macro_f1"] for n in f1_pca], "Solo 5 componentes": list(f1_pca.values())}, index=list(f1_pca))
comp.plot(kind="bar", ax=ejes[1], rot=0, color=["#55A868", "#DD8452"])
ejes[1].set_ylabel("Macro F1")
ejes[1].set_title("Macro F1 con todas las variables contra PCA de 5")
guardar(fig, "abandono-6-b2-pca.png")

mejor = max(metricas, key=lambda n: metricas[n]["macro_f1"])
pred_mejor = predicciones[mejor]
altos = y_pru == 2
fn_canal = pd.DataFrame({"canal": c_pru[altos], "fn": pred_mejor[altos] != 2}).groupby("canal")["fn"].agg(["mean", "size"])
resultado["b3_modelo"] = mejor
resultado["b3_falsos_negativos_por_canal"] = fn_canal.round(4).to_dict(orient="index")
print("B3 con", mejor)
print(fn_canal.round(4))
fig, eje = plt.subplots(figsize=(9, 4.5))
orden = fn_canal["mean"].sort_values(ascending=False)
eje.bar(orden.index, orden.values * 100, color=["#C44E52" if c in ("Social_Ads", "Paid_Search", "Organico") else "#8C8C8C" for c in orden.index])
for i, v in enumerate(orden.values):
    eje.text(i, v * 100, "%.1f%%" % (v * 100), ha="center", va="bottom")
eje.set_ylabel("% de abandono alto que no detectó")
eje.set_title("Falsos negativos en riesgo alto por canal (%s)" % mejor)
guardar(fig, "abandono-7-b3-canal.png")

resultado["iteraciones_logistica"] = int(logistica.n_iter_[0])
resultado["xgb_mejor_arbol"] = mejor_arbol
resultado["red_mejor_epoca"] = mejor_epoca
resultado["red_perdidas"] = {"train": p_ent, "val": p_val}
guardar_resultados("abandono", resultado)
print("Tiempo total (min):", round((time.time() - inicio) / 60, 1))
