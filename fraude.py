import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from comun import (AUTOR, SEMILLA, agregar_ruido, curva_perdida, guardar, guardar_resultados, leer, numero,
                   red_por_epocas, resumen_sucio, texto)

BASE = "fintech_fraud.db"
MUESTRA = 400000
inicio = time.time()
print("Autor:", AUTOR)

clientes = leer(BASE, "clientes")
comercios = leer(BASE, "comercios")
tx = leer(BASE, "transacciones")
resultado = {"filas_originales": {"clientes": len(clientes), "comercios": len(comercios), "transacciones": len(tx)}}
resultado["sucio"] = {
    "clientes": resumen_sucio(clientes, "clientes"),
    "comercios": resumen_sucio(comercios, "comercios"),
    "transacciones": resumen_sucio(tx, "transacciones"),
}
monto_crudo = pd.to_numeric(tx["monto"], errors="coerce")

dup = {"clientes": int(clientes["client_id"].duplicated().sum()), "comercios": int(comercios["merchant_id"].duplicated().sum()),
       "transacciones": int(tx["tx_id"].duplicated().sum())}
clientes = clientes.drop_duplicates(subset="client_id")
comercios = comercios.drop_duplicates(subset="merchant_id")
tx = tx.drop_duplicates(subset="tx_id")
resultado["duplicados_quitados"] = dup
print("Duplicados quitados:", dup)

clientes["segmento"] = texto(clientes["segmento"])
clientes["ingreso_anual"] = numero(clientes["ingreso_anual"], minimo=1000)
clientes["score_buro"] = numero(clientes["score_buro"], minimo=300, maximo=850)
for col in ["ingreso_anual", "score_buro"]:
    clientes[col] = clientes.groupby("segmento")[col].transform(lambda s: s.fillna(s.median()))

comercios["categoria_mcc"] = texto(comercios["categoria_mcc"])
comercios["pais"] = comercios["pais"].astype("string").str.strip().str.upper().fillna("DESCONOCIDO")
comercios["riesgo_historico"] = numero(comercios["riesgo_historico"], minimo=0, maximo=1)
comercios["riesgo_historico"] = comercios.groupby("categoria_mcc")["riesgo_historico"].transform(lambda s: s.fillna(s.median()))

tx["moneda"] = tx["moneda"].astype("string").str.strip().str.upper().fillna("DESCONOCIDO")
tx["dispositivo"] = texto(tx["dispositivo"])
tx["monto"] = numero(tx["monto"], minimo=0.01)
df = tx.merge(clientes, on="client_id", how="left").merge(comercios, on="merchant_id", how="left")
df["monto"] = df.groupby("categoria_mcc")["monto"].transform(lambda s: s.fillna(s.median()))
resultado["vacios_monto_llenados"] = int(tx["monto"].isna().sum())

fecha = pd.to_datetime(df["timestamp"], errors="coerce")
df["hora"] = fecha.dt.hour
df["dia_semana"] = fecha.dt.dayofweek
df["madrugada"] = df["hora"].between(0, 5).astype(int)
df["log_monto"] = np.log1p(df["monto"])
df["monto_vs_ingreso"] = df["monto"] / (df["ingreso_anual"] / 12)
print("Transacciones limpias:", len(df), "tasa de fraude:", round(df["is_fraud"].mean(), 4))
resultado["filas_limpias"] = len(df)
resultado["tasa_fraude"] = float(df["is_fraud"].mean())

fig, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
ejes[0].hist(monto_crudo.dropna(), bins=60, color="#C44E52")
ejes[0].set_yscale("log")
ejes[0].set_title("Monto antes del ETL")
ejes[0].set_xlabel("Monto")
ejes[0].set_ylabel("Transacciones (escala log)")
ejes[1].hist(df["log_monto"], bins=60, color="#4C72B0")
ejes[1].set_title("Logaritmo del monto después del ETL")
ejes[1].set_xlabel("log(1 + monto)")
ejes[1].set_ylabel("Transacciones")
guardar(fig, "fraude-1-etl-monto.png")

numericas = ["monto", "log_monto", "monto_vs_ingreso", "intentos_pin", "hora", "dia_semana", "madrugada", "edad",
             "ingreso_anual", "score_buro", "antiguedad_meses", "riesgo_historico"]
categoricas = ["segmento", "categoria_mcc", "pais", "moneda", "dispositivo"]

caract = {}
for col in ["categoria_mcc", "dispositivo", "segmento", "pais"]:
    caract[col] = df.groupby(col)["is_fraud"].mean().sort_values(ascending=False).round(4).to_dict()
caract["por_hora"] = df.groupby("hora")["is_fraud"].mean().round(4).to_dict()
caract["por_intentos_pin"] = df.groupby("intentos_pin")["is_fraud"].mean().round(4).to_dict()
caract["medias_por_clase"] = df.groupby("is_fraud")[numericas].mean().round(3).to_dict()
resultado["caracterizacion"] = caract
print("Fraude por categoria:", caract["categoria_mcc"])
print("Fraude por intentos de PIN:", caract["por_intentos_pin"])

fig, ejes = plt.subplots(2, 2, figsize=(13, 8))
df.groupby("hora")["is_fraud"].mean().mul(100).plot(ax=ejes[0, 0], color="#C44E52", marker="o")
ejes[0, 0].set_title("Tasa de fraude por hora del día")
ejes[0, 0].set_ylabel("% de fraude")
df.groupby("categoria_mcc")["is_fraud"].mean().mul(100).sort_values().plot(kind="barh", ax=ejes[0, 1], color="#4C72B0")
ejes[0, 1].set_title("Tasa de fraude por categoría MCC")
ejes[0, 1].set_xlabel("% de fraude")
df.groupby("intentos_pin")["is_fraud"].mean().mul(100).plot(kind="bar", ax=ejes[1, 0], color="#DD8452", rot=0)
ejes[1, 0].set_title("Tasa de fraude por intentos de PIN")
ejes[1, 0].set_ylabel("% de fraude")
muestra_graf = df.sample(200000, random_state=SEMILLA)
sns.boxplot(data=muestra_graf, x="is_fraud", y="log_monto", ax=ejes[1, 1], showfliers=False)
ejes[1, 1].set_title("Monto según la clase")
ejes[1, 1].set_xticks([0, 1], ["Legítima", "Fraude"])
ejes[1, 1].set_xlabel("")
guardar(fig, "fraude-2-caracterizacion.png")

muestra, _ = train_test_split(df, train_size=MUESTRA, stratify=df["is_fraud"], random_state=SEMILLA)
X = pd.get_dummies(muestra[numericas + categoricas], columns=categoricas, dtype=float)
y = muestra["is_fraud"].to_numpy()
X_ent, X_tmp, y_ent, y_tmp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEMILLA)
X_val, X_pru, y_val, y_pru = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEMILLA)
X_ent, varianzas = agregar_ruido(X_ent, numericas)
resultado["ruido_varianzas"] = varianzas
resultado["tamanos"] = {"entrenamiento": len(X_ent), "validacion": len(X_val), "prueba": len(X_pru)}
print("Tamaños:", resultado["tamanos"])

escala = StandardScaler().fit(X_ent)
E_ent, E_val, E_pru = escala.transform(X_ent), escala.transform(X_val), escala.transform(X_pru)

logistica = LogisticRegression(max_iter=300, random_state=SEMILLA).fit(E_ent, y_ent)
print("Regresion logistica iteraciones usadas:", logistica.n_iter_[0])

xgb = XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=6, subsample=0.9, colsample_bytree=0.9,
                    tree_method="hist", eval_metric=["logloss", "aucpr"], random_state=SEMILLA, n_jobs=-1)
xgb.fit(X_ent, y_ent, eval_set=[(X_ent, y_ent), (X_val, y_val)], verbose=False)
historia = xgb.evals_result()
mejor_arbol = int(np.argmin(historia["validation_1"]["logloss"])) + 1
print("XGBoost mejor numero de arboles por val logloss:", mejor_arbol)

red, p_ent, p_val, mejor_epoca = red_por_epocas(E_ent, y_ent, E_val, y_val, epocas=100)
print("Red neuronal mejor epoca:", mejor_epoca)
curva_perdida(p_ent, p_val, mejor_epoca, "Red neuronal en fraude: train_loss contra val_loss", "fraude-3-red-perdida.png")

fig, eje = plt.subplots(figsize=(9, 4.5))
eje.plot(historia["validation_0"]["logloss"], label="Entrenamiento")
eje.plot(historia["validation_1"]["logloss"], label="Validación")
eje.axvline(mejor_arbol, color="gray", linestyle="--", label="Mejor árbol (%d)" % mejor_arbol)
eje.set_xlabel("Número de árboles")
eje.set_ylabel("Log loss")
eje.set_title("XGBoost en fraude: pérdida según el número de árboles")
eje.legend()
guardar(fig, "fraude-4-xgb-arboles.png")

prob = {
    "Regresión logística": logistica.predict_proba(E_pru)[:, 1],
    "XGBoost": xgb.predict_proba(X_pru)[:, 1],
    "Red neuronal": red.predict_proba(E_pru)[:, 1],
}
metricas = {}
fig, eje = plt.subplots(figsize=(8, 6))
for nombre, p in prob.items():
    pred = (p >= 0.5).astype(int)
    metricas[nombre] = {
        "pr_auc": average_precision_score(y_pru, p), "roc_auc": roc_auc_score(y_pru, p),
        "precision": precision_score(y_pru, pred), "recall": recall_score(y_pru, pred), "f1": f1_score(y_pru, pred),
    }
    pr, rc, _ = precision_recall_curve(y_pru, p)
    eje.plot(rc, pr, label="%s (PR-AUC %.3f)" % (nombre, metricas[nombre]["pr_auc"]))
eje.axhline(y_pru.mean(), color="gray", linestyle=":", label="Azar (%.3f)" % y_pru.mean())
eje.set_xlabel("Recall (fraude capturado)")
eje.set_ylabel("Precisión")
eje.set_title("Curvas Precision-Recall en fraude")
eje.legend()
guardar(fig, "fraude-5-curvas-pr.png")
resultado["metricas"] = metricas
print(pd.DataFrame(metricas).T.round(3))

umbrales = np.round(np.arange(0.05, 0.99, 0.01), 2)
tabla_umbral = {}
for nombre, p in prob.items():
    filas = []
    negativos = (y_pru == 0).sum()
    for u in umbrales:
        pred = p >= u
        rec = pred[y_pru == 1].mean()
        fpr = pred[y_pru == 0].sum() / negativos
        filas.append({"umbral": float(u), "recall": float(rec), "fpr": float(fpr)})
    tabla_umbral[nombre] = filas
resultado["umbrales"] = tabla_umbral

fig, ejes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
cumplen = {}
for eje, (nombre, filas) in zip(ejes, tabla_umbral.items()):
    t = pd.DataFrame(filas)
    eje.plot(t["umbral"], t["recall"] * 100, label="Fraude capturado (recall)", color="#4C72B0")
    eje.plot(t["umbral"], t["fpr"] * 100, label="Legítimos bloqueados (FPR)", color="#C44E52")
    eje.axhline(80, color="#4C72B0", linestyle=":")
    eje.axhline(1.5, color="#C44E52", linestyle=":")
    ok = t[(t["recall"] >= 0.8) & (t["fpr"] < 0.015)]
    cumplen[nombre] = ok["umbral"].tolist()
    if len(ok):
        eje.axvspan(ok["umbral"].min(), ok["umbral"].max(), color="green", alpha=0.15, label="Cumple las dos metas")
    eje.set_title(nombre)
    eje.set_xlabel("Umbral de probabilidad")
    eje.legend(fontsize=8)
ejes[0].set_ylabel("Porcentaje")
guardar(fig, "fraude-6-umbral.png")
resultado["umbrales_que_cumplen"] = cumplen
for nombre in prob:
    t = pd.DataFrame(tabla_umbral[nombre]).set_index("umbral")
    print(nombre, "umbral 0.65:", t.loc[0.65].round(4).to_dict(), "umbral 0.82:", t.loc[0.82].round(4).to_dict(),
          "umbrales que cumplen:", (min(cumplen[nombre]), max(cumplen[nombre])) if cumplen[nombre] else "ninguno")
limites = {}
for nombre, p in prob.items():
    fpr, tpr, cortes = roc_curve(y_pru, p)
    i80 = int(np.argmax(tpr >= 0.8))
    dentro = fpr < 0.015
    j = int(np.argmax(np.where(dentro, tpr, -1)))
    limites[nombre] = {"umbral_para_80": float(cortes[i80]), "fpr_con_80": float(fpr[i80]),
                       "umbral_fpr_15": float(cortes[j]), "recall_con_fpr_15": float(tpr[j])}
    print(nombre, "para 80% de recall:", limites[nombre])
resultado["limites_umbral"] = limites
resultado["umbral_065_082"] ={n: {str(u): pd.DataFrame(tabla_umbral[n]).set_index("umbral").loc[u].to_dict() for u in [0.65, 0.82]} for n in prob}

importancia = pd.Series(xgb.get_booster().get_score(importance_type="gain")).sort_values(ascending=False).head(12)
resultado["importancia_xgb"] = importancia.round(2).to_dict()
fig, eje = plt.subplots(figsize=(9, 5))
importancia.sort_values().plot(kind="barh", ax=eje, color="#55A868")
eje.set_title("Variables que más usa XGBoost para detectar fraude (ganancia)")
eje.set_xlabel("Ganancia")
guardar(fig, "fraude-7-importancia.png")

riesgo_mcc = df.groupby("categoria_mcc")["is_fraud"].mean()
mcc_altos = riesgo_mcc[riesgo_mcc > df["is_fraud"].mean()].index.tolist()
df["monto_alto"] = (df["monto"] > df["monto"].quantile(0.9)).astype(int)
df["mcc_riesgo"] = df["categoria_mcc"].isin(mcc_altos).astype(int)
combo = df.groupby(["monto_alto", "madrugada", "mcc_riesgo"])["is_fraud"].agg(["mean", "size"]).reset_index()
combo["mean"] = combo["mean"].round(4)
resultado["mcc_alto_riesgo"] = mcc_altos
resultado["interacciones"] = combo.to_dict(orient="records")
print("MCC de alto riesgo:", mcc_altos)
print(combo)
fig, eje = plt.subplots(figsize=(10, 4.8))
etiquetas = ["Monto %s\n%s\nMCC %s" % ("alto" if r.monto_alto else "normal", "madrugada" if r.madrugada else "día",
                                        "riesgo" if r.mcc_riesgo else "normal") for r in combo.itertuples()]
eje.bar(range(len(combo)), combo["mean"] * 100, color=["#C44E52" if r.monto_alto and r.madrugada and r.mcc_riesgo else "#8C8C8C" for r in combo.itertuples()])
eje.set_xticks(range(len(combo)), etiquetas, fontsize=7.5)
eje.set_ylabel("% de fraude")
eje.set_title("Tasa de fraude por combinación de factores")
guardar(fig, "fraude-8-interacciones.png")

resultado["iteraciones_logistica"] = int(logistica.n_iter_[0])
resultado["xgb_mejor_arbol"] = mejor_arbol
resultado["red_mejor_epoca"] = mejor_epoca
resultado["red_perdidas"] = {"train": p_ent, "val": p_val}
fig, ejes = plt.subplots(1, 3, figsize=(15, 4.3))
for eje, (nombre, p) in zip(ejes, prob.items()):
    sns.heatmap(confusion_matrix(y_pru, (p >= 0.5).astype(int)), annot=True, fmt="d", cmap="Blues", cbar=False, ax=eje,
                xticklabels=["Legítima", "Fraude"], yticklabels=["Legítima", "Fraude"])
    eje.set_title(nombre + " (umbral 0.5)")
    eje.set_xlabel("Predicción")
    eje.set_ylabel("Real")
guardar(fig, "fraude-9-matrices.png")
guardar_resultados("fraude", resultado)
print("Tiempo total (min):", round((time.time() - inicio) / 60, 1))
