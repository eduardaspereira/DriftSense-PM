#!/usr/bin/env python3
"""
Descrição: Seleção do modelo de baseline (IF / LOF / OC-SVM) usando APENAS
           dados nominais de treino, sem tocar no conjunto de teste.
Autores: Eduarda Pereira, Gonçalo Ferreira, Gonçalo Magalhães

Responde à revisão P1 "Validação cronológica e data leakage" (achado F12:
train_baseline_full.py escolhe o modelo pelo F1 ponderado no conjunto de teste).

Protocolo (só as 95 janelas de treino de D0, split cronológico 80/20 como em
train_baseline_full.py; o teste de D0 e os cenários D1-D5 NÃO são usados para
escolher):
  1. Validação cruzada em blocos contíguos (k = 5) dentro do treino de D0.
     Em cada fold: StandardScaler + modelo ajustados aos outros 4 blocos.
  2. Rejeição nominal: fração do bloco retido classificada como anómala
     (FPR nominal; mede robustez à deriva lenta de D0).
  3. Desvios sintéticos (definidos a priori, sem usar D1-D5): cada janela do
     bloco retido é deslocada, no espaço normalizado, numa direção aleatória
     unitária com magnitude delta (1, 2, 3 desvios-padrão), 20 sorteios.
     Mede-se a recall nesses desvios e a AUC (decision_function) entre
     nominal retido e deslocado (independente do limiar do modelo).
  4. Outliers artificiais uniformes (Tax & Duin, 2001) numa caixa 10% maior
     que a do treino: fração aceite (proxy do volume da fronteira).
Critério de seleção (fixado antes de correr): maior AUC média sobre delta;
desempate pela menor FPR nominal.

Para referência, o F1 ponderado no conjunto de teste (o critério antigo) é
calculado no fim, mas NÃO entra na escolha.

Saídas (results/driftsense_dataset/metrics/revision/model_selection/):
  cv_folds.csv, summary.csv, test_reference.csv, metadata.json
Determinístico:
    python model_selection_nominal.py
"""

import argparse
import json
import os
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../.."))
PROC = os.path.join(ROOT, "data/driftsense_dataset/processed")
OUT = os.path.join(ROOT, "results/driftsense_dataset/metrics/revision/model_selection")
DROP = ["Scenario", "Timestamp", "SysState", "SampleCount"]

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--draws", type=int, default=20)
ap.add_argument("--deltas", type=float, nargs="+", default=[1.0, 2.0, 3.0])
ap.add_argument("--n-uniform", type=int, default=10000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()


def candidates():
    """Configurações de train_baseline_full.py (por omissão) + a usada nas adaptações."""
    return {
        "IsolationForest (n=100, cont=0.001)":
            lambda: IsolationForest(n_estimators=100, contamination=0.001, random_state=42),
        "LOF (k=20, cont=0.01)":
            lambda: LocalOutlierFactor(n_neighbors=20, contamination=0.01, novelty=True),
        "OC-SVM (nu=0.01, gamma=scale)":
            lambda: OneClassSVM(kernel="rbf", nu=0.01, gamma="scale"),
        "OC-SVM (nu=0.05, gamma=auto)":
            lambda: OneClassSVM(kernel="rbf", nu=0.05, gamma="auto"),
    }


def load(name):
    df = pd.read_csv(os.path.join(PROC, name))
    return df.drop(columns=DROP, errors="ignore")


def random_shift(X, delta, rng):
    d = rng.standard_normal(X.shape)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return X + delta * d


def main():
    os.makedirs(OUT, exist_ok=True)
    d0 = load("D0_dataset_features.csv")
    n_train = len(d0) - int(np.ceil(len(d0) * 0.2))  # = train_test_split(test_size=0.2, shuffle=False)
    X_tr = d0.iloc[:n_train].to_numpy(float)
    folds = np.array_split(np.arange(n_train), args.folds)
    rng = np.random.default_rng(args.seed)

    rows = []
    for name, make in candidates().items():
        for k, idx_val in enumerate(folds):
            idx_fit = np.setdiff1d(np.arange(n_train), idx_val)
            sc = StandardScaler().fit(X_tr[idx_fit])
            Zf, Zv = sc.transform(X_tr[idx_fit]), sc.transform(X_tr[idx_val])
            m = make().fit(Zf)
            fpr = float(np.mean(m.predict(Zv) == -1))
            s_nom = m.decision_function(Zv)
            lo = Zf.min(0) - 0.1 * np.ptp(Zf, 0)
            hi = Zf.max(0) + 0.1 * np.ptp(Zf, 0)
            U = rng.uniform(lo, hi, size=(args.n_uniform, Zf.shape[1]))
            row = {"model": name, "fold": k, "n_fit": len(idx_fit), "n_val": len(idx_val),
                   "nominal_fpr": fpr,
                   "uniform_accepted": float(np.mean(m.predict(U) == 1))}
            for delta in args.deltas:
                rec, auc = [], []
                for _ in range(args.draws):
                    Zs = random_shift(Zv, delta, rng)
                    rec.append(np.mean(m.predict(Zs) == -1))
                    s_shift = m.decision_function(Zs)
                    y = np.r_[np.ones(len(Zv)), np.zeros(len(Zs))]   # 1 = nominal
                    auc.append(roc_auc_score(y, np.r_[s_nom, s_shift]))
                row[f"recall_d{delta:g}"] = float(np.mean(rec))
                row[f"auc_d{delta:g}"] = float(np.mean(auc))
            rows.append(row)
    cv = pd.DataFrame(rows)
    cv.to_csv(os.path.join(OUT, "cv_folds.csv"), index=False)

    auc_cols = [c for c in cv.columns if c.startswith("auc_")]
    summ = cv.groupby("model", sort=False).agg(
        {c: "mean" for c in cv.columns if c not in ("model", "fold", "n_fit", "n_val")})
    summ["auc_mean"] = summ[auc_cols].mean(axis=1)
    summ["fpr_sd_over_folds"] = cv.groupby("model", sort=False)["nominal_fpr"].std()
    summ = summ.sort_values(["auc_mean", "nominal_fpr"], ascending=[False, True])
    summ["rank"] = np.arange(1, len(summ) + 1)
    summ.reset_index().to_csv(os.path.join(OUT, "summary.csv"), index=False)

    # Referência: o critério antigo (F1 ponderado no teste). NÃO usado na escolha.
    sc = StandardScaler().fit(X_tr)
    X_te = [d0.iloc[n_train:].to_numpy(float)]
    y_te = [np.ones(len(d0) - n_train)]
    for f in sorted(os.listdir(PROC)):
        if f.endswith(".csv") and not f.startswith("D0"):
            Xa = load(f).to_numpy(float)
            X_te.append(Xa)
            y_te.append(-np.ones(len(Xa)))
    X_te, y_te = sc.transform(np.vstack(X_te)), np.concatenate(y_te)
    ref = []
    for name, make in candidates().items():
        p = make().fit(sc.transform(X_tr)).predict(X_te)
        ref.append({"model": name,
                    "test_weighted_f1": f1_score(y_te, p, average="weighted"),
                    "test_specificity": float(np.mean(p[y_te == 1] == 1)),
                    "test_recall_shift": float(np.mean(p[y_te == -1] == -1))})
    ref = pd.DataFrame(ref).sort_values("test_weighted_f1", ascending=False)
    ref.to_csv(os.path.join(OUT, "test_reference.csv"), index=False)

    with open(os.path.join(OUT, "metadata.json"), "w") as f:
        json.dump({"args": vars(args), "n_train": n_train, "n_test_nominal": len(d0) - n_train,
                   "criterion": "max mean AUC over deltas (nominal-only CV), tie-break min nominal FPR",
                   "python": platform.python_version(), "sklearn": sklearn.__version__,
                   "numpy": np.__version__, "pandas": pd.__version__}, f, indent=2)

    pd.set_option("display.width", 200)
    print("Seleção só com dados nominais (CV em blocos no treino de D0):")
    print(summ.round(3).to_string())
    print("\nReferência (critério antigo, conjunto de teste; não usado):")
    print(ref.round(3).to_string(index=False))
    print(f"\nEscolhido: {summ.index[0]}")
    print(f"Resultados em {OUT}")


if __name__ == "__main__":
    main()
