#!/usr/bin/env python3
"""
Descrição: Análises offline que respondem aos comentários de revisão do artigo
           (paper/comentarios.md). Não requer hardware nem novos cenários:
           usa apenas data/driftsense_dataset/{raw,processed}.
Autores: Eduarda Pereira, Gonçalo Ferreira, Gonçalo Magalhães

Subcomandos (todos escrevem em results/driftsense_dataset/metrics/revision/<nome>/):

  scenarios  Caracterização quantitativa de cada cenário a partir dos dados raw
             (duração real, taxa efetiva, falhas de aquisição, temperatura,
             proveniência das colunas dos cenários combinados D4/D5).
             -> P2 Reprodutibilidade das perturbações, P0 Frequência de amostragem.
  features   Separabilidade de cada feature (D0 vs Dk) e ablação
             temporal / espectral / ambiental do OC-SVM.
             -> P2 Justificação das características espectrais.
  a0         Avaliação por cenário do modelo estático com a mesma definição de
             classe positiva em todos os cenários (teste = D0 held-out ∪ Dk).
             Inclui D5. -> P0 Consistência da avaliação por cenário, P2 D5.
  stream     Experiência cronológica D0_pre -> Dk -> D0_post (retorno ao regime
             nominal) para A0/A1/A1-buf/A2/A2-hist x DET1/DET2, com o Algoritmo 1
             do artigo (lockout). Para D3/D5 usa N realizações independentes do
             ruído (sementes). -> P0 Degradação, P0 Catastrophic forgetting,
             P1 Retorno ao regime nominal, P1 Independência dos ensaios,
             P1 Falsos alarmes, P1 Validade estatística das repetições.
  sensitivity  Sensibilidade dos detetores a P, alpha, N_test e lockout.
             -> P2 Justificação dos parâmetros dos detetores.
  all        Corre tudo.

Protocolo comum (documentado para P1 Validação cronológica):
  * Classe positiva = "regime alterado" (-1). D0 = nominal (+1).
  * Divisão cronológica de D0 (sem baralhar), ANTES de qualquer ajuste:
      a0/features:  treino = 80 % inicial (95 janelas), teste = 20 % final (24)
                    (idêntico a train_baseline_full.py / Tabela III)
      stream:       treino = 60 % (71), D0_pre = 20 % seguinte (24),
                    D0_post = 20 % final (24, nunca visto antes da adaptação)
  * StandardScaler ajustado apenas ao treino de D0.
  * OC-SVM rbf, nu=0.05, gamma='auto' (= adaptations.py).

Uso:
    python revision_analyses.py all --seeds 30
"""

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import kurtosis, ks_2samp, skew
from scipy.fft import rfft, rfftfreq
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, "../.."))
RAW = os.path.join(ROOT, "data/driftsense_dataset/raw")
PROC = os.path.join(ROOT, "data/driftsense_dataset/processed")
OUT = os.path.join(ROOT, "results/driftsense_dataset/metrics/revision")
META = ['Scenario', 'Timestamp', 'SysState', 'SampleCount']
RAW_COLS = ['Timestamp', 'Scenario', 'Temp', 'Hum', 'AccX', 'AccY', 'AccZ', 'SysState', 'SampleCount']
AXES = ['AccX', 'AccY', 'AccZ']
# Nome no artigo -> ficheiro. NOTA: o ficheiro "D4_D2eD3" é o cenário D5 do artigo.
SCEN = {"D0": "D0_dataset", "D1": "D1_dataset", "D2": "D2_dataset", "D3": "D3_dataset",
        "D4": "D4_D1eD2_dataset", "D5": "D4_D2eD3_dataset"}
SHIFTED = ["D1", "D2", "D3", "D4", "D5"]
WIN, STEP, FS_CFG = 20, 10, 2.0          # = configs/driftsense_config.yaml
NOISE_FACTOR = 0.15                       # = raw/gerar_ruidoD3.py

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["scenarios", "features", "a0", "stream", "sensitivity", "all"])
ap.add_argument("--seeds", type=int, default=30, help="Realizações independentes do ruído (D3, D5)")
ap.add_argument("--persistence", type=int, default=10)
ap.add_argument("--alpha", type=float, default=0.001)
ap.add_argument("--ks-window", type=int, default=20)
ap.add_argument("--lockout", type=int, default=50)
ap.add_argument("--a1-interval", type=int, default=50)
ap.add_argument("--buffer", type=int, default=20)
ap.add_argument("--nu", type=float, default=0.05)
ap.add_argument("--gamma", default="auto")
ap.add_argument("--anchor-k", type=int, default=20, help="Nº de âncoras nominais (A2-anchor*)")
ap.add_argument("--gate-tau", type=float, default=0.8, help="Especificidade mínima no gate")
ap.add_argument("--mitigation", action="store_true",
                help="stream: incluir A2-anchor, A2-gate, A2-anchor-gate")
ap.add_argument("--nominal-split", choices=["chrono", "blocked"], default="chrono",
                help="chrono: 60/20/20 cronológico; blocked: blocos intercalados de D0 "
                     "(controla a deriva lenta dentro de D0)")
args = ap.parse_args()


# ============================================================ utilitários
def outdir(name):
    p = os.path.join(OUT, name)
    os.makedirs(p, exist_ok=True)
    return p


def read_raw(name, header=None):
    return pd.read_csv(os.path.join(RAW, SCEN[name] + ".csv"), names=RAW_COLS, header=header)


def read_feat(name):
    return pd.read_csv(os.path.join(PROC, SCEN[name] + "_features.csv"))


def feat_cols(df):
    return [c for c in df.columns if c not in META]


def peak_freq(x, fs):
    if len(x) == 0 or np.all(x == x[0]):
        return 0.0
    yf = np.abs(rfft(x))
    xf = rfftfreq(len(x), 1 / fs)
    return round(xf[np.argmax(yf[1:]) + 1], 3)


def extract_features(raw):
    """Réplica exata de feature_engineering.py (validada em check_feature_replica)."""
    rows = []
    for i in range(0, len(raw) - WIN + 1, STEP):
        w = raw.iloc[i:i + WIN]
        r = {'Scenario': w['Scenario'].iloc[0], 'Temp_Mean': round(w['Temp'].astype(float).mean(), 2),
             'Hum_Mean': round(w['Hum'].astype(float).mean(), 2)}
        for ax in AXES:
            x = w[ax].astype(float).values
            sd = np.std(x)
            r[f'{ax}_Mean'] = round(np.mean(x), 2)
            r[f'{ax}_Std'] = round(sd, 2)
            r[f'{ax}_Max'] = round(np.max(x), 2)
            r[f'{ax}_Min'] = round(np.min(x), 2)
            r[f'{ax}_RMS'] = round(np.sqrt(np.mean(x ** 2)), 2)
            if sd < 1e-4:
                r[f'{ax}_Skew'], r[f'{ax}_Kurt'] = 0.0, 0.0
            else:
                r[f'{ax}_Skew'] = round(skew(x), 3)
                r[f'{ax}_Kurt'] = round(kurtosis(x), 3)
            r[f'{ax}_PeakFreq_Hz'] = peak_freq(x, FS_CFG)
        rows.append(r)
    return pd.DataFrame(rows)


def check_feature_replica():
    got = extract_features(read_raw("D0", header=0))
    ref = read_feat("D0")
    cols = feat_cols(ref)
    ok = got.shape == ref.shape and np.allclose(got[cols].values, ref[cols].values, equal_nan=True)
    if not ok:
        sys.exit("ERRO: a réplica de feature_engineering.py não reproduz D0 processado")
    return ok


def synthetic_realisation(name, seed):
    """Nova realização independente do ruído sintético.

    D3 = D0 + N(0, (0.15 sd_D0)^2) por eixo   (o ficheiro D3 usado NÃO tem o
         bias de 20 que gerar_ruidoD3.py e o artigo descrevem: verificado em
         scenarios -> provenance.csv)
    D5 = D2 + N(0, (0.15 sd_D2)^2) por eixo   (ficheiro D4_D2eD3; sem bias)
    """
    base = read_raw("D0" if name == "D3" else "D2", header=0)
    rng = np.random.default_rng(seed)
    d = base.copy()
    for ax in AXES:
        d[ax] = (d[ax] + rng.normal(0, d[ax].std() * NOISE_FACTOR, len(d))).round(1)
    d['Scenario'] = name
    return extract_features(d)


def ocsvm():
    return OneClassSVM(kernel='rbf', nu=args.nu, gamma=args.gamma)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _chi2_lo(k):
    """IC95 exato (Poisson) para uma contagem k: limite inferior."""
    from scipy.stats import chi2
    return 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2


def _chi2_hi(k):
    from scipy.stats import chi2
    return chi2.ppf(0.975, 2 * (k + 1)) / 2


def binary_metrics(y_true, y_pred):
    """Classe positiva = alterado (-1)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == -1) & (y_pred == -1)).sum())
    fn = int(((y_true == -1) & (y_pred == 1)).sum())
    fp = int(((y_true == 1) & (y_pred == -1)).sum())
    tn = int(((y_true == 1) & (y_pred == 1)).sum())
    div = lambda a, b: a / b if b else np.nan
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    spec = div(tn, tn + fp)
    npv = div(tn, tn + fn)
    f1a = div(2 * tp, 2 * tp + fp + fn)
    f1n = div(2 * tn, 2 * tn + fn + fp)
    na, nn = tp + fn, tn + fp
    wf1 = (na * (f1a if na else 0) + nn * (f1n if nn else 0)) / (na + nn)
    return dict(TP=tp, FN=fn, FP=fp, TN=tn, support_shift=na, support_nominal=nn,
                precision=prec, recall=rec, specificity=spec, fpr=div(fp, fp + tn), npv=npv,
                f1_shift=f1a, f1_nominal=f1n, macro_f1=np.nanmean([f1a, f1n]),
                weighted_f1=wf1, balanced_acc=np.nanmean([rec, spec]))


def tex(df, path, caption, fmt="%.3f"):
    with open(path, "w") as f:
        f.write(f"% {caption}\n")
        f.write(df.to_latex(index=False, float_format=lambda v: fmt % v, na_rep="--"))


# ============================================================ 1. cenários
def run_scenarios():
    od = outdir("scenarios")
    rows = []
    for name in SCEN:
        d = read_raw(name)
        t = pd.to_datetime(d.Timestamp, format="%H:%M:%S")
        dt = t.diff().dt.total_seconds().dropna()
        dur = (t.iloc[-1] - t.iloc[0]).total_seconds()
        gaps = dt[dt > 2]
        f = read_feat(name)
        acc_mag = np.sqrt((d[AXES].astype(float) ** 2).sum(axis=1))
        rows.append({
            "scenario": name, "file": SCEN[name] + ".csv", "start": d.Timestamp.iloc[0],
            "end": d.Timestamp.iloc[-1], "duration_s": dur, "n_samples": len(d),
            "fs_effective_hz": len(d) / dur, "fs_excl_gaps_hz": len(d) / (dur - gaps.sum() + len(gaps)),
            "n_gaps_gt2s": len(gaps), "gaps_total_s": float(gaps.sum()),
            "gap_list_s": ";".join(str(int(g)) for g in gaps), "n_windows": len(f),
            "window_step_s": dur / max(len(f), 1),
            "temp_start_c": d.Temp.iloc[:20].mean(), "temp_end_c": d.Temp.iloc[-20:].mean(),
            "temp_min_c": d.Temp.min(), "temp_max_c": d.Temp.max(), "hum_mean_pct": d.Hum.mean(),
            "accX_mean_lsb": d.AccX.mean(), "accX_sd_lsb": d.AccX.std(),
            "accY_mean_lsb": d.AccY.mean(), "accY_sd_lsb": d.AccY.std(),
            "accZ_mean_lsb": d.AccZ.mean(), "accZ_sd_lsb": d.AccZ.std(),
            "acc_magnitude_lsb": acc_mag.mean(),
        })
    sc = pd.DataFrame(rows)
    sc.to_csv(os.path.join(od, "scenarios.csv"), index=False)

    # Proveniência dos cenários combinados: de onde vem cada coluna?
    D = {n: read_raw(n) for n in SCEN}
    prov = []
    for comb, srcs in [("D4", ["D1", "D2"]), ("D5", ["D2", "D3"]), ("D3", ["D0"])]:
        n = min(len(D[comb]), *[len(D[s]) for s in srcs])
        for c in ['Timestamp', 'Temp', 'Hum'] + AXES:
            r = {"scenario": comb, "column": c}
            for s in srcs:
                r[f"identical_to_{s}"] = float((D[comb][c].values[:n] == D[s][c].values[:n]).mean())
            if c in AXES:
                s0 = "D2" if comb in ("D4", "D5") else "D0"   # origem das acelerações
                e = D[comb][c].values[:n].astype(float) - D[s0][c].values[:n].astype(float)
                r.update({"diff_vs": s0, "diff_mean_lsb": e.mean(), "diff_sd_lsb": e.std(),
                          "0.15sd_source_lsb": NOISE_FACTOR * D[s0][c].astype(float).std()})
            prov.append(r)
    pv = pd.DataFrame(prov)
    pv.to_csv(os.path.join(od, "provenance.csv"), index=False)

    paper = sc[["scenario", "duration_s", "n_samples", "fs_effective_hz", "gaps_total_s",
                "n_windows", "temp_start_c", "temp_end_c", "accZ_mean_lsb", "accZ_sd_lsb"]]
    tex(paper, os.path.join(od, "table_scenarios.tex"),
        "Quantitative scenario description from raw logs", fmt="%.2f")
    print(sc.drop(columns=["file", "gap_list_s"]).round(2).to_string(index=False))
    print("\nProveniência:\n" + pv.round(3).to_string(index=False))
    return sc, pv


# ============================================================ 2. features
GROUPS = {
    "time": lambda c: any(c.endswith(s) for s in ["_Mean", "_Std", "_Max", "_Min", "_RMS", "_Skew", "_Kurt"]) and c.startswith("Acc"),
    "spectral": lambda c: c.endswith("_PeakFreq_Hz"),
    "environment": lambda c: c in ("Temp_Mean", "Hum_Mean"),
}
ABLATIONS = {
    "all": ["time", "spectral", "environment"],
    "time+spectral (no env.)": ["time", "spectral"],
    "time only": ["time"],
    "spectral only": ["spectral"],
    "environment only": ["environment"],
    "time+environment (no spectral)": ["time", "environment"],
}


def d0_split_80():
    d0 = read_feat("D0")
    n_tr = int(round(len(d0) * 0.8))
    return d0.iloc[:n_tr], d0.iloc[n_tr:]


def run_features():
    od = outdir("features")
    d0 = read_feat("D0")
    cols = feat_cols(d0)
    sep = []
    for k in SHIFTED:
        dk = read_feat(k)
        for c in cols:
            a, b = d0[c].values, dk[c].values
            pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            ks = ks_2samp(a, b)
            grp = next(g for g, f in GROUPS.items() if f(c))
            sep.append({"scenario": k, "feature": c, "group": grp, "ks_stat": ks.statistic,
                        "ks_p": ks.pvalue, "cohens_d": (b.mean() - a.mean()) / pooled if pooled > 0 else np.nan,
                        "n_unique_d0": len(np.unique(a)), "n_unique_dk": len(np.unique(b))})
    sp = pd.DataFrame(sep)
    sp.to_csv(os.path.join(od, "feature_separability.csv"), index=False)
    by_group = sp.groupby(["scenario", "group"]).ks_stat.agg(["mean", "max"]).unstack("group")
    by_group.to_csv(os.path.join(od, "separability_by_group.csv"))

    # Valores distintos das features espectrais (resolução 0.1 Hz em [0.1, 1.0])
    spec_vals = {c: sorted(d0[c].unique().tolist()) for c in cols if GROUPS["spectral"](c)}

    tr, te = d0_split_80()
    abl = []
    for name, groups in ABLATIONS.items():
        fc = [c for c in cols if any(GROUPS[g](c) for g in groups)]
        sc = StandardScaler().fit(tr[fc])
        m = ocsvm().fit(sc.transform(tr[fc]))
        for k in SHIFTED:
            dk = read_feat(k)
            X = pd.concat([te[fc], dk[fc]])
            y = np.r_[np.ones(len(te)), -np.ones(len(dk))]
            Xs = sc.transform(X)
            pred = m.predict(Xs)
            score = -m.decision_function(Xs)
            r = binary_metrics(y, pred)
            abl.append({"feature_set": name, "n_features": len(fc), "scenario": k,
                        "auc": roc_auc_score(y == -1, score), "recall": r["recall"],
                        "specificity": r["specificity"], "weighted_f1": r["weighted_f1"]})
    ab = pd.DataFrame(abl)
    ab.to_csv(os.path.join(od, "ablation.csv"), index=False)
    piv = ab.pivot(index="feature_set", columns="scenario", values="auc")
    piv["mean_auc"] = piv.mean(axis=1)
    piv = piv.loc[list(ABLATIONS)]
    piv.to_csv(os.path.join(od, "ablation_auc.csv"))
    tex(piv.reset_index(), os.path.join(od, "table_ablation_auc.tex"),
        "ROC-AUC of OC-SVM per feature set (test = D0 held-out + Dk)")
    with open(os.path.join(od, "spectral_values.json"), "w") as f:
        json.dump(spec_vals, f, indent=1)
    print("KS médio/máx por grupo:\n" + by_group.round(3).to_string())
    print("\nAUC por conjunto de features:\n" + piv.round(3).to_string())
    print("\nValores distintos de PeakFreq em D0:", spec_vals)
    return sp, ab


# ============================================================ 3. A0 por cenário
def run_a0():
    od = outdir("a0_per_scenario")
    tr, te = d0_split_80()
    cols = feat_cols(tr)
    sc = StandardScaler().fit(tr[cols])
    m = ocsvm().fit(sc.transform(tr[cols]))
    p_te = m.predict(sc.transform(te[cols]))
    rows = []
    # D0 sozinho: só há classe nominal -> só especificidade/FPR fazem sentido
    k_ok = int((p_te == 1).sum())
    lo, hi = wilson(k_ok, len(te))
    rows.append({"scenario": "D0 (held-out only)", "n_nominal": len(te), "n_shift": 0,
                 "specificity": k_ok / len(te), "spec_ci_lo": lo, "spec_ci_hi": hi})
    for k in SHIFTED:
        dk = read_feat(k)
        pk = m.predict(sc.transform(dk[cols]))
        y = np.r_[np.ones(len(te)), -np.ones(len(dk))]
        r = binary_metrics(y, np.r_[p_te, pk])
        lo, hi = wilson(r["TP"], r["support_shift"])
        rows.append({"scenario": f"D0 held-out + {k}", "n_nominal": len(te), "n_shift": len(dk),
                     **r, "recall_ci_lo": lo, "recall_ci_hi": hi})
    # Global (= protocolo da Tabela III com nu=0.05/gamma=auto, agora com D5 rotulado)
    allk = pd.concat([read_feat(k)[cols] for k in SHIFTED])
    y = np.r_[np.ones(len(te)), -np.ones(len(allk))]
    rows.append({"scenario": "Global (D0 held-out + D1..D5)", "n_nominal": len(te),
                 "n_shift": len(allk), **binary_metrics(y, np.r_[p_te, m.predict(sc.transform(allk))])})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(od, "a0_per_scenario.csv"), index=False)
    tex(df[["scenario", "n_nominal", "n_shift", "precision", "recall", "specificity", "f1_shift",
            "weighted_f1"]], os.path.join(od, "table_v_recomputed.tex"),
        "Table V recomputed: positive class = shifted regime; test = D0 held-out (24) + Dk (119)")
    print(df[["scenario", "n_nominal", "n_shift", "TP", "FN", "FP", "TN", "precision", "recall",
              "specificity", "f1_shift", "weighted_f1"]].round(3).to_string(index=False))
    return df


# ============================================================ 4. stream / retorno a D0
# nome -> (gatilho, dados de treino, validation gate)
#   BUF      = só as B janelas recentes
#   HIST+BUF = todo o treino nominal + buffer
#   ANCHOR   = buffer + K âncoras nominais fixas (memória episódica pequena,
#              igualmente espaçadas no treino de D0) -> "nominal anchor rehearsal"
# Validation gate: o modelo candidato só substitui o atual se aceitar como
# normais >= gate_tau das janelas nominais de validação V, em que V = janelas de
# treino de D0 que NÃO entraram no ajuste do candidato (fora da amostra).
STRATS = {"A0": (None, None, False), "A1": ("periodic", "HIST+BUF", False),
          "A1-buf": ("periodic", "BUF", False), "A2": ("detect", "BUF", False),
          "A2-hist": ("detect", "HIST+BUF", False),
          "A2-anchor": ("detect", "ANCHOR", False), "A2-gate": ("detect", "BUF", True),
          "A2-anchor-gate": ("detect", "ANCHOR", True)}
BASE_STRATS = ["A0", "A1", "A1-buf", "A2", "A2-hist"]


def stream_split():
    """Divide D0 em (treino, D0_pre, D0_post).

    chrono : 60 % / 20 % / 20 % por ordem temporal (realista, mas D0 tem deriva
             lenta própria: AccZ 1081->1066 LSB, AccY 1445->1455 LSB em 11 min).
    blocked: blocos de 12 janelas, atribuídos ciclicamente treino,treino,treino,
             pre,post; remove-se 1 janela de guarda em cada fronteira entre
             blocos de papéis diferentes (sobreposição de 50 %: a janela i
             partilha amostras só com i-1 e i+1). O nominal de teste vem do
             mesmo intervalo temporal do treino -> isola o efeito da adaptação.
    """
    d0 = read_feat("D0")
    n = len(d0)
    if args.nominal_split == "chrono":
        a, b = int(round(n * 0.6)), int(round(n * 0.8))
        return d0.iloc[:a], d0.iloc[a:b], d0.iloc[b:]
    role = np.array([["train", "train", "train", "pre", "post"][(i // 12) % 5] for i in range(n)])
    guard = np.zeros(n, bool)
    for i in range(1, n):
        if role[i] != role[i - 1]:
            guard[i] = True          # 1.ª janela do novo bloco partilha amostras com a anterior
    keep = lambda r: d0[(role == r) & ~guard]
    return keep("train"), keep("pre"), keep("post")


def simulate(seq, seg, X_hist, ref_vib, detector, strategy, p):
    """Algoritmo 1 do artigo, com estado explícito (P2 Coerência do algoritmo).

    * DET1 e DET2 são avaliados em corridas separadas (nunca em simultâneo).
    * O detetor corre sempre (também em A0/A1, apenas para contar alarmes).
    * Lockout: inicia a 0; após um alarme aceite fica L janelas ativo e
      decrementa 1 por janela; alarmes durante o lockout são suprimidos.
      O contador de persistência (DET1) é reposto a 0 após cada alarme.
    * A2*: só re-treinam se o buffer tiver >= buffer janelas; caso contrário o
      alarme é registado como 'deferred' e o modelo mantém-se.
    * A1*: re-treino periódico a cada a1_interval janelas, sem detetor.
    * Gate (A2-gate, A2-anchor-gate): candidato rejeitado -> mantém o modelo.
    * Referência KS fixa = AccX_RMS do treino de D0 (como master_script.py).
    Devolve também os tempos (ms) de cada re-treino e de cada validação.
    """
    trigger, data, gate = STRATS[strategy]
    cols = feat_cols(seq)
    X = seq[cols].reset_index(drop=True)
    H = X_hist[cols].reset_index(drop=True)
    anchor_idx = np.unique(np.linspace(0, len(H) - 1, min(p["anchor_k"], len(H))).round().astype(int))
    sc = StandardScaler().fit(H)
    m = ocsvm().fit(sc.transform(H))
    buf, kswin = [], []
    consec, lock = 0, 0
    st = {"n_updates": 0, "deferred_updates": 0, "rejected_updates": 0}
    t_fit, t_gate = [], []
    preds, alarms = [], []

    def try_refit():
        """Ajusta um candidato; aplica o gate se pedido. Devolve (scaler, modelo) ou None."""
        B = pd.DataFrame(buf, columns=cols)
        if data == "HIST+BUF":
            tr, val = pd.concat([H, B], ignore_index=True), None
        elif data == "ANCHOR":
            tr = pd.concat([H.iloc[anchor_idx], B], ignore_index=True)
            val = H.drop(index=anchor_idx)
        else:
            tr, val = B, H
        t0 = time.perf_counter()
        sc_new = StandardScaler().fit(tr)
        m_new = ocsvm().fit(sc_new.transform(tr))
        t_fit.append((time.perf_counter() - t0) * 1e3)
        if gate:
            t0 = time.perf_counter()
            spec_val = float((m_new.predict(sc_new.transform(val)) == 1).mean())
            t_gate.append((time.perf_counter() - t0) * 1e3)
            if spec_val < p["gate_tau"]:
                st["rejected_updates"] += 1
                return None
        st["n_updates"] += 1
        return sc_new, m_new

    for i in range(len(X)):
        xi = X.iloc[[i]]
        buf.append(xi.values[0])
        buf = buf[-p["buffer"]:]
        kswin.append(seq["AccX_RMS"].iloc[i])
        kswin = kswin[-p["ks_window"]:]
        y = int(m.predict(sc.transform(xi))[0])
        preds.append(y)

        if detector == "DET1":
            consec = consec + 1 if y == -1 else 0
            raw_alarm = consec >= p["persistence"]
        else:
            raw_alarm = len(kswin) == p["ks_window"] and ks_2samp(ref_vib, kswin).pvalue < p["alpha"]

        if lock > 0:
            lock -= 1
        elif raw_alarm:
            alarms.append(i)
            lock, consec = p["lockout"], 0
            if trigger == "detect":
                if len(buf) >= p["buffer"]:
                    r = try_refit()
                    if r is not None:
                        sc, m = r
                else:
                    st["deferred_updates"] += 1
        if trigger == "periodic" and i > 0 and i % p["a1_interval"] == 0:
            r = try_refit()
            if r is not None:
                sc, m = r
    st["fit_ms_mean"] = float(np.mean(t_fit)) if t_fit else np.nan
    st["gate_ms_mean"] = float(np.mean(t_gate)) if t_gate else np.nan
    st["n_train_update"] = (len(H) + p["buffer"] if data == "HIST+BUF" else
                            len(anchor_idx) + p["buffer"] if data == "ANCHOR" else
                            p["buffer"] if data else 0)
    return np.array(preds), alarms, st


def build_streams(seeds):
    """(cenário, semente, sequência, segmento por janela)."""
    hist, pre, post = stream_split()
    out = []
    for k in SHIFTED:
        reals = ([(s, synthetic_realisation(k, 1000 + s)) for s in range(seeds)]
                 if k in ("D3", "D5") else [(0, read_feat(k))])
        for s, dk in reals:
            seq = pd.concat([pre, dk, post], ignore_index=True)
            seg = np.array(["pre"] * len(pre) + ["shift"] * len(dk) + ["post"] * len(post))
            out.append((k, s, seq, seg))
    return hist, out


def evaluate_run(preds, alarms, seg, step_s):
    y = np.where(seg == "shift", -1, 1)
    r = binary_metrics(y, preds)
    on = int(np.argmax(seg == "shift"))
    off = int(len(seg) - np.argmax(seg[::-1] == "shift"))
    a = np.array(alarms, dtype=int)
    in_shift = a[(a >= on) & (a < off)]
    false_pre = int(((a < on)).sum())
    # alarmes no D0_post: só contam como falsos depois de a janela KS/persistência
    # deixar de conter janelas do regime alterado (margem de 20 janelas)
    false_post = int(((a >= off + 20)).sum())
    first = int(in_shift[0] - on) if len(in_shift) else np.nan
    spec = lambda s: float((preds[seg == s] == 1).mean())
    return {**r, "spec_pre": spec("pre"), "recall_shift": float((preds[seg == "shift"] == -1).mean()),
            "spec_post": spec("post"), "forgetting_drop": spec("pre") - spec("post"),
            "detected": int(len(in_shift) > 0), "delay_windows": first, "delay_s": first * step_s,
            "n_alarms_shift": int(len(in_shift)), "false_alarms_pre": false_pre,
            "false_alarms_post": false_post,
            "nominal_windows_eval": int((seg == "pre").sum() + max(0, (seg == "post").sum() - 20))}


def params():
    return dict(persistence=args.persistence, alpha=args.alpha, ks_window=args.ks_window,
                lockout=args.lockout, a1_interval=args.a1_interval, buffer=args.buffer,
                anchor_k=args.anchor_k, gate_tau=args.gate_tau)


def step_seconds():
    sc = pd.read_csv(os.path.join(OUT, "scenarios", "scenarios.csv")) if os.path.exists(
        os.path.join(OUT, "scenarios", "scenarios.csv")) else run_scenarios()[0]
    return float(sc.loc[sc.scenario == "D0", "window_step_s"].iloc[0])


def run_stream():
    strategies = list(STRATS) if args.mitigation else BASE_STRATS
    od = outdir(f"stream_return_to_nominal/{args.nominal_split}" + ("_mitigation" if args.mitigation else ""))
    step_s = step_seconds()
    hist, streams = build_streams(args.seeds)
    ref_vib = hist["AccX_RMS"].values
    p = params()
    rows = []
    for k, s, seq, seg in streams:
        for det in ["DET1", "DET2"]:
            for st in strategies:
                preds, alarms, info = simulate(seq, seg, hist, ref_vib, det, st, p)
                rows.append({"scenario": k, "seed": s, "detector": det, "strategy": st,
                             **info, **evaluate_run(preds, alarms, seg, step_s)})
        print(f"  {k} seed {s} concluído")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(od, "runs.csv"), index=False)

    metrics = ["weighted_f1", "f1_shift", "f1_nominal", "recall_shift", "spec_pre", "spec_post",
               "forgetting_drop", "n_updates", "rejected_updates", "fit_ms_mean", "gate_ms_mean"]
    # (a) por cenário: média sobre sementes (D3/D5) -> depois agregado global com
    #     peso igual por cenário (cada cenário conta uma vez)
    per_scen = df.groupby(["scenario", "detector", "strategy"])[metrics].mean().reset_index()
    per_scen_sd = df.groupby(["scenario", "detector", "strategy"])[metrics].std().reset_index()
    per_scen.to_csv(os.path.join(od, "per_scenario_mean.csv"), index=False)
    per_scen_sd.to_csv(os.path.join(od, "per_scenario_sd.csv"), index=False)
    glob = per_scen.groupby(["detector", "strategy"])[metrics].mean().reset_index()
    glob.to_csv(os.path.join(od, "global.csv"), index=False)

    # (b) forgetting: queda de especificidade no D0_post relativamente a A0 (controlo)
    a0 = per_scen[per_scen.strategy == "A0"][["scenario", "detector", "spec_post"]].rename(
        columns={"spec_post": "spec_post_A0"})
    fg = per_scen.merge(a0, on=["scenario", "detector"])
    fg["spec_post_minus_A0"] = fg.spec_post - fg.spec_post_A0
    fg.to_csv(os.path.join(od, "return_to_nominal.csv"), index=False)

    # (c) Detetores (corridas A0 = detetor sem adaptação): atrasos e falsos alarmes
    det = df[df.strategy == "A0"]
    dl = det.groupby(["scenario", "detector"]).agg(
        runs=("seed", "size"), detection_rate=("detected", "mean"),
        delay_mean_w=("delay_windows", "mean"), delay_sd_w=("delay_windows", "std"),
        delay_median_w=("delay_windows", "median"), delay_min_w=("delay_windows", "min"),
        delay_max_w=("delay_windows", "max")).reset_index()
    from scipy.stats import t as tdist
    dl["delay_ci95_w"] = dl.apply(lambda r: tdist.ppf(0.975, r.runs - 1) * r.delay_sd_w / np.sqrt(r.runs)
                                  if r.runs > 1 else np.nan, axis=1)
    dl["delay_mean_s"] = dl.delay_mean_w * step_s
    dl.to_csv(os.path.join(od, "detector_delays.csv"), index=False)

    # Falsos alarmes: D0_pre é comum a todas as corridas -> contar uma vez
    # (corrida D1, A0); D0_post (após margem) depende do que vem antes.
    fa = []
    for d in ["DET1", "DET2"]:
        one = det[(det.detector == d) & (det.scenario == "D1")].iloc[0]
        k, nwin = int(one.false_alarms_pre), int((stream_split()[1]).shape[0])
        hours = nwin * step_s / 3600
        lo, hi = _chi2_lo(k), _chi2_hi(k)
        fa.append({"detector": d, "segment": "D0_pre (nominal, unseen)", "windows": nwin,
                   "hours": hours, "false_alarms": k, "rate_per_h": k / hours,
                   "rate_ci95_lo": lo / hours, "rate_ci95_hi": hi / hours})
        sub = det[det.detector == d]
        k2 = int(sub.false_alarms_post.sum())
        n2 = int(sub.nominal_windows_eval.sum() - nwin * len(sub))
        h2 = n2 * step_s / 3600
        fa.append({"detector": d, "segment": "D0_post after shift (+20-window margin), all runs",
                   "windows": n2, "hours": h2, "false_alarms": k2,
                   "rate_per_h": k2 / h2 if h2 else np.nan,
                   "rate_ci95_lo": _chi2_lo(k2) / h2 if h2 else np.nan,
                   "rate_ci95_hi": _chi2_hi(k2) / h2 if h2 else np.nan})
    fa = pd.DataFrame(fa)
    # Repetição do protocolo original: D0 completo, referência = D0 completo
    # (in-sample), contagem de janelas com p < alpha SEM lockout
    d0 = read_feat("D0")
    pv = [ks_2samp(d0["AccX_RMS"].values, d0["AccX_RMS"].values[i - args.ks_window + 1:i + 1]).pvalue
          for i in range(args.ks_window - 1, len(d0))]
    fa_orig = {"windows_tested": len(pv), "windows_p_below_alpha": int(np.sum(np.array(pv) < args.alpha)),
               "alpha": args.alpha}
    for a in [1e-3, 1e-2, 5e-2]:
        fa_orig[f"p<{a}"] = int(np.sum(np.array(pv) < a))
    fa.to_csv(os.path.join(od, "false_alarms.csv"), index=False)
    with open(os.path.join(od, "false_alarms_original_protocol.json"), "w") as f:
        json.dump(fa_orig, f, indent=1)

    tbl = glob[["detector", "strategy", "weighted_f1", "f1_shift", "f1_nominal", "spec_pre",
                "spec_post", "n_updates"]]
    tex(tbl, os.path.join(od, "table_strategies_global.tex"),
        "Strategies on D0_pre -> Dk -> D0_post, mean over scenarios (equal weight)")
    pd.set_option("display.width", 250)
    print("\nGLOBAL (média por cenário, peso igual):\n" + glob.round(3).to_string(index=False))
    print("\nRETORNO A D0 (spec_post vs A0):\n" + fg[["scenario", "detector", "strategy", "spec_pre", "spec_post",
          "spec_post_minus_A0", "recall_shift", "n_updates"]].round(3).to_string(index=False))
    print("\nATRASOS:\n" + dl.round(2).to_string(index=False))
    print("\nFALSOS ALARMES:\n" + fa.round(3).to_string(index=False))
    print("Protocolo original (D0 in-sample, sem lockout):", fa_orig)
    return df


# ============================================================ 5. sensibilidade
def run_sensitivity():
    od = outdir(f"sensitivity/{args.nominal_split}" + ("_mitigation" if args.mitigation else ""))
    step_s = step_seconds()
    hist, streams = build_streams(min(args.seeds, 10))
    ref_vib = hist["AccX_RMS"].values
    base = params()
    if args.mitigation:
        return run_mitigation_sensitivity(od, step_s, hist, streams, ref_vib, base)
    grid = ([("DET1", dict(persistence=v)) for v in [3, 5, 10, 15, 20]] +
            [("DET2", dict(alpha=v)) for v in [1e-4, 1e-3, 1e-2, 5e-2]] +
            [("DET2", dict(ks_window=v)) for v in [10, 20, 30]] +
            [(d, dict(lockout=v)) for d in ["DET1", "DET2"] for v in [25, 50, 100]])
    rows = []
    for det, change in grid:
        p = {**base, **change}
        name, val = next(iter(change.items()))
        for k, s, seq, seg in streams:
            for st in ["A0", "A2"]:
                preds, alarms, info = simulate(seq, seg, hist, ref_vib, det, st, p)
                rows.append({"detector": det, "param": name, "value": val, "scenario": k, "seed": s,
                             "strategy": st, **info, **evaluate_run(preds, alarms, seg, step_s)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(od, "sensitivity_runs.csv"), index=False)
    scen = df.groupby(["detector", "param", "value", "strategy", "scenario"]).agg(
        detection_rate=("detected", "mean"), delay_w=("delay_windows", "mean"),
        false_alarms_pre=("false_alarms_pre", "mean"), weighted_f1=("weighted_f1", "mean"),
        spec_post=("spec_post", "mean"), n_updates=("n_updates", "mean")).reset_index()
    summ = scen.groupby(["detector", "param", "value", "strategy"]).mean(numeric_only=True).reset_index()
    summ.to_csv(os.path.join(od, "sensitivity_summary.csv"), index=False)
    print(summ.round(3).to_string(index=False))
    return summ


def run_mitigation_sensitivity(od, step_s, hist, streams, ref_vib, base):
    """Sensibilidade da mitigação ao nº de âncoras K e ao limiar do gate tau."""
    grid = ([("A2-anchor", dict(anchor_k=k)) for k in [5, 10, 20, 40]] +
            [("A2-anchor-gate", dict(anchor_k=k)) for k in [5, 10, 20, 40]] +
            [("A2-anchor-gate", dict(gate_tau=t)) for t in [0.5, 0.6, 0.7, 0.8, 0.9]] +
            [("A2-gate", dict(gate_tau=t)) for t in [0.5, 0.6, 0.7, 0.8, 0.9]])
    rows = []
    for st, change in grid:
        p = {**base, **change}
        name, val = next(iter(change.items()))
        for det in ["DET1", "DET2"]:
            for k, s, seq, seg in streams:
                preds, alarms, info = simulate(seq, seg, hist, ref_vib, det, st, p)
                rows.append({"strategy": st, "param": name, "value": val, "detector": det,
                             "scenario": k, "seed": s, **info, **evaluate_run(preds, alarms, seg, step_s)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(od, "mitigation_sensitivity_runs.csv"), index=False)
    m = ["weighted_f1", "recall_shift", "spec_post", "n_updates", "rejected_updates"]
    summ = (df.groupby(["strategy", "param", "value", "detector", "scenario"])[m].mean()
            .groupby(["strategy", "param", "value", "detector"]).mean().reset_index())
    summ.to_csv(os.path.join(od, "mitigation_sensitivity_summary.csv"), index=False)
    print(summ.round(3).to_string(index=False))
    return summ


# ============================================================ main
if __name__ == "__main__":
    check_feature_replica()
    meta = {"started": datetime.now().isoformat(timespec="seconds"), "platform": platform.platform(),
            "python": sys.version.split()[0], "sklearn": sklearn.__version__, "args": vars(args)}
    cmds = ["scenarios", "features", "a0", "stream", "sensitivity"] if args.cmd == "all" else [args.cmd]
    for c in cmds:
        print(f"\n{'=' * 30} {c} {'=' * 30}")
        {"scenarios": run_scenarios, "features": run_features, "a0": run_a0,
         "stream": run_stream, "sensitivity": run_sensitivity}[c]()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"metadata_{args.cmd}.json"), "w") as f:
        json.dump(meta, f, indent=2)
