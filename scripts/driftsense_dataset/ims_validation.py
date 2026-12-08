#!/usr/bin/env python3
"""
Descrição: Validação do Algoritmo 1 do DriftSense numa falha física verificada
           (NASA/IMS Bearings, ensaio 2, rolamento 1: falha da pista exterior).
Autores: Eduarda Pereira, Gonçalo Ferreira, Gonçalo Magalhães

Responde à revisão P1 "Relevância industrial dos cenários" (falha física /
dados industriais com anomalias verificadas).

Protocolo (fixado antes de correr; nada é ajustado aos resultados):
  * Dados: 984 snapshots de 1 s a 20 kHz, um a cada 10 min (~7 dias), canal 0
    (rolamento 1). Desfecho documentado: falha da pista exterior do rolamento 1
    no fim do ensaio.
  * Entradas do modelo (por snapshot = uma janela): famílias temporal e espectral
    como no DriftSense (média, desvio-padrão, RMS, mín, máx, pico-a-pico,
    assimetria, curtose, fator de crista, frequência de pico, energia em
    0-1 kHz, 1-5 kHz e 5-10 kHz).
  * Rótulos INDEPENDENTES das entradas (corrige a circularidade de
    IMS_Bearings/01_feature_engineering.py, que rotulava por limiares de RMS,
    sendo o RMS também uma entrada): indicador de envelope na frequência de
    defeito da pista exterior (BPFO = 236.4 Hz, eixo a 2000 rpm) e nas 2 harmónicas
    seguintes, normalizado pela mediana do espetro de envelope. Este indicador
    NÃO é entrada do modelo.
    Início da falha = primeiro snapshot de uma sequência de >= RUN snapshots
    consecutivos com log(indicador) > média + K*dp do dia de referência
    (primeiros 144 snapshots). K = 3, RUN = 6 (1 h); sensibilidade reportada.
  * Treino = primeiros 144 snapshots (24 h); stream = restantes, por ordem.
  * Algoritmo 1 = revision_analyses.simulate() (o mesmo código dos resultados do
    artigo), com os mesmos parâmetros do DriftSense (P = 10, alpha = 1e-3,
    N_test = 20, lockout = 50, buffer = 20, A1 a cada 50, K_anchor = 20,
    tau = 0.8, OC-SVM nu = 0.05, gamma = auto). NOTA: um passo = 10 min, por
    isso P = 10 equivale a 100 min e o lockout a 8.3 h.
  * Pergunta central: a adaptação "aprende" a falha como normal? Mede-se a
    recall no fim de vida (últimas 24 h) além da recall global.

Ensaio único (uma corrida até à falha): sem barras de erro.

Saídas (results/driftsense_dataset/metrics/revision/ims_validation/):
  features.csv, labels.csv, onset_sensitivity.csv, runs.csv,
  predictions.csv, ims_stream.png, metadata.json
Uso:
    python ims_validation.py               # extrai features (cache) e corre tudo
"""

import glob
import json
import os
import platform
import sys

import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import kurtosis, skew

sys.argv = [sys.argv[0], "stream"]          # usa os valores por omissão do artigo
import revision_analyses as ra               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../.."))
RAW = os.path.join(ROOT, "data/IMS_Bearings/raw/2nd_test")
OUT = os.path.join(ROOT, "results/driftsense_dataset/metrics/revision/ims_validation")

FS = 20480.0                 # 20480 pontos por snapshot de 1 s. A documentação diz "20 kHz", mas com
                             # 20000 Hz a linha de falha aparece em 230.5 Hz (= 236.0 x 20000/20480);
                             # com 20480 Hz coincide com a BPFO publicada (236 Hz).
BPFO = 236.4                 # 8 * 33.33 Hz * (1 - d/D cos(phi)), ZA-2115
TOL_HZ = 4.0
ENV_BAND = (1000.0, 9000.0)  # banda de demodulação (larga, fixada a priori)
N_REF = 144                  # 24 h de referência / treino
K_SD, RUN = 3.0, 6
LAST_H = 24                  # "fim de vida" = últimas 24 h
STEP_MIN = 10.0
STRATEGIES = ["A0", "A1", "A1-buf", "A2", "A2-hist", "A2-anchor", "A2-gate", "A2-anchor-gate"]


def snapshot_features(x):
    n = len(x)
    xc = x - x.mean()
    X = np.abs(rfft(xc)) ** 2 / n
    f = rfftfreq(n, 1 / FS)
    band = lambda lo, hi: float(X[(f >= lo) & (f < hi)].sum())
    rms = float(np.sqrt(np.mean(x ** 2)))
    feats = {
        "AccX_Mean": float(x.mean()), "AccX_Std": float(x.std()), "AccX_RMS": rms,
        "AccX_Min": float(x.min()), "AccX_Max": float(x.max()), "AccX_P2P": float(np.ptp(x)),
        "AccX_Skew": float(skew(x)), "AccX_Kurt": float(kurtosis(x)),
        "AccX_Crest": float(np.max(np.abs(x)) / rms), "AccX_PeakFreq": float(f[np.argmax(X[1:]) + 1]),
        "AccX_E0_1k": band(1, 1000), "AccX_E1_5k": band(1000, 5000), "AccX_E5_10k": band(5000, 10000),
    }
    # indicador de envelope (só para rótulos)
    sos = butter(4, ENV_BAND, btype="bandpass", fs=FS, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, xc)))
    E = np.abs(rfft(env - env.mean())) / n
    ref = np.median(E[(f >= 10) & (f <= 1000)])
    amp = sum(E[(f >= h * BPFO - TOL_HZ) & (f <= h * BPFO + TOL_HZ)].max() for h in (1, 2, 3))
    feats["_env_bpfo_ratio"] = float(amp / ref)
    feats["_env_peak_hz_150_350"] = float(f[(f >= 150) & (f <= 350)][np.argmax(E[(f >= 150) & (f <= 350)])])
    return feats


def load_features():
    cache = os.path.join(OUT, "features.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, parse_dates=["Timestamp"])
    files = sorted(glob.glob(os.path.join(RAW, "2004*")))
    rows = []
    for i, p in enumerate(files):
        x = np.loadtxt(p, usecols=0)
        r = snapshot_features(x)
        r["Timestamp"] = pd.to_datetime(os.path.basename(p), format="%Y.%m.%d.%H.%M.%S")
        rows.append(r)
        if i % 200 == 0:
            print(f"  {i}/{len(files)}")
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def onset_index(ind, k, run):
    z = np.log(ind)
    mu, sd = z[:N_REF].mean(), z[:N_REF].std()
    above = z > mu + k * sd
    for i in range(N_REF, len(z) - run + 1):
        if above[i:i + run].all():
            return i
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load_features()
    ind = df["_env_bpfo_ratio"].to_numpy()

    sens = []
    for k in (2.0, 3.0, 4.0, 5.0):
        for run in (3, 6, 12):
            o = onset_index(ind, k, run)
            sens.append({"k_sd": k, "run": run, "onset_idx": o,
                         "onset_time": None if o is None else str(df.Timestamp.iloc[o]),
                         "hours_before_end": None if o is None else (len(df) - o) * STEP_MIN / 60})
    pd.DataFrame(sens).to_csv(os.path.join(OUT, "onset_sensitivity.csv"), index=False)
    onset = onset_index(ind, K_SD, RUN)
    assert onset is not None and onset > N_REF, "sem início de falha detetável"
    lab = pd.DataFrame({"Timestamp": df.Timestamp, "label": np.where(np.arange(len(df)) >= onset, -1, 1),
                        "env_bpfo_ratio": ind})
    lab.to_csv(os.path.join(OUT, "labels.csv"), index=False)
    print(f"Início da falha (K={K_SD}, RUN={RUN}): snapshot {onset} = {df.Timestamp.iloc[onset]} "
          f"({(len(df) - onset) * STEP_MIN / 60:.1f} h antes do fim)")

    cols = [c for c in df.columns if c.startswith("AccX_")]
    X = df[cols]
    hist, seq = X.iloc[:N_REF].reset_index(drop=True), X.iloc[N_REF:].reset_index(drop=True)
    seg = np.where(np.arange(N_REF, len(df)) >= onset, "shift", "pre")
    n_last = int(LAST_H * 60 / STEP_MIN)
    ref_vib = hist["AccX_RMS"].to_numpy()
    p = ra.params()

    runs, preds_out = [], {"Timestamp": df.Timestamp.iloc[N_REF:].to_numpy(), "segment": seg}
    on = int(np.argmax(seg == "shift"))
    for det in ("DET1", "DET2"):
        for s in STRATEGIES:
            pr, al, st = ra.simulate(seq, seg, hist, ref_vib, det, s, p)
            y = np.where(seg == "shift", -1, 1)
            met = ra.binary_metrics(y, pr)
            a = np.array(al, dtype=int)
            false_pre = int((a < on).sum())
            after = a[a >= on]
            runs.append({
                "detector": det, "strategy": s, **{k: met[k] for k in met if not isinstance(met[k], tuple)},
                "spec_pre_onset": float((pr[seg == "pre"] == 1).mean()),
                "recall_fault": float((pr[seg == "shift"] == -1).mean()),
                f"recall_last_{LAST_H}h": float((pr[-n_last:] == -1).mean()),
                "false_alarms_pre_onset": false_pre,
                "false_alarms_per_day": false_pre / ((on) * STEP_MIN / 60 / 24),
                "first_alarm_after_onset_h": float((after[0] - on) * STEP_MIN / 60) if len(after) else np.nan,
                "n_alarms": len(a), **st})
            preds_out[f"{det}_{s}"] = pr
    R = pd.DataFrame(runs)
    R.to_csv(os.path.join(OUT, "runs.csv"), index=False)
    pd.DataFrame(preds_out).to_csv(os.path.join(OUT, "predictions.csv"), index=False)

    show = ["detector", "strategy", "weighted_f1", "spec_pre_onset", "recall_fault", f"recall_last_{LAST_H}h",
            "false_alarms_pre_onset", "first_alarm_after_onset_h", "n_updates", "rejected_updates"]
    pd.set_option("display.width", 220)
    print(R[[c for c in show if c in R.columns]].round(3).to_string(index=False))

    plot(df, onset, preds_out)
    import sklearn
    with open(os.path.join(OUT, "metadata.json"), "w") as f:
        json.dump({"fs": FS, "bpfo_hz": BPFO, "tol_hz": TOL_HZ, "env_band": ENV_BAND, "n_ref": N_REF,
                   "k_sd": K_SD, "run": RUN, "onset_idx": onset, "onset_time": str(df.Timestamp.iloc[onset]),
                   "n_snapshots": len(df), "params": p, "features": cols,
                   "python": platform.python_version(), "sklearn": sklearn.__version__}, f, indent=2)


def plot(df, onset, preds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = (df.Timestamp - df.Timestamp.iloc[0]).dt.total_seconds() / 86400
    fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True,
                           gridspec_kw={"height_ratios": [1.2, 1.2, 1.6]})
    ax[0].plot(t, df["AccX_RMS"], lw=0.8, color="#444")
    ax[0].set_ylabel("RMS (g)\n[model input]")
    ax[1].semilogy(t, df["_env_bpfo_ratio"], lw=0.8, color="#444")
    ax[1].set_ylabel("Envelope at BPFO\n[label only]")
    shown = ["A0", "A2", "A2-hist", "A2-anchor-gate"]
    ts = t.iloc[N_REF:].to_numpy()
    for j, s in enumerate(shown):
        pr = preds[f"DET1_{s}"]
        ax[2].scatter(ts[pr == -1], np.full((pr == -1).sum(), j), s=2, color="#b2182b", marker="|")
    ax[2].set_yticks(range(len(shown)), shown)
    ax[2].set_ylim(-0.6, len(shown) - 0.4)
    ax[2].set_ylabel("flagged as fault\n(DET1)")
    for a in ax:
        a.axvline(t.iloc[onset], color="#2166ac", ls="--", lw=1)
        a.axvspan(0, t.iloc[N_REF - 1], color="#ddd", alpha=0.5, lw=0)
    ax[2].set_xlabel("days since start of test 2 (grey = training day; dashed = fault onset)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ims_stream.png"), dpi=150)
    plt.close(fig)

    # versão de uma coluna para o artigo (IEEE, 3.5 in)
    # fontes TrueType (42): o IEEE PDF eXpress rejeita fontes Type 3
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 2.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.1]})
    ax[0].semilogy(t, df["_env_bpfo_ratio"], lw=0.6, color="#444")
    ax[0].set_ylabel("Envelope at\nBPFO (label)")
    for j, s in enumerate(shown):
        pr = preds[f"DET1_{s}"]
        ax[1].scatter(ts[pr == -1], np.full((pr == -1).sum(), j), s=1, color="#b2182b", marker="|", lw=0.6)
    ax[1].set_yticks(range(len(shown)), shown)
    ax[1].set_ylim(-0.6, len(shown) - 0.4)
    for a in ax:
        a.axvline(t.iloc[onset], color="#2166ac", ls="--", lw=0.8)
        a.axvspan(0, t.iloc[N_REF - 1], color="#ddd", alpha=0.6, lw=0)
    ax[1].set_xlabel("Days since start of IMS test 2")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "ims_stream_column.pdf"))
    fig.savefig(os.path.join(OUT, "ims_stream_column.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
