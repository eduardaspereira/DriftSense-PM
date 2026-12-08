#!/usr/bin/env python3
"""
Descrição: Reconstrói a tabela de estratégias do artigo ("Scenario-averaged
           performance on blocked streams") a partir dos runs.csv gerados por
           revision_analyses.py stream.
Autores: Eduarda Pereira, Gonçalo Ferreira, Gonçalo Magalhães

Agregação (igual à do artigo):
  1. por execução: BA = balanced_acc; MCC calculado de TP/FN/FP/TN
     (MCC = 0 quando o denominador é 0); Ret. = spec_post;
  2. média sobre as realizações de ruído dentro de cada cenário (D3, D5: 30);
  3. média com peso igual sobre os cinco cenários D1..D5.

Só usa a biblioteca padrão. Uso (a partir da raiz do projeto ou de qualquer pasta):
    python scripts/driftsense_dataset/paper_strategy_table.py
    python scripts/driftsense_dataset/paper_strategy_table.py --runs <runs.csv> [--csv out.csv]
"""
import argparse
import csv
import math
import os
from collections import defaultdict

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
DEFAULT_RUNS = os.path.join(
    ROOT, "results/driftsense_dataset/metrics/revision/stream_return_to_nominal/blocked_mitigation/runs.csv")
ORDER = ["A0", "A1", "A1-buf", "A2", "A2-hist", "A2-anchor", "A2-gate", "A2-anchor-gate"]


def mcc(tp, fn, fp, tn):
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=DEFAULT_RUNS)
    ap.add_argument("--csv", default=None, help="opcional: gravar a tabela em CSV")
    args = ap.parse_args()

    per = defaultdict(lambda: defaultdict(list))   # (det, strat) -> scenario -> [(ba, mcc, ret)]
    with open(args.runs, newline="") as f:
        for r in csv.DictReader(f):
            tp, fn, fp, tn = (float(r[k]) for k in ("TP", "FN", "FP", "TN"))
            per[(r["detector"], r["strategy"])][r["scenario"]].append(
                (float(r["balanced_acc"]), mcc(tp, fn, fp, tn), float(r["spec_post"])))

    rows = []
    for (det, strat), scen in per.items():
        means = [[sum(x[i] for x in runs) / len(runs) for i in range(3)] for runs in scen.values()]
        ba, m, ret = (sum(v[i] for v in means) / len(means) for i in range(3))
        rows.append({"detector": det, "strategy": strat, "n_scenarios": len(means),
                     "BA": round(ba, 3), "MCC": round(m, 3), "Ret": round(ret, 3)})
    rows.sort(key=lambda r: (r["detector"], ORDER.index(r["strategy"]) if r["strategy"] in ORDER else 99))

    print(f"{'Det':5} {'Strategy':16} {'BA':>6} {'MCC':>6} {'Ret':>6}")
    for r in rows:
        print(f"{r['detector']:5} {r['strategy']:16} {r['BA']:6.3f} {r['MCC']:6.3f} {r['Ret']:6.3f}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
