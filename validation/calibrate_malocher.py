"""
Kalibrierung der Malocher-Index-Gewichte an realen Event-Daten (StatsBomb Open Data).

Eingabe: validation/results/malocher_validation.csv (aus validate_malocher.py).
Vorgehen:
1. Nicht-negative Regression (NNLS) des realen Arbeits-Scores auf die fünf
   standardisierten EA-FC-Attribute, Gewichte auf Summe 1 normiert.
2. Shrinkage: finale Gewichte = 50 % theoretische Ausgangsgewichte (v1)
   + 50 % kalibrierte Gewichte, auf 5 %-Schritte gerundet. Das begrenzt
   Überanpassung an die kleine Stichprobe und erhält die inhaltliche Idee des Index.
3. Güte außerhalb der Stichprobe: 5-fache Kreuzvalidierung, 20 Wiederholungen
   (Kalibrierung nur auf den Trainingsdaten, Spearman-rho auf den Testdaten).

Aufruf: python validation/calibrate_malocher.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scout_core as core  # noqa: E402

RES = ROOT / "validation" / "results"
COLS = list(core.MALOCHER_WEIGHTS_V1)
W0 = np.array([core.MALOCHER_WEIGHTS_V1[c] for c in COLS])
LAMBDA = 0.5


def nnls_weights(d):
    X = d[COLS].values.astype(float)
    sd = X.std(0)
    b, _ = nnls((X - X.mean(0)) / sd, d["real_work_score"].values - d["real_work_score"].mean())
    w = b / sd
    return w / w.sum() if w.sum() > 0 else W0


def shrink(d):
    return (1 - LAMBDA) * W0 + LAMBDA * nnls_weights(d)


def rho(d, w):
    return spearmanr(d[COLS].values @ w, d["real_work_score"])


def main():
    v = pd.read_csv(RES / "malocher_validation.csv")
    rng = np.random.default_rng(42)
    cv = {"v1 (theoretisch)": [], "kalibriert (NNLS)": [], "Shrinkage 50 %": []}
    for _ in range(20):
        folds = np.array_split(rng.permutation(len(v)), 5)
        for k in range(5):
            te, tr = v.iloc[folds[k]], v.drop(v.index[folds[k]])
            cv["v1 (theoretisch)"].append(rho(te, W0)[0])
            cv["kalibriert (NNLS)"].append(rho(te, nnls_weights(tr))[0])
            cv["Shrinkage 50 %"].append(rho(te, shrink(tr))[0])
    w_cal = nnls_weights(v)
    w_shr = shrink(v)
    w_new = np.array([core.MALOCHER_WEIGHTS[c] for c in COLS])  # gerundete Shrinkage-Gewichte, im Tool verwendet
    lines = ["# Kalibrierung des Malocher-Index", "",
             f"Stichprobe: {len(v)} Feldspieler (StatsBomb Open Data, >= 270 Min.)", "",
             "| Attribut | v1 (theoretisch) | NNLS-kalibriert | Shrinkage 50 % | v2 (gerundet, verwendet) |", "| --- | --- | --- | --- | --- |"]
    for c, a, b, m, n in zip(COLS, W0, w_cal, w_shr, w_new):
        lines.append(f"| {c} | {a:.2f} | {b:.2f} | {m:.3f} | {n:.2f} |")
    lines += ["", "| Variante | rho Kreuzvalidierung (Mittel) | SD |", "| --- | --- | --- |"]
    for k, x in cv.items():
        lines.append(f"| {k} | {np.mean(x):.3f} | {np.std(x):.3f} |")
    r1, p1 = rho(v, W0)
    r2, p2 = rho(v, w_new)
    lines += ["", f"Gesamte Stichprobe (in-sample): v1 rho = {r1:.3f} (p = {p1:.4f}), v2 rho = {r2:.3f} (p = {p2:.2g})", "",
              "| Positionsgruppe | n | rho v1 | rho v2 |", "| --- | --- | --- | --- |"]
    for g, d in v.groupby("group"):
        lines.append(f"| {g} | {len(d)} | {rho(d, W0)[0]:.2f} | {rho(d, w_new)[0]:.2f} |")
    (RES / "calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame({k: x for k, x in cv.items()}).to_csv(RES / "calibration_cv.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
