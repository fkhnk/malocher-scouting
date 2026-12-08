"""
Robustheit des Rankings (Ergänzung zu FF2): Wie stark hängen die Top-5 von den gesetzten
Gewichten des Scouting-Scores ab?

Für jede der 36 Testanfragen (Gold-Parameter) werden 400 Gewichtsvarianten aus einer
Dirichlet-Verteilung um die gesetzten Gewichte gezogen (Konzentration 40, Standardabweichung
je Gewicht etwa 5 bis 7 Prozentpunkte). Gemessen wird, wie oft die Top-5 bzw. der Top-1
erhalten bleiben. Aufruf: python evaluation/robustness.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scout_core as core  # noqa: E402

df = core.load_data(str(ROOT / "FC26_20250921.csv"))
cases = json.loads((ROOT / "evaluation" / "testset.json").read_text(encoding="utf-8"))
rows = []
for case in cases:
    q, _ = core.apply_club_defaults(core.ScoutQuery.model_validate(case["gold"]))
    res = core.rank_players(df, q, case["query"])
    cand = res["results"]
    if len(cand) < 6:
        continue
    st = core.rank_stability(cand, res["meta"])
    rows.append({"id": case["id"], "n_candidates": len(cand), "top5_stability": st["mean_top"],
                 "top1_stability": st["top1"], "min_player_stability": min(st["per_player"].values())})
r = pd.DataFrame(rows)
out = ROOT / "evaluation" / "results"
out.mkdir(parents=True, exist_ok=True)
r.to_csv(out / "robustness.csv", index=False)
lines = ["# Robustheit des Rankings gegenüber den Score-Gewichten", "",
         f"Anfragen mit mindestens 6 Kandidaten: {len(r)} von {len(cases)}", "",
         f"- Anteil der Top-5-Spieler, die in den Top-5 bleiben (Mittel): {r.top5_stability.mean():.3f}",
         f"- Top-1 bleibt auf Platz 1 (Mittel): {r.top1_stability.mean():.3f} "
         f"(Median {r.top1_stability.median():.3f})",
         f"- Anfragen, in denen der Top-1 in mindestens 80 % der Varianten Platz 1 bleibt: "
         f"{(r.top1_stability >= 0.8).sum()} von {len(r)}",
         f"- Instabilster Top-5-Platz (Mittel über Anfragen): {r.min_player_stability.mean():.3f}"]
(out / "robustness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
