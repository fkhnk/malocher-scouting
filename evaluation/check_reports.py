"""
Wendet den Faktencheck (scout_core.check_report) auf die gespeicherten KI-Berichte an.

Aufruf: python evaluation/check_reports.py
Hinweis: Der Faktencheck wurde anhand dieser zehn Berichte entwickelt; die Erkennungsrate
ist daher nicht unabhängig geprüft.
"""
import io
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scout_core as core  # noqa: E402

REP = ROOT / "evaluation" / "results" / "reports"
total = 0
for f in sorted(REP.glob("bericht_*.md")):
    t = f.read_text(encoding="utf-8")
    cand = pd.read_fwf(io.StringIO(t.split("```")[1].strip("\n")))
    text = t.split("## Bericht")[1].split("## Prüfung")[0]
    n, issues = core.check_report(text, cand)
    total += n
    print(f"{f.name}: {n} Vergleichsaussagen geprüft, {len(issues)} Abweichung(en)")
    for i in issues:
        print(f"   - {i['spieler']}: {i['kennzahl']} {i['wert_spieler']:g} "
              f"({i['richtung']} = {i['wert_richtig']:g}, {i['richtig']})")
print("Gesamt geprüft:", total)
