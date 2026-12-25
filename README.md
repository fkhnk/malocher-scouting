# Malocher Scouting

Prototyp für das Modul *AI Business Intelligence* (FOM, Master Business Consulting & Digital Management).

Ein Scout beschreibt in Alltagssprache, welchen Spieler er sucht. Gemini übersetzt die Anfrage in
Suchparameter, die gegen ein Pydantic-Schema validiert werden. Die Bewertung erfolgt deterministisch
mit Pandas/NumPy: Filter, Tactical Fit, Cosine Similarity zum SOLL-Profil bzw. Referenzspieler,
Perzentil-Badges und Radar-Charts. Ein KI-Bericht fasst die Ergebnisse zusammen. Im Chat können Fragen getippt oder
eingesprochen werden (Transkription durch Gemini); Antworten nutzen Spieler- und Kaderdaten.

**Datenbasis:** EA SPORTS FC 26 Spielerdaten (`FC26_20250921.csv`, 18.405 Spieler). Spiel-Ratings,
keine realen Event- oder Trackingdaten.

## Dateien

| Datei | Inhalt |
| --- | --- |
| `app.py` | Streamlit-Oberfläche |
| `scout_core.py` | Kernlogik: Schema, LLM-Extraktion, Ranking, Badges |
| `evaluation/testset.json` | 36 Testanfragen mit Gold-Standard |
| `evaluation/evaluate.py` | Precision/Recall/F1, Schema-Validität, Precision@5 |

## Start

```bash
pip install -r requirements.txt
# .streamlit/secrets.toml:
#   GEMINI_API_KEY = "..."
#   GEMINI_MODEL = "gemini-helium"   # optional; Fallbacks: gemini-4-hydrogen, gemini-3.8-flash,
#                                      gemini-3.6-flash, gemini-3.5-flash-lite
streamlit run app.py
```

## Evaluation

```bash
export GEMINI_API_KEY=...        # Windows PowerShell: $env:GEMINI_API_KEY="..."
python evaluation/evaluate.py --runs 3 --reports 10
```

Ergebnisse in `evaluation/results/`. Modell wählbar mit `--model`.

## Externe Validierung (StatsBomb Open Data)

`validation/validate_malocher.py` gleicht den Malocher-Index mit realen Event-Daten ab
(UEFA Euro 2024, Copa América 2024, 1. Bundesliga 2023/24, dort nur die 34 Spiele von Bayer Leverkusen): Pressings, Tacklings,
Balleroberungen und Interceptions je 90 Minuten, ballbesitzbereinigt.

```bash
python validation/validate_malocher.py --download   # lädt die Rohdaten einmalig nach /tmp/sb
```

Ergebnis (239 zugeordnete Feldspieler): Spearman ρ = 0,20 (p = 0,002) für den Malocher-Index,
ρ = 0,16 für OVR als Baseline; im Mittelfeld ρ = 0,28. Details in `validation/results/summary.md`.

Daten: [StatsBomb Open Data](https://github.com/statsbomb/open-data), Nutzung gemäß StatsBomb-Lizenz
mit Quellenangabe „Data provided by StatsBomb“.

### Kalibrierung des Malocher-Index und Faktencheck (v12)

- `validation/calibrate_malocher.py`: Gewichte des Malocher-Index an den StatsBomb-Daten kalibriert
  (nicht-negative Regression, 50 % Shrinkage zu den theoretischen Gewichten, 5-fache Kreuzvalidierung
  mit 20 Wiederholungen). Kreuzvalidiertes Spearman ρ steigt von 0,19 (v1) auf 0,24 (v2).
  Ergebnis in `validation/results/calibration.md`.
- Faktencheck: `scout_core.check_report` gleicht Rangaussagen der KI-Berichte („höchste Pace“,
  „günstigste Option“) mit der Kandidatentabelle ab; die App zeigt Abweichungen direkt unter dem Bericht.
  `evaluation/check_reports.py` wendet ihn auf die gespeicherten Evaluationsberichte an.
- Spieler-Steckbrief zeigt für 239 abgeglichene Spieler reale Event-Werte je 90 Minuten (StatsBomb).

### Erklärbarkeit und Robustheit (v13)

- Score-Zerlegung: Beitrag jedes Kriteriums zum Scouting-Score gegenüber dem Durchschnitt der Kandidaten
  (`scout_core.score_contributions`; bei linearem Score exakt Shapley-Werte).
- Robustheit: 400 Dirichlet-Varianten der Score-Gewichte je Anfrage (`scout_core.rank_stability`).
  Über die 36 Testanfragen bleiben im Mittel 77 % der Top 5 erhalten, Platz 1 in 65 % der Varianten
  (`evaluation/robustness.py`, Ergebnis in `evaluation/results/robustness.md`).

### Design (v14)

Eigenes Theme in Königsblau (`.streamlit/config.toml`), Schrift Inter (selbst gehostet unter `static/fonts/`,
SIL Open Font License, siehe `LICENSE-Inter.txt`), Kartenlayout, einheitliche und auf Farbfehlsichtigkeit
geprüfte Diagrammfarben. Kennzahlen und Spielerkarten brechen auf schmalen Bildschirmen um.
Funktionen und Berechnungen sind gegenüber v13 unverändert.

### Dark Mode, Filterleiste, neue Startseiten (v15)

- Heller und dunkler Modus (`[theme.light]`, `[theme.dark]` in `.streamlit/config.toml`), umschaltbar oben rechts,
  Diagramme passen sich an.
- Filter stehen direkt unter dem Suchfeld statt in der Seitenleiste. Werte aus der Anfrage werden übernommen und
  lassen sich danach ändern; ohne Text läuft die Suche nur mit Filtern und ohne KI.
- Standardmodell `gemini-helium` (seit 18.12.2026, Nachfolger von `gemini-4-hydrogen`). Ein Secret mit
  `gemini-4-hydrogen` wird automatisch umgestellt. Für Gemini 4 und Helium ist die Denkstufe gesetzt (Extraktion und
  Chat `low`, Bericht `medium`). Verbindungstest unter „Methodik & Glossar“.
- Die Evaluation wurde mit `gemini-3.5-flash-lite` durchgeführt und nicht mit dem neuen Standardmodell wiederholt.
- Steckbrief mit Positionsvergleich und ähnlichen Spielern, Chat mit Fragevorschlägen und Datenkontext, eigene Shortlist-Seite.
- Gleichnamige Ligen (z. B. Bundesliga in Deutschland und Österreich) werden getrennt; vorher filterte „Bundesliga“ beide.
  Dadurch ändern sich Liga-Perzentile, nicht der Scouting-Score.
