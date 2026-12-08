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
#   GEMINI_MODEL = "gemini-4-hydrogen"   # optional; Fallbacks: gemini-3.8-flash, gemini-3.5-flash-lite
streamlit run app.py
```

## Evaluation

```bash
export GEMINI_API_KEY=...        # Windows PowerShell: $env:GEMINI_API_KEY="..."
python evaluation/evaluate.py --runs 3 --reports 10
```

Ergebnisse in `evaluation/results/`. Modell wählbar mit `--model`.
