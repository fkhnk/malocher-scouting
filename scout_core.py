"""
Malocher Scout – Kernlogik (ohne Streamlit), damit App und Evaluation
dieselben Funktionen verwenden.

Pipeline:
1. Freitext -> Gemini -> JSON, validiert gegen das Pydantic-Schema ScoutQuery
2. Deterministische Analyse (Pandas/NumPy): Filter, Tactical Fit,
   Cosine Similarity zum SOLL-Profil, Scouting-Score
3. Erklärbarkeit: Perzentil-Badges (Position bzw. Position + Liga)

Datenbasis: EA SPORTS FC 26 Spielerdaten (FC26_20250921.csv). Es handelt sich
um Spiel-Ratings, nicht um reale Event- oder Trackingdaten.
"""

from __future__ import annotations

import json
import re
import time
from typing import List, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError, field_validator
from sklearn.metrics.pairwise import cosine_similarity

# Bei jeder Änderung zusammen mit CORE_VERSION in app.py erhöhen
VERSION = "15.3"

# ---------------------------------------------------------------------------
# Konstanten
# ---------------------------------------------------------------------------
# Stand 25.12.2026 (https://ai.google.dev/gemini-api/docs/changelog):
# gemini-helium ist seit 18.12.2026 allgemein verfügbar und Nachfolger von
# gemini-4-hydrogen (gleicher Preis, kostenloses Kontingent). gemini-3.5-flash ist
# abgekündigt und wurde durch gemini-3.6-flash ersetzt.
# Das erste Modell kann über das Secret GEMINI_MODEL überschrieben werden (models_for()).
DEFAULT_MODEL = "gemini-helium"
FALLBACK_MODELS = [
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]
MODEL_LABELS = {
    "gemini-helium": "Gemini Helium",
    "gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-3.6-flash": "Gemini 3.6 Flash",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
}
# Abgelöste Kennungen, die noch in den Secrets stehen können -> Nachfolger
SUCCESSORS = {
    "gemini-4-hydrogen": "gemini-helium",
    "gemini-3.7-flash": "gemini-3.8-flash",
    "gemini-3.5-flash": "gemini-3.6-flash",
}


def models_for(preferred: Optional[str] = None) -> List[str]:
    """Bevorzugtes Modell zuerst, danach die Fallbacks ohne Duplikate."""
    order = [preferred] if preferred else []
    return order + [m for m in FALLBACK_MODELS if m not in order]


def available_models(client) -> Optional[set]:
    """Modelle, die der API-Schlüssel nutzen darf (None, wenn die Abfrage scheitert).

    Die Modellliste verbraucht kein Kontingent für Textanfragen.
    """
    try:
        return {(m.name or "").split("/")[-1] for m in client.models.list()
                if not m.supported_actions or "generateContent" in m.supported_actions}
    except Exception:
        return None


def _config(model: str, thinking: Optional[str] = None, **extra) -> Optional[dict]:
    """Anfrage-Konfiguration. Gemini 4 und Helium denken standardmäßig auf Stufe "high";
    für Extraktion und kurze Texte reicht eine niedrigere Stufe und antwortet schneller.
    Ältere Modelle behalten ihre Voreinstellung (so wurden sie evaluiert)."""
    if thinking and model.startswith(("gemini-helium", "gemini-4-")):
        from google.genai import types
        extra["thinking_config"] = types.ThinkingConfig(thinking_level=thinking.upper())
    return extra or None


def _attempts(models, thinking=None, **extra):
    """Alle Versuche in Reihenfolge: (Modell, Konfiguration, nur_bei_400).

    Lehnt ein Modell die Denkstufe ab (HTTP 400), folgt ein Versuch ohne diese Angabe.
    """
    for m in models:
        with_level, plain = _config(m, thinking, **extra), _config(m, None, **extra)
        yield m, with_level, False
        if with_level != plain:
            yield m, plain, True


def friendly_error(error) -> str:
    """Technische API-Fehler in eine verständliche Meldung übersetzen."""
    t = str(error or "")
    code = (re.match(r"\s*(\d{3})\b", t) or [None, ""])[1]
    if code == "429" or "RESOURCE_EXHAUSTED" in t:
        return ("Das kostenlose Gemini-Kontingent ist gerade ausgeschöpft. "
                "Die Suche mit Filtern funktioniert weiterhin ohne KI.")
    if code in ("401", "403") or "API key" in t:
        return "Der Gemini-Schlüssel wurde nicht akzeptiert. Bitte GEMINI_API_KEY in den Secrets prüfen."
    if code in ("500", "503", "504"):
        return f"Gemini ist gerade überlastet (Fehler {code}). Bitte in einer Minute erneut versuchen."
    if "timed out" in t.lower() or "timeout" in t.lower():
        return "Gemini hat nicht rechtzeitig geantwortet. Bitte erneut versuchen."
    return f"Gemini ist nicht erreichbar ({t[:160] or 'keine Antwort'})."


SKILL_COLUMNS = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]

GK_COLUMNS = ["goalkeeping_diving", "goalkeeping_handling", "goalkeeping_kicking",
              "goalkeeping_positioning", "goalkeeping_reflexes", "goalkeeping_speed"]

SKILL_MAP = {
    "pace": "Tempo",
    "shooting": "Schuss",
    "passing": "Passen",
    "dribbling": "Dribbling",
    "defending": "Defensive",
    "physic": "Physis",
}

POSITION_CODES = [
    "GK", "CB", "LB", "RB", "LWB", "RWB", "CDM", "CM", "CAM",
    "LM", "RM", "LW", "RW", "CF", "ST",
]
PositionCode = Literal[
    "GK", "CB", "LB", "RB", "LWB", "RWB", "CDM", "CM", "CAM",
    "LM", "RM", "LW", "RW", "CF", "ST",
]
TacticCode = Literal["possession", "counter", "pressing", "defensive", "attacking"]

# Malocher-Index: Proxy für Arbeitsrate, Zweikampf- und Pressingverhalten,
# gebildet aus EA-FC-Detailattributen (Skala 0-100).
# v1: theoretisch gesetzte Gewichte.
MALOCHER_WEIGHTS_V1 = {
    "power_stamina": 0.30,             # Ausdauer  -> Laufbereitschaft
    "mentality_aggression": 0.20,      # Aggressivität -> Pressing/Zweikampf
    "defending_standing_tackle": 0.20, # Tackling -> Zweikampf
    "mentality_interceptions": 0.15,   # Antizipation -> Balleroberung
    "power_strength": 0.15,            # Robustheit
}
# v2 (verwendet): an realen Event-Daten kalibriert (StatsBomb Open Data, 239 Spieler),
# 50 % v1 + 50 % NNLS-Schätzung, auf 5 %-Schritte gerundet; siehe validation/calibrate_malocher.py
MALOCHER_WEIGHTS = {
    "power_stamina": 0.45,
    "mentality_aggression": 0.10,
    "defending_standing_tackle": 0.10,
    "mentality_interceptions": 0.25,
    "power_strength": 0.10,
}

TACTICAL_PROFILES = {
    "balanced":   {"pace": .15, "shooting": .15, "passing": .20, "dribbling": .15, "defending": .20, "physic": .15},
    "possession": {"pace": .10, "shooting": .10, "passing": .30, "dribbling": .20, "defending": .15, "physic": .15},
    "counter":    {"pace": .30, "shooting": .15, "passing": .20, "dribbling": .20, "defending": .05, "physic": .10},
    "pressing":   {"pace": .20, "shooting": .05, "passing": .10, "dribbling": .10, "defending": .25, "physic": .30},
    "defensive":  {"pace": .15, "shooting": .05, "passing": .15, "dribbling": .05, "defending": .35, "physic": .25},
    "attacking":  {"pace": .20, "shooting": .30, "passing": .15, "dribbling": .25, "defending": .05, "physic": .05},
}

TACTICAL_LABELS = {
    "balanced": "Ausgewogen",
    "possession": "Ballbesitz",
    "counter": "Umschalten/Konter",
    "pressing": "Pressing",
    "defensive": "Defensive",
    "attacking": "Offensive",
}

# Nur noch Fallback, falls das LLM keinen Fokus liefert
TACTICAL_KEYWORDS = {
    "possession": ["ballbesitz", "kombination", "spielaufbau", "spieleröffn", "technisch", "passstark", "spielstark"],
    "counter": ["konter", "umschalt", "gegenstoß", "transition", "schnelle angriffe"],
    "pressing": ["pressing", "gegenpressing", "aggressiv", "intensiv", "zweikampfstark", "arbeitsintensiv", "malocher"],
    "defensive": ["defensiv", "abwehr", "kompakt", "abräumer"],
    "attacking": ["offensiv", "angriff", "torgefährlich", "torjäger", "kreativ", "abschlussstark", "knipser"],
}


# ---------------------------------------------------------------------------
# Schema (Guardrail für die LLM-Ausgabe)
# ---------------------------------------------------------------------------
class ScoutQuery(BaseModel):
    """Strukturierte Suchparameter. Alle Felder optional: null = nicht genannt."""

    club_name: Optional[str] = Field(None, description="Genannter Verein, sonst null.")
    positions: List[PositionCode] = Field(
        default_factory=list,
        description="FC-Positionscodes. Sechser/ZDM/Abräumer=CDM, Achter=CM, Zehner=CAM, "
        "IV=CB, LV=LB, RV=RB, Flügel=LW/RW, Mittelstürmer/Knipser=ST.",
    )
    max_age: Optional[int] = Field(None, ge=15, le=45)
    max_value_eur: Optional[int] = Field(None, ge=0, description="Maximaler Marktwert in Euro.")
    min_overall: Optional[int] = Field(None, ge=40, le=99)
    min_potential: Optional[int] = Field(None, ge=40, le=99)
    preferred_foot: Optional[Literal["Left", "Right"]] = None
    similar_to_player: Optional[str] = Field(None, description="Referenzspieler, falls genannt.")
    tactical_focus: List[TacticCode] = Field(
        default_factory=list,
        description="Taktische Schwerpunkte aus der Anfrage, leer wenn keiner erkennbar.",
    )

    @field_validator("positions", "tactical_focus", mode="before")
    @classmethod
    def _to_list(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            return [p.strip() for p in v.split(",") if p.strip()]
        return v


EXTRACTION_INSTRUCTIONS = """Du bist ein Parser für Scouting-Anfragen im Profifußball.
Übersetze die Anfrage in die Suchparameter des vorgegebenen JSON-Schemas.

Regeln:
- Nur Werte setzen, die in der Anfrage genannt oder eindeutig impliziert sind. Sonst null bzw. leere Liste.
- Beträge in Euro als ganze Zahl (\"5 Mio.\" = 5000000, \"500k\" = 500000).
- \"jung\" ohne Zahl = max_age 23. \"Talent\" ohne Zahl = max_age 21.
- Positionen als FC-Codes: Sechser/ZDM/Abräumer=CDM, Achter/ZM=CM, Zehner/Spielmacher=CAM,
  Innenverteidiger/IV=CB, Linksverteidiger=LB, Rechtsverteidiger=RB, Flügel links=LW, rechts=RW,
  Flügelspieler ohne Seite=[LW, RW], Außenverteidiger ohne Seite=[LB, RB], Stürmer/Knipser/Neuner=ST.
- tactical_focus: possession (Ballbesitz, Spielaufbau, spielstark), counter (Umschalten, Konter, schnell),
  pressing (Pressing, zweikampfstark, laufstark, Malocher), defensive (defensivstark, Abräumer),
  attacking (torgefährlich, kreativ, offensiv).
- preferred_foot: \"Left\" bei Linksfuß, \"Right\" bei Rechtsfuß.

Anfrage: \"{query}\"
"""

# Vereinsprofile (Budgetannahmen) werden NICHT mehr vom LLM erraten, sondern
# deterministisch und transparent im Code ergänzt.
CLUB_DEFAULTS = {
    "top": {"clubs": ["bayern", "dortmund", "bvb", "leipzig", "leverkusen"],
            "max_value_eur": 50_000_000, "min_overall": 78},
    "ambitioniert": {"clubs": ["frankfurt", "stuttgart", "wolfsburg", "gladbach", "freiburg", "augsburg"],
                     "max_value_eur": 12_000_000},
    "tradition": {"clubs": ["schalke", "köln", "hsv", "hamburg", "hertha", "bochum", "mainz", "st. pauli", "pauli"],
                  "max_value_eur": 4_000_000},
}


def apply_club_defaults(q: ScoutQuery) -> tuple[ScoutQuery, Optional[str]]:
    """Ergänzt fehlende Budgetgrenzen anhand des Vereins. Gibt die Kategorie zurück."""
    if not q.club_name:
        return q, None
    name = q.club_name.lower()
    for cat, cfg in CLUB_DEFAULTS.items():
        if any(c in name for c in cfg["clubs"]):
            upd = {}
            for key in ("max_value_eur", "min_overall"):
                if key in cfg and getattr(q, key) is None:
                    upd[key] = cfg[key]
            return q.model_copy(update=upd), cat
    return q, None


# ---------------------------------------------------------------------------
# LLM-Aufruf
# ---------------------------------------------------------------------------
def _strip_fences(text: str) -> str:
    return text.strip().replace("```json", "").replace("```", "").strip()


def extract_query(client, query: str, use_schema: bool = True, models=None,
                  timeout_s: Optional[float] = None) -> dict:
    """
    Extrahiert Suchparameter. Liefert ein Dict mit:
    query (ScoutQuery|None), raw (str), valid (bool), error (str|None),
    model (str|None), latency_s (float), mode ('schema'|'plain').
    use_schema=False reproduziert das alte Verfahren (nur json.loads) als Baseline.
    """
    models = models or FALLBACK_MODELS
    prompt = EXTRACTION_INSTRUCTIONS.format(query=query)
    if not use_schema:
        prompt += "\nAntworte ausschließlich mit einem JSON-Objekt ohne Markdown."
    result = {"query": None, "raw": None, "valid": False, "error": None,
              "model": None, "latency_s": None, "mode": "schema" if use_schema else "plain"}
    t0 = time.time()
    last_error = None
    schema = {"response_mime_type": "application/json",
              "response_json_schema": ScoutQuery.model_json_schema()} if use_schema else {}
    if timeout_s:  # hängt ein Modell, übernimmt nach dieser Zeit das nächste
        schema["http_options"] = {"timeout": int(timeout_s * 1000)}
    for model, config, only_400 in _attempts(models, "low", **schema):
        if only_400 and "400" not in str(last_error):
            continue
        try:
            resp = client.models.generate_content(model=model, contents=prompt, config=config)
            text = getattr(resp, "text", None)
            if not text:
                last_error = "leere Antwort"
                continue
            result["raw"], result["model"] = text, model
            break
        except Exception as exc:  # Modell nicht verfügbar, Quota, ...
            last_error = str(exc)
    result["latency_s"] = round(time.time() - t0, 2)
    if result["raw"] is None:
        result["error"] = last_error
        return result
    try:
        if use_schema:
            result["query"] = ScoutQuery.model_validate_json(_strip_fences(result["raw"]))
        else:
            # Baseline: nur syntaktische Prüfung wie in v08, danach Schema-Check zur Messung
            data = json.loads(_strip_fences(result["raw"]))
            result["query"] = ScoutQuery.model_validate(data)
        result["valid"] = True
    except (ValidationError, json.JSONDecodeError, ValueError) as exc:
        result["error"] = f"Validierung fehlgeschlagen: {exc}"
    return result


def generate_text(client, prompt, models=None, thinking="low") -> tuple[Optional[str], Optional[str]]:
    models = models or FALLBACK_MODELS
    last_error = None
    for model, config, only_400 in _attempts(models, thinking):
        if only_400 and "400" not in str(last_error):
            continue
        try:
            resp = client.models.generate_content(model=model, contents=prompt, config=config)
            if getattr(resp, "text", None):
                return resp.text, None
        except Exception as exc:
            last_error = str(exc)
    return None, last_error


def stream_text(client, prompt, models=None, thinking="low", info=None):
    """Generator für Streaming-Ausgabe; wechselt bei Fehlern vor dem ersten Token zum nächsten Modell.

    info (dict) nimmt das tatsächlich verwendete Modell bzw. den Fehler auf.
    """
    info = info if info is not None else {}
    models = models or FALLBACK_MODELS
    last_error = None
    for model, config, only_400 in _attempts(models, thinking):
        if only_400 and "400" not in str(last_error):
            continue
        try:
            started = False
            for chunk in client.models.generate_content_stream(model=model, contents=prompt, config=config):
                if getattr(chunk, "text", None):
                    started = True
                    info["model"] = model
                    yield chunk.text
            if started:
                return
        except Exception as exc:
            if started:
                info["error"] = str(exc)
                yield f"\n\n(Verbindung abgebrochen: {exc})"
                return
            last_error = str(exc)
    info["error"] = last_error or "leere Antwort"
    yield friendly_error(last_error)


def transcribe(client, audio_bytes: bytes, mime_type: str = "audio/wav", models=None):
    """Sprachaufnahme -> Text (deutsche Transkription durch Gemini)."""
    from google.genai import types
    contents = [types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                "Transkribiere diese deutsche Sprachaufnahme wörtlich. Gib nur den Text zurück."]
    text, err = generate_text(client, contents, models)
    return (text or "").strip(), err


CLUB_ALIASES = {
    "bvb": "Borussia Dortmund", "s04": "FC Schalke 04", "schalke": "FC Schalke 04",
    "hsv": "Hamburger SV", "fcb": "FC Bayern München", "bayern": "FC Bayern München",
    "gladbach": "Borussia Mönchengladbach", "union berlin": "1. FC Union Berlin",
    "effzeh": "1. FC Köln", "fc köln": "1. FC Köln", "bochum": "VfL Bochum 1848",
}


def find_clubs(df: pd.DataFrame, text: str, max_hits: int = 2) -> List[str]:
    """
    Erkennt Vereinsnamen in einer Frage. Reihenfolge: Alias (BVB, S04, ...),
    voller Vereinsname, dann Vereine mit den meisten markanten Namensteilen.
    """
    t = _plain(text)
    clubs = set(df["club_name"].dropna().unique())
    found = []
    for alias, club in CLUB_ALIASES.items():
        if re.search(rf"\b{re.escape(_plain(alias))}\b", t) and club in clubs and club not in found:
            found.append(club)
    generic = {"fc", "sv", "vfl", "vfb", "tsg", "sc", "fsv", "bsc", "club", "city", "united", "real",
               "sporting", "athletic", "borussia", "eintracht", "afc", "cf", "ac", "as", "ss", "union",
               "deportivo", "atletico", "olympique", "racing", "sport", "football"}
    scored = []
    for c in clubs:
        if c in found:
            continue
        pc = _plain(c)
        if re.search(rf"\b{re.escape(pc)}\b", t):
            scored.append((100, len(pc), c))
            continue
        toks = [tok for tok in pc.split() if len(tok) >= 4 and tok not in generic and not tok.isdigit()]
        n = sum(1 for tok in toks if re.search(rf"\b{re.escape(tok)}\b", t))
        if n:
            scored.append((n, len(pc), c))
    scored.sort(reverse=True)
    if scored:
        best = scored[0][0]
        found += [c for sc, _, c in scored if sc == best]
    return found[:max_hits]


def club_context(df: pd.DataFrame, club: str, positions: Optional[List[str]] = None) -> str:
    """Kaderdaten eines Vereins als Kontext für die KI (nur Daten aus dem Datensatz)."""
    squad = df[df["club_name"] == club]
    if squad.empty:
        return f"Keine Daten zu {club}."
    lines = [f"Verein {club} ({squad['league_name'].iloc[0]}): {len(squad)} Spieler, "
             f"Ø OVR {squad['overall'].mean():.1f}, Ø Alter {squad['age'].mean():.1f}, "
             f"Ø Marktwert {squad['value_eur'].mean() / 1e6:.1f} Mio. €, "
             f"Ø Malocher-Index {squad['malocher_index'].mean():.1f}"]
    pos = positions or []
    rel = squad[squad["pos_list"].apply(lambda ps: bool(set(pos) & set(ps)))] if pos else squad
    rel = rel.sort_values("overall", ascending=False).head(6)
    lines.append("Kaderspieler" + (f" auf Position {', '.join(pos)}" if pos else " (Top 6 nach OVR)") + ":")
    for _, r in rel.iterrows():
        lines.append(f"- {r['long_name']} ({r['player_positions']}, {int(r['age'])} J., OVR {int(r['overall'])}, "
                     f"Wert {r['value_eur'] / 1e6:.1f} Mio. €)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Daten & Feature Engineering
# ---------------------------------------------------------------------------
# Gleichnamige Ligen verschiedener Länder (z. B. Bundesliga Deutschland/Österreich)
LEAGUE_COUNTRY = {80: "Österreich", 332: "Ukraine", 335: "Chile", 2019: "Venezuela", 4: "Belgien",
                  350: "Saudi-Arabien", 2013: "VAE", 2018: "Ecuador", 63: "Griechenland", 189: "Schweiz",
                  2012: "China", 2149: "Indien"}


def _unique_leagues(df: pd.DataFrame) -> pd.Series:
    """Ergänzt das Land, wenn mehrere Ligen denselben Namen tragen."""
    ids = df.groupby("league_name")["league_id"].nunique()
    dup = df["league_name"].isin(ids[ids > 1].index)
    suffix = df["league_id"].map(LEAGUE_COUNTRY)
    return df["league_name"].where(~(dup & suffix.notna()), df["league_name"] + " (" + suffix.fillna("") + ")")


def load_data(path: str = "FC26_20250921.csv") -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    num_cols = ["age", "overall", "potential", "value_eur", *SKILL_COLUMNS, *GK_COLUMNS, *MALOCHER_WEIGHTS]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["long_name"] = df["long_name"].fillna(df["short_name"])
    df["league_name"] = _unique_leagues(df)
    df["pos_list"] = df["player_positions"].astype(str).str.split(",").apply(
        lambda xs: [x.strip() for x in xs]
    )
    df["main_pos"] = df["pos_list"].str[0]
    df["is_gk"] = df["main_pos"] == "GK"
    # Torhüter haben keine Feldspieler-Hauptattribute (NaN). Sie werden nur bei
    # einer GK-Suche berücksichtigt; für Feldspieler-Vergleiche bleiben sie außen vor.
    df["malocher_index"] = np.round(
        sum(df[c] * w for c, w in MALOCHER_WEIGHTS.items()), 1
    )
    df["potential_growth"] = df["potential"] - df["overall"]
    # Marktwert 0 = vereinslos bzw. ohne Bewertung -> kein ROI berechenbar
    df["has_value"] = df["value_eur"].fillna(0) > 0
    val_mio = np.maximum(df["value_eur"] / 1_000_000, 0.1)
    df["roi_score"] = np.where(df["has_value"], np.round(df["potential_growth"] / val_mio, 2), np.nan)
    # Min-Max-Skalierung (0-1) für Radar-Charts
    field = df[~df["is_gk"]]
    mins, maxs = field[SKILL_COLUMNS].min(), field[SKILL_COLUMNS].max()
    scaled = (df[SKILL_COLUMNS] - mins) / (maxs - mins)
    for col in SKILL_COLUMNS:
        df[f"{col}_scaled"] = scaled[col].clip(0, 1)
    # z-Standardisierung je Gruppe (Feldspieler / Torhüter) für Cosine Similarity:
    # Ohne Zentrierung liegen fast alle Profile im selben Quadranten und die
    # Cosine Similarity ist kaum trennscharf (Werte meist > 0,9).
    for cols, mask in ((SKILL_COLUMNS, ~df["is_gk"]), (GK_COLUMNS, df["is_gk"])):
        grp = df.loc[mask, cols]
        z = (grp - grp.mean()) / grp.std()
        for col in cols:
            df.loc[mask, f"{col}_z"] = z[col]
    return df


# ---------------------------------------------------------------------------
# Taktik
# ---------------------------------------------------------------------------
def keyword_tactics(text: str) -> List[str]:
    t = text.lower()
    return [p for p, kws in TACTICAL_KEYWORDS.items() if any(k in t for k in kws)]


def tactical_weights(focus: List[str]) -> tuple[dict, List[str]]:
    if not focus:
        return dict(TACTICAL_PROFILES["balanced"]), [TACTICAL_LABELS["balanced"]]
    w = {s: 0.0 for s in SKILL_COLUMNS}
    for p in focus:
        for s, v in TACTICAL_PROFILES[p].items():
            w[s] += v / len(focus)
    return w, [TACTICAL_LABELS[p] for p in focus]


def calc_tactical_fit(df: pd.DataFrame, weights: dict) -> np.ndarray:
    total = sum(weights.values())
    fit = sum(df[s].fillna(0).to_numpy() * w for s, w in weights.items()) / total
    return np.round(fit, 1)


def soll_profile(weights: dict) -> np.ndarray:
    """SOLL-Profil für die Radar-Darstellung (0-1): stärkste Gewichtung = 1."""
    v = np.array([weights[s] for s in SKILL_COLUMNS], dtype=float)
    return v / v.max()


def soll_profile_z(weights: dict) -> np.ndarray:
    """SOLL-Profil im z-Raum: überdurchschnittlich in stark gewichteten Skills."""
    v = np.array([weights[s] for s in SKILL_COLUMNS], dtype=float)
    return v - v.mean()


# ---------------------------------------------------------------------------
# Suche & Ranking
# ---------------------------------------------------------------------------
def _plain(text: str) -> str:
    """Kleinschreibung ohne Akzente (Håland -> haland)."""
    import unicodedata
    t = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return t.lower().strip()


def find_player(df: pd.DataFrame, name: str) -> Optional[pd.Series]:
    """
    Findet einen Spieler anhand eines Namens: exakter Treffer (Lang-/Kurzname),
    dann alle Namensbestandteile im vollen Namen, dann Nachname = Nachname im Kurznamen.
    Bei mehreren Treffern der Spieler mit dem höchsten OVR.
    """
    if not name or not str(name).strip():
        return None
    n = _plain(name)
    long_p = df["long_name"].map(_plain)
    short_p = df["short_name"].map(_plain)
    tokens = n.split()
    long_tokens = long_p.str.split()
    for mask in (
        (long_p == n) | (short_p == n),
        long_tokens.apply(lambda lt: all(t in lt for t in tokens))
        | (short_p.str.split().str[-1] == tokens[-1]) if len(tokens) == 1
        else long_tokens.apply(lambda lt: all(t in lt for t in tokens)),
        short_p.str.split().str[-1] == tokens[-1],
        long_p.str.contains(re.escape(n), na=False),
    ):
        hit = df[mask]
        if not hit.empty:
            return hit.sort_values("overall", ascending=False).iloc[0]
    return None


def hard_filter(df: pd.DataFrame, q: ScoutQuery, tolerance: float = 0.0) -> pd.DataFrame:
    """
    Filter wie eine klassische Datenbankabfrage. tolerance (z. B. 0.10) lässt
    Spieler knapp außerhalb von Budget/Alter zu und markiert sie (near_miss).
    """
    out = df.copy()
    if q.positions:
        wanted = set(q.positions)
        out = out[out["pos_list"].apply(lambda ps: bool(wanted.intersection(ps)))]
    if "GK" not in q.positions:
        out = out[~out["is_gk"]]
    out = out[out["has_value"]]
    near = pd.Series(False, index=out.index)
    if q.max_value_eur is not None:
        lim = q.max_value_eur * (1 + tolerance)
        near |= (out["value_eur"] > q.max_value_eur) & (out["value_eur"] <= lim)
        out, near = out[out["value_eur"] <= lim], near[out["value_eur"] <= lim]
    if q.max_age is not None:
        lim = q.max_age + (1 if tolerance > 0 else 0)
        near |= out["age"] > q.max_age
        out, near = out[out["age"] <= lim], near[out["age"] <= lim]
    if q.min_overall is not None:
        out, near = out[out["overall"] >= q.min_overall], near[out["overall"] >= q.min_overall]
    if q.min_potential is not None:
        out, near = out[out["potential"] >= q.min_potential], near[out["potential"] >= q.min_potential]
    if q.preferred_foot:
        m = out["preferred_foot"].astype(str).str.lower() == q.preferred_foot.lower()
        out, near = out[m], near[m]
    out = out.copy()
    out["near_miss"] = near.to_numpy()
    return out


def rank_players(df: pd.DataFrame, q: ScoutQuery, user_text: str = "",
                 tolerance: float = 0.0, malocher_min: Optional[float] = None,
                 roi_min: Optional[float] = None, leagues: Optional[List[str]] = None) -> dict:
    """Komplette Analyse. Gibt Ergebnis-DataFrame und Metadaten zurück."""
    focus = list(q.tactical_focus)
    focus_source = "LLM"
    if not focus and user_text:
        focus = keyword_tactics(user_text)
        focus_source = "Keyword-Fallback" if focus else "Standard"
    weights, labels = tactical_weights(focus)

    cand = hard_filter(df, q, tolerance)
    if leagues:
        cand = cand[cand["league_name"].isin(leagues)]
    if malocher_min is not None:
        cand = cand[cand["malocher_index"] >= malocher_min]
    if roi_min is not None:
        cand = cand[cand["roi_score"] >= roi_min]

    ref = find_player(df, q.similar_to_player) if q.similar_to_player else None
    meta = {"weights": weights, "labels": labels, "focus_source": focus_source,
            "reference": None if ref is None else ref["long_name"],
            "soll_vector": None, "n_candidates": len(cand)}
    if cand.empty:
        return {"results": cand, "meta": meta}

    cand = cand.copy()
    gk_search = q.positions == ["GK"]
    if gk_search:
        # Torhüter: eigene Attribute, gleich gewichtet; Taktikprofile gelten nicht
        cols = GK_COLUMNS
        cand["tactical_fit"] = np.round(cand[GK_COLUMNS].mean(axis=1), 1)
        meta["labels"], meta["focus_source"] = ["Torhüter-Profil"], "Standard"
        target_z = np.ones(len(cols))
    else:
        cand = cand[~cand["is_gk"]]
        cols = SKILL_COLUMNS
        cand["tactical_fit"] = calc_tactical_fit(cand, weights)
        target_z = soll_profile_z(weights)
        meta["soll_vector"] = soll_profile(weights)
    if ref is not None and ref["is_gk"] == gk_search:
        target_z = ref[[f"{s}_z" for s in cols]].astype(float).to_numpy()
        if not gk_search:
            meta["soll_vector"] = ref[[f"{s}_scaled" for s in SKILL_COLUMNS]].astype(float).to_numpy()
    X = cand[[f"{s}_z" for s in cols]].fillna(0).to_numpy()
    cos = cosine_similarity(X, target_z.reshape(1, -1)).flatten()
    # Cosine im zentrierten Raum liegt in [-1, 1] -> Darstellung 0-100 %
    cand["similarity_%"] = np.round((cos + 1) / 2 * 100, 1)

    max_roi = max(float(cand["roi_score"].max()), 0.1)
    roi_norm = np.clip(cand["roi_score"].fillna(0) / max_roi * 100, 0, 100)
    cand["roi_norm"] = roi_norm
    # Gewichte: Mit Referenzspieler dominiert die Ähnlichkeit, sonst Ähnlichkeit + Taktik
    w_sim, w_fit, w_pot = (0.50, 0.10, 0.20) if meta["reference"] else (0.30, 0.30, 0.20)
    meta["score_weights"] = {"similarity": w_sim, "tactical_fit": w_fit, "potential": w_pot,
                             "roi": 0.10, "overall": 0.10}
    cand["scouting_score"] = np.round(
        w_sim * cand["similarity_%"]
        + w_fit * cand["tactical_fit"]
        + w_pot * cand["potential"]
        + 0.10 * roi_norm
        + 0.10 * cand["overall"]
        - np.where(cand["near_miss"], 5, 0),  # Abschlag für Toleranz-Treffer
        1,
    )
    if ref is not None:
        cand = cand[cand["player_id"] != ref["player_id"]]
    cand = cand.sort_values(["scouting_score", "similarity_%", "potential"], ascending=False)
    return {"results": cand, "meta": meta}


# ---------------------------------------------------------------------------
# Erklärbarkeit: Score-Zerlegung und Robustheit
# ---------------------------------------------------------------------------
SCORE_COMPONENTS = [("similarity", "similarity_%", "Profil-Ähnlichkeit"),
                    ("tactical_fit", "tactical_fit", "Tactical Fit"),
                    ("potential", "potential", "Potenzial (POT)"),
                    ("roi", "roi_norm", "ROI"),
                    ("overall", "overall", "Gesamtstärke (OVR)")]


def score_contributions(cand: pd.DataFrame, meta: dict, player_ids) -> pd.DataFrame:
    """Beitrag jedes Kriteriums zum Scouting-Score relativ zum Durchschnitt aller Kandidaten.

    Weil der Score linear ist, entsprechen diese Beiträge exakt den Shapley-Werten
    (Basislinie: Mittelwert des Kandidatenpools), vgl. Lundberg & Lee (2017).
    """
    w = meta["score_weights"]
    rows = []
    for pid in player_ids:
        r = cand[cand["player_id"] == pid].iloc[0]
        row = {"player_id": pid}
        for key, col, label in SCORE_COMPONENTS:
            row[label] = w[key] * (float(r[col]) - float(cand[col].mean()))
        row["Toleranz-Abschlag"] = -5.0 if r.get("near_miss", False) else 0.0
        rows.append(row)
    return pd.DataFrame(rows).set_index("player_id")


def rank_stability(cand: pd.DataFrame, meta: dict, top_n: int = 5, n_samples: int = 400,
                   concentration: float = 40.0, seed: int = 0) -> dict:
    """Wie stabil ist das Ranking, wenn die Gewichte des Scouting-Scores variieren?

    Gewichte werden aus einer Dirichlet-Verteilung um die gesetzten Gewichte gezogen
    (Konzentration 40: Standardabweichung je Gewicht etwa 5 bis 7 Prozentpunkte).
    Rückgabe: Anteil der Varianten, in denen jeder Top-Spieler in den Top-n bleibt,
    sowie Anteil, in dem der Top-1 auf Platz 1 bleibt.
    """
    if cand.empty:
        return {"per_player": {}, "top1": float("nan"), "mean_top": float("nan")}
    w = meta["score_weights"]
    keys = [k for k, _, _ in SCORE_COMPONENTS]
    base = np.array([w[k] for k in keys])
    X = cand[[c for _, c, _ in SCORE_COMPONENTS]].astype(float).fillna(0).to_numpy()
    pen = np.where(cand["near_miss"].to_numpy(), 5.0, 0.0) if "near_miss" in cand else 0.0
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(base * concentration, size=n_samples)
    scores = X @ W.T - np.asarray(pen)[:, None] if np.ndim(pen) else X @ W.T
    top_ids = cand["player_id"].to_numpy()[:top_n]
    order = np.argsort(-scores, axis=0)
    ids = cand["player_id"].to_numpy()
    top_sets = ids[order[:top_n]]  # top_n x n_samples
    per = {pid: float((top_sets == pid).any(axis=0).mean()) for pid in top_ids}
    top1 = float((ids[order[0]] == top_ids[0]).mean())
    return {"per_player": per, "top1": top1, "mean_top": float(np.mean(list(per.values())))}


# ---------------------------------------------------------------------------
# Erklärbarkeit
# ---------------------------------------------------------------------------
def percentile(df_ref: pd.DataFrame, col: str, value: float) -> float:
    s = df_ref[col].dropna()
    if s.empty:
        return np.nan
    return float((s < value).mean() * 100)


def percentile_profile(row: pd.Series, df: pd.DataFrame) -> pd.DataFrame:
    """Perzentile der Hauptattribute gegenüber allen Spielern auf derselben Hauptposition."""
    ref = df[df["main_pos"] == row["main_pos"]]
    cols = ({"goalkeeping_diving": "Hechten", "goalkeeping_handling": "Fangsicherheit",
             "goalkeeping_kicking": "Abschlag", "goalkeeping_positioning": "Stellungsspiel",
             "goalkeeping_reflexes": "Reflexe"} if row["is_gk"]
            else {**SKILL_MAP, "malocher_index": "Malocher-Index"})
    return pd.DataFrame([{"label": lab, "value": float(row[c]), "pct": percentile(ref, c, row[c])}
                         for c, lab in cols.items() if pd.notna(row[c])])


def similar_players(df: pd.DataFrame, row: pd.Series, n: int = 4,
                    max_value: Optional[float] = None) -> pd.DataFrame:
    """Ähnlichste Spieler mit gemeinsamer Position (Cosine Similarity auf z-Werten wie im Ranking)."""
    cols = [f"{c}_z" for c in (GK_COLUMNS if row["is_gk"] else SKILL_COLUMNS)]
    pool = df[(df["is_gk"] == row["is_gk"]) & df["has_value"] & (df["player_id"] != row["player_id"])
              & (df["overall"] >= row["overall"] - 6)]
    pool = pool[pool["pos_list"].apply(lambda ps: row["main_pos"] in ps)]
    if max_value is not None:
        pool = pool[pool["value_eur"] <= max_value]
    if pool.empty:
        return pool
    pool = pool.copy()
    cos = cosine_similarity(pool[cols].fillna(0).to_numpy(),
                            row[cols].astype(float).fillna(0).to_numpy().reshape(1, -1)).flatten()
    pool["similarity_%"] = np.round((cos + 1) / 2 * 100, 1)
    return pool.sort_values(["similarity_%", "overall"], ascending=False).head(n)


def player_badges(row: pd.Series, df: pd.DataFrame, scope: str = "position") -> List[str]:
    """Perzentil-Badges. scope='position' (alle Ligen) oder 'league' (gleiche Position + Liga)."""
    pos = row["main_pos"]
    ref = df[df["pos_list"].apply(lambda ps: pos in ps)]
    ctx = pos
    if scope == "league" and isinstance(row.get("league_name"), str):
        lg = ref[ref["league_name"] == row["league_name"]]
        if len(lg) >= 15:
            ref, ctx = lg, f"{pos}, {row['league_name']}"
    if len(ref) < 15:
        ref = df
    badges = []
    for col, name in [("physic", "Physis"), ("defending", "Defensive"), ("pace", "Tempo"),
                      ("passing", "Passen"), ("malocher_index", "Malocher-Index"), ("roi_score", "ROI")]:
        val = row.get(col)
        if pd.isna(val):
            continue
        top = 100 - percentile(ref, col, val)
        if top <= 5:
            badges.append(f"Top {max(1, int(round(top)))}% {name} ({ctx})")
        elif top <= 15:
            badges.append(f"Top {int(round(top))}% {name} ({ctx})")
    return badges


def explain(row: pd.Series, meta: dict) -> List[str]:
    """Regelbasierte, aus den Daten ableitbare Begründungen (keine LLM-Aussagen)."""
    out = [f"Profil-Ähnlichkeit {row['similarity_%']:.1f} % zum "
           + (f"Referenzspieler {meta['reference']}." if meta.get("reference") else "SOLL-Profil ("
              + ", ".join(meta["labels"]) + ").")]
    out.append(f"Tactical Fit {row['tactical_fit']:.1f}/100.")
    if row["potential_growth"] >= 4:
        out.append(f"Entwicklungspotenzial +{int(row['potential_growth'])} (OVR {int(row['overall'])} -> POT {int(row['potential'])}).")
    if row["malocher_index"] >= 75:
        out.append(f"Malocher-Index {row['malocher_index']:.1f}.")
    if row.get("near_miss"):
        out.append("Liegt knapp außerhalb einer harten Grenze (Toleranz-Treffer).")
    return out


# ---------------------------------------------------------------------------
# Faktencheck für KI-Berichte: Vergleichsaussagen ("höchste Pace", "günstigste
# Option" ...) werden gegen die Kandidatentabelle geprüft. Zahlen allein reichen
# nicht: In der Evaluation waren alle Zahlen korrekt, aber 4 von 56 Rangaussagen falsch.
# ---------------------------------------------------------------------------
_SUPERLATIVE = re.compile(
    r"\b(höchst\w*|beste[nrsm]?|best|stärkst\w*|größt\w*|niedrigst\w*|geringst\w*|schwächst\w*|jüngst\w*|"
    r"ältest\w*|preisgünstigst\w*|günstigst\w*|billigst\w*|teuerst\w*|schnellst\w*)", re.I)
_METRICS = [
    (r"ähnlich|similar", "similarity_%", "max"),
    (r"takti\w*|tactical", "tactical_fit", "max"),
    (r"malocher", "malocher_index", "max"),
    (r"\broi\b|preis-leistung", "roi_score", "max"),
    (r"potenzial|potential", "potential", "max"),
    (r"\bpace\b|tempo|speed|geschwindigkeit|schnell", "pace", "max"),
    (r"physis|physic|physisch", "physic", "max"),
    (r"overall|\bovr\b|gesamtstärke", "overall", "max"),
    (r"defens|defending", "defending", "max"),
    (r"dribbl|technisch", "dribbling", "max"),
    (r"schuss|shooting|abschluss", "shooting", "max"),
    (r"passspiel|passing|passwert|\bpassen\b", "passing", "max"),
]
_DIRECT = [(r"jüngst", "age", "min"), (r"ältest", "age", "max"), (r"günstigst|billigst", "value_eur", "min"),
           (r"teuerst", "value_eur", "max"), (r"schnellst|höchstgeschwindigkeit", "pace", "max")]
_LOW = re.compile(r"niedrigst|geringst|schwächst", re.I)


def _name_keys(name):
    toks = [t for t in re.findall(r"[^\W\d_]+", _plain(name)) if len(t) >= 4 and t.isascii()]
    return toks[-1:] + toks[:1] if toks else []


def check_report(text, cand):
    """Prüft Vergleichsaussagen eines Berichts gegen die Kandidatentabelle.

    Rückgabe: (Anzahl geprüfter Aussagen, Liste der Abweichungen als dict).
    """
    cand = cand.reset_index(drop=True)
    keys = {i: _name_keys(n) for i, n in cand["long_name"].items()}
    checked, issues, ctx = 0, [], None
    for line in re.split(r"\n+", text):
        pl = _plain(line)
        pos = {}
        for i, ks in keys.items():
            hits = [m.start() for k in ks for m in re.finditer(r"\b" + re.escape(k) + r"\b", pl)]
            if hits:
                pos[i] = min(hits)
        for m in _SUPERLATIVE.finditer(line):
            word = m.group(1).lower()
            col = direction = None
            for pat, c, d in _DIRECT:
                if re.search(pat, word):
                    col, direction = c, d
            if col is None:
                lo, hi = max(0, m.start() - 30), min(len(line), m.end() + 45)
                best_dist = None
                for pat, c, d in _METRICS:
                    for mm in re.finditer(pat, line[lo:hi], re.I):
                        dist = abs(lo + mm.start() - m.end()) if lo + mm.start() >= m.end() else m.start() - (lo + mm.end()) + 5
                        if best_dist is None or dist < best_dist:
                            best_dist, col, direction = dist, c, d
                if col is not None and _LOW.search(word):
                    direction = "min"
            if col is None or col not in cand:
                continue
            before = {i: p for i, p in pos.items() if p <= m.start() + 5}
            if len(pos) == 1:
                who = next(iter(pos))
            elif before:
                who = max(before, key=before.get)
            elif not pos:
                who = ctx
            else:
                who = None
            if who is None:
                continue
            vals = pd.to_numeric(cand[col], errors="coerce")
            target = vals.max() if direction == "max" else vals.min()
            checked += 1
            if abs(vals.iloc[who] - target) > 1e-6:
                right = cand.loc[(vals - target).abs() < 1e-6, "long_name"].tolist()
                issues.append({"aussage": line.strip(" *-\t")[:220], "spieler": cand.at[who, "long_name"],
                               "kennzahl": col, "wert_spieler": vals.iloc[who], "richtig": ", ".join(right),
                               "wert_richtig": target, "richtung": direction})
        if len(pos) == 1:
            ctx = next(iter(pos))
    return checked, issues
