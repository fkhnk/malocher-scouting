"""
Malocher Scouting – Streamlit-App (v15)

Freitext-Scouting-Anfrage -> Gemini (strukturierte Ausgabe, Pydantic-validiert)
-> deterministische Analyse (Pandas/NumPy, Cosine Similarity) -> Dashboard.
Kernlogik: scout_core.py | Evaluation: evaluation/ | Validierung: validation/

Secrets (Streamlit -> Settings -> Secrets):
    GEMINI_API_KEY = "..."
    GEMINI_MODEL = "gemini-helium"   # optional
"""

import importlib
import io
import html
import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from google import genai

import scout_core as core

# Streamlit Cloud lädt nach einem Update nur app.py neu und behält importierte Module im Speicher
CORE_VERSION = "15.3"
if getattr(core, "VERSION", None) != CORE_VERSION:
    core = importlib.reload(core)

st.set_page_config(page_title="Malocher Scouting", layout="wide", page_icon=":material/sports_soccer:",
                   initial_sidebar_state="collapsed")

# Hell/Dunkel: folgt der Browser-Einstellung und ist über den Knopf oben rechts umschaltbar
DARK = st.context.theme.type == "dark"


LIGHT_VARS = """
  --ms-royal: #0050A0; --ms-royal-dark: #003B7A; --ms-navy: #0A1F44; --ms-tint: #EAF1FB;
  --ms-ink: #0F1B33; --ms-muted: #5B6B82; --ms-line: #DCE4F0; --ms-card: #FFFFFF; --ms-ring: #A8B6CA;
  --ms-warn-bg: #FFF4E5; --ms-warn-ink: #8A4B08; --ms-track: #E3EAF5;
  --ms-shadow: 0 1px 2px rgba(15,27,51,.04), 0 4px 16px rgba(15,27,51,.06);
  --ms-shadow-hover: 0 2px 4px rgba(15,27,51,.06), 0 10px 26px rgba(0,59,122,.12);"""
DARK_VARS = """
  --ms-royal: #3B82F6; --ms-royal-dark: #B5D3FF; --ms-navy: #F1F5FD; --ms-tint: #1A2C52;
  --ms-ink: #E6EDF9; --ms-muted: #9DB0CF; --ms-line: #263656; --ms-card: #111C33; --ms-ring: #5F7398;
  --ms-warn-bg: #3A2A12; --ms-warn-ink: #FFC98A; --ms-track: #22314F;
  --ms-shadow: 0 1px 2px rgba(0,0,0,.3), 0 4px 16px rgba(0,0,0,.25);
  --ms-shadow-hover: 0 2px 4px rgba(0,0,0,.35), 0 10px 26px rgba(0,0,0,.45);"""

st.markdown("<style>:root {" + (DARK_VARS if DARK else LIGHT_VARS) + "}</style>", unsafe_allow_html=True)
st.markdown("""
<style>
header[data-testid="stHeader"] {background: transparent;}
div[data-testid="stDecoration"] {display: none;}
div[data-testid="stStatusWidget"] {margin-right: 6.8rem;}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px;}
h1, h2, h3, h4 {color: var(--ms-navy); letter-spacing: -0.015em;}
h2 {font-size: 1.45rem !important;} h3 {font-size: 1.2rem !important;}

/* Hero */
.ms-hero {position: relative; overflow: hidden; border-radius: 1.1rem; padding: 1.6rem 1.9rem 1.5rem;
  margin-bottom: 1.2rem; color: #fff;
  background: radial-gradient(1200px 300px at 85% -40%, rgba(255,255,255,.16), transparent 60%),
              linear-gradient(115deg, #0A1F44 0%, #003B7A 45%, #0050A0 100%);
  box-shadow: 0 10px 30px rgba(0,59,122,.25);}
.ms-hero::after {content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
  border-radius: 50%; border: 40px solid rgba(255,255,255,.05);}
.ms-hero .ms-eyebrow {font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; font-weight: 600;
  color: #9CC3F5; margin-bottom: .35rem;}
.ms-hero h1 {color: #fff; margin: 0; font-size: 2rem; font-weight: 700; letter-spacing: -0.02em;}
.ms-hero p {color: #D7E6FA; margin: .45rem 0 .9rem; font-size: .98rem; max-width: 760px; line-height: 1.5;}
.ms-chip {display: inline-block; padding: .22rem .7rem; margin: 0 .4rem .3rem 0; border-radius: 999px;
  font-size: .76rem; font-weight: 500; color: #fff; background: rgba(255,255,255,.12);
  border: 1px solid rgba(255,255,255,.22);}

/* Tabs */
div[data-baseweb="tab-list"] {gap: .25rem; border-bottom: 1px solid var(--ms-line);}
button[data-baseweb="tab"] {padding: .55rem .9rem; border-radius: .6rem .6rem 0 0; font-weight: 500;}
button[data-baseweb="tab"][aria-selected="true"] {color: var(--ms-royal); background: var(--ms-tint);}
button[data-baseweb="tab"] p {font-size: .95rem;}

/* Karten (Container mit Schlüssel card_...) */
[class*="st-key-card_"] {background: var(--ms-card); border-color: var(--ms-line) !important;
  box-shadow: var(--ms-shadow); border-radius: 1rem !important; transition: box-shadow .15s ease, transform .15s ease;}
[class*="st-key-card_"]:hover {box-shadow: var(--ms-shadow-hover);}

/* Kennzahlen */
div[data-testid="stMetric"] {background: var(--ms-card); border: 1px solid var(--ms-line); border-radius: .9rem;
  padding: .7rem .9rem; box-shadow: var(--ms-shadow);}
div[data-testid="stMetricLabel"] p {font-size: .74rem !important; text-transform: uppercase; letter-spacing: .06em;
  color: var(--ms-muted); font-weight: 600;}
div[data-testid="stMetricValue"] {font-size: 1.55rem !important; font-weight: 700; color: var(--ms-navy);}

/* Buttons und Eingaben */
.stButton button, .stDownloadButton button, .stFormSubmitButton button {font-weight: 600; min-height: 2.6rem;}
.stButton button[kind="secondary"]:hover, .stDownloadButton button:hover {border-color: var(--ms-royal); color: var(--ms-royal);}
div[data-testid="stTextInput"] input {min-height: 2.6rem;}

/* Spielerkarten */
.ms-card-name {font-weight: 700; font-size: 1.02rem; color: var(--ms-navy); margin-bottom: .15rem;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.ms-card-sub {color: var(--ms-muted); font-size: .8rem; margin-bottom: .55rem; line-height: 1.45;}
.ms-rank {display: inline-flex; align-items: center; justify-content: center; width: 1.45rem; height: 1.45rem;
  background: var(--ms-royal); color: #fff; border-radius: 50%; font-size: .75rem; font-weight: 700; margin-right: .45rem;}
.ms-stats {display: grid; grid-template-columns: 1fr 1fr; gap: .55rem .6rem; margin: .35rem 0 .7rem;
  padding-top: .6rem; border-top: 1px solid var(--ms-line);}
.ms-stat-l {font-size: .68rem; color: var(--ms-muted); white-space: nowrap; cursor: help; text-transform: uppercase;
  letter-spacing: .05em; font-weight: 600;}
.ms-q {display: inline-flex; align-items: center; justify-content: center; width: .9rem; height: .9rem;
  border: 1px solid var(--ms-ring); border-radius: 50%; font-size: .58rem; color: var(--ms-muted); text-transform: none;}
.ms-stat-v {font-size: 1.2rem; font-weight: 700; color: var(--ms-navy); line-height: 1.25;}
.ms-robust {display: flex; align-items: center; gap: .45rem; font-size: .74rem; color: var(--ms-muted); margin-bottom: .6rem; cursor: help;}
.ms-bar {flex: 1; height: .38rem; background: var(--ms-track); border-radius: 999px; overflow: hidden;}
.ms-bar > span {display: block; height: 100%; background: var(--ms-royal); border-radius: 999px;}
.ms-badge {display: inline-block; background: var(--ms-tint); color: var(--ms-royal-dark); border-radius: 999px;
  padding: .14rem .62rem; font-size: .75rem; font-weight: 500; margin: 0 .3rem .3rem 0;}
.ms-warn {background: var(--ms-warn-bg); color: var(--ms-warn-ink);}
.ms-section {display: flex; align-items: baseline; flex-wrap: wrap; gap: 0 .7rem; margin: .5rem 0 .3rem;}
.ms-section h3 {margin: 0; padding: .3rem 0;}
.ms-section > span {color: var(--ms-muted); font-size: .85rem;}

/* Umbruchfähige Reihen: Kennzahlen und Spielerkarten */
[class*="st-key-ms_metrics"] div[data-testid="stHorizontalBlock"] {display: grid !important;
  grid-template-columns: repeat(auto-fit, minmax(7.5rem, 1fr)); gap: .75rem;}
[class*="st-key-ms_metrics"] div[data-testid="stColumn"] {width: auto !important; min-width: 0 !important;}
.st-key-ms_search div[data-testid="stColumn"]:last-child {flex: 0 0 auto !important; width: auto !important; min-width: 8.5rem !important;}
.st-key-ms_search div[data-testid="stColumn"]:first-child {flex: 1 1 0 !important; min-width: 0 !important;}
.st-key-ms_cards div[data-testid="stHorizontalBlock"] {flex-wrap: wrap; row-gap: 1rem;}
.st-key-ms_cards div[data-testid="stColumn"] {flex: 1 1 12.5rem !important; min-width: 12.5rem !important;}
div[data-testid="stMetricLabel"] p {white-space: nowrap;}

/* Filterleiste */
.st-key-ms_filters {background: var(--ms-card); border: 1px solid var(--ms-line); border-radius: 1rem;
  padding: .7rem .9rem; box-shadow: var(--ms-shadow);}
.st-key-ms_filters button {font-weight: 500 !important; min-height: 2.3rem !important;}

/* Klickbare Karten und Listen */
[class*="st-key-ex_"] button {height: 100%; min-height: 6.4rem !important; justify-content: flex-start; align-items: flex-start;
  text-align: left; padding: .9rem 1rem; background: var(--ms-card); border-color: var(--ms-line);
  box-shadow: var(--ms-shadow); border-radius: 1rem;}
[class*="st-key-ex_"] button:hover {box-shadow: var(--ms-shadow-hover); border-color: var(--ms-royal);}
[class*="st-key-ex_"] button > div {justify-content: flex-start; text-align: left; width: 100%;}
[class*="st-key-ex_"] button p {font-size: .82rem; line-height: 1.45; font-weight: 400; color: var(--ms-muted);
  white-space: normal; text-align: left;}
[class*="st-key-ex_"] button p strong {font-size: .95rem; color: var(--ms-navy); font-weight: 650;}
[class*="st-key-row_"] button {justify-content: flex-start; min-height: 2.2rem !important; padding: .2rem .5rem; width: 100%;}
[class*="st-key-row_"] button > div {justify-content: flex-start; width: 100%; overflow: hidden;}
[class*="st-key-row_"] button p {font-size: .86rem; font-weight: 400; text-align: left; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; color: var(--ms-muted);}
[class*="st-key-row_"] button p strong {color: var(--ms-navy); font-weight: 600;}
[class*="st-key-row_"] button:hover {background: var(--ms-tint);}

/* Ablauf in drei Schritten */
.ms-steps {display: grid; grid-template-columns: repeat(auto-fit, minmax(15rem, 1fr)); gap: .9rem; margin: .4rem 0 .4rem;}
.ms-step {display: flex; gap: .8rem; align-items: flex-start; color: var(--ms-muted); font-size: .85rem; line-height: 1.5;}
.ms-step b {display: block; color: var(--ms-navy); font-size: .92rem;}
.ms-step i {font-style: normal; flex: 0 0 auto; width: 1.9rem; height: 1.9rem; border-radius: .6rem; display: inline-flex;
  align-items: center; justify-content: center; background: var(--ms-tint); color: var(--ms-royal-dark); font-weight: 700;}

/* Steckbrief */
.ms-profile {display: flex; gap: 1.1rem; align-items: center; background: var(--ms-card); border: 1px solid var(--ms-line);
  border-radius: 1rem; padding: 1.1rem 1.3rem; box-shadow: var(--ms-shadow); flex-wrap: wrap; margin-bottom: 1rem;}
.ms-avatar {flex: 0 0 auto; width: 4rem; height: 4rem; border-radius: 50%; display: inline-flex; align-items: center;
  justify-content: center; font-weight: 700; font-size: 1.25rem; color: #fff;
  background: linear-gradient(135deg, #003B7A, #1F6FD6);}
.ms-avatar.sm {width: 2.3rem; height: 2.3rem; font-size: .8rem;}
.ms-profile-main {flex: 1 1 16rem; min-width: 0;}
.ms-profile-name {font-size: 1.4rem; font-weight: 700; color: var(--ms-navy); line-height: 1.25;}
.ms-profile-sub {color: var(--ms-muted); font-size: .88rem; margin-top: .15rem;}
.ms-facts {display: flex; flex-wrap: wrap; gap: .5rem 1.6rem;}
.ms-facts div {font-size: .92rem; font-weight: 600; color: var(--ms-navy);}
.ms-facts span {display: block; font-size: .68rem; font-weight: 600; letter-spacing: .05em; text-transform: uppercase; color: var(--ms-muted);}
.ms-pct {margin-bottom: 1rem; display: grid; grid-template-columns: 7rem 1fr 6.6rem; gap: .5rem .8rem; align-items: center; font-size: .86rem; color: var(--ms-ink);}
.ms-pct .ms-bar {height: .5rem;}
.ms-pct small {color: var(--ms-muted); text-align: right; font-size: .78rem;}
.ms-mini {display: flex; gap: .7rem; align-items: center; margin-bottom: .5rem;}
.ms-mini > div {min-width: 0;}

[class*="st-key-ex_chat"] button {min-height: 4.6rem !important;}
[class*="st-key-ms_list"] {gap: .15rem;}
.st-key-ms_radar {align-items: center;}

/* Chat */
.ms-welcome {text-align: center; padding: 1.6rem 1rem .6rem;}
.ms-welcome .ms-avatar {margin-bottom: .6rem;}
.ms-welcome h4 {margin: 0 0 .3rem; padding: 0;}
.ms-welcome p {color: var(--ms-muted); font-size: .9rem; max-width: 30rem; margin: 0 auto;}

@media (max-width: 900px) {
  [class*="st-key-ms_metrics"] div[data-testid="stHorizontalBlock"] {grid-template-columns: repeat(2, minmax(0, 1fr));}
  .ms-hero {padding: 1.2rem 1.2rem;} .ms-hero h1 {font-size: 1.5rem;}
  div[data-testid="stMetricValue"] {font-size: 1.25rem !important;}
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Glossar
# ---------------------------------------------------------
GLOSSARY = {
    "OVR": "Overall Rating: aktuelle Gesamtstärke laut EA SPORTS FC 26 (0-99).",
    "POT": "Potential: erwartete maximale Gesamtstärke laut EA SPORTS FC 26 (0-99).",
    "ROI": "Return on Investment: Entwicklungspotenzial (POT minus OVR) je Million Euro Marktwert.",
    "Profil-Ähnlichkeit": "Cosine Similarity zwischen Skill-Profil des Spielers und SOLL-Profil bzw. "
                          "Referenzspieler, auf standardisierten Werten. 100 % = gleiche Profilform.",
    "Tactical Fit": "Gewichteter Mittelwert der sechs Hauptattribute nach dem Taktik-Fokus (0-100).",
    "Malocher-Index": "Arbeits- und Zweikampfindex aus EA-FC-Attributen (0-100): Ausdauer 45 %, Antizipation 25 %, "
                      "Aggressivität 10 %, Tackling 10 %, Stärke 10 %. Gewichte an realen StatsBomb-Event-Daten "
                      "kalibriert.",
    "Scouting Score": "Gesamtwertung: 30 % Profil-Ähnlichkeit, 30 % Tactical Fit, 20 % Potenzial, "
                      "10 % ROI, 10 % OVR (mit Referenzspieler 50 % Ähnlichkeit).",
    "SOLL-Profil": "Wunschprofil, abgeleitet aus dem Taktik-Fokus der Anfrage.",
    "Robustheit": "Anteil von 400 zufälligen Varianten der Score-Gewichte (je etwa ±5 bis 7 Prozentpunkte), in "
                  "denen der Spieler in den Top 5 bleibt. Niedrige Werte heißen: Die Platzierung hängt stark von "
                  "der Gewichtung ab.",
    "Score-Zerlegung": "Beitrag jedes Kriteriums zum Scouting-Score im Vergleich zum Durchschnitt aller "
                       "Kandidaten. Weil der Score linear ist, sind das exakt die Shapley-Werte (Lundberg & Lee, 2017).",
    "Perzentil": "Top X % = besser als (100 - X) % der Vergleichsgruppe.",
    "Toleranz-Treffer": "Knapp über Budget oder Höchstalter, wegen der Toleranz mit Abschlag aufgenommen.",
}
POSITIONS = {
    "GK": "Torwart", "CB": "Innenverteidiger", "LB": "Linksverteidiger", "RB": "Rechtsverteidiger",
    "LWB": "linker Schienenspieler", "RWB": "rechter Schienenspieler", "CDM": "Sechser",
    "CM": "Achter", "CAM": "Zehner", "LM": "linkes Mittelfeld", "RM": "rechtes Mittelfeld",
    "LW": "Linksaußen", "RW": "Rechtsaußen", "CF": "hängende Spitze", "ST": "Mittelstürmer",
}
POS_HELP = "Positionscodes: " + "; ".join(f"{k} = {v}" for k, v in POSITIONS.items())

st.markdown(
    '<div class="ms-hero"><div class="ms-eyebrow">KI-gestütztes Scouting</div><h1>Malocher Scouting</h1>'
    "<p>Scouting-Anfragen in Alltagssprache. Gemini übersetzt sie in geprüfte Suchparameter, "
    "die Bewertung erfolgt nachvollziehbar und reproduzierbar in Python.</p>"
    '<span class="ms-chip">18.405 Spieler · EA SPORTS FC 26</span>'
    '<span class="ms-chip">Schema-validierte KI-Extraktion</span>'
    '<span class="ms-chip">Index an StatsBomb-Daten kalibriert</span>'
    '<span class="ms-chip">Faktencheck der KI-Berichte</span></div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# API, Daten, Caches
# ---------------------------------------------------------
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    st.error("GEMINI_API_KEY fehlt. Bitte in Streamlit unter Settings → Secrets hinterlegen.")
    st.stop()


@st.cache_resource
def get_client(key):
    return genai.Client(api_key=key, http_options={"timeout": 60_000})


client = get_client(GEMINI_API_KEY)


@st.cache_data(show_spinner=False, ttl=3600)
def usable_models(_client):
    return core.available_models(_client)


# Reihenfolge: Auswahl im Tab "Methodik & Glossar" > Secret > Standard. Abgelöste Kennungen im Secret
# werden auf den Nachfolger umgestellt; Modelle, die der Schlüssel nicht nutzen darf, entfallen.
_secret = st.secrets.get("GEMINI_MODEL", core.DEFAULT_MODEL)
_wanted = st.session_state.get("ki_model") or core.SUCCESSORS.get(_secret, _secret)
ON_KEY = usable_models(client)
ALL_MODELS = core.models_for(_wanted)
MODELS = [m for m in ALL_MODELS if ON_KEY is None or m in ON_KEY] or ALL_MODELS


def model_label(m):
    return core.MODEL_LABELS.get(m, m or "unbekannt")

for key, default in {
    "shortlist": [], "chat_history": [],
    "chat_players": "", "query_log": [], "report": None,
    "chat_ids": [], "chat_clubs": [], "search_text": "", "auto_run": False, "profile_pid": None, "f_src": {},
}.items():
    st.session_state.setdefault(key, default)


@st.cache_data(show_spinner="Spielerdaten werden geladen ...")
def load():
    return core.load_data("FC26_20250921.csv")


@st.cache_data(show_spinner=False)
def load_events():
    try:
        return pd.read_csv("validation/results/malocher_validation.csv").drop_duplicates("player_id").set_index("player_id")
    except Exception:
        return pd.DataFrame()


try:
    df = load()
except Exception as e:
    st.error(f"Fehler beim Laden der Spielerdaten: {e}")
    st.stop()


@st.cache_data(show_spinner=False)
def name_index(_df):
    leagues = _df["league_name"].value_counts()
    return (dict(zip(_df["player_id"], _df["long_name"])), _df["long_name"].map(core._plain),
            leagues.index.tolist())


name_by_id, plain_names, league_list = name_index(df)


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def cached_extract(prompt: str, models: tuple) -> dict:
    res = core.extract_query(client, prompt, use_schema=True, models=list(models), timeout_s=12)
    if res["raw"] is None:  # Ausfälle nicht zwischenspeichern
        raise RuntimeError(res["error"] or "leere Antwort")
    res["query"] = res["query"].model_dump() if res["query"] is not None else None
    return res


def chart_colors(dark):
    """Diagrammfarben je Modus; beide Reihen auf Farbfehlsichtigkeit geprüft."""
    if dark:
        return {"series": ["#3B82F6", "#E0692B", "#8B6CF0", "#0E9DB8", "#DB4C8B"],
                "ink": "#E6EDF9", "muted": "#9DB0CF", "grid": "#2E4068"}
    return {"series": ["#0050A0", "#E8590C", "#7048E8", "#0891B2", "#C2255C"],
            "ink": "#1E293B", "muted": "#64748B", "grid": "#DCE4F0"}


@st.cache_data(show_spinner=False)
def radar_png(profiles: tuple, soll: tuple | None, soll_label: str, dark: bool = False) -> bytes:
    labels = [core.SKILL_MAP[s] for s in core.SKILL_COLUMNS]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(4.2, 4.2), subplot_kw={"polar": True})
    c = chart_colors(dark)
    colors = c["series"]
    if soll is not None:
        vals = [v * 100 for v in soll]
        ax.plot(angles, vals + vals[:1], color=c["muted"], linestyle="--", linewidth=1.5, label=soll_label)
    for i, (name, values) in enumerate(profiles):
        vals = [v * 100 for v in values]
        ax.plot(angles, vals + vals[:1], color=colors[i % 5], linewidth=2, label=name)
        ax.fill(angles, vals + vals[:1], color=colors[i % 5], alpha=0.10)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9, color=c["ink"])
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75])
    ax.set_yticklabels(["25", "50", "75"], fontsize=7, color=c["muted"])
    ax.grid(color=c["grid"])
    ax.spines["polar"].set_color(c["grid"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8, frameon=False, labelcolor=c["ink"])
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def contrib_png(items: tuple, dark: bool = False) -> bytes:
    """Horizontale Balken: Beitrag je Kriterium in Score-Punkten (positiv navy, negativ orange)."""
    c = chart_colors(dark)
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(4.6, 0.42 * len(items) + 0.5))
    y = np.arange(len(items))
    ax.barh(y, vals, 0.6, color=[c["series"][0] if v >= 0 else c["series"][1] for v in vals])
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9, color=c["ink"])
    ax.invert_yaxis()
    ax.axvline(0, color=c["muted"], linewidth=1)
    lim = max(1.0, max(abs(v) for v in vals)) * 1.35
    ax.set_xlim(-lim, lim)
    for yy, v in zip(y, vals):
        ax.text(v + (0.02 * lim if v >= 0 else -0.02 * lim), yy, f"{v:+.1f}".replace(".", ","), va="center",
                ha="left" if v >= 0 else "right", fontsize=9, color=c["ink"])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=8, colors=c["muted"])
    ax.set_xlabel("Score-Punkte gegenüber dem Durchschnitt der Kandidaten", fontsize=8, color=c["muted"])
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return buf.getvalue()


def show_radar(players: pd.DataFrame, soll=None, soll_label="SOLL-Profil", width=380):
    profiles = tuple((r["short_name"], tuple(float(r[f"{s}_scaled"]) for s in core.SKILL_COLUMNS))
                     for _, r in players.iterrows())
    soll_t = tuple(float(v) for v in soll) if soll is not None else None
    st.image(radar_png(profiles, soll_t, soll_label, DARK), width=width)


def fmt_value(v):
    return f"{v / 1e6:.1f} Mio. €".replace(".", ",", 1) if v >= 1e6 else f"{v / 1e3:.0f} Tsd. €"


# ---------------------------------------------------------
# PDF
# ---------------------------------------------------------
def _pdf_safe(value):
    if value is None:
        return ""
    text = str(value)
    for a, b in [("**", ""), ("__", ""), ("###", ""), ("##", ""), ("# ", ""),
                 ("–", "-"), ("—", "-"), ("‑", "-"), ("−", "-"),
                 ("•", "-"), (" ", " ")]:
        text = text.replace(a, b)
    text = text.encode("latin-1", "replace").decode("latin-1")
    lines = []
    for line in text.splitlines() or [""]:
        parts = re.split(r"(\s+)", line)
        lines.append("".join(
            "\n".join(p[i:i + 60] for i in range(0, len(p), 60)) if len(p) > 60 and not p.isspace() else p
            for p in parts))
    return "\n".join(lines)


def _pdf_lines(pdf, text, h=5, size=9, style=""):
    pdf.set_font("Helvetica", style, size)
    pdf.multi_cell(0, h, _pdf_safe(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)


GLOSSARY_COL = {"similarity_%": "Profil-Ähnlichkeit", "tactical_fit": "Tactical Fit", "malocher_index": "Malocher-Index",
                "roi_score": "ROI", "potential": "Potenzial", "overall": "OVR", "pace": "Tempo", "physic": "Physis",
                "defending": "Defensive", "dribbling": "Dribbling", "shooting": "Schuss", "passing": "Passen",
                "age": "Alter", "value_eur": "Marktwert (€)"}


def fact_lines(n_checked, issues):
    if not n_checked:
        return ["Faktencheck: keine Vergleichsaussagen gefunden."]
    if not issues:
        word = "Vergleichsaussage" if n_checked == 1 else "Vergleichsaussagen"
        return [f"Faktencheck: {n_checked} {word} geprüft, {'stimmt' if n_checked == 1 else 'alle stimmen'} "
                "mit den Daten überein."]
    out = [f"Faktencheck: {len(issues)} von {n_checked} Vergleichsaussagen widersprechen den Daten."]
    for i in issues:
        out.append(f"- {i['spieler']}: {i['kennzahl']} = {i['wert_spieler']:g}; "
                   f"{'höchster' if i['richtung'] == 'max' else 'niedrigster'} Wert {i['wert_richtig']:g} ({i['richtig']})")
    return out


def create_pdf_report(club, query, report, top, facts=None):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    _pdf_lines(pdf, "MALOCHER SCOUTING - BERICHT", 10, 18, "B")
    _pdf_lines(pdf, f"Verein: {club}", 8, 12, "I")
    _pdf_lines(pdf, f"Anforderungsprofil: {query}", 7, 11, "B")
    pdf.ln(3)
    _pdf_lines(pdf, "KI-generierter Bericht (auf Basis der unten gelisteten Daten):", 7, 12, "B")
    _pdf_lines(pdf, report, 6, 10)
    if facts:
        pdf.ln(2)
        for line in facts:
            _pdf_lines(pdf, line, 6, 9, "I")
    pdf.ln(3)
    _pdf_lines(pdf, "Top-Kandidaten:", 7, 11, "B")
    for _, r in top.iterrows():
        _pdf_lines(pdf, f"{r['long_name']} | OVR {int(r['overall'])} | POT {int(r['potential'])} | "
                        f"Aehnlichkeit {r['similarity_%']} % | Tactical Fit {r['tactical_fit']} | "
                        f"Malocher {r['malocher_index']} | ROI {r['roi_score']}")
    _pdf_lines(pdf, "Datenbasis: EA SPORTS FC 26 Spielerdaten (Spiel-Ratings).", 5, 8, "I")
    return bytes(pdf.output())


def create_shortlist_pdf(short_df):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    _pdf_lines(pdf, "MALOCHER SCOUTING - SHORTLIST", 10, 18, "B")
    _pdf_lines(pdf, f"Anzahl Spieler: {len(short_df)}", 7, 11, "B")
    for _, r in short_df.iterrows():
        _pdf_lines(pdf, f"{r['long_name']} | Alter {int(r['age'])} | {r['player_positions']} | "
                        f"OVR {int(r['overall'])} | POT {int(r['potential'])} | "
                        f"{r['value_eur'] / 1e6:.2f} Mio. EUR | Malocher {r['malocher_index']} | ROI {r['roi_score']}",
                   6, 10)
    return bytes(pdf.output())


def toggle_shortlist(pid):
    if pid in st.session_state["shortlist"]:
        st.session_state["shortlist"].remove(pid)
    else:
        st.session_state["shortlist"].append(pid)


# ---------------------------------------------------------
# Navigation und Aktionen (Callbacks laufen vor dem Neuaufbau der Seite)
# ---------------------------------------------------------
TAB_SEARCH, TAB_PROFILE, TAB_CHAT, TAB_SHORT, TAB_METHOD = (
    "Suche", "Spieler-Steckbrief", "Scout-Chat", "Shortlist", "Methodik & Glossar")


def open_profile(pid):
    st.session_state["profile_pid"] = pid
    st.session_state["lookup_term"] = ""
    st.session_state["nav"] = TAB_PROFILE


def ask_chat(question):
    st.session_state["pending_question"] = question
    st.session_state["nav"] = TAB_CHAT


def run_example(text):
    st.session_state["search_text"] = text
    st.session_state["auto_run"] = True


def new_search():
    for k in ("query", "extraction", "report", "top_matches"):
        st.session_state.pop(k, None)
    st.session_state["report"] = None
    st.session_state["search_text"] = ""
    reset_filters()


# ---------------------------------------------------------
# Filter: gelten vor und nach der Suche. Werte aus der Anfrage werden übernommen
# und können danach von Hand geändert werden.
# ---------------------------------------------------------
FILTER_OFF = {"f_value": None, "f_age": 45, "f_ovr": 40, "f_pot": 40, "f_pos": [], "f_foot": "Egal",
              "f_focus": [], "f_leagues": [], "f_malocher": 0, "f_roi": False}
FOOT = {"Egal": None, "Links": "Left", "Rechts": "Right"}
FILTER_START = {**FILTER_OFF, "f_tol": 10, "f_scope": "Position + Liga"}
for _k, _v in FILTER_START.items():
    st.session_state.setdefault(_k, _v)
st.session_state.setdefault("f_base", dict(FILTER_START))
st.session_state.setdefault("f_ver", dict.fromkeys(FILTER_START, 0))


def set_filter(key, value):
    """Setzt einen Filter per Programm. Geschlossene Popover bauen ihre Felder erst beim Öffnen auf und
    kennen nur den Startwert; deshalb bekommt das Feld einen neuen Schlüssel und Startwert."""
    value = list(value) if isinstance(value, list) else value
    if st.session_state[key] != value or st.session_state["f_base"][key] != value:
        st.session_state["f_ver"][key] += 1
    st.session_state[key] = st.session_state["f_base"][key] = value


def bind(key):
    """Schlüssel und Rückruf für das Eingabefeld eines Filters."""
    return {"key": f"w_{key}_{st.session_state['f_ver'][key]}", "on_change": touched, "args": (key,)}


def base(key):
    return st.session_state["f_base"][key]


def touched(key):
    st.session_state[key] = st.session_state[f"w_{key}_{st.session_state['f_ver'][key]}"]
    st.session_state["f_src"][key] = "du"


def seed_filters(q):
    """Übernimmt die Werte einer Anfrage in die Filter. Reihenfolge je Filter:
    Anfrage > eigene Einstellung > Annahme für den Verein > aus."""
    club_q, _ = core.apply_club_defaults(q)
    src = st.session_state["f_src"]
    foot = next((k for k, v in FOOT.items() if v and v == q.preferred_foot), None)
    values = {
        "f_value": (q.max_value_eur / 1e6 if q.max_value_eur else None,
                    club_q.max_value_eur / 1e6 if club_q.max_value_eur else None),
        "f_age": (q.max_age, None),
        "f_ovr": (q.min_overall, club_q.min_overall),
        "f_pot": (q.min_potential, None),
        "f_pos": (list(q.positions) or None, None),
        "f_foot": (foot, None),
        "f_focus": (list(q.tactical_focus) or None, None),
    }
    for key, (asked, assumed) in values.items():
        if asked is not None:
            set_filter(key, asked)
            src[key] = "ki"
        elif src.get(key) == "du":
            continue
        elif assumed is not None:
            set_filter(key, assumed)
            src[key] = "verein"
        else:
            set_filter(key, FILTER_OFF[key])
            src.pop(key, None)


def clear_filters():
    st.session_state["f_src"] = {}
    for key, value in FILTER_OFF.items():
        set_filter(key, value)


def reset_filters():
    clear_filters()
    if "query" in st.session_state:
        seed_filters(st.session_state["query"])


def clear_filter(key):
    set_filter(key, FILTER_OFF[key])
    st.session_state["f_src"][key] = "du"


def set_value(v):
    set_filter("f_value", v)
    st.session_state["f_src"]["f_value"] = "du"


def start_search(q, text, model=None):
    """Startet eine Suche ohne KI-Aufruf (nur Filter bzw. Referenzspieler)."""
    st.session_state["query"] = q
    st.session_state["extraction"] = {"query": q.model_dump(), "model": model, "latency_s": 0}
    st.session_state["user_prompt"] = text
    st.session_state["report"] = None
    seed_filters(q)


def search_similar(pid):
    r = df[df["player_id"] == pid].iloc[0]
    clear_filters()
    st.session_state["search_text"] = ""
    start_search(core.ScoutQuery(positions=[r["main_pos"]], similar_to_player=r["long_name"]),
                 f"Spieler wie {r['long_name']}")
    st.session_state["nav"] = TAB_SEARCH


def filtered_query(q):
    """Suchanfrage mit den aktuell eingestellten Filterwerten."""
    s = st.session_state
    return q.model_copy(update={
        "max_value_eur": int(round(s["f_value"] * 1e6)) if s["f_value"] else None,
        "max_age": s["f_age"] if s["f_age"] < 45 else None,
        "min_overall": s["f_ovr"] if s["f_ovr"] > 40 else None,
        "min_potential": s["f_pot"] if s["f_pot"] > 40 else None,
        "positions": list(s["f_pos"]), "preferred_foot": FOOT.get(s["f_foot"]),
        "tactical_focus": list(s["f_focus"])})


def run_ranking(q, text):
    s = st.session_state
    return core.rank_players(df, q, text, tolerance=s["f_tol"] / 100, malocher_min=s["f_malocher"] or None,
                             roi_min=1.5 if s["f_roi"] else None, leagues=s["f_leagues"] or None)


def num(v):
    return f"{v:g}".replace(".", ",")


def filter_active(key):
    return st.session_state[key] != FILTER_OFF[key]


def filter_bar():
    s = st.session_state
    more = sum(filter_active(k) for k in ("f_ovr", "f_pot", "f_foot", "f_malocher", "f_roi"))
    with st.container(key="ms_filters", horizontal=True, vertical_alignment="center", gap="small"):
        with st.popover(f"Marktwert: bis {num(s['f_value'])} Mio. €" if s["f_value"] else "Max. Marktwert",
                        icon=":material/euro:", key="pop_value"):
            st.number_input("Max. Marktwert (Mio. €)", value=base("f_value"), min_value=0.0, max_value=500.0, step=1.0, **bind("f_value"),
                            placeholder="keine Grenze")
            with st.container(horizontal=True):
                for v in (1.0, 5.0, 10.0, 25.0, 50.0):
                    st.button(f"{v:g} Mio.", key=f"qv_{v:g}", on_click=set_value, args=(v,))
                st.button("Keine Grenze", key="qv_none", on_click=set_value, args=(None,))
        with st.popover(f"Alter: bis {s['f_age']}" if filter_active("f_age") else "Alter",
                        icon=":material/cake:", key="pop_age"):
            st.slider("Höchstalter", 15, 45, base("f_age"), **bind("f_age"), help="45 = keine Grenze")
        with st.popover("Position: " + ", ".join(s["f_pos"]) if s["f_pos"] else "Position",
                        icon=":material/sports:", key="pop_pos"):
            st.multiselect("Positionen", list(POSITIONS), format_func=lambda p: f"{p} · {POSITIONS[p]}", default=base("f_pos"), **bind("f_pos"),
                           placeholder="Alle Feldspieler")
        with st.popover((s["f_leagues"][0] if len(s["f_leagues"]) == 1 else f"Ligen: {len(s['f_leagues'])}")
                        if s["f_leagues"] else "Liga", icon=":material/trophy:", key="pop_league"):
            st.multiselect("Ligen", league_list, default=base("f_leagues"), **bind("f_leagues"), placeholder="Alle Ligen")
        with st.popover("Spielstil: " + ", ".join(core.TACTICAL_LABELS[f] for f in s["f_focus"])
                        if s["f_focus"] else "Spielstil", icon=":material/strategy:", key="pop_focus"):
            st.multiselect("Spielstil", [t for t in core.TACTICAL_LABELS if t != "balanced"], default=base("f_focus"), **bind("f_focus"),
                           format_func=core.TACTICAL_LABELS.get, placeholder="Ausgewogen",
                           help=GLOSSARY["Tactical Fit"])
        with st.popover(f"Weitere ({more})" if more else "Weitere", icon=":material/tune:", key="pop_more"):
            st.slider("Min. Gesamtstärke (OVR)", 40, 99, base("f_ovr"), **bind("f_ovr"), help=GLOSSARY["OVR"] + " 40 = keine Grenze.")
            st.slider("Min. Potenzial (POT)", 40, 99, base("f_pot"), **bind("f_pot"), help=GLOSSARY["POT"] + " 40 = keine Grenze.")
            st.slider("Min. Malocher-Index", 0, 95, base("f_malocher"), **bind("f_malocher"), help=GLOSSARY["Malocher-Index"])
            st.segmented_control("Starker Fuß", list(FOOT), default=base("f_foot"), **bind("f_foot"), required=True)
            st.toggle("Nur ROI ≥ 1,5", value=base("f_roi"), **bind("f_roi"), help=GLOSSARY["ROI"])
            st.slider("Toleranz an Grenzen (%)", 0, 20, base("f_tol"), **bind("f_tol"),
                      help="Spieler bis X % über Budget bzw. 1 Jahr über Höchstalter werden mit Abschlag gezeigt. "
                           "0 = harter Filter.")
            st.radio("Perzentil-Vergleich", ["Position + Liga", "Position (alle Ligen)"],
                     index=int(base("f_scope") != "Position + Liga"), **bind("f_scope"),
                     help=GLOSSARY["Perzentil"])
        if any(filter_active(k) for k in FILTER_OFF):
            st.button("Zurücksetzen", icon=":material/restart_alt:", key="f_reset", type="tertiary",
                      on_click=reset_filters, help="Eigene Änderungen verwerfen. Werte aus der Anfrage bleiben.")


FILTER_NAMES = {"f_value": "Marktwert-Grenze", "f_age": "Altersgrenze", "f_ovr": "Mindeststärke",
                "f_pot": "Mindestpotenzial", "f_pos": "Position", "f_foot": "Starker Fuß", "f_leagues": "Liga",
                "f_malocher": "Malocher-Grenze", "f_roi": "ROI-Grenze", "f_focus": "Spielstil"}


def show_relaxations(q, text):
    """Zeigt bei leerem Ergebnis, welcher Filter die Treffer verhindert."""
    st.warning("Mit diesen Filtern gibt es keinen Treffer.", icon=":material/filter_alt_off:")
    s, options = st.session_state, []
    fields = {"f_value": {"max_value_eur": None}, "f_age": {"max_age": None}, "f_ovr": {"min_overall": None},
              "f_pot": {"min_potential": None}, "f_pos": {"positions": []}, "f_foot": {"preferred_foot": None}}
    kw = {"tolerance": s["f_tol"] / 100, "malocher_min": s["f_malocher"] or None,
          "roi_min": 1.5 if s["f_roi"] else None, "leagues": s["f_leagues"] or None}
    extra = {"f_leagues": "leagues", "f_malocher": "malocher_min", "f_roi": "roi_min"}
    for key in (*fields, *extra):
        if filter_active(key):
            n = len(core.rank_players(df, q.model_copy(update=fields.get(key, {})), text,
                                      **{**kw, **({extra[key]: None} if key in extra else {})})["results"])
            if n:
                options.append((n, key))
    if options:
        st.caption("Diese Filter kannst du lockern:")
        with st.container(horizontal=True):
            for n, key in sorted(options, reverse=True)[:4]:
                st.button(f"{FILTER_NAMES[key]} aufheben ({n} Spieler)", key=f"relax_{key}",
                          on_click=clear_filter, args=(key,))
    else:
        st.caption("Kein einzelner Filter ist allein der Grund. Bitte mehrere lockern oder zurücksetzen.")


# ---------------------------------------------------------
# Bausteine
# ---------------------------------------------------------
def esc(v):
    return html.escape(str(v), quote=True)


def club_of(r):
    return r["club_name"] if isinstance(r["club_name"], str) else "vereinslos"


def initials(name):
    parts = str(name).replace(".", " ").split()
    return (parts[0][0] + (parts[-1][0] if len(parts) > 1 else "")).upper()


def player_row(r, key, right):
    """Eine Zeile als Knopf, öffnet den Steckbrief."""
    st.button(f"**{r['short_name']}** · {right} · {club_of(r)}", key=f"row_{key}_{r['player_id']}", type="tertiary",
              width="stretch", on_click=open_profile, args=(r["player_id"],))


@st.cache_data(show_spinner=False)
def discovery(_df):
    """Drei Einstiegslisten für die Startseite (nur Spieler mit Marktwert)."""
    d = _df[_df["has_value"] & ~_df["is_gk"]]
    ger = d[d["league_name"].isin(["Bundesliga", "2. Bundesliga"])]
    return {
        "malocher": ger.sort_values(["malocher_index", "overall"], ascending=False).head(5),
        "talente": d[(d["age"] <= 19) & (d["value_eur"] <= 30e6)].sort_values(
            ["potential", "overall"], ascending=False).head(5),
        "gems": ger[(ger["value_eur"] <= 5e6) & (ger["potential_growth"] >= 5)].sort_values(
            ["potential", "overall"], ascending=False).head(5),
    }


def player_card(r, rank, key_prefix, badges=None, stability=None):
    with st.container(border=True, key=f"card_{key_prefix}_{r['player_id']}"):
        warn = '<span class="ms-badge ms-warn">Toleranz-Treffer</span>' if r.get("near_miss") else ""
        st.markdown(
            f'<div class="ms-card-name"><span class="ms-rank">{rank}</span>{esc(r["short_name"])}</div>'
            f'<div class="ms-card-sub">{esc(r["player_positions"])} · {int(r["age"])} J. · {esc(club_of(r))}<br>'
            f'{esc(r["league_name"])} · {fmt_value(r["value_eur"])}</div>{warn}',
            unsafe_allow_html=True)
        stats = [("Ähnlichkeit", f"{r['similarity_%']:.0f} %", GLOSSARY["Profil-Ähnlichkeit"]),
                 ("OVR / POT", f"{int(r['overall'])} / {int(r['potential'])}", GLOSSARY["OVR"] + " " + GLOSSARY["POT"]),
                 ("Malocher", "–" if pd.isna(r["malocher_index"]) else f"{r['malocher_index']:.0f}",
                  GLOSSARY["Malocher-Index"]),
                 ("Score", f"{r['scouting_score']:.1f}".replace(".", ","), GLOSSARY["Scouting Score"])]
        st.markdown('<div class="ms-stats">' + "".join(
            f'<div class="ms-stat" title="{html.escape(h, quote=True)}"><div class="ms-stat-l">{l} '
            f'<span class="ms-q">?</span></div><div class="ms-stat-v">{v}</div></div>'
            for l, v, h in stats) + '</div>', unsafe_allow_html=True)
        if stability is not None:
            tip = html.escape(GLOSSARY["Robustheit"], quote=True)
            st.markdown(f'<div class="ms-robust" title="{tip}">Robust <div class="ms-bar"><span style="width:'
                        f'{stability * 100:.0f}%"></span></div><b>{stability * 100:.0f} %</b></div>',
                        unsafe_allow_html=True)
        if badges:
            st.markdown("".join(f'<span class="ms-badge">{esc(b)}</span>' for b in badges[:2]), unsafe_allow_html=True)
        st.button("Steckbrief", key=f"{key_prefix}_p_{r['player_id']}", width="stretch",
                  on_click=open_profile, args=(r["player_id"],))
        saved = r["player_id"] in st.session_state["shortlist"]
        st.button("Gespeichert ✓" if saved else "Auf Shortlist", key=f"{key_prefix}_{r['player_id']}",
                  width="stretch", type="tertiary", on_click=toggle_shortlist, args=(r["player_id"],))


# ---------------------------------------------------------
# Umschalter Hell/Dunkel. Nutzt den eingebauten Theme-Wechsel von Streamlit (kein Neuladen, die
# Suche bleibt erhalten); gelingt das nicht, wird die Auswahl gespeichert und neu geladen.
# ---------------------------------------------------------
theme_toggle = st.components.v2.component(
    "ms_theme_toggle",
    html='<button type="button" class="ms-theme"></button>',
    css="""
.ms-theme {position: fixed; top: .7rem; right: 3.6rem; z-index: 999991; cursor: pointer; font: 600 .8rem Inter, sans-serif;
  padding: .42rem .85rem; border-radius: 999px; border: 1px solid var(--st-border-color);
  background: var(--st-secondary-background-color); color: var(--st-text-color);}
.ms-theme:hover, .ms-theme:focus-visible {border-color: var(--st-primary-color); outline: none;}
""",
    js="""
export default function ({ parentElement, data, setTriggerValue }) {
  const btn = parentElement.querySelector(".ms-theme");
  const target = data.dark ? "Light" : "Dark";
  btn.textContent = data.dark ? "☀ Hell" : "☾ Dunkel";
  btn.setAttribute("aria-label", data.dark ? "Zum hellen Design wechseln" : "Zum dunklen Design wechseln");
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  btn.onclick = async () => {
    const hide = document.createElement("style");
    hide.textContent = '[data-testid="stMainMenuPopover"]{opacity:0 !important}';
    document.head.appendChild(hide);
    let done = false;
    try {
      const menu = document.querySelector('[data-testid="stMainMenuButton"], [data-testid="stMainMenu"] button');
      if (menu) {
        menu.click();
        for (let i = 0; i < 20 && !done; i++) {
          await wait(25);
          const group = document.querySelector('[data-testid="stThemeSwitcher"]');
          const items = group ? [...group.children] : [];
          const el = items.find((x) => (x.textContent + (x.getAttribute("aria-label") || "")).includes(target));
          if (el) {
            (el.matches("button,[role],label") ? el : el.querySelector("button,[role],input,label") || el).click();
            done = true;
          }
        }
        await wait(60);
        if (document.querySelector('[data-testid="stMainMenuList"]')) menu.click();
        // Neuaufbau anstoßen, damit Diagramme und Karten die Farben des Modus übernehmen
        if (done) setTriggerValue("switched", target);
      }
    } finally {
      setTimeout(() => hide.remove(), 400);
    }
    if (!done) {
      window.localStorage.setItem("stActiveTheme-" + window.location.pathname + "-v2", JSON.stringify(target));
      window.location.reload();
    }
  };
}
""")
theme_toggle(data={"dark": DARK}, key="theme_toggle", height=1, on_switched_change=lambda: None)

tab_search, tab_profile, tab_chat, tab_short, tab_method = st.tabs(
    [TAB_SEARCH, TAB_PROFILE, TAB_CHAT, TAB_SHORT, TAB_METHOD], key="nav", on_change="rerun")

# ---------------------------------------------------------
# Tab: Suche
# ---------------------------------------------------------
EXAMPLES = [
    ("Spielstarker Innenverteidiger", "Schalke 04, guter Spielaufbau",
     "Schlage mir einen spielstarken Innenverteidiger mit gutem Spielaufbau für Schalke 04 vor"),
    ("Junges Offensivtalent", "Borussia Dortmund, viel Entwicklungspotenzial",
     "Finde ein junges Offensivtalent mit hohem Entwicklungspotenzial für Borussia Dortmund"),
    ("Malocher auf der Sechs", "VfL Bochum, unter 5 Mio. €",
     "Ich suche einen laufstarken, zweikampfstarken Sechser unter 5 Mio. Euro für den VfL Bochum"),
    ("Wie Kimmich, nur günstiger", "Referenzspieler, unter 15 Mio. €",
     "Gib mir einen Spieler wie Joshua Kimmich, aber günstiger als 15 Mio."),
]

with tab_search:
    with st.form("search_form", border=False):
        c1, c2 = st.container(key="ms_search").columns([5, 1], vertical_alignment="bottom")
        c1.text_input("Welchen Spieler suchst du?", key="search_text",
                      placeholder="z. B. laufstarker, zweikampfstarker Sechser unter 5 Mio. € für den VfL Bochum")
        submitted = c2.form_submit_button("Analysieren", type="primary", width="stretch")
    user_prompt = st.session_state["search_text"].strip()
    auto, st.session_state["auto_run"] = st.session_state["auto_run"], False

    if submitted and not user_prompt:
        start_search(core.ScoutQuery(), "")
    elif submitted and len(user_prompt.split()) < 3:
        st.warning("Die Anfrage ist sehr kurz. Bitte Position, Anforderung oder Verein angeben.")
    elif submitted or auto:
        res, api_error = None, None
        with st.status("Anfrage wird analysiert ...", expanded=False) as status:
            st.write("Gemini übersetzt die Anfrage in Suchparameter ...")
            try:
                res = cached_extract(user_prompt, tuple(MODELS))
            except Exception as err:
                api_error = str(err)
            st.write("Schema-Prüfung ...")
            if res and res["valid"]:
                status.update(label=f"Suchparameter erkannt ({model_label(res['model'])}, {num(res['latency_s'])} s)",
                              state="complete")
            else:
                status.update(label="Keine verwertbare KI-Antwort", state="error")
        st.session_state["query_log"].append({
            "zeit": datetime.now().isoformat(timespec="seconds"), "anfrage": user_prompt,
            "modell": res and res["model"], "schema_valide": bool(res and res["valid"]),
            "latenz_s": res and res["latency_s"], "json": res and res["raw"],
            "fehler": res["error"] if res else api_error})
        if res and res["valid"]:
            q = core.ScoutQuery.model_validate(res["query"])
            start_search(q, user_prompt)
            st.session_state["extraction"] = res
        else:
            st.session_state.pop("query", None)
            st.error(core.friendly_error(api_error) if api_error else
                     f"Die KI-Antwort hat die Schema-Prüfung nicht bestanden und wurde verworfen. {res['error'] or ''}")

    filter_bar()

    if "query" not in st.session_state:
        st.caption("Filter gelten zusätzlich zur Anfrage. Ohne Text sucht „Analysieren“ nur mit den Filtern, ganz ohne KI.")
        st.markdown('<div class="ms-section"><h3>Direkt ausprobieren</h3></div>', unsafe_allow_html=True)
        for i, (col, (title, sub, text)) in enumerate(zip(st.container(key="ms_cards_ex").columns(4), EXAMPLES)):
            col.button(f"**{title}**  \n{sub}", key=f"ex_{i}", width="stretch", on_click=run_example, args=(text,))
        st.markdown('<div class="ms-section"><h3>Im Datensatz entdecken</h3><span>Klick öffnet den Steckbrief</span></div>',
                    unsafe_allow_html=True)
        lists = discovery(df)
        for col, (key, title, sub, right) in zip(st.container(key="ms_cards_disc").columns(3), [
                ("malocher", "Größte Malocher", "Bundesliga und 2. Bundesliga, Malocher-Index",
                 lambda r: f"{r['malocher_index']:.0f}"),
                ("talente", "Talente bis 19 Jahre", "Weltweit, höchstens 30 Mio. €, Potenzial",
                 lambda r: f"POT {int(r['potential'])}"),
                ("gems", "Hidden Gems", "Deutschland, höchstens 5 Mio. €, ab +5 Entwicklung",
                 lambda r: f"{int(r['overall'])} → {int(r['potential'])}")]):
            with col.container(border=True, key=f"card_disc_{key}"):
                st.markdown(f"**{title}**")
                st.caption(sub)
                with st.container(key=f"ms_list_{key}"):
                    for _, r in lists[key].iterrows():
                        player_row(r, key, right(r))
        st.markdown('<div class="ms-section"><h3>So funktioniert es</h3></div>'
                    '<div class="ms-steps">'
                    '<div class="ms-step"><i>1</i><div><b>Beschreiben</b>Anfrage in eigenen Worten eingeben. '
                    'Gemini erkennt Position, Budget, Alter und Spielstil.</div></div>'
                    '<div class="ms-step"><i>2</i><div><b>Nachjustieren</b>Die erkannten Werte stehen in der '
                    'Filterleiste und lassen sich jederzeit ändern.</div></div>'
                    '<div class="ms-step"><i>3</i><div><b>Entscheiden</b>Top 5 vergleichen, Begründung prüfen, '
                    'Bericht erzeugen und auf die Shortlist setzen.</div></div></div>', unsafe_allow_html=True)
    else:
        ext = st.session_state["extraction"]
        user_prompt = st.session_state["user_prompt"]
        query = filtered_query(st.session_state["query"])
        scope = "league" if st.session_state["f_scope"] == "Position + Liga" else "position"
        club = query.club_name or "Verein"
        out = run_ranking(query, user_prompt)
        results, meta = out["results"], out["meta"]

        src = st.session_state["f_src"]
        chips = [f"{len(results)} Kandidaten"]
        if query.club_name:
            chips.append(f"Verein: {query.club_name}")
        if meta["reference"]:
            chips.append(f"Ähnlich wie: {meta['reference']}")
        chips.append("Fokus: " + ", ".join(meta["labels"]))
        for kind, lab in (("ki", "Aus der Anfrage"), ("verein", "Annahme für den Verein"), ("du", "Von dir geändert")):
            names = [FILTER_NAMES[k] for k in FILTER_OFF if src.get(k) == kind and (kind == "du" or filter_active(k))]
            if names:
                chips.append(f"{lab}: {', '.join(names)}")
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        c1.markdown("".join(f'<span class="ms-badge">{esc(c)}</span>' for c in chips), unsafe_allow_html=True)
        c2.button("Neue Suche", icon=":material/add:", key="new_search", width="stretch", on_click=new_search)
        if ext.get("model"):
            with st.expander("Technische Details: validiertes JSON"):
                st.json({k: v for k, v in ext["query"].items() if v not in (None, [])})
                st.caption(f"Schema-Prüfung bestanden · Modell {ext['model']} · {ext['latency_s']} s · "
                           f"Taktik-Quelle: {meta['focus_source']} · {meta['n_candidates']} Kandidaten nach Filter")

        if results.empty:
            show_relaxations(query, user_prompt)
        else:
            top = results.head(5).copy()
            stab = core.rank_stability(results, meta) if len(results) > 5 else {"per_player": {}, "top1": float("nan")}
            st.session_state["top_matches"] = top
            best = top.iloc[0]
            soll_label = f"Referenz: {meta['reference']}" if meta["reference"] else "SOLL-Profil"

            st.subheader("Top-Empfehlung")
            c1, c2 = st.columns([3, 2], gap="large")
            with c1:
                bclub = best["club_name"] if isinstance(best["club_name"], str) else "vereinslos"
                st.markdown(f"#### {best['long_name']}")
                st.caption(f"{best['player_positions']} · {int(best['age'])} Jahre · {bclub} · "
                           f"{best['league_name']} · {fmt_value(best['value_eur'])}", help=POS_HELP)
                m = st.container(key="ms_metrics").columns(4)
                m[0].metric("Ähnlichkeit", f"{best['similarity_%']:.1f} %".replace(".", ","), help=GLOSSARY["Profil-Ähnlichkeit"])
                m[1].metric("Tactical Fit", f"{best['tactical_fit']:.1f}".replace(".", ","), help=GLOSSARY["Tactical Fit"])
                m[2].metric("Malocher", f"{best['malocher_index']:.1f}".replace(".", ","), help=GLOSSARY["Malocher-Index"])
                m[3].metric("OVR / POT", f"{int(best['overall'])} / {int(best['potential'])}",
                            help=GLOSSARY["OVR"] + " " + GLOSSARY["POT"])
                st.markdown("**Begründung** (regelbasiert aus den Daten)")
                for reason in core.explain(best, meta):
                    st.markdown("- " + re.sub(r"(\d)\.(\d)", r"\1,\2", reason))
                badges = core.player_badges(best, df, scope)
                if badges:
                    st.markdown("".join(f'<span class="ms-badge">{b}</span>' for b in badges),
                                unsafe_allow_html=True, help=GLOSSARY["Perzentil"])
                with st.container(horizontal=True):
                    st.button("Steckbrief öffnen", icon=":material/person:", key="best_profile",
                              on_click=open_profile, args=(best["player_id"],))
                    st.button("Im Chat besprechen", icon=":material/forum:", key="best_chat",
                              on_click=ask_chat, args=(f"Was spricht für und gegen {best['long_name']}"
                                                       + (f" bei {club}?" if query.club_name else "?"),))
            with c2:
                if not best["is_gk"]:
                    show_radar(top.head(1), meta["soll_vector"], soll_label, width=340)
                contrib = core.score_contributions(results, meta, [best["player_id"]]).iloc[0]
                items = tuple((k, round(float(v), 2)) for k, v in contrib.items() if k != "Toleranz-Abschlag" or v)
                st.markdown("**Woraus sich der Score zusammensetzt**", help=GLOSSARY["Score-Zerlegung"])
                st.image(contrib_png(items, DARK), width=420)
                if len(results) > 5:
                    t1_share = stab["top1"] * 100
                    verdict = ("stabil" if t1_share >= 80 else "mäßig stabil" if t1_share >= 50
                               else "abhängig von der Gewichtung")
                    st.caption(f"Platz 1 bleibt in {t1_share:.0f} % der Gewichtsvarianten bestehen ({verdict}). "
                               "Die Top 5 sind als Shortlist gedacht, nicht als feste Rangfolge.",
                               help=GLOSSARY["Robustheit"])

            st.subheader("Top 5 Kandidaten")
            cols = st.container(key="ms_cards").columns(5)
            for i, (_, r) in enumerate(top.iterrows()):
                with cols[i]:
                    player_card(r, i + 1, "top", core.player_badges(r, df, scope),
                                stab["per_player"].get(r["player_id"]))

            t1, t2, t3 = st.tabs(["Vergleich", "Hidden Gems", "Tabelle & Export"])
            cc = st.column_config
            with t1:
                if best["is_gk"]:
                    st.caption("Für Torhüter gibt es keinen Radar-Vergleich der Feldspieler-Attribute.")
                else:
                    sel = st.multiselect("Spieler (max. 5)", top["long_name"].tolist(),
                                         default=top["long_name"].tolist()[:3], max_selections=5)
                    if len(sel) >= 2:
                        chosen = top[top["long_name"].isin(sel)]
                        v1, v2 = st.columns([2, 3], gap="large", vertical_alignment="center")
                        with v1:
                            show_radar(chosen, meta["soll_vector"], soll_label, width=420)
                        cmp = chosen.set_index("short_name")[["age", *core.SKILL_COLUMNS, "malocher_index"]]
                        cmp = cmp.rename(columns={"age": "Alter", **core.SKILL_MAP, "malocher_index": "Malocher-Index"})
                        v2.dataframe(cmp.T.rename_axis("Merkmal"), width="stretch")
            with t2:
                gems = results[results["potential_growth"] >= 5].sort_values(
                    ["roi_score", "similarity_%"], ascending=False).head(5)
                st.caption("Kandidaten mit dem höchsten ROI und mindestens +5 Entwicklungspotenzial.")
                if gems.empty:
                    st.caption("Keine Hidden Gems unter den aktuellen Filtern.")
                else:
                    g = gems[["long_name", "age", "club_name", "overall", "potential", "value_eur",
                              "similarity_%", "roi_score"]].copy()
                    g["value_eur"] = g["value_eur"] / 1e6
                    st.dataframe(g, hide_index=True, width="stretch", column_config={
                        "long_name": cc.TextColumn("Spieler"), "age": cc.NumberColumn("Alter"),
                        "club_name": cc.TextColumn("Verein"),
                        "overall": cc.NumberColumn("OVR", help=GLOSSARY["OVR"]),
                        "potential": cc.NumberColumn("POT", help=GLOSSARY["POT"]),
                        "value_eur": cc.NumberColumn("Wert (Mio. €)", format="%.2f"),
                        "similarity_%": cc.NumberColumn("Ähnlichkeit %", help=GLOSSARY["Profil-Ähnlichkeit"]),
                        "roi_score": cc.NumberColumn("ROI", help=GLOSSARY["ROI"])})
            with t3:
                table = results.head(25)[["long_name", "age", "player_positions", "club_name", "league_name",
                                          "overall", "potential", "value_eur", "similarity_%", "tactical_fit",
                                          "malocher_index", "roi_score", "scouting_score", "near_miss"]].copy()
                table["value_eur"] = table["value_eur"] / 1e6
                st.dataframe(table, hide_index=True, width="stretch", column_config={
                    "long_name": cc.TextColumn("Spieler"), "age": cc.NumberColumn("Alter"),
                    "player_positions": cc.TextColumn("Position", help=POS_HELP),
                    "club_name": cc.TextColumn("Verein"), "league_name": cc.TextColumn("Liga"),
                    "overall": cc.NumberColumn("OVR", help=GLOSSARY["OVR"]),
                    "potential": cc.NumberColumn("POT", help=GLOSSARY["POT"]),
                    "value_eur": cc.NumberColumn("Wert (Mio. €)", format="%.2f"),
                    "similarity_%": cc.NumberColumn("Ähnlichkeit %", help=GLOSSARY["Profil-Ähnlichkeit"]),
                    "tactical_fit": cc.NumberColumn("Tactical Fit", help=GLOSSARY["Tactical Fit"]),
                    "malocher_index": cc.NumberColumn("Malocher", help=GLOSSARY["Malocher-Index"]),
                    "roi_score": cc.NumberColumn("ROI", help=GLOSSARY["ROI"]),
                    "scouting_score": cc.NumberColumn("Score", help=GLOSSARY["Scouting Score"]),
                    "near_miss": cc.CheckboxColumn("Toleranz", help=GLOSSARY["Toleranz-Treffer"])})
                st.download_button("Top 25 als CSV", table.to_csv(index=False).encode("utf-8"),
                                   "malocher_top25.csv", "text/csv")

            st.subheader(f"KI-Scouting-Bericht für {club}")
            st.caption("Von Gemini formuliert, ausschließlich auf Basis der Daten. Vor Weitergabe prüfen.")
            ctx_cols = ["long_name", "age", "player_positions", "club_name", "overall", "potential", "value_eur",
                        "similarity_%", "tactical_fit", "malocher_index", "roi_score", *core.SKILL_COLUMNS]
            rep_key = (user_prompt, tuple(top["player_id"]))
            rep = st.session_state["report"]
            if rep and rep["key"] == rep_key:
                st.markdown(rep["text"])
            elif st.button("Bericht erzeugen", type="primary"):
                club_ctx = (core.club_context(df, query.club_name, list(query.positions))
                            if query.club_name in set(df["club_name"].dropna()) else "")
                report_prompt = f"""Du bist Chef-Scout bei {club}. Anfrage: "{user_prompt or 'Suche über Filter'}"
Taktischer Fokus: {', '.join(meta['labels'])}
{club_ctx}

Daten der Top-Kandidaten (EA SPORTS FC 26 Ratings, Marktwert in Euro):
{top[ctx_cols].to_string(index=False)}

Schreibe einen kurzen, sachlichen Scouting-Bericht:
1. Kurzfazit  2. Passung des Top-Kandidaten  3. Vergleich mit den anderen
4. Potenzial und Preis-Leistung  5. Risiken / offene Punkte  6. Nächste Schritte
Verwende ausschließlich die Zahlen aus den Daten. Keine Angaben zu Verletzungen, Gehalt, Ablöse,
Spielpraxis oder Charakter, die nicht in den Daten stehen. Nenne Zahlen exakt wie in den Daten."""
                info = {}
                with st.container(border=True):
                    text = st.write_stream(core.stream_text(client, report_prompt, MODELS, thinking="medium", info=info))
                if not info.get("error"):
                    st.session_state["report"] = {"key": rep_key, "text": text, "model": info.get("model")}
                rep = st.session_state["report"]
            if rep and rep["key"] == rep_key:
                n_checked, issues = core.check_report(rep["text"], top[ctx_cols])
                facts = fact_lines(n_checked, issues)
                if issues:
                    with st.container(border=True):
                        st.warning(facts[0], icon=":material/fact_check:")
                        for i in issues:
                            st.markdown(f"- **{i['spieler']}**: {GLOSSARY_COL.get(i['kennzahl'], i['kennzahl'])} "
                                        f"{i['wert_spieler']:g}; {'höchster' if i['richtung'] == 'max' else 'niedrigster'} Wert ist "
                                        f"{i['wert_richtig']:g} bei {i['richtig']}.  \n  _Aussage:_ „{i['aussage']}“")
                else:
                    st.success(facts[0], icon=":material/fact_check:")
                st.caption(f"Erstellt mit {model_label(rep.get('model'))}. Der Faktencheck gleicht Rangaussagen wie „höchste Pace“ oder „günstigste Option“ "
                           "automatisch mit der Datentabelle ab. Wertende Aussagen prüft er nicht.")
                try:
                    safe_club = re.sub(r"\W+", "_", club)
                    st.download_button("Bericht als PDF", create_pdf_report(club, user_prompt, rep["text"], top, facts),
                                       f"Scouting_Bericht_{safe_club}.pdf", "application/pdf")
                except Exception as err:
                    st.warning(f"PDF-Erstellung fehlgeschlagen: {err}")

# ---------------------------------------------------------
# Tab: Steckbrief
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def position_mean(pos, _df):
    return _df.loc[_df["main_pos"] == pos, [f"{s}_scaled" for s in core.SKILL_COLUMNS]].mean().to_numpy()


DETAILS = {
    "Technik": {"attacking_short_passing": "Kurzpass", "skill_long_passing": "Langer Pass", "skill_ball_control": "Ballkontrolle",
                "skill_dribbling": "Dribbling", "attacking_crossing": "Flanken"},
    "Abschluss": {"attacking_finishing": "Abschluss", "power_shot_power": "Schusskraft", "power_long_shots": "Fernschüsse",
                  "attacking_heading_accuracy": "Kopfball", "mentality_penalties": "Elfmeter"},
    "Athletik": {"movement_acceleration": "Antritt", "movement_sprint_speed": "Sprint", "power_stamina": "Ausdauer",
                 "power_strength": "Stärke", "power_jumping": "Sprungkraft"},
    "Defensive und Kopf": {"defending_standing_tackle": "Tackling", "mentality_interceptions": "Antizipation",
                           "mentality_aggression": "Aggressivität", "mentality_vision": "Übersicht",
                           "mentality_composure": "Nervenstärke"},
}


def pct_bars(rows):
    """Balken 0 bis 100 mit direkter Beschriftung (Wert und Perzentil)."""
    return '<div class="ms-pct">' + "".join(
        f'<div>{esc(lab)}</div><div class="ms-bar" title="{esc(tip)}"><span style="width:{w:.0f}%"></span></div>'
        f'<small>{esc(txt)}</small>' for lab, w, txt, tip in rows) + "</div>"


with tab_profile:
    tm = st.session_state.get("top_matches")
    c1, c2 = st.columns([1, 1], gap="medium", vertical_alignment="bottom")
    term = c1.text_input("Spieler suchen", placeholder="Name eingeben, z. B. Kimmich", key="lookup_term").strip()
    pid = None
    if len(term) >= 3:
        hits = df[plain_names.str.contains(re.escape(core._plain(term)), na=False)]
        hits = hits.sort_values("overall", ascending=False).head(30)
        if hits.empty:
            c2.caption("Kein Spieler gefunden. Bitte Schreibweise prüfen.")
        else:
            labels = {r.player_id: f"{r.long_name} ({r.club_name if isinstance(r.club_name, str) else 'vereinslos'}, OVR {r.overall})"
                      for r in hits.itertuples()}
            pid = c2.selectbox(f"Treffer ({len(hits)})", list(labels), format_func=labels.get)
            st.session_state["profile_pid"] = pid
    elif term:
        c2.caption("Mindestens drei Buchstaben eingeben.")
    if pid is None:
        pid = st.session_state["profile_pid"]
    if pid is None:
        pid = tm.iloc[0]["player_id"] if tm is not None else discovery(df)["malocher"].iloc[0]["player_id"]

    if tm is not None:
        quick, quick_label = tm, "Aus deiner Suche"
    else:
        quick, quick_label = discovery(df)["malocher"], "Vorschläge"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(quick_label, width="content")
        for _, r in quick.iterrows():
            st.button(r["short_name"], key=f"qp_{r['player_id']}", on_click=open_profile, args=(r["player_id"],),
                      type="primary" if r["player_id"] == pid else "secondary")

    p = df[df["player_id"] == pid].iloc[0]
    contract = p["club_contract_valid_until_year"]
    facts = [("Marktwert", fmt_value(p["value_eur"]) if p["has_value"] else "–"), ("Alter", f"{int(p['age'])} Jahre"),
             ("Größe", f"{num(p['height_cm'] / 100)} m"),
             ("Starker Fuß", "Links" if p["preferred_foot"] == "Left" else "Rechts"),
             ("Vertrag bis", "–" if pd.isna(contract) else f"{int(contract)}")]
    st.markdown(
        f'<div class="ms-profile"><div class="ms-avatar">{esc(initials(p["short_name"]))}</div>'
        f'<div class="ms-profile-main"><div class="ms-profile-name">{esc(p["long_name"])}</div>'
        f'<div class="ms-profile-sub">{esc(", ".join(POSITIONS.get(x, x) for x in p["pos_list"]))}<br>{esc(club_of(p))} · '
        f'{esc(p["league_name"] if isinstance(p["league_name"], str) else "ohne Liga")} · {esc(p["nationality_name"])}</div></div>'
        '<div class="ms-facts">' + "".join(f"<div><span>{k}</span>{esc(v)}</div>" for k, v in facts) + "</div></div>",
        unsafe_allow_html=True)
    with st.container(horizontal=True):
        st.button("Gespeichert ✓" if pid in st.session_state["shortlist"] else "Auf Shortlist",
                  icon=":material/bookmark:", key="lk_sl", type="primary", on_click=toggle_shortlist, args=(pid,))
        st.button("Ähnliche suchen", icon=":material/search:", key="lk_sim", on_click=search_similar, args=(pid,))
        st.button("Im Chat besprechen", icon=":material/forum:", key="lk_chat", on_click=ask_chat,
                  args=(f"Welche Stärken und Schwächen hat {p['long_name']}?",))

    m = st.container(key="ms_metrics_p").columns(4)
    m[0].metric("Gesamtstärke", f"{int(p['overall'])}", help=GLOSSARY["OVR"])
    m[1].metric("Potenzial", f"{int(p['potential'])}", f"+{int(p['potential_growth'])}" if p["potential_growth"] > 0 else None,
                help=GLOSSARY["POT"])
    m[2].metric("Malocher-Index", "–" if pd.isna(p["malocher_index"]) else num(p["malocher_index"]),
                help=GLOSSARY["Malocher-Index"])
    m[3].metric("ROI", "–" if pd.isna(p["roi_score"]) else num(p["roi_score"]), help=GLOSSARY["ROI"])

    c1, c2 = st.columns([1, 1], gap="medium")
    with c1.container(border=True, key="card_pct"):
        st.markdown(f"**Stärken im Positionsvergleich**", help=GLOSSARY["Perzentil"])
        st.caption(f"Anteil der Spieler mit Hauptposition {POSITIONS.get(p['main_pos'], p['main_pos'])}, die niedrigere Werte haben")
        prof = core.percentile_profile(p, df)
        st.markdown(pct_bars([(r.label, r.pct, f"{num(r.value)} · {int(r.pct)} %",
                               f"{r.label}: Wert {num(r.value)}, besser als {int(r.pct)} % auf der Position")
                              for r in prof.itertuples()]), unsafe_allow_html=True)
        badges = core.player_badges(p, df, "league" if st.session_state["f_scope"] == "Position + Liga" else "position")
        if badges and not p["is_gk"]:
            st.markdown("<br>" + "".join(f'<span class="ms-badge">{esc(b)}</span>' for b in badges),
                        unsafe_allow_html=True)
    with c2.container(border=True, key="card_radar"):
        if p["is_gk"]:
            st.markdown("**Torwartprofil**")
            st.caption("Der Radar-Chart vergleicht Feldspieler-Attribute und entfällt bei Torhütern.")
        else:
            st.markdown("**Spielerprofil**")
            with st.container(key="ms_radar"):
                show_radar(df[df["player_id"] == pid], position_mean(p["main_pos"], df), f"Ø {p['main_pos']}", width=350)

    ev = load_events()
    if pid in ev.index:
        e = ev.loc[pid]
        st.markdown('<div class="ms-section"><h3>Reale Event-Daten je 90 Minuten</h3><span>StatsBomb</span></div>',
                    unsafe_allow_html=True)
        em = st.container(key="ms_metrics_e").columns(4)
        for col_, (k, lab) in zip(em, [("pressures_p90", "Pressings"), ("duels_p90", "Tacklings"),
                                       ("recoveries_p90", "Ballgewinne"), ("interceptions_p90", "Abgefangen")]):
            pct = (ev[k] < e[k]).mean() * 100
            col_.metric(lab, f"{e[k]:.1f}".replace(".", ","),
                        help=f"{lab} je 90 Minuten, ballbesitzbereinigt. Höher als {pct:.0f} % der "
                             f"{len(ev)} abgeglichenen Feldspieler.")
        st.caption(f"{int(e['minutes'])} Einsatzminuten in UEFA Euro 2024, Copa América 2024 bzw. "
                   "der Bundesliga 2023/24 (nur Spiele von Bayer Leverkusen). Data provided by StatsBomb (Open Data).")

    st.markdown('<div class="ms-section"><h3>Ähnliche Spieler</h3><span>gleiche Position, ähnliches Fähigkeitsprofil</span></div>',
                unsafe_allow_html=True)
    cheaper = st.toggle("Nur günstigere Spieler", key="sim_cheaper", disabled=not p["has_value"])
    sim = core.similar_players(df, p, 4, max_value=p["value_eur"] - 1 if cheaper and p["has_value"] else None)
    if sim.empty:
        st.caption("Keine vergleichbaren Spieler gefunden.")
    for col, (_, r) in zip(st.container(key="ms_cards_sim").columns(4), sim.iterrows()):
        with col.container(border=True, key=f"card_sim_{r['player_id']}"):
            st.markdown(f'<div class="ms-mini"><div class="ms-avatar sm">{esc(initials(r["short_name"]))}</div><div>'
                        f'<div class="ms-card-name">{esc(r["short_name"])}</div>'
                        f'<div class="ms-card-sub" style="margin:0">{esc(club_of(r))}</div></div></div>'
                        f'<div class="ms-card-sub">{num(r["similarity_%"])} % ähnlich · OVR {int(r["overall"])} · '
                        f'{int(r["age"])} J.<br>{fmt_value(r["value_eur"])}</div>', unsafe_allow_html=True)
            st.button("Steckbrief", key=f"sim_{r['player_id']}", width="stretch", on_click=open_profile,
                      args=(r["player_id"],))
    if not p["is_gk"]:
        with st.expander("Alle Detailwerte"):
            for col, (group, cols_) in zip(st.container(key="ms_cards_det").columns(4), DETAILS.items()):
                col.markdown(f"**{group}**")
                col.markdown("  \n".join(f"{lab}: **{int(p[c])}**" for c, lab in cols_.items() if pd.notna(p[c])))

# ---------------------------------------------------------
# Tab: Scout-Chat (Text oder Sprache, mit Verlauf und Vereinskontext)
# ---------------------------------------------------------
def chat_suggestions():
    tm_ = st.session_state.get("top_matches")
    if tm_ is not None and len(tm_) >= 2:
        a, b = tm_.iloc[0]["long_name"], tm_.iloc[1]["long_name"]
        return [("Top 2 vergleichen", f"Vergleiche {a} mit {b}."),
                ("Risiken des Favoriten", f"Welche Schwächen hat {a}?"),
                ("Bestes Preis-Leistungs-Verhältnis", "Welcher Spieler aus den Suchergebnissen bietet das beste Preis-Leistungs-Verhältnis?"),
                ("Kader prüfen", "Wo ist der Kader von Schalke 04 auf der Sechs aufgestellt?")]
    return [("Passt er zum Verein?", "Passt Joshua Kimmich zu Schalke 04?"),
            ("Zwei Spieler vergleichen", "Vergleiche Granit Xhaka mit Leon Goretzka."),
            ("Stärken und Schwächen", "Welche Stärken und Schwächen hat Kenan Karaman?"),
            ("Kader einschätzen", "Wie ist der Kader des VfL Bochum aufgestellt?")]


def queue_question(text):
    st.session_state["pending_question"] = text


def reset_chat():
    st.session_state.update(chat_history=[], chat_players="", chat_ids=[], chat_clubs=[])


def answer(question, chat_box):
    with chat_box:
        st.chat_message("user", avatar=":material/person:").write(question)
    ql = core._plain(question)
    hits = df[plain_names.apply(lambda n: n in ql)]
    # Kurzform "Joshua Kimmich" statt des vollen Namens "Joshua Walter Kimmich"
    words = set(re.findall(r"[^\W\d_]{3,}", ql))
    parts = plain_names.str.split()
    if len(words) > 1:
        both = df[parts.apply(lambda t: len(t) > 1 and t[0] in words and t[-1] in words)]
        hits = pd.concat([hits, both]).drop_duplicates("player_id")
    if hits.empty:
        hits = df[parts.str[-1].isin({w for w in words if len(w) >= 4})]
    hits = hits.sort_values("overall", ascending=False).head(3)
    if not hits.empty:
        st.session_state["chat_ids"] = hits["player_id"].tolist()
        st.session_state["chat_players"] = hits[[
            "long_name", "age", "player_positions", "club_name", "league_name", "overall", "potential",
            "value_eur", "malocher_index", "roi_score", *core.SKILL_COLUMNS]].to_string(index=False)
    player_ctx = st.session_state["chat_players"] or "Kein Spieler aus der Datenbank erkannt."
    clubs = core.find_clubs(df, question)
    if clubs:
        st.session_state["chat_clubs"] = clubs
    positions = hits["pos_list"].iloc[0] if not hits.empty else None
    club_ctx = "\n\n".join(core.club_context(df, c, positions) for c in clubs) or "Kein Verein erkannt."
    tm_ = st.session_state.get("top_matches")
    top_ctx = tm_[["long_name", "age", "overall", "potential", "value_eur", "malocher_index",
                   "roi_score"]].to_string(index=False) if tm_ is not None else "Noch keine Suche durchgeführt."
    history = "\n".join(f"Manager: {a}\nScout: {b}" for a, b in st.session_state["chat_history"][-6:])
    chat_prompt = f"""Du bist der "Malocher Scout", ein datengestützter Scout. Antworte auf Deutsch,
sachlich und knapp (höchstens 8 Sätze), nur auf Basis der Daten unten.

Bisheriges Gespräch:
{history or "(neu)"}

Aktuelle Frage des Managers: "{question}"

Spieler aus der Datenbank (EA SPORTS FC 26 Ratings; bei Rückfragen wie "er" ist der zuletzt genannte gemeint):
{player_ctx}

Vereinsdaten aus der Datenbank:
{club_ctx}

Aktuelle Suchergebnisse:
{top_ctx}

Bei Fragen, ob ein Spieler zu einem Verein passt: vergleiche OVR, Alter, Marktwert und Position mit dem
Kader des Vereins (Ø-Werte und Spieler auf der Position) und begründe Passung oder Nicht-Passung mit
konkreten Zahlen. Wenn die Daten die Frage nicht beantworten, sage das. Erfinde keine Angaben zu
Verletzungen, Gehalt, Ablöse, Spielpraxis oder Charakter."""
    info = {}
    with chat_box:
        with st.chat_message("assistant", avatar=":material/sports_soccer:"):
            reply = st.write_stream(core.stream_text(client, chat_prompt, MODELS, info=info))
    if not info.get("error"):
        st.session_state["chat_history"].append((question, reply))


with tab_chat:
    left, right = st.columns([7, 3], gap="medium")
    pending = st.session_state.pop("pending_question", None)
    with left:
        with st.container(border=True, key="card_chat"):
            chat_box = st.container(height=440, border=False, autoscroll=True)
            with chat_box:
                if not st.session_state["chat_history"] and not pending:
                    st.markdown('<div class="ms-welcome"><div class="ms-avatar">MS</div><h4>Frag den Malocher Scout</h4>'
                                "<p>Fragen zu Spielern, Vereinen und deinen Suchergebnissen, getippt oder gesprochen. "
                                "Die Antworten beruhen nur auf dem Datensatz.</p></div>", unsafe_allow_html=True)
                    grid = st.container(key="ms_chat_start").columns(2)
                    for i, (title, text) in enumerate(chat_suggestions()):
                        grid[i % 2].button(f"**{title}**  \n{text}", key=f"ex_chat_{i}", width="stretch",
                                           on_click=queue_question, args=(text,))
                for q_, a_ in st.session_state["chat_history"]:
                    st.chat_message("user", avatar=":material/person:").write(q_)
                    st.chat_message("assistant", avatar=":material/sports_soccer:").write(a_)
            chat_val = st.chat_input("Frage an den Malocher Scout ...", accept_audio=True)
        question = pending or ""
        if chat_val:
            question = (chat_val.text or "").strip()
            if chat_val.audio is not None:
                with st.spinner("Sprachaufnahme wird transkribiert ..."):
                    spoken, err = core.transcribe(client, chat_val.audio.getvalue(),
                                                  chat_val.audio.type or "audio/wav", MODELS)
                if not spoken:
                    st.error(f"Transkription fehlgeschlagen. {core.friendly_error(err)}")
                question = (question + " " + spoken).strip()
        if question:
            answer(question, chat_box)
        if st.session_state["chat_history"]:
            with st.container(horizontal=True):
                for i, (title, text) in enumerate(chat_suggestions()[:3]):
                    st.button(title, key=f"fu_{i}", on_click=queue_question, args=(text,))
                st.button("Gespräch zurücksetzen", icon=":material/restart_alt:", type="tertiary", on_click=reset_chat)
    with right:
        with st.container(border=True, key="card_topic"):
            st.markdown("**Worüber wir sprechen**")
            ids = st.session_state["chat_ids"]
            for cid in ids:
                player_row(df[df["player_id"] == cid].iloc[0], "chat", f"OVR {int(df.loc[df['player_id'] == cid, 'overall'].iloc[0])}")
            for c in st.session_state["chat_clubs"]:
                squad = df[df["club_name"] == c]
                st.markdown(f"**{c}**")
                st.caption(f"{len(squad)} Spieler · Ø OVR {num(round(squad['overall'].mean(), 1))} · "
                           f"Ø Alter {num(round(squad['age'].mean(), 1))} · "
                           f"Ø Marktwert {num(round(squad['value_eur'].mean() / 1e6, 1))} Mio. €")
            if not ids and not st.session_state["chat_clubs"]:
                st.caption("Sobald du einen Spieler oder Verein nennst, erscheinen hier die verwendeten Daten.")
        with st.container(border=True, key="card_top"):
            st.markdown("**Aktuelle Suchergebnisse**")
            tm = st.session_state.get("top_matches")
            if tm is None:
                st.caption("Noch keine Suche. Nach einer Suche kennt der Chat deine Top 5.")
            else:
                for _, r in tm.iterrows():
                    player_row(r, "chat_top", f"Score {num(r['scouting_score'])}")
        st.caption(f"KI-Modell: {model_label(MODELS[0])}")

# ---------------------------------------------------------
# Tab: Shortlist
# ---------------------------------------------------------
with tab_short:
    short_ids = st.session_state["shortlist"]
    if not short_ids:
        st.markdown('<div class="ms-welcome"><div class="ms-avatar">0</div><h4>Deine Shortlist ist noch leer</h4>'
                    "<p>Speichere Spieler aus der Suche oder dem Steckbrief. Hier kannst du sie vergleichen und als "
                    "CSV oder PDF exportieren.</p></div>", unsafe_allow_html=True)
    else:
        short_df = df[df["player_id"].isin(short_ids)]
        st.subheader(f"Shortlist ({len(short_df)})")
        for _, r in short_df.iterrows():
            with st.container(border=True, key=f"card_sl_{r['player_id']}"):
                c1, c2, c3 = st.columns([6, 1.6, 1.4], vertical_alignment="center")
                c1.markdown(f'<div class="ms-mini" style="margin:0 0 1rem"><div class="ms-avatar sm">{esc(initials(r["short_name"]))}'
                            f'</div><div><div class="ms-card-name">{esc(r["long_name"])}</div>'
                            f'<div class="ms-card-sub" style="margin:0">{esc(r["player_positions"])} · {int(r["age"])} J. · '
                            f'{esc(club_of(r))} · OVR {int(r["overall"])} / POT {int(r["potential"])} · '
                            f'{fmt_value(r["value_eur"])}</div></div></div>', unsafe_allow_html=True)
                c2.button("Steckbrief", key=f"sl_p_{r['player_id']}", width="stretch", on_click=open_profile,
                          args=(r["player_id"],))
                c3.button("Entfernen", key=f"rm_{r['player_id']}", type="tertiary", width="stretch",
                          on_click=toggle_shortlist, args=(r["player_id"],))
        field = short_df[~short_df["is_gk"]].head(5)
        if len(field) >= 2:
            with st.container(border=True, key="card_slcmp"):
                st.markdown("**Vergleich**" + (" (erste 5 Feldspieler)" if len(short_df) > 5 else ""))
                show_radar(field, width=420)
        with st.container(horizontal=True):
            st.download_button("Als CSV", short_df.drop(columns=["pos_list"]).to_csv(index=False).encode("utf-8"),
                               "malocher_shortlist.csv", "text/csv", icon=":material/download:")
            try:
                st.download_button("Als PDF", create_shortlist_pdf(short_df), "malocher_shortlist.pdf",
                                   "application/pdf", icon=":material/picture_as_pdf:")
            except Exception as err:
                st.caption(f"PDF-Export Fehler: {err}")
    if st.session_state["query_log"]:
        st.download_button("Anfrage-Protokoll (CSV)",
                           pd.DataFrame(st.session_state["query_log"]).to_csv(index=False).encode("utf-8"),
                           "malocher_query_log.csv", "text/csv", icon=":material/history:", type="tertiary")

# ---------------------------------------------------------
# Tab: Methodik & Glossar
# ---------------------------------------------------------
with tab_method:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("""
#### So arbeitet das Tool
1. **Übersetzung:** Gemini wandelt die Anfrage in Suchparameter um (Position, Budget, Alter, Taktik, Referenzspieler). Die Werte erscheinen in der Filterleiste und lassen sich dort ändern.
2. **Prüfung:** Ein Pydantic-Schema validiert die KI-Antwort. Ungültige Antworten werden verworfen.
3. **Analyse:** Filter, Tactical Fit und Cosine Similarity zum SOLL-Profil werden deterministisch berechnet.
4. **Erklärung:** Begründungen, Score-Zerlegung, Perzentile und Radar-Chart machen die Empfehlung nachvollziehbar; ein Robustheitstest zeigt, wie stark das Ranking von den Gewichten abhängt.
5. **Bericht und Chat:** Gemini formuliert Texte ausschließlich aus den berechneten Daten.

#### Evaluation (Testset mit 36 Anfragen, Gemini 3.5 Flash-Lite)
- Extraktion: Micro-F1 **0,93** mit Schema vs. **0,78** ohne Schema
- Ranking: Top-5 im Mittel **85 %** Profil-Ähnlichkeit vs. **60 %** beim starren Filter
- KI-Berichte: **498 von 498** Zahlenangaben belegt, aber **4 von 56** Vergleichsaussagen falsch

#### Externe Validierung des Malocher-Index
Abgleich mit realen Event-Daten (StatsBomb Open Data: Euro 2024, Copa América 2024, Bundesliga 2023/24 (nur Spiele mit Bayer Leverkusen),
239 Feldspieler, Spearman-Rangkorrelation mit einem realen Arbeits-Score aus Pressings, Tacklings,
Balleroberungen und Interceptions je 90 Minuten).
- Ursprüngliche, theoretisch gesetzte Gewichte (v1): ρ = 0,20 (Kreuzvalidierung 0,19)
- An den Event-Daten kalibrierte Gewichte (v2, im Tool verwendet): Kreuzvalidierung ρ = 0,24
- Antizipation bildet reale Interceptions gut ab (ρ = 0,52), Aggressivität dagegen nicht das reale Pressing.
  Deshalb wurde Aggressivität von 20 % auf 10 % gesenkt, Ausdauer und Antizipation erhöht.

#### Robustheit des Rankings
Bei 400 zufälligen Varianten der Score-Gewichte bleiben über alle Testanfragen im Mittel 77 % der Top 5
erhalten, Platz 1 aber nur in 65 % der Varianten. Die Top 5 sind deshalb als Shortlist gedacht.

#### Faktencheck der KI-Berichte
Rangaussagen wie „höchste Pace“ werden automatisch mit den Daten abgeglichen. In der Evaluation waren alle
Zahlen korrekt, aber 4 von 56 Vergleichsaussagen falsch; der Faktencheck markiert solche Fälle.
""")
    with c2:
        st.markdown("#### Glossar")
        for k, v in GLOSSARY.items():
            st.markdown(f"**{k}:** {v}")
        st.markdown("**Positionen:** " + ", ".join(f"{k} = {v}" for k, v in POSITIONS.items()))
    st.caption("Quellen: EA SPORTS FC 26 Spielerdaten (Spiel-Ratings, keine realen Leistungsdaten); "
               "StatsBomb Open Data (github.com/statsbomb/open-data).")

    # KI-Anbindung: Modellwahl und Verbindungstest
    with st.expander("KI-Anbindung und Verbindungstest"):
        st.selectbox("Bevorzugtes Modell", core.FALLBACK_MODELS, format_func=model_label, key="ki_model",
                     index=core.FALLBACK_MODELS.index(MODELS[0]) if MODELS[0] in core.FALLBACK_MODELS else 0,
                     help="Gilt für diese Sitzung. Ist ein Modell ausgelastet, übernimmt automatisch das nächste.")
        st.caption("Reihenfolge bei Ausfällen: " + " → ".join(model_label(m) for m in MODELS))
        missing = [m for m in ALL_MODELS if m not in MODELS]
        if missing:
            st.caption("Für diesen Schlüssel nicht verfügbar: " + ", ".join(model_label(m) for m in missing))
        st.caption("Die Evaluationswerte oben wurden mit Gemini 3.5 Flash-Lite gemessen, nicht mit dem Standardmodell.")
        if st.button("Verbindung testen", icon=":material/network_check:",
                     help="Sendet eine kleine Testanfrage je Modell (zählt zum Tageskontingent)."):
            rows = []
            with st.spinner("Modelle werden getestet ..."):
                for m in MODELS:
                    res = core.extract_query(client, "Junger Sechser unter 5 Mio. Euro für den VfL Bochum", models=[m],
                                             timeout_s=12)
                    ok = (res["valid"] and res["query"].positions == ["CDM"]
                          and res["query"].max_value_eur == 5_000_000)
                    rows.append({"Modell": model_label(m), "Kennung": m,
                                 "Ergebnis": "Antwort korrekt" if ok else
                                 ("Antwort weicht ab" if res["valid"] else core.friendly_error(res["error"])),
                                 "Antwortzeit (s)": res["latency_s"]})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
