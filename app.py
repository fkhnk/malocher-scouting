"""
Malocher Scouting – Streamlit-App (v11)

Freitext-Scouting-Anfrage -> Gemini (strukturierte Ausgabe, Pydantic-validiert)
-> deterministische Analyse (Pandas/NumPy, Cosine Similarity) -> Dashboard.
Kernlogik: scout_core.py | Evaluation: evaluation/ | Validierung: validation/

Secrets (Streamlit -> Settings -> Secrets):
    GEMINI_API_KEY = "..."
    GEMINI_MODEL = "gemini-4-hydrogen"   # optional
"""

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

st.set_page_config(page_title="Malocher Scouting", layout="wide", page_icon=":material/sports_soccer:")

st.markdown("""
<style>
:root {
  --ms-royal: #0050A0; --ms-royal-dark: #003B7A; --ms-navy: #0A1F44; --ms-tint: #EAF1FB;
  --ms-ink: #0F1B33; --ms-muted: #5B6B82; --ms-line: #DCE4F0; --ms-card: #FFFFFF;
  --ms-shadow: 0 1px 2px rgba(15,27,51,.04), 0 4px 16px rgba(15,27,51,.06);
}
header[data-testid="stHeader"] {background: transparent;}
div[data-testid="stDecoration"] {display: none;}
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

/* Karten (st.container(border=True)) */
div[data-testid="stVerticalBlockBorderWrapper"] {background: var(--ms-card); border-color: var(--ms-line) !important;
  box-shadow: var(--ms-shadow); border-radius: 1rem !important; transition: box-shadow .15s ease, transform .15s ease;}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {box-shadow: 0 2px 4px rgba(15,27,51,.06), 0 10px 26px rgba(0,59,122,.12);}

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

/* Sidebar */
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {font-size: 1rem !important;
  text-transform: uppercase; letter-spacing: .08em; color: var(--ms-muted);}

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
  border: 1px solid #A8B6CA; border-radius: 50%; font-size: .58rem; color: var(--ms-muted); text-transform: none;}
.ms-stat-v {font-size: 1.2rem; font-weight: 700; color: var(--ms-navy); line-height: 1.25;}
.ms-robust {display: flex; align-items: center; gap: .45rem; font-size: .74rem; color: var(--ms-muted); margin-bottom: .6rem; cursor: help;}
.ms-bar {flex: 1; height: .38rem; background: var(--ms-tint); border-radius: 999px; overflow: hidden;}
.ms-bar > span {display: block; height: 100%; background: var(--ms-royal); border-radius: 999px;}
.ms-badge {display: inline-block; background: var(--ms-tint); color: var(--ms-royal-dark); border-radius: 999px;
  padding: .14rem .62rem; font-size: .75rem; font-weight: 500; margin: 0 .3rem .3rem 0;}
.ms-warn {background: #FFF4E5; color: #8A4B08;}
.ms-section {display: flex; align-items: baseline; gap: .6rem; margin: 1.4rem 0 .6rem;}
.ms-section h3 {margin: 0;}
.ms-section span {color: var(--ms-muted); font-size: .85rem;}

/* Umbruchfähige Reihen: Kennzahlen und Spielerkarten */
[class*="st-key-ms_metrics"] div[data-testid="stHorizontalBlock"] {display: grid !important;
  grid-template-columns: repeat(auto-fit, minmax(7.5rem, 1fr)); gap: .75rem;}
[class*="st-key-ms_metrics"] div[data-testid="stColumn"] {width: auto !important; min-width: 0 !important;}
.st-key-ms_search div[data-testid="stColumn"]:last-child {flex: 0 0 auto !important; width: auto !important; min-width: 8.5rem !important;}
.st-key-ms_search div[data-testid="stColumn"]:first-child {flex: 1 1 0 !important; min-width: 0 !important;}
.st-key-ms_cards div[data-testid="stHorizontalBlock"] {flex-wrap: wrap; row-gap: 1rem;}
.st-key-ms_cards div[data-testid="stColumn"] {flex: 1 1 12.5rem !important; min-width: 12.5rem !important;}
div[data-testid="stMetricLabel"] p {white-space: nowrap;}

@media (max-width: 900px) {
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
MODELS = core.models_for(st.secrets.get("GEMINI_MODEL", core.DEFAULT_MODEL))


@st.cache_resource
def get_client(key):
    return genai.Client(api_key=key)


client = get_client(GEMINI_API_KEY)

for key, default in {
    "selected_prompt": "", "last_processed": "", "shortlist": [], "chat_history": [],
    "chat_players": "", "query_log": [], "report": None,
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
    res = core.extract_query(client, prompt, use_schema=True, models=list(models))
    res["query"] = res["query"].model_dump() if res["query"] is not None else None
    return res


@st.cache_data(show_spinner=False)
def radar_png(profiles: tuple, soll: tuple | None, soll_label: str) -> bytes:
    labels = [core.SKILL_MAP[s] for s in core.SKILL_COLUMNS]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(4.2, 4.2), subplot_kw={"polar": True})
    colors = ["#0050A0", "#E8590C", "#7048E8", "#0891B2", "#C2255C"]
    if soll is not None:
        vals = [v * 100 for v in soll]
        ax.plot(angles, vals + vals[:1], color="#64748B", linestyle="--", linewidth=1.5, label=soll_label)
    for i, (name, values) in enumerate(profiles):
        vals = [v * 100 for v in values]
        ax.plot(angles, vals + vals[:1], color=colors[i % 5], linewidth=2, label=name)
        ax.fill(angles, vals + vals[:1], color=colors[i % 5], alpha=0.10)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9, color="#1E293B")
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75])
    ax.set_yticklabels(["25", "50", "75"], fontsize=7, color="#94A3B8")
    ax.grid(color="#E2E8F0")
    ax.spines["polar"].set_color("#CBD5E1")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def contrib_png(items: tuple) -> bytes:
    """Horizontale Balken: Beitrag je Kriterium in Score-Punkten (positiv navy, negativ orange)."""
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(4.6, 0.42 * len(items) + 0.5))
    y = np.arange(len(items))
    ax.barh(y, vals, 0.6, color=["#0050A0" if v >= 0 else "#E8590C" for v in vals])
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9, color="#1E293B")
    ax.invert_yaxis()
    ax.axvline(0, color="#64748B", linewidth=1)
    lim = max(1.0, max(abs(v) for v in vals)) * 1.35
    ax.set_xlim(-lim, lim)
    for yy, v in zip(y, vals):
        ax.text(v + (0.02 * lim if v >= 0 else -0.02 * lim), yy, f"{v:+.1f}".replace(".", ","), va="center",
                ha="left" if v >= 0 else "right", fontsize=9, color="#1E293B")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=8, colors="#64748B")
    ax.set_xlabel("Score-Punkte gegenüber dem Durchschnitt der Kandidaten", fontsize=8, color="#64748B")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return buf.getvalue()


def show_radar(players: pd.DataFrame, soll=None, soll_label="SOLL-Profil", width=380):
    profiles = tuple((r["short_name"], tuple(float(r[f"{s}_scaled"]) for s in core.SKILL_COLUMNS))
                     for _, r in players.iterrows())
    soll_t = tuple(float(v) for v in soll) if soll is not None else None
    st.image(radar_png(profiles, soll_t, soll_label), width=width)


def fmt_value(v):
    return f"{v / 1e6:.1f} Mio. €" if v >= 1e6 else f"{v / 1e3:.0f} Tsd. €"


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


def player_card(r, rank, key_prefix, badges=None, stability=None):
    with st.container(border=True):
        warn = '<span class="ms-badge ms-warn">Toleranz-Treffer</span>' if r.get("near_miss") else ""
        club = r["club_name"] if isinstance(r["club_name"], str) else "vereinslos"
        st.markdown(
            f'<div class="ms-card-name"><span class="ms-rank">{rank}</span>{r["short_name"]}</div>'
            f'<div class="ms-card-sub">{r["player_positions"]} · {int(r["age"])} J. · {club}<br>'
            f'{r["league_name"]} · {fmt_value(r["value_eur"])}</div>{warn}',
            unsafe_allow_html=True)
        stats = [("Ähnlichkeit", f"{r['similarity_%']:.0f} %", GLOSSARY["Profil-Ähnlichkeit"]),
                 ("OVR / POT", f"{int(r['overall'])} / {int(r['potential'])}", GLOSSARY["OVR"] + " " + GLOSSARY["POT"]),
                 ("Malocher", f"{r['malocher_index']:.0f}", GLOSSARY["Malocher-Index"]),
                 ("Score", f"{r['scouting_score']:.1f}", GLOSSARY["Scouting Score"])]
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
            st.markdown("".join(f'<span class="ms-badge">{b}</span>' for b in badges[:2]), unsafe_allow_html=True)
        saved = r["player_id"] in st.session_state["shortlist"]
        if st.button("Gespeichert ✓" if saved else "Auf Shortlist", key=f"{key_prefix}_{r['player_id']}",
                     width="stretch", type="secondary"):
            toggle_shortlist(r["player_id"])
            st.rerun()


# ---------------------------------------------------------
# Sidebar: Filter & Shortlist
# ---------------------------------------------------------
with st.sidebar:
    st.subheader("Filter")
    st.caption("Wirken zusätzlich zu den Werten aus der Anfrage.")
    leagues = st.multiselect("Ligen", league_list, placeholder="Alle Ligen",
                             help="Nur Spieler aus den gewählten Ligen. Leer = alle Ligen.")
    override_max_value = st.slider("Max. Marktwert (Mio. €)", 0.5, 100.0, 100.0, 0.5) * 1e6
    override_max_age = st.slider("Max. Alter", 16, 40, 40)
    override_min_potential = st.slider("Min. Potenzial (POT)", 40, 95, 40, help=GLOSSARY["POT"])
    malocher_mode = st.toggle("Nur Malocher-Index ≥ 70", help=GLOSSARY["Malocher-Index"])
    roi_mode = st.toggle("Nur ROI ≥ 1,5", help=GLOSSARY["ROI"])
    with st.expander("Erweitert"):
        tolerance_pct = st.slider("Toleranz an Grenzen (%)", 0, 20, 10,
                                  help="Spieler bis X % über Budget bzw. 1 Jahr über Höchstalter werden mit "
                                       "Abschlag gezeigt. 0 = harter Filter.")
        scope = "league" if st.radio("Perzentil-Vergleich", ["Position + Liga", "Position (alle Ligen)"],
                                     help=GLOSSARY["Perzentil"]) == "Position + Liga" else "position"

    st.divider()
    st.subheader(f"Shortlist ({len(st.session_state['shortlist'])})")
    if st.session_state["shortlist"]:
        for pid in list(st.session_state["shortlist"]):
            c1, c2 = st.columns([5, 1])
            c1.write(name_by_id.get(pid, pid))
            if c2.button("×", key=f"rm_{pid}", help="Entfernen"):
                toggle_shortlist(pid)
                st.rerun()
        short_df = df[df["player_id"].isin(st.session_state["shortlist"])]
        c1, c2 = st.columns(2)
        c1.download_button("CSV", short_df.to_csv(index=False).encode("utf-8"), "malocher_shortlist.csv",
                           "text/csv", width="stretch")
        try:
            c2.download_button("PDF", create_shortlist_pdf(short_df), "malocher_shortlist.pdf",
                               "application/pdf", width="stretch")
        except Exception as err:
            st.caption(f"PDF-Export Fehler: {err}")
    else:
        st.caption("Noch keine Spieler gespeichert.")
    if st.session_state["query_log"]:
        st.download_button("Anfrage-Protokoll (CSV)",
                           pd.DataFrame(st.session_state["query_log"]).to_csv(index=False).encode("utf-8"),
                           "malocher_query_log.csv", "text/csv", width="stretch")
    st.divider()
    st.caption(f"KI-Modell: {MODELS[0]} · Fallback: {', '.join(MODELS[1:])}")
    st.caption("Datenbasis: EA SPORTS FC 26 (Stand 21.09.2025, 18.405 Spieler). Spiel-Ratings, keine realen "
               "Leistungsdaten.")

tab_search, tab_profile, tab_chat, tab_method = st.tabs(["Suche", "Spieler-Steckbrief", "Scout-Chat", "Methodik & Glossar"])

# ---------------------------------------------------------
# Tab: Suche
# ---------------------------------------------------------
with tab_search:
    with st.form("search_form", border=False):
        c1, c2 = st.container(key="ms_search").columns([5, 1], vertical_alignment="bottom")
        user_prompt = c1.text_input(
            "Welchen Spieler suchst du?", value=st.session_state["selected_prompt"],
            placeholder="z. B. laufstarker, zweikampfstarker Sechser unter 5 Mio. € für den VfL Bochum")
        submitted = c2.form_submit_button("Analysieren", type="primary", width="stretch")
    examples = {
        "Schalke: spielstarker IV": "Schlage mir einen spielstarken Innenverteidiger mit gutem Spielaufbau für Schalke 04 vor",
        "BVB: Offensivtalent": "Finde ein junges Offensivtalent mit hohem Entwicklungspotenzial für Borussia Dortmund",
        "Bochum: Malocher-Sechser": "Ich suche einen laufstarken, zweikampfstarken Sechser unter 5 Mio. Euro für den VfL Bochum",
        "Wie Kimmich, günstiger": "Gib mir einen Spieler wie Joshua Kimmich, aber günstiger als 15 Mio.",
    }
    clicked = st.pills("Beispiele", list(examples), selection_mode="single", key="example_pill",
                       label_visibility="collapsed")
    if clicked and examples[clicked] != st.session_state["last_processed"] and not submitted:
        user_prompt = examples[clicked]
        st.session_state["selected_prompt"] = user_prompt

    run = bool(submitted or (user_prompt and user_prompt != st.session_state["last_processed"]))
    if run:
        if len(user_prompt.split()) < 3:
            st.warning("Die Anfrage ist sehr kurz. Bitte Position, Anforderung oder Verein angeben.")
        else:
            st.session_state["last_processed"] = user_prompt
            with st.status("Anfrage wird analysiert ...", expanded=False) as status:
                st.write("Gemini übersetzt die Anfrage in Suchparameter ...")
                res = cached_extract(user_prompt, tuple(MODELS))
                st.write("Schema-Prüfung ...")
                if res["valid"]:
                    status.update(label=f"Suchparameter erkannt ({res['model']}, {res['latency_s']} s)",
                                  state="complete")
                else:
                    status.update(label="KI-Antwort verworfen", state="error")
            st.session_state["query_log"].append({
                "zeit": datetime.now().isoformat(timespec="seconds"), "anfrage": user_prompt,
                "modell": res["model"], "schema_valide": res["valid"], "latenz_s": res["latency_s"],
                "json": res["raw"], "fehler": res["error"]})
            if res["valid"]:
                st.session_state["query"] = core.ScoutQuery.model_validate(res["query"])
                st.session_state["extraction"] = res
                st.session_state["user_prompt"] = user_prompt
                st.session_state["report"] = None
            else:
                st.session_state.pop("query", None)
                st.error("Die KI-Antwort hat die Schema-Prüfung nicht bestanden und wurde verworfen. "
                         f"{res['error'] or ''}")

    if "query" not in st.session_state:
        st.info("Beschreibe den gesuchten Spieler in eigenen Worten oder wähle ein Beispiel.")
    else:
        query: core.ScoutQuery = st.session_state["query"]
        ext = st.session_state["extraction"]
        user_prompt = st.session_state["user_prompt"]
        query, club_cat = core.apply_club_defaults(query)
        query = query.model_copy(update={
            "max_value_eur": min(query.max_value_eur or 10**12, override_max_value),
            "max_age": min(query.max_age or 99, override_max_age),
            "min_potential": max(query.min_potential or 0, override_min_potential)})
        club = query.club_name or "Verein"
        out = core.rank_players(df, query, user_prompt, tolerance=tolerance_pct / 100,
                                malocher_min=70 if malocher_mode else None, roi_min=1.5 if roi_mode else None,
                                leagues=leagues or None)
        results, meta = out["results"], out["meta"]

        chips = []
        q = ext["query"]
        if q.get("positions"):
            chips.append("Position: " + ", ".join(f"{p} ({POSITIONS[p]})" for p in q["positions"]))
        if q.get("max_value_eur"):
            chips.append(f"Budget ≤ {fmt_value(q['max_value_eur'])}")
        if q.get("max_age"):
            chips.append(f"Alter ≤ {q['max_age']}")
        if q.get("club_name"):
            chips.append(f"Verein: {q['club_name']}")
        if q.get("similar_to_player"):
            chips.append(f"Ähnlich wie: {q['similar_to_player']}")
        chips.append("Fokus: " + ", ".join(meta["labels"]))
        if leagues:
            chips.append(f"Ligen: {len(leagues)}")
        st.markdown("".join(f'<span class="ms-badge">{c}</span>' for c in chips), unsafe_allow_html=True)
        with st.expander("Technische Details: validiertes JSON"):
            st.json({k: v for k, v in q.items() if v not in (None, [])})
            st.caption(f"Schema-Prüfung bestanden · Modell {ext['model']} · {ext['latency_s']} s · "
                       f"Taktik-Quelle: {meta['focus_source']} · {meta['n_candidates']} Kandidaten nach Filter"
                       + (f" · Budgetannahme für Kategorie '{club_cat}'" if club_cat else ""))

        if results.empty:
            st.warning("Keine Spieler gefunden. Filter lockern oder Anfrage breiter formulieren.")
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
                m[0].metric("Ähnlichkeit", f"{best['similarity_%']:.1f} %", help=GLOSSARY["Profil-Ähnlichkeit"])
                m[1].metric("Tactical Fit", f"{best['tactical_fit']:.1f}", help=GLOSSARY["Tactical Fit"])
                m[2].metric("Malocher", f"{best['malocher_index']:.1f}", help=GLOSSARY["Malocher-Index"])
                m[3].metric("OVR / POT", f"{int(best['overall'])} / {int(best['potential'])}",
                            help=GLOSSARY["OVR"] + " " + GLOSSARY["POT"])
                st.markdown("**Begründung** (regelbasiert aus den Daten)")
                for reason in core.explain(best, meta):
                    st.markdown(f"- {reason}")
                badges = core.player_badges(best, df, scope)
                if badges:
                    st.markdown("".join(f'<span class="ms-badge">{b}</span>' for b in badges),
                                unsafe_allow_html=True, help=GLOSSARY["Perzentil"])
                contrib = core.score_contributions(results, meta, [best["player_id"]]).iloc[0]
                items = tuple((k, round(float(v), 2)) for k, v in contrib.items() if k != "Toleranz-Abschlag" or v)
                st.markdown("**Woraus sich der Score zusammensetzt**", help=GLOSSARY["Score-Zerlegung"])
                st.image(contrib_png(items), width=420)
                if len(results) > 5:
                    t1_share = stab["top1"] * 100
                    verdict = ("stabil" if t1_share >= 80 else "mäßig stabil" if t1_share >= 50
                               else "abhängig von der Gewichtung")
                    st.caption(f"Platz 1 bleibt in {t1_share:.0f} % der Gewichtsvarianten bestehen ({verdict}). "
                               "Die Top 5 sind als Shortlist gedacht, nicht als feste Rangfolge.",
                               help=GLOSSARY["Robustheit"])
            with c2:
                if not best["is_gk"]:
                    show_radar(top.head(1), meta["soll_vector"], soll_label, width=360)

            st.subheader("Top 5 Kandidaten")
            cols = st.container(key="ms_cards").columns(5)
            for i, (_, r) in enumerate(top.iterrows()):
                with cols[i]:
                    player_card(r, i + 1, "card", core.player_badges(r, df, scope),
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
                        show_radar(top[top["long_name"].isin(sel)], meta["soll_vector"], soll_label, width=420)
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
                report_prompt = f"""Du bist Chef-Scout bei {club}. Anfrage: "{user_prompt}"
Taktischer Fokus: {', '.join(meta['labels'])}
{club_ctx}

Daten der Top-Kandidaten (EA SPORTS FC 26 Ratings, Marktwert in Euro):
{top[ctx_cols].to_string(index=False)}

Schreibe einen kurzen, sachlichen Scouting-Bericht:
1. Kurzfazit  2. Passung des Top-Kandidaten  3. Vergleich mit den anderen
4. Potenzial und Preis-Leistung  5. Risiken / offene Punkte  6. Nächste Schritte
Verwende ausschließlich die Zahlen aus den Daten. Keine Angaben zu Verletzungen, Gehalt, Ablöse,
Spielpraxis oder Charakter, die nicht in den Daten stehen. Nenne Zahlen exakt wie in den Daten."""
                with st.container(border=True):
                    text = st.write_stream(core.stream_text(client, report_prompt, MODELS))
                st.session_state["report"] = {"key": rep_key, "text": text}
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
                st.caption("Der Faktencheck gleicht Rangaussagen wie „höchste Pace“ oder „günstigste Option“ "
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
with tab_profile:
    term = st.text_input("Spielername", placeholder="z. B. Kimmich", key="lookup_term")
    if term and len(term.strip()) >= 3:
        hits = df[plain_names.str.contains(re.escape(core._plain(term)), na=False)]
        hits = hits.sort_values("overall", ascending=False).head(30)
        if hits.empty:
            st.caption("Kein Spieler gefunden.")
        else:
            labels = {r.player_id: f"{r.long_name} ({r.club_name if isinstance(r.club_name, str) else 'vereinslos'}, OVR {r.overall})"
                      for r in hits.itertuples()}
            pid = st.selectbox("Treffer", list(labels), format_func=labels.get)
            p = df[df["player_id"] == pid].iloc[0]
            c1, c2 = st.columns([3, 2], gap="large")
            with c1:
                st.markdown(f"#### {p['long_name']}")
                st.caption(f"{p['player_positions']} · {int(p['age'])} Jahre · {p['club_name']} · "
                           f"{p['league_name']} · {p['nationality_name']} · {fmt_value(p['value_eur'])}",
                           help=POS_HELP)
                m = st.container(key="ms_metrics_p").columns(4)
                m[0].metric("OVR / POT", f"{int(p['overall'])} / {int(p['potential'])}",
                            help=GLOSSARY["OVR"] + " " + GLOSSARY["POT"])
                m[1].metric("Malocher", f"{p['malocher_index']:.1f}", help=GLOSSARY["Malocher-Index"])
                m[2].metric("ROI", "–" if pd.isna(p["roi_score"]) else f"{p['roi_score']:.2f}", help=GLOSSARY["ROI"])
                m[3].metric("Starker Fuß", "Links" if p["preferred_foot"] == "Left" else "Rechts")
                badges = core.player_badges(p, df, scope)
                if badges:
                    st.markdown("".join(f'<span class="ms-badge">{b}</span>' for b in badges),
                                unsafe_allow_html=True, help=GLOSSARY["Perzentil"])
                ev = load_events()
                if pid in ev.index:
                    e = ev.loc[pid]
                    st.markdown("##### Reale Event-Daten je 90 Minuten (StatsBomb)")
                    em = st.container(key="ms_metrics_e").columns(4)
                    for col_, (k, lab) in zip(em, [("pressures_p90", "Pressings"), ("duels_p90", "Tacklings"),
                                                   ("recoveries_p90", "Ballgewinne"),
                                                   ("interceptions_p90", "Abgefangen")]):
                        pct = (ev[k] < e[k]).mean() * 100
                        col_.metric(lab, f"{e[k]:.1f}".replace(".", ","),
                                    help=f"{lab} je 90 Minuten, ballbesitzbereinigt. Höher als {pct:.0f} % der "
                                         f"{len(ev)} abgeglichenen Feldspieler.")
                    st.caption(f"{int(e['minutes'])} Einsatzminuten in UEFA Euro 2024, Copa América 2024 bzw. "
                               "1. Bundesliga 2023/24. Data provided by StatsBomb (Open Data).")
                if st.button("Gespeichert ✓" if pid in st.session_state["shortlist"] else "Auf Shortlist",
                             key="lk_sl"):
                    toggle_shortlist(pid)
                    st.rerun()
            with c2:
                if not p["is_gk"]:
                    show_radar(df[df["player_id"] == pid], width=340)
    else:
        st.caption("Mindestens drei Buchstaben eingeben.")

# ---------------------------------------------------------
# Tab: Scout-Chat (Text oder Sprache, mit Verlauf und Vereinskontext)
# ---------------------------------------------------------
with tab_chat:
    st.caption("Tippen oder Mikrofon nutzen. Beispiele: „Passt Kimmich zu Schalke?“, „Warum nicht?“, "
               "„Vergleiche ihn mit Xhaka.“ Antworten beruhen nur auf dem Datensatz.")
    if st.session_state["chat_history"] and st.button("Gespräch zurücksetzen"):
        st.session_state["chat_history"], st.session_state["chat_players"] = [], ""
        st.rerun()
    chat_box = st.container()
    with chat_box:
        for q_, a_ in st.session_state["chat_history"]:
            st.chat_message("user").write(q_)
            st.chat_message("assistant").write(a_)
    chat_val = st.chat_input("Frage an den Malocher Scout ...", accept_audio=True)
    question = ""
    if chat_val:
        question = (chat_val.text or "").strip()
        if chat_val.audio is not None:
            with st.spinner("Sprachaufnahme wird transkribiert ..."):
                spoken, err = core.transcribe(client, chat_val.audio.getvalue(),
                                              chat_val.audio.type or "audio/wav", MODELS)
            if not spoken:
                st.error(f"Transkription fehlgeschlagen: {err}")
            question = (question + " " + spoken).strip()
    if question:
        with chat_box:
            st.chat_message("user").write(question)
        ql = core._plain(question)
        hits = df[plain_names.apply(lambda n: n in ql)]
        if hits.empty:
            tokens = set(re.findall(r"\w{4,}", ql))
            hits = df[plain_names.str.split().str[-1].isin(tokens)]
        hits = hits.sort_values("overall", ascending=False).head(3)
        if not hits.empty:
            st.session_state["chat_players"] = hits[[
                "long_name", "age", "player_positions", "club_name", "league_name", "overall", "potential",
                "value_eur", "malocher_index", "roi_score", *core.SKILL_COLUMNS]].to_string(index=False)
        player_ctx = st.session_state["chat_players"] or "Kein Spieler aus der Datenbank erkannt."
        clubs = core.find_clubs(df, question)
        positions = hits["pos_list"].iloc[0] if not hits.empty else None
        club_ctx = "\n\n".join(core.club_context(df, c, positions) for c in clubs) or "Kein Verein erkannt."
        tm = st.session_state.get("top_matches")
        top_ctx = tm[["long_name", "age", "overall", "potential", "value_eur", "malocher_index",
                      "roi_score"]].to_string(index=False) if tm is not None else "Noch keine Suche durchgeführt."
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
        with chat_box:
            with st.chat_message("assistant"):
                reply = st.write_stream(core.stream_text(client, chat_prompt, MODELS))
        st.session_state["chat_history"].append((question, reply))

# ---------------------------------------------------------
# Tab: Methodik & Glossar
# ---------------------------------------------------------
with tab_method:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("""
#### So arbeitet das Tool
1. **Übersetzung:** Gemini wandelt die Anfrage in Suchparameter um (Position, Budget, Alter, Taktik, Referenzspieler).
2. **Prüfung:** Ein Pydantic-Schema validiert die KI-Antwort. Ungültige Antworten werden verworfen.
3. **Analyse:** Filter, Tactical Fit und Cosine Similarity zum SOLL-Profil werden deterministisch berechnet.
4. **Erklärung:** Begründungen, Score-Zerlegung, Perzentile und Radar-Chart machen die Empfehlung nachvollziehbar; ein Robustheitstest zeigt, wie stark das Ranking von den Gewichten abhängt.
5. **Bericht und Chat:** Gemini formuliert Texte ausschließlich aus den berechneten Daten.

#### Evaluation (Testset mit 36 Anfragen, Gemini 3.5 Flash-Lite)
- Extraktion: Micro-F1 **0,93** mit Schema vs. **0,78** ohne Schema
- Ranking: Top-5 im Mittel **85 %** Profil-Ähnlichkeit vs. **60 %** beim starren Filter
- KI-Berichte: **498 von 498** Zahlenangaben belegt, aber **4 von 56** Vergleichsaussagen falsch

#### Externe Validierung des Malocher-Index
Abgleich mit realen Event-Daten (StatsBomb Open Data: Euro 2024, Copa América 2024, Bundesliga 2023/24,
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
    st.caption("Quellen: EA SPORTS FC 26 Spielerdaten; StatsBomb Open Data (github.com/statsbomb/open-data).")
