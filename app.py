"""
Malocher Scouting – Streamlit-App (v10)

Freitext-Scouting-Anfrage -> Gemini (strukturierte Ausgabe, Pydantic-validiert)
-> deterministische Analyse (Pandas/NumPy, Cosine Similarity) -> Dashboard.
Kernlogik: scout_core.py

Secrets (Streamlit -> Settings -> Secrets):
    GEMINI_API_KEY = "..."
    GEMINI_MODEL = "gemini-4-hydrogen"   # optional, sonst Standard aus scout_core
"""

import io
import re
from datetime import datetime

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

st.set_page_config(page_title="Malocher Scouting", layout="wide", page_icon="⚒️")

# ---------------------------------------------------------
# Glossar: Erklärungen für alle Abkürzungen (Tooltips + Übersicht)
# ---------------------------------------------------------
GLOSSARY = {
    "OVR": "Overall Rating: aktuelle Gesamtstärke des Spielers laut EA SPORTS FC 26 (0-99).",
    "POT": "Potential: erwartete maximale Gesamtstärke laut EA SPORTS FC 26 (0-99).",
    "ROI": "Return on Investment: Entwicklungspotenzial (POT minus OVR) je Million Euro Marktwert. "
           "Höher = mehr Entwicklung pro investiertem Euro.",
    "Profil-Ähnlichkeit": "Cosine Similarity zwischen dem Skill-Profil des Spielers und dem SOLL-Profil "
                          "(bzw. dem Referenzspieler), berechnet auf standardisierten Werten. 100 % = gleiche Profilform.",
    "Tactical Fit": "Gewichteter Mittelwert der sechs Hauptattribute nach dem erkannten Taktik-Fokus (0-100).",
    "Malocher-Index": "Arbeits- und Zweikampfindex aus EA-FC-Attributen: Ausdauer 30 %, Aggressivität 20 %, "
                      "Tackling 20 %, Antizipation 15 %, Stärke 15 % (0-100).",
    "Scouting Score": "Gesamtwertung für das Ranking: 30 % Profil-Ähnlichkeit, 30 % Tactical Fit, "
                      "20 % Potenzial, 10 % ROI, 10 % OVR (mit Referenzspieler 50 % Ähnlichkeit).",
    "SOLL-Profil": "Wunschprofil, abgeleitet aus dem Taktik-Fokus der Anfrage.",
    "IST-Profil": "Tatsächliche Attribute des Spielers.",
    "Perzentil": "Top X % = der Spieler ist besser als (100 - X) % der Vergleichsgruppe.",
    "Toleranz-Treffer": "Spieler liegt knapp über Budget oder Höchstalter und wurde wegen der Toleranz "
                        "mit Abschlag aufgenommen.",
}
POSITIONS = {
    "GK": "Torwart", "CB": "Innenverteidiger (IV)", "LB": "Linksverteidiger (LV)", "RB": "Rechtsverteidiger (RV)",
    "LWB": "linker Schienenspieler", "RWB": "rechter Schienenspieler", "CDM": "defensives Mittelfeld (Sechser)",
    "CM": "zentrales Mittelfeld (Achter)", "CAM": "offensives Mittelfeld (Zehner)", "LM": "linkes Mittelfeld",
    "RM": "rechtes Mittelfeld", "LW": "Linksaußen", "RW": "Rechtsaußen", "CF": "hängende Spitze",
    "ST": "Mittelstürmer",
}
POS_HELP = "Positionscodes: " + "; ".join(f"{k} = {v}" for k, v in POSITIONS.items())
SKILL_HELP = "Hauptattribute (0-99): Tempo, Schuss, Passen, Dribbling, Defensive, Physis."

st.title("⚒️ Malocher Scouting")
st.markdown(
    "LLM-gestützte Spielersuche: **Gemini** übersetzt die Anfrage in validierte Suchparameter, "
    "die Bewertung erfolgt deterministisch über **Cosine Similarity, Tactical Fit und Kennzahlen**."
)
st.caption(
    "Datenbasis: EA SPORTS FC 26 Spielerdaten (Stand 21.09.2025, 18.405 Spieler). "
    "Es handelt sich um Spiel-Ratings, nicht um reale Leistungs- oder Trackingdaten."
)

# ---------------------------------------------------------
# API & Modell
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


@st.cache_data(show_spinner=False)
def load():
    return core.load_data("FC26_20250921.csv")


try:
    df = load()
except Exception as e:
    st.error(f"Fehler beim Laden der Spielerdaten: {e}")
    st.stop()


@st.cache_data(show_spinner=False)
def name_index(_df):
    return dict(zip(_df["player_id"], _df["long_name"])), _df["long_name"].map(core._plain)


name_by_id, plain_names = name_index(df)


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def cached_extract(prompt: str, models: tuple) -> dict:
    """Gleiche Anfrage = gleiches Ergebnis ohne erneuten API-Aufruf (Beispiel-Buttons sofort)."""
    res = core.extract_query(client, prompt, use_schema=True, models=list(models))
    res["query"] = res["query"].model_dump() if res["query"] is not None else None
    return res


# ---------------------------------------------------------
# Visualisierung (gecacht, feste Größe)
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def radar_png(profiles: tuple, soll: tuple | None, soll_label: str) -> bytes:
    """profiles: ((Name, (6 Werte 0-1)), ...). Liefert PNG-Bytes in fester Größe."""
    labels = [core.SKILL_MAP[s] for s in core.SKILL_COLUMNS]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(4.2, 4.2), subplot_kw={"polar": True})
    colors = ["#004D98", "#E30613", "#2E7D32", "#F9A825", "#00838F"]
    if soll is not None:
        vals = [v * 100 for v in soll]
        ax.plot(angles, vals + vals[:1], color="#64748B", linestyle="--", linewidth=1.5, label=soll_label)
    for i, (name, values) in enumerate(profiles):
        vals = [v * 100 for v in values]
        ax.plot(angles, vals + vals[:1], color=colors[i % 5], linewidth=2, label=name)
        ax.fill(angles, vals + vals[:1], color=colors[i % 5], alpha=0.10)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75])
    ax.set_yticklabels(["25", "50", "75"], fontsize=7, color="#94A3B8")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def show_radar(players: pd.DataFrame, soll=None, soll_label="SOLL-Profil", width=380):
    profiles = tuple(
        (r["short_name"], tuple(float(r[f"{s}_scaled"]) for s in core.SKILL_COLUMNS))
        for _, r in players.iterrows()
    )
    soll_t = tuple(float(v) for v in soll) if soll is not None else None
    st.image(radar_png(profiles, soll_t, soll_label), width=width)
    st.caption("Radar-Chart: IST-Profil (Linie) vs. SOLL-Profil (gestrichelt), Werte skaliert 0-100.",
               help=GLOSSARY["SOLL-Profil"] + " " + GLOSSARY["IST-Profil"])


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
            for p in parts
        ))
    return "\n".join(lines)


def _pdf_lines(pdf, text, h=5, size=9, style=""):
    pdf.set_font("Helvetica", style, size)
    pdf.multi_cell(0, h, _pdf_safe(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def create_pdf_report(club, query, report, top):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    _pdf_lines(pdf, "MALOCHER SCOUTING - BERICHT", 10, 18, "B")
    _pdf_lines(pdf, f"Verein: {club}", 8, 12, "I")
    _pdf_lines(pdf, f"Anforderungsprofil: {query}", 7, 11, "B")
    pdf.ln(3)
    _pdf_lines(pdf, "KI-generierter Bericht (auf Basis der unten gelisteten Daten):", 7, 12, "B")
    _pdf_lines(pdf, report, 6, 10)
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
# Sidebar
# ---------------------------------------------------------
st.sidebar.header("🎛️ Feinjustierung")
st.sidebar.caption("Die Regler wirken zusätzlich zu den Werten aus der Anfrage (Human-in-the-Loop).")
malocher_mode = st.sidebar.checkbox("⚒️ Nur Malocher (Index ≥ 70)", value=False, help=GLOSSARY["Malocher-Index"])
roi_mode = st.sidebar.checkbox("💎 Nur Schnäppchen (ROI ≥ 1,5)", value=False, help=GLOSSARY["ROI"])
override_max_value = st.sidebar.slider("Maximaler Marktwert (€)", 500_000, 100_000_000, 100_000_000, 500_000)
override_max_age = st.sidebar.slider("Maximales Alter", 16, 40, 40)
override_min_potential = st.sidebar.slider("Mindest-Potenzial (POT)", 40, 95, 40, help=GLOSSARY["POT"])
tolerance_pct = st.sidebar.slider(
    "Toleranz an harten Grenzen (%)", 0, 20, 10,
    help="Spieler bis zu X % über dem Budget bzw. 1 Jahr über dem Höchstalter werden mit Abschlag "
         "gezeigt und als Toleranz-Treffer markiert. 0 = klassischer harter Filter.",
)
badge_scope = st.sidebar.radio("Perzentil-Vergleich", ["Position (alle Ligen)", "Position + Liga"], index=1,
                               help=GLOSSARY["Perzentil"])
scope = "league" if badge_scope.startswith("Position +") else "position"

st.sidebar.divider()
st.sidebar.subheader("⭐ Meine Shortlist")
if st.session_state["shortlist"]:
    for pid in list(st.session_state["shortlist"]):
        c1, c2 = st.sidebar.columns([4, 1])
        c1.write(name_by_id.get(pid, pid))
        if c2.button("×", key=f"rm_{pid}", help="Von der Shortlist entfernen"):
            toggle_shortlist(pid)
            st.rerun()
    short_df = df[df["player_id"].isin(st.session_state["shortlist"])]
    st.sidebar.download_button("📥 Shortlist als CSV", short_df.to_csv(index=False).encode("utf-8"),
                               "malocher_shortlist.csv", "text/csv")
    try:
        st.sidebar.download_button("📄 Shortlist als PDF", create_shortlist_pdf(short_df),
                                   "malocher_shortlist.pdf", "application/pdf")
    except Exception as err:
        st.sidebar.caption(f"PDF-Export Fehler: {err}")
else:
    st.sidebar.caption("Noch keine Spieler gespeichert.")

if st.session_state["query_log"]:
    st.sidebar.divider()
    st.sidebar.download_button(
        "🧾 Anfrage-Protokoll (CSV)",
        pd.DataFrame(st.session_state["query_log"]).to_csv(index=False).encode("utf-8"),
        "malocher_query_log.csv", "text/csv",
    )

st.sidebar.divider()
with st.sidebar.expander("📖 Glossar"):
    for k, v in GLOSSARY.items():
        st.markdown(f"**{k}**: {v}")
    st.markdown("**Positionen**: " + ", ".join(f"{k} = {v}" for k, v in POSITIONS.items()))
st.sidebar.caption(f"KI-Modell: {MODELS[0]} (Fallback: {', '.join(MODELS[1:])})")

# ---------------------------------------------------------
# Einzelspieler-Steckbrief (Suche statt 18.000er-Liste -> schneller)
# ---------------------------------------------------------
with st.expander("👤 Einzelspieler-Steckbrief", expanded=False):
    term = st.text_input("Spielername eingeben", placeholder="z. B. Kimmich", key="lookup_term")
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
            c1, c2 = st.columns([1, 1])
            with c1:
                st.subheader(p["long_name"])
                st.write(f"**Alter:** {int(p['age'])} | **Position:** {p['player_positions']} | "
                         f"**Verein:** {p['club_name']}")
                st.caption(POS_HELP)
                st.write(f"**Marktwert:** {p['value_eur'] / 1e6:.2f} Mio. €")
                m1, m2, m3 = st.columns(3)
                m1.metric("OVR / POT", f"{int(p['overall'])} / {int(p['potential'])}",
                          help=GLOSSARY["OVR"] + " " + GLOSSARY["POT"])
                m2.metric("⚒️ Malocher-Index", f"{p['malocher_index']:.1f}", help=GLOSSARY["Malocher-Index"])
                m3.metric("💎 ROI", "–" if pd.isna(p["roi_score"]) else f"{p['roi_score']:.2f}", help=GLOSSARY["ROI"])
                if st.button("✓ Auf Shortlist" if pid in st.session_state["shortlist"] else "⭐ Zur Shortlist",
                             key="lk_sl"):
                    toggle_shortlist(pid)
                    st.rerun()
                for b in core.player_badges(p, df, scope):
                    st.write(f"🏷️ {b}")
            with c2:
                if not p["is_gk"]:
                    show_radar(df[df["player_id"] == pid], width=340)

# ---------------------------------------------------------
# Suche
# ---------------------------------------------------------
st.markdown("### 🔎 Spielerprofil definieren")
with st.form("search_form"):
    user_prompt = st.text_input(
        "Suchanfrage", value=st.session_state["selected_prompt"], label_visibility="collapsed",
        placeholder="Suche einen laufstarken, zweikampfstarken Sechser unter 5 Mio. € für den VfL Bochum",
    )
    submitted = st.form_submit_button("🔍 Scouting-Analyse starten")

st.markdown("⚡ **Beispiele:**")
q1, q2, q3 = st.columns(3)
examples = {
    q1: ("🔵 Schalke: spielstarker IV", "Schlage mir einen spielstarken Innenverteidiger mit gutem Spielaufbau für Schalke 04 vor"),
    q2: ("🟡 BVB: Offensivtalent", "Finde ein junges Offensivtalent mit hohem Entwicklungspotenzial für Borussia Dortmund"),
    q3: ("⚒️ Bochum: Malocher-Sechser", "Ich suche einen laufstarken, zweikampfstarken Sechser unter 5 Mio. Euro für den VfL Bochum"),
}
clicked = None
for col, (label, text) in examples.items():
    if col.button(label, help=text):
        clicked = text
if clicked:
    st.session_state["selected_prompt"] = clicked
    user_prompt = clicked

run = bool(clicked or submitted or (user_prompt and user_prompt != st.session_state["last_processed"]))

if run:
    if len(user_prompt.split()) < 3:
        st.warning("Die Anfrage ist sehr kurz. Bitte Position, Anforderung oder Verein angeben.")
    else:
        st.session_state["last_processed"] = user_prompt
        with st.spinner("Gemini extrahiert die Suchparameter ..."):
            res = cached_extract(user_prompt, tuple(MODELS))
        st.session_state["query_log"].append({
            "zeit": datetime.now().isoformat(timespec="seconds"), "anfrage": user_prompt,
            "modell": res["model"], "schema_valide": res["valid"], "latenz_s": res["latency_s"],
            "json": res["raw"], "fehler": res["error"],
        })
        if res["valid"]:
            st.session_state["query"] = core.ScoutQuery.model_validate(res["query"])
            st.session_state["extraction"] = res
            st.session_state["user_prompt"] = user_prompt
            st.session_state["report"] = None
        else:
            st.session_state.pop("query", None)
            st.error("Die KI-Antwort hat die Schema-Prüfung nicht bestanden und wurde verworfen. "
                     f"{res['error'] or ''}")

# ---------------------------------------------------------
# Analyse
# ---------------------------------------------------------
if "query" in st.session_state:
    query: core.ScoutQuery = st.session_state["query"]
    ext = st.session_state["extraction"]
    user_prompt = st.session_state["user_prompt"]

    query, club_cat = core.apply_club_defaults(query)
    query = query.model_copy(update={
        "max_value_eur": min(query.max_value_eur or 10**12, override_max_value),
        "max_age": min(query.max_age or 99, override_max_age),
        "min_potential": max(query.min_potential or 0, override_min_potential),
    })
    club = query.club_name or "Verein"

    with st.expander("🧩 Extrahierte und validierte Suchparameter", expanded=False):
        c1, c2 = st.columns([2, 1])
        c1.json({k: v for k, v in ext["query"].items() if v not in (None, [])})
        c2.success(f"Schema-Prüfung bestanden ({ext['model']}, {ext['latency_s']} s)")
        if club_cat:
            c2.info(f"Budgetannahme für Vereinskategorie '{club_cat}' ergänzt, sofern nicht genannt.")
        c2.caption(POS_HELP)

    out = core.rank_players(
        df, query, user_prompt, tolerance=tolerance_pct / 100,
        malocher_min=70 if malocher_mode else None, roi_min=1.5 if roi_mode else None,
    )
    results, meta = out["results"], out["meta"]
    st.info(f"🎯 Taktischer Fokus: {', '.join(meta['labels'])} (Quelle: {meta['focus_source']}). "
            f"{meta['n_candidates']} Kandidaten nach Filter.")

    if results.empty:
        st.warning("Keine Spieler gefunden. Regler lockern oder Anfrage breiter formulieren.")
    else:
        top = results.head(5).copy()
        st.session_state["top_matches"] = top
        st.session_state["tactical_labels"] = meta["labels"]
        best = top.iloc[0]
        soll_label = f"Referenz: {meta['reference']}" if meta["reference"] else "SOLL-Profil"

        st.markdown("### 🏆 Top-Empfehlung")
        m = st.columns(5)
        m[0].metric("Spieler", best["short_name"], help=f"{best['long_name']}, {best['club_name']}")
        m[1].metric("OVR / POT", f"{int(best['overall'])} / {int(best['potential'])}",
                    help=GLOSSARY["OVR"] + " " + GLOSSARY["POT"])
        m[2].metric("🧭 Profil-Ähnlichkeit", f"{best['similarity_%']:.1f} %", help=GLOSSARY["Profil-Ähnlichkeit"])
        m[3].metric("🎯 Tactical Fit", f"{best['tactical_fit']:.1f}", help=GLOSSARY["Tactical Fit"])
        m[4].metric("⚒️ Malocher-Index", f"{best['malocher_index']:.1f}", help=GLOSSARY["Malocher-Index"])

        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown("**🧠 Warum dieser Spieler?** (regelbasiert aus den Daten)")
            for reason in core.explain(best, meta):
                st.write(f"• {reason}")
            badges = core.player_badges(best, df, scope)
            if badges:
                st.markdown("**🏷️ Perzentil-Badges**", help=GLOSSARY["Perzentil"])
                for b in badges:
                    st.write(f"🏷️ {b}")
        with c2:
            if not best["is_gk"]:
                show_radar(top.head(1), meta["soll_vector"], soll_label)

        st.markdown("### 📋 Top 5 Kandidaten")
        table = top[["long_name", "age", "player_positions", "club_name", "overall", "potential", "value_eur",
                     "similarity_%", "tactical_fit", "malocher_index", "roi_score", "scouting_score",
                     "near_miss"]].copy()
        table["value_eur"] = table["value_eur"] / 1e6
        cc = st.column_config
        st.dataframe(
            table, hide_index=True, width="stretch",
            column_config={
                "long_name": cc.TextColumn("Spieler"),
                "age": cc.NumberColumn("Alter"),
                "player_positions": cc.TextColumn("Position", help=POS_HELP),
                "club_name": cc.TextColumn("Verein"),
                "overall": cc.NumberColumn("OVR", help=GLOSSARY["OVR"]),
                "potential": cc.NumberColumn("POT", help=GLOSSARY["POT"]),
                "value_eur": cc.NumberColumn("Marktwert (Mio. €)", format="%.2f"),
                "similarity_%": cc.NumberColumn("Ähnlichkeit %", help=GLOSSARY["Profil-Ähnlichkeit"]),
                "tactical_fit": cc.NumberColumn("Tactical Fit", help=GLOSSARY["Tactical Fit"]),
                "malocher_index": cc.NumberColumn("Malocher", help=GLOSSARY["Malocher-Index"]),
                "roi_score": cc.NumberColumn("ROI", help=GLOSSARY["ROI"]),
                "scouting_score": cc.NumberColumn("Scouting Score", help=GLOSSARY["Scouting Score"]),
                "near_miss": cc.CheckboxColumn("Toleranz", help=GLOSSARY["Toleranz-Treffer"]),
            },
        )
        cols = st.columns(len(top))
        for i, (_, r) in enumerate(top.iterrows()):
            saved = r["player_id"] in st.session_state["shortlist"]
            if cols[i].button("✓ Gespeichert" if saved else f"⭐ {r['short_name']}", key=f"sv_{r['player_id']}",
                              help="Zur Shortlist hinzufügen bzw. entfernen"):
                toggle_shortlist(r["player_id"])
                st.rerun()

        st.markdown("### 💎 Hidden Gems", help="Kandidaten mit dem höchsten ROI und mindestens +5 Entwicklungspotenzial.")
        gems = results[results["potential_growth"] >= 5].sort_values(
            ["roi_score", "similarity_%"], ascending=False).head(5)
        if gems.empty:
            st.caption("Keine Hidden Gems unter den aktuellen Filtern.")
        else:
            g = gems[["long_name", "age", "overall", "potential", "value_eur", "similarity_%", "roi_score"]].copy()
            g["value_eur"] = g["value_eur"] / 1e6
            st.dataframe(g, hide_index=True, width="stretch", column_config={
                "long_name": cc.TextColumn("Spieler"), "age": cc.NumberColumn("Alter"),
                "overall": cc.NumberColumn("OVR", help=GLOSSARY["OVR"]),
                "potential": cc.NumberColumn("POT", help=GLOSSARY["POT"]),
                "value_eur": cc.NumberColumn("Marktwert (Mio. €)", format="%.2f"),
                "similarity_%": cc.NumberColumn("Ähnlichkeit %", help=GLOSSARY["Profil-Ähnlichkeit"]),
                "roi_score": cc.NumberColumn("ROI", help=GLOSSARY["ROI"]),
            })

        st.markdown("### 🥊 Vergleich (Radar-Chart)")
        if best["is_gk"]:
            st.caption("Für Torhüter gibt es keinen Radar-Vergleich der Feldspieler-Attribute.")
        else:
            sel = st.multiselect("Spieler auswählen (max. 5)", top["long_name"].tolist(),
                                 default=top["long_name"].tolist()[:3], max_selections=5)
            if len(sel) >= 2:
                show_radar(top[top["long_name"].isin(sel)], meta["soll_vector"], soll_label, width=420)

        st.markdown(f"### 📝 KI-Scouting-Bericht für {club}")
        st.caption("Text von Gemini, ausschließlich auf Basis der Tabelle oben. Bitte vor Weitergabe prüfen.")
        ctx_cols = ["long_name", "age", "player_positions", "club_name", "overall", "potential", "value_eur",
                    "similarity_%", "tactical_fit", "malocher_index", "roi_score", *core.SKILL_COLUMNS]
        rep_key = (user_prompt, tuple(top["player_id"]))
        rep = st.session_state["report"]
        if rep and rep["key"] == rep_key:
            st.markdown(rep["text"])
        elif st.button("📝 KI-Bericht erzeugen", type="primary"):
            report_prompt = f"""Du bist Chef-Scout bei {club}. Anfrage: "{user_prompt}"
Taktischer Fokus: {', '.join(meta['labels'])}
{core.club_context(df, query.club_name, list(query.positions)) if query.club_name in set(df['club_name'].dropna()) else ''}

Daten der Top-Kandidaten (EA SPORTS FC 26 Ratings, Marktwert in Euro):
{top[ctx_cols].to_string(index=False)}

Schreibe einen kurzen, sachlichen Scouting-Bericht:
1. Kurzfazit  2. Passung des Top-Kandidaten  3. Vergleich mit den anderen
4. Potenzial und Preis-Leistung  5. Risiken / offene Punkte  6. Nächste Schritte
Verwende ausschließlich die Zahlen aus den Daten. Keine Angaben zu Verletzungen, Gehalt, Ablöse,
Spielpraxis oder Charakter, die nicht in den Daten stehen. Nenne Zahlen exakt wie in den Daten."""
            text = st.write_stream(core.stream_text(client, report_prompt, MODELS))
            st.session_state["report"] = {"key": rep_key, "text": text}
            rep = st.session_state["report"]
        if rep and rep["key"] == rep_key:
            try:
                safe_club = re.sub(r"\W+", "_", club)
                st.download_button("📄 Bericht als PDF", create_pdf_report(club, user_prompt, rep["text"], top),
                                   f"Scouting_Bericht_{safe_club}.pdf", "application/pdf")
            except Exception as err:
                st.warning(f"PDF-Erstellung fehlgeschlagen: {err}")
else:
    st.info("Starte eine Analyse oder nutze ein Beispiel.")

# ---------------------------------------------------------
# Chat mit Spracheingabe und Gesprächsverlauf
# ---------------------------------------------------------
st.divider()
st.subheader("💬 Frage den Malocher Scout")
st.caption("Tippen oder 🎙️ Mikrofon nutzen. Beispiele: „Passt Kimmich zu Schalke?“, „Warum nicht?“, "
           "„Vergleiche ihn mit Xhaka.“ Die Antworten beruhen nur auf dem Datensatz.")
if st.session_state["chat_history"] and st.button("🗑️ Gespräch zurücksetzen"):
    st.session_state["chat_history"], st.session_state["chat_players"] = [], ""
    st.rerun()
for q, a in st.session_state["chat_history"]:
    st.chat_message("user").write(q)
    st.chat_message("assistant").write(a)

chat_val = st.chat_input("Frage an den Malocher Scout ...", accept_audio=True)
if chat_val:
    question = (chat_val.text or "").strip()
    if chat_val.audio is not None:
        with st.spinner("Sprachaufnahme wird transkribiert ..."):
            spoken, err = core.transcribe(client, chat_val.audio.getvalue(),
                                          chat_val.audio.type or "audio/wav", MODELS)
        if not spoken:
            st.error(f"Transkription fehlgeschlagen: {err}")
        question = (question + " " + spoken).strip()
if chat_val and question:
    st.chat_message("user").write(question)
    ql = core._plain(question)
    # Spielererkennung: voller Name, dann Nachname (>= 4 Zeichen)
    hits = df[plain_names.apply(lambda n: n in ql)]
    if hits.empty:
        tokens = set(re.findall(r"\w{4,}", ql))
        last = plain_names.str.split().str[-1]
        hits = df[last.isin(tokens)]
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
    history = "\n".join(f"Manager: {q}\nScout: {a}" for q, a in st.session_state["chat_history"][-6:])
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
    with st.chat_message("assistant"):
        reply = st.write_stream(core.stream_text(client, chat_prompt, MODELS))
    st.session_state["chat_history"].append((question, reply))
