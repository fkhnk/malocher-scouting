"""
Malocher Scouting – Streamlit-App (v09)

Freitext-Scouting-Anfrage -> Gemini (strukturierte Ausgabe, Pydantic-validiert)
-> deterministische Analyse (Pandas/NumPy, Cosine Similarity) -> Dashboard.
Kernlogik: scout_core.py
"""

import re
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from google import genai

import scout_core as core

st.set_page_config(page_title="Malocher Scouting", layout="wide", page_icon="⚒️")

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
# API
# ---------------------------------------------------------
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    st.error("GEMINI_API_KEY fehlt. Bitte in Streamlit unter Settings → Secrets hinterlegen.")
    st.stop()
client = genai.Client(api_key=GEMINI_API_KEY)

# ---------------------------------------------------------
# Session State
# ---------------------------------------------------------
for key, default in {
    "selected_prompt": "",
    "last_processed": "",
    "shortlist": [],      # player_ids
    "chat_history": [],
    "query_log": [],
}.items():
    st.session_state.setdefault(key, default)


@st.cache_data
def load():
    return core.load_data("FC26_20250921.csv")


try:
    df = load()
except Exception as e:
    st.error(f"Fehler beim Laden der Spielerdaten: {e}")
    st.stop()

name_by_id = dict(zip(df["player_id"], df["long_name"]))


# ---------------------------------------------------------
# Visualisierung
# ---------------------------------------------------------
def radar_chart(players: pd.DataFrame, soll=None, soll_label="SOLL-Profil"):
    labels = [core.SKILL_MAP[s] for s in core.SKILL_COLUMNS]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(5.5, 5.5), subplot_kw={"polar": True})
    colors = ["#004D98", "#E30613", "#2E7D32", "#F9A825", "#00838F"]
    if soll is not None:
        vals = list(np.asarray(soll) * 100) + [soll[0] * 100]
        ax.plot(angles, vals, color="#555", linestyle="--", linewidth=1.5, label=soll_label)
    for i, (_, row) in enumerate(players.iterrows()):
        vals = [float(row[f"{s}_scaled"]) * 100 for s in core.SKILL_COLUMNS]
        vals += vals[:1]
        ax.plot(angles, vals, color=colors[i % 5], linewidth=2, label=row["short_name"])
        ax.fill(angles, vals, color=colors[i % 5], alpha=0.12)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75])
    ax.set_yticklabels(["25", "50", "75"], fontsize=7, color="#777")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8, frameon=False)
    ax.set_title("Skill-Profil (skaliert, 0-100)", fontsize=10, pad=14)
    fig.tight_layout()
    return fig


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
                        f"Similarity {r['similarity_%']} % | Tactical Fit {r['tactical_fit']} | "
                        f"Malocher {r['malocher_index']} | ROI {r['roi_score']}")
    _pdf_lines(pdf, "Datenbasis: EA SPORTS FC 26 Spielerdaten (Spiel-Ratings).", 5, 8, "I")
    out = pdf.output()
    return bytes(out)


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
st.sidebar.header("🎛️ Feinjustierung (Human-in-the-Loop)")
malocher_mode = st.sidebar.checkbox("⚒️ Nur Malocher (Index ≥ 70)", value=False)
roi_mode = st.sidebar.checkbox("💎 Nur Schnäppchen (ROI ≥ 1,5)", value=False)
override_max_value = st.sidebar.slider("Maximaler Marktwert (€)", 500_000, 100_000_000, 100_000_000, 500_000)
override_max_age = st.sidebar.slider("Maximales Alter", 16, 40, 40)
override_min_potential = st.sidebar.slider("Mindest-Potenzial (POT)", 40, 95, 40)
tolerance_pct = st.sidebar.slider(
    "Toleranz an harten Grenzen (%)", 0, 20, 10,
    help="Spieler bis zu X % über dem Budget bzw. 1 Jahr über dem Höchstalter werden mit Abschlag "
         "gezeigt und als Toleranz-Treffer markiert. 0 = klassischer harter Filter.",
)
badge_scope = st.sidebar.radio("Perzentil-Vergleich", ["Position (alle Ligen)", "Position + Liga"], index=1)
scope = "league" if badge_scope.startswith("Position +") else "position"

st.sidebar.divider()
st.sidebar.subheader("⭐ Meine Shortlist")
if st.session_state["shortlist"]:
    for pid in list(st.session_state["shortlist"]):
        c1, c2 = st.sidebar.columns([4, 1])
        c1.write(name_by_id.get(pid, pid))
        if c2.button("×", key=f"rm_{pid}"):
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

# ---------------------------------------------------------
# Einzelspieler-Lookup
# ---------------------------------------------------------
with st.expander("👤 Einzelspieler-Steckbrief", expanded=False):
    options = df.sort_values("long_name")[["player_id", "long_name", "club_name"]]
    labels = {r.player_id: f"{r.long_name} ({r.club_name})" for r in options.itertuples()}
    pid = st.selectbox("Spieler suchen:", [None] + list(labels), format_func=lambda x: "" if x is None else labels[x])
    if pid:
        p = df[df["player_id"] == pid].iloc[0]
        c1, c2 = st.columns([1, 1])
        with c1:
            st.subheader(p["long_name"])
            st.write(f"**Alter:** {int(p['age'])} | **Position:** {p['player_positions']} | **Verein:** {p['club_name']}")
            st.write(f"**Marktwert:** {p['value_eur'] / 1e6:.2f} Mio. €")
            m1, m2, m3 = st.columns(3)
            m1.metric("OVR / POT", f"{int(p['overall'])} / {int(p['potential'])}")
            m2.metric("⚒️ Malocher-Index", f"{p['malocher_index']:.1f}")
            m3.metric("💎 ROI", f"{p['roi_score']:.2f}")
            if st.button("✓ Auf Shortlist" if pid in st.session_state["shortlist"] else "⭐ Zur Shortlist", key="lk_sl"):
                toggle_shortlist(pid)
                st.rerun()
            for b in core.player_badges(p, df, scope):
                st.write(f"🏷️ {b}")
        with c2:
            if not p["is_gk"]:
                st.pyplot(radar_chart(df[df["player_id"] == pid]))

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
for col, (label, text) in examples.items():
    if col.button(label):
        st.session_state["selected_prompt"] = text
        st.rerun()

run = bool(submitted or (user_prompt and user_prompt != st.session_state["last_processed"]))

if run:
    if len(user_prompt.split()) < 3:
        st.warning("Die Anfrage ist sehr kurz. Bitte Position, Anforderung oder Verein angeben.")
    else:
        st.session_state["last_processed"] = user_prompt
        with st.spinner("Gemini extrahiert die Suchparameter ..."):
            res = core.extract_query(client, user_prompt, use_schema=True)
        st.session_state["query_log"].append({
            "zeit": datetime.now().isoformat(timespec="seconds"), "anfrage": user_prompt,
            "modell": res["model"], "schema_valide": res["valid"], "latenz_s": res["latency_s"],
            "json": res["raw"], "fehler": res["error"],
        })
        if res["valid"]:
            st.session_state["query"] = res["query"]
            st.session_state["extraction"] = res
            st.session_state["user_prompt"] = user_prompt
        else:
            st.session_state.pop("query", None)
            st.error(f"Die KI-Antwort hat die Schema-Prüfung nicht bestanden und wurde verworfen. {res['error'] or ''}")

# ---------------------------------------------------------
# Analyse
# ---------------------------------------------------------
if "query" in st.session_state:
    query: core.ScoutQuery = st.session_state["query"]
    ext = st.session_state["extraction"]
    user_prompt = st.session_state["user_prompt"]

    query, club_cat = core.apply_club_defaults(query)
    # Sidebar-Regler wirken als zusätzliche Obergrenzen
    query = query.model_copy(update={
        "max_value_eur": min(query.max_value_eur or 10**12, override_max_value),
        "max_age": min(query.max_age or 99, override_max_age),
        "min_potential": max(query.min_potential or 0, override_min_potential),
    })
    club = query.club_name or "Verein"

    with st.expander("🧩 Extrahierte und validierte Suchparameter", expanded=True):
        c1, c2 = st.columns([2, 1])
        c1.json(ext["query"].model_dump(exclude_none=True))
        c2.success(f"Schema-Prüfung bestanden ({ext['model']}, {ext['latency_s']} s)")
        if club_cat:
            c2.info(f"Budgetannahme für Vereinskategorie '{club_cat}' ergänzt, sofern nicht genannt.")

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

        st.markdown("### 🏆 Top-Empfehlung")
        m = st.columns(5)
        m[0].metric("Spieler", best["short_name"], help=best["long_name"])
        m[1].metric("OVR / POT", f"{int(best['overall'])} / {int(best['potential'])}")
        m[2].metric("🧭 Profil-Ähnlichkeit", f"{best['similarity_%']:.1f} %",
                    help="Cosine Similarity der skalierten Skills zum SOLL-Profil bzw. Referenzspieler.")
        m[3].metric("🎯 Tactical Fit", f"{best['tactical_fit']:.1f}")
        m[4].metric("⚒️ Malocher-Index", f"{best['malocher_index']:.1f}",
                    help="Ausdauer 30 %, Aggressivität 20 %, Tackling 20 %, Antizipation 15 %, Stärke 15 % (EA-FC-Attribute).")

        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**🧠 Warum dieser Spieler? (regelbasiert aus den Daten)**")
            for reason in core.explain(best, meta):
                st.write(f"• {reason}")
            badges = core.player_badges(best, df, scope)
            if badges:
                st.markdown("**🏷️ Perzentil-Badges**")
                for b in badges:
                    st.write(f"🏷️ {b}")
        with c2:
            soll_label = f"Referenz: {meta['reference']}" if meta["reference"] else "SOLL-Profil"
            st.pyplot(radar_chart(top.head(1), meta["soll_vector"], soll_label))

        st.markdown("### 📋 Top 5 Kandidaten")
        table = top[["long_name", "age", "player_positions", "club_name", "overall", "potential", "value_eur",
                     "similarity_%", "tactical_fit", "malocher_index", "roi_score", "scouting_score", "near_miss"]].copy()
        table["value_eur"] = table["value_eur"] / 1e6
        table = table.rename(columns={
            "long_name": "Spieler", "age": "Alter", "player_positions": "Position", "club_name": "Verein",
            "overall": "OVR", "potential": "POT", "value_eur": "Marktwert (Mio. €)",
            "similarity_%": "Ähnlichkeit %", "tactical_fit": "Tactical Fit", "malocher_index": "Malocher",
            "roi_score": "ROI", "scouting_score": "Scouting Score", "near_miss": "Toleranz-Treffer",
        })
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"Marktwert (Mio. €)": st.column_config.NumberColumn(format="%.2f")})
        cols = st.columns(len(top))
        for i, (_, r) in enumerate(top.iterrows()):
            saved = r["player_id"] in st.session_state["shortlist"]
            if cols[i].button("✓ Gespeichert" if saved else f"⭐ {r['short_name']}", key=f"sv_{r['player_id']}"):
                toggle_shortlist(r["player_id"])
                st.rerun()

        st.markdown("### 💎 Hidden Gems (höchster ROI unter den Kandidaten)")
        gems = results[results["potential_growth"] >= 5].sort_values(
            ["roi_score", "similarity_%"], ascending=False).head(5)
        if gems.empty:
            st.caption("Keine Hidden Gems unter den aktuellen Filtern.")
        else:
            g = gems[["long_name", "age", "overall", "potential", "value_eur", "similarity_%", "roi_score"]].copy()
            g["value_eur"] = (g["value_eur"] / 1e6).round(2)
            st.dataframe(g.rename(columns={"long_name": "Spieler", "age": "Alter", "overall": "OVR",
                                           "potential": "POT", "value_eur": "Marktwert (Mio. €)",
                                           "similarity_%": "Ähnlichkeit %", "roi_score": "ROI"}),
                         hide_index=True, width="stretch")

        st.markdown("### 🥊 Vergleich (Radar-Chart)")
        sel = st.multiselect("Spieler auswählen", top["long_name"].tolist(),
                             default=top["long_name"].tolist()[:3], max_selections=5)
        if len(sel) >= 2:
            st.pyplot(radar_chart(top[top["long_name"].isin(sel)], meta["soll_vector"], soll_label))

        st.markdown(f"### 📝 KI-Scouting-Bericht für {club}")
        st.caption("Text von Gemini, ausschließlich auf Basis der Tabelle oben. Bitte vor Weitergabe prüfen.")
        ctx_cols = ["long_name", "age", "player_positions", "club_name", "overall", "potential", "value_eur",
                    "similarity_%", "tactical_fit", "malocher_index", "roi_score", "pace", "shooting",
                    "passing", "dribbling", "defending", "physic"]
        report_prompt = f"""Du bist Chef-Scout bei {club}. Anfrage: "{user_prompt}"
Taktischer Fokus: {', '.join(meta['labels'])}

Daten der Top-Kandidaten (EA SPORTS FC 26 Ratings, Marktwert in Euro):
{top[ctx_cols].to_string(index=False)}

Schreibe einen kurzen, sachlichen Scouting-Bericht:
1. Kurzfazit  2. Passung des Top-Kandidaten  3. Vergleich mit den anderen
4. Potenzial und Preis-Leistung  5. Risiken / offene Punkte  6. Nächste Schritte
Verwende ausschließlich die Zahlen aus der Tabelle. Keine Angaben zu Verletzungen, Gehalt, Ablöse,
Spielpraxis oder Charakter, die nicht in den Daten stehen. Nenne Zahlen exakt wie in der Tabelle."""
        # Bericht nur neu erzeugen, wenn sich Anfrage oder Kandidaten ändern (spart API-Aufrufe)
        rep_key = (user_prompt, tuple(top["player_id"]))
        if st.session_state.get("report_key") != rep_key:
            st.session_state["report"] = core.generate_text(client, report_prompt)
            st.session_state["report_key"] = rep_key
        report, rep_err = st.session_state["report"]
        if report:
            st.markdown(report)
            try:
                safe_club = re.sub(r"\W+", "_", club)
                st.download_button("📄 Bericht als PDF", create_pdf_report(club, user_prompt, report, top),
                                   f"Scouting_Bericht_{safe_club}.pdf", "application/pdf")
            except Exception as err:
                st.warning(f"PDF-Erstellung fehlgeschlagen: {err}")
        else:
            st.warning(f"Bericht konnte nicht erzeugt werden: {rep_err}")
else:
    st.info("Starte eine Analyse oder nutze ein Beispiel.")

# ---------------------------------------------------------
# Chat
# ---------------------------------------------------------
st.divider()
st.subheader("💬 Frage den Malocher Scout")
for q, a in st.session_state["chat_history"]:
    st.chat_message("user").write(q)
    st.chat_message("assistant").write(a)

question = st.chat_input("z. B. Passt Spieler X zu Schalke?")
if question:
    st.chat_message("user").write(question)
    ql = question.lower()
    # Spielererkennung: vollständiger Name vor Kurzname vor Nachname (>= 5 Zeichen)
    hits = df[df["long_name"].str.lower().apply(lambda n: n in ql)]
    if hits.empty:
        hits = df[df["short_name"].str.lower().apply(lambda n: len(n) >= 5 and n in ql)]
    if hits.empty:
        tokens = set(re.findall(r"\w{5,}", ql))
        last = df["long_name"].str.split().str[-1].str.lower()
        hits = df[last.isin(tokens)]
    hits = hits.sort_values("overall", ascending=False).head(3)
    player_ctx = hits[["long_name", "age", "player_positions", "club_name", "overall", "potential",
                       "value_eur", "malocher_index", "roi_score", *core.SKILL_COLUMNS]].to_string(index=False) \
        if not hits.empty else "Kein Spieler aus der Datenbank erkannt."
    tm = st.session_state.get("top_matches")
    top_ctx = tm[["long_name", "age", "overall", "potential", "value_eur", "malocher_index",
                  "roi_score"]].to_string(index=False) if tm is not None else "Noch keine Suche durchgeführt."
    chat_prompt = f"""Du bist der "Malocher Scout", ein datengestützter Scout. Frage: "{question}"
Spieler aus der Datenbank (EA SPORTS FC 26 Ratings):
{player_ctx}
Aktuelle Suchergebnisse:
{top_ctx}
Antworte sachlich auf Deutsch und nur auf Basis dieser Daten. Wenn die Daten die Frage nicht beantworten,
sage das. Erfinde keine Angaben zu Verletzungen, Gehalt, Ablöse oder Spielpraxis."""
    reply, err = core.generate_text(client, chat_prompt)
    if reply:
        st.session_state["chat_history"].append((question, reply))
        st.rerun()
    else:
        st.error(f"Keine Antwort: {err}")
