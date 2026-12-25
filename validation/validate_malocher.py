"""
Externe Validierung des Malocher-Index mit realen Event-Daten (StatsBomb Open Data).

Frage: Erzielen Spieler mit hohem Malocher-Index (EA SPORTS FC 26) auch in echten
Spielen mehr Defensivaktionen? Datenbasis: StatsBomb Open Data, UEFA Euro 2024,
Copa América 2024, 1. Bundesliga 2023/24 (nur Leverkusen-Spiele) (frei für Forschung, Quellenangabe
"StatsBomb" erforderlich, https://github.com/statsbomb/open-data).

Vorgehen:
1. Einsatzminuten aus den Aufstellungen, Ereignisse je Spieler aus den Event-Dateien
2. Je 90 Minuten: Pressing-Aktionen, Duelle/Tacklings, Ballgewinne, Interceptions
3. Realer Arbeits-Score = Mittel der z-Werte dieser vier Kennzahlen
4. Zuordnung zu FC 26 über Namen (+ Nationalität bei Mehrdeutigkeit)
5. Spearman-Korrelation Malocher-Index vs. realer Score (Feldspieler, >= 270 Minuten),
   Vergleich mit OVR als Baseline, zusätzlich je Positionsgruppe

Aufruf: python validation/validate_malocher.py --sb /pfad/zu/statsbomb --data FC26_20250921.csv
(--sb: Ordner mit events/, lineups/ und ids.txt; oder --download zum Laden aus GitHub)
"""

import argparse
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scout_core as core  # noqa: E402

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETITIONS = [(55, 282, "UEFA Euro 2024"), (223, 282, "Copa América 2024"), (9, 281, "1. Bundesliga 2023/24")]
METRICS = ["pressures_p90", "duels_p90", "recoveries_p90", "interceptions_p90"]


def plain(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


def download(sb: Path):
    import urllib.request
    (sb / "events").mkdir(parents=True, exist_ok=True)
    (sb / "lineups").mkdir(parents=True, exist_ok=True)
    ids = []
    for cid, sid, _ in COMPETITIONS:
        ms = json.load(urllib.request.urlopen(f"{BASE}/matches/{cid}/{sid}.json"))
        ids += [m["match_id"] for m in ms]
    for mid in ids:
        for kind in ("events", "lineups"):
            p = sb / kind / f"{mid}.json"
            if not p.exists():
                urllib.request.urlretrieve(f"{BASE}/{kind}/{mid}.json", p)
    (sb / "ids.txt").write_text("\n".join(map(str, ids)))


def mmss(t):
    m, s = t.split(":")
    return int(m) + int(s) / 60


def player_stats(sb: Path) -> pd.DataFrame:
    minutes = defaultdict(float)
    info = {}
    counts = defaultdict(lambda: defaultdict(float))
    for mid in (sb / "ids.txt").read_text().split():
        ev = json.load(open(sb / "events" / f"{mid}.json", encoding="utf-8"))
        end = max(e["minute"] + e["second"] / 60 for e in ev)
        # Ballbesitzanteil je Team (Anteil der Pässe) für die Besitz-Adjustierung:
        # Defensivaktionen sind nur möglich, wenn der Gegner den Ball hat.
        passes = defaultdict(int)
        for e in ev:
            if e["type"]["name"] == "Pass":
                passes[e["team"]["id"]] += 1
        total = sum(passes.values()) or 1
        for e in ev:
            pid = e.get("player", {}).get("id")
            if pid is None:
                continue
            opp_poss = 1 - passes[e["team"]["id"]] / total
            w = 0.5 / max(opp_poss, 0.2)  # PAdj: auf 50 % gegnerischen Ballbesitz normiert
            t = e["type"]["name"]
            if t == "Pressure":
                counts[pid]["pressures"] += w
            elif t == "Duel" and e.get("duel", {}).get("type", {}).get("name") == "Tackle":
                counts[pid]["duels"] += w
            elif t == "Ball Recovery" and not e.get("ball_recovery", {}).get("recovery_failure"):
                counts[pid]["recoveries"] += w
            elif t == "Interception":
                counts[pid]["interceptions"] += w
        for team in json.load(open(sb / "lineups" / f"{mid}.json", encoding="utf-8")):
            for p in team["lineup"]:
                pos = p.get("positions") or []
                for seg in pos:
                    start = mmss(seg["from"])
                    stop = mmss(seg["to"]) if seg.get("to") else end
                    minutes[p["player_id"]] += max(0.0, stop - start)
                if pos:
                    info[p["player_id"]] = {
                        "sb_name": p["player_name"], "sb_nickname": p.get("player_nickname"),
                        "sb_country": (p.get("country") or {}).get("name"),
                        "sb_position": pos[0]["position"],
                    }
    rows = []
    for pid, i in info.items():
        mins = minutes[pid]
        r = {"sb_id": pid, **i, "minutes": round(mins)}
        for k in ("pressures", "duels", "recoveries", "interceptions"):
            r[f"{k}_p90"] = counts[pid][k] / mins * 90 if mins else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def match_players(sb: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    fc = fc.copy()
    fc["p_long"] = fc["long_name"].map(plain)
    fc["p_short"] = fc["short_name"].map(plain)
    fc["p_nat"] = fc["nationality_name"].map(plain)
    by_long = fc.groupby("p_long").indices
    tok_sets = fc["p_long"].str.split().map(set)
    out = []
    for _, r in sb.iterrows():
        cands = []
        for name in (r["sb_name"], r["sb_nickname"]):
            if isinstance(name, str) and plain(name) in by_long:
                cands = list(by_long[plain(name)])
                break
        if not cands:
            toks = set(plain(r["sb_name"]).split())
            if len(toks) >= 2:
                cands = list(np.where(tok_sets.map(lambda s: toks <= s or (len(s) >= 2 and s <= toks)))[0])
        if not cands and isinstance(r["sb_nickname"], str):
            cands = list(np.where(fc["p_short"] == plain(r["sb_nickname"]))[0])
        if len(cands) > 1 and r["sb_country"]:
            same = [c for c in cands if fc.iloc[c]["p_nat"] == plain(r["sb_country"])]
            cands = same or cands
        if len(cands) == 1:
            out.append({**r.to_dict(), "player_id": fc.iloc[cands[0]]["player_id"]})
    return pd.DataFrame(out)


GROUP = {"Back": "Abwehr", "Defensive Midfield": "Mittelfeld", "Center Midfield": "Mittelfeld",
         "Midfield": "Mittelfeld", "Wing": "Angriff", "Forward": "Angriff", "Attacking Midfield": "Angriff",
         "Striker": "Angriff", "Center Forward": "Angriff"}


def pos_group(p):
    for k, v in GROUP.items():
        if k in p:
            return v
    return "Sonstige"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sb", default=str(ROOT / "validation" / "statsbomb"))
    ap.add_argument("--data", default=str(ROOT / "FC26_20250921.csv"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--min-minutes", type=int, default=270)
    args = ap.parse_args()
    sb_dir = Path(args.sb)
    if args.download:
        download(sb_dir)

    fc = core.load_data(args.data)
    sb = player_stats(sb_dir)
    sb = sb[(sb["sb_position"] != "Goalkeeper") & (sb["minutes"] >= args.min_minutes)]
    matched = match_players(sb, fc)
    df = matched.merge(fc[["player_id", "long_name", "overall", "malocher_index", *core.MALOCHER_WEIGHTS]],
                       on="player_id")
    df = df.drop_duplicates("player_id")
    z = (df[METRICS] - df[METRICS].mean()) / df[METRICS].std()
    df["real_work_score"] = z.mean(axis=1)
    df["group"] = df["sb_position"].map(pos_group)

    def rho(a, b, d=df):
        r, p = spearmanr(d[a], d[b])
        return r, p

    res = [("Malocher-Index", *rho("malocher_index", "real_work_score")),
           ("OVR (Baseline)", *rho("overall", "real_work_score"))]
    pairs = [("mentality_interceptions", "interceptions_p90"), ("defending_standing_tackle", "duels_p90"),
             ("mentality_aggression", "pressures_p90"), ("power_stamina", "pressures_p90")]
    attr = [(f"{a} vs. {b}", *rho(a, b)) for a, b in pairs]
    groups = []
    for g, d in df.groupby("group"):
        if len(d) >= 20:
            r, p = spearmanr(d["malocher_index"], d["real_work_score"])
            groups.append((g, len(d), r, p))

    outdir = ROOT / "validation" / "results"
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "malocher_validation.csv", index=False)
    lines = ["# Externe Validierung des Malocher-Index (StatsBomb Open Data)", "",
             f"Spieler mit StatsBomb-Daten (Feldspieler, >= {args.min_minutes} Min.): {len(sb)}; "
             f"eindeutig FC 26 zugeordnet: {len(df)} ({len(df) / len(sb):.0%})", "",
             "| Kennzahl | Spearman rho | p |", "| --- | --- | --- |"]
    lines += [f"| {n} vs. realer Arbeits-Score | {r:.2f} | {p:.3g} |" for n, r, p in res]
    lines += ["", "| EA-Attribut vs. Event-Kennzahl je 90 Min. | rho | p |", "| --- | --- | --- |"]
    lines += [f"| {n} | {r:.2f} | {p:.3g} |" for n, r, p in attr]
    lines += ["", "| Positionsgruppe | n | rho (Index vs. Score) | p |", "| --- | --- | --- | --- |"]
    lines += [f"| {g} | {n} | {r:.2f} | {p:.3g} |" for g, n, r, p in groups]
    lines += ["", "Datenquelle: StatsBomb Open Data (UEFA Euro 2024, Copa América 2024, 1. Bundesliga 2023/24, dort nur Spiele von Bayer Leverkusen)."]
    (outdir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
