"""
Evaluation des Malocher Scouts.

FF1  Extraktion: Precision, Recall, F1 je Feld gegen den Gold-Standard (testset.json),
     Schema-Validitätsrate und Latenz; Vergleich mit Schema (v09) vs. ohne Schema (v08-Verfahren).
FF2  Ranking: Precision@5 der End-to-End-Empfehlung gegen die harten Kriterien des
     Gold-Standards sowie Vergleich Similarity-Ranking vs. starrer Filter (sortiert nach OVR).
FF3  Berichte: exportiert KI-Berichte zur manuellen Prüfung auf nicht belegte Aussagen.

Aufruf (im Repo-Ordner, GEMINI_API_KEY als Umgebungsvariable):
    python evaluation/evaluate.py --runs 3 --reports 10
    python evaluation/evaluate.py --offline        # ohne API, Gold als Vorhersage (Plausibilitätstest)
Ergebnisse: evaluation/results/*.csv und summary.md
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scout_core as core  # noqa: E402

FIELDS = ["club_name", "positions", "max_age", "max_value_eur", "min_overall", "min_potential",
          "preferred_foot", "similar_to_player", "tactical_focus"]
LIST_FIELDS = {"positions", "tactical_focus"}


def _norm(s):
    return " ".join(str(s).lower().replace("fc", "").replace("1.", "").replace(".", "").split())


def _match_scalar(field, pred, gold, df):
    if field == "club_name":
        a, b = _norm(pred), _norm(gold)
        return a in b or b in a
    if field == "similar_to_player":
        p, g = core.find_player(df, pred), core.find_player(df, gold)
        return p is not None and g is not None and p["player_id"] == g["player_id"]
    if field == "max_value_eur":
        return abs(float(pred) - float(gold)) <= 0.01 * float(gold) + 1
    return pred == gold


def field_counts(pred: dict, gold: dict, df) -> dict:
    """TP/FP/FN je Feld (Slot-Filling-Logik; Listen elementweise)."""
    out = {}
    for f in FIELDS:
        p, g = pred.get(f), gold.get(f)
        if f in LIST_FIELDS:
            ps, gs = set(p or []), set(g or [])
            out[f] = (len(ps & gs), len(ps - gs), len(gs - ps))
        else:
            p_set, g_set = p is not None, g is not None
            if p_set and g_set:
                ok = _match_scalar(f, p, g, df)
                out[f] = (1, 0, 0) if ok else (0, 1, 1)
            else:
                out[f] = (0, int(p_set), int(g_set))
    return out


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f = 2 * p * r / (p + r) if p and r and not np.isnan(p) and not np.isnan(r) else np.nan
    return p, r, f


def gold_relevant_ids(df, gold_q: core.ScoutQuery) -> set:
    gq, _ = core.apply_club_defaults(gold_q)
    return set(core.hard_filter(df, gq, 0.0)["player_id"])


def ranking_eval(df, case, pred_q: core.ScoutQuery) -> dict:
    gold_q = core.ScoutQuery.model_validate(case["gold"])
    relevant = gold_relevant_ids(df, gold_q)
    pq, _ = core.apply_club_defaults(pred_q)
    res = core.rank_players(df, pq, case["query"])["results"].head(5)
    p_at_5 = np.mean([pid in relevant for pid in res["player_id"]]) if len(res) else np.nan

    # Vergleich auf Basis der Gold-Parameter: starrer Filter (Top-5 nach OVR) vs. Similarity-Ranking
    gq, _ = core.apply_club_defaults(gold_q)
    sim = core.rank_players(df, gq, case["query"])
    sim_all = sim["results"]
    sim_top = sim_all.head(5)
    base_top = sim_all.sort_values("overall", ascending=False).head(5) if len(sim_all) else sim_all
    tol = core.rank_players(df, gq, case["query"], tolerance=0.10)["results"].head(10)
    return {
        "id": case["id"], "p_at_5": p_at_5, "n_relevant": len(relevant),
        "sim_top5_similarity": sim_top["similarity_%"].mean() if len(sim_top) else np.nan,
        "filter_top5_similarity": base_top["similarity_%"].mean() if len(base_top) else np.nan,
        "sim_top5_tactical_fit": sim_top["tactical_fit"].mean() if len(sim_top) else np.nan,
        "filter_top5_tactical_fit": base_top["tactical_fit"].mean() if len(base_top) else np.nan,
        "sim_top5_value_mio": sim_top["value_eur"].mean() / 1e6 if len(sim_top) else np.nan,
        "filter_top5_value_mio": base_top["value_eur"].mean() / 1e6 if len(base_top) else np.nan,
        "overlap_top5": len(set(sim_top["player_id"]) & set(base_top["player_id"])),
        "near_miss_in_top10_tol10": int(tol["near_miss"].sum()) if len(tol) else 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1, help="Durchläufe je Anfrage (Konsistenz)")
    ap.add_argument("--modes", default="schema,plain")
    ap.add_argument("--reports", type=int, default=0, help="Anzahl KI-Berichte zur manuellen Prüfung")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--pause", type=float, default=4.0, help="Sekunden zwischen API-Aufrufen (Rate-Limit)")
    ap.add_argument("--model", default=os.environ.get("GEMINI_MODEL", core.DEFAULT_MODEL),
                    help="Bevorzugtes Gemini-Modell (Fallbacks siehe scout_core)")
    ap.add_argument("--data", default=str(ROOT / "FC26_20250921.csv"))
    args = ap.parse_args()

    cases = json.loads((Path(__file__).parent / "testset.json").read_text(encoding="utf-8"))
    df = core.load_data(args.data)
    outdir = Path(__file__).parent / "results"
    outdir.mkdir(exist_ok=True)

    client = None
    if not args.offline:
        from google import genai
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            sys.exit("GEMINI_API_KEY fehlt (Umgebungsvariable setzen).")
        client = genai.Client(api_key=key)

    rows, field_rows, rank_rows = [], [], []
    modes = ["gold"] if args.offline else args.modes.split(",")
    for mode in modes:
        for run in range(1, args.runs + 1):
            for case in cases:
                if mode == "gold":
                    res = {"query": core.ScoutQuery.model_validate(case["gold"]), "valid": True,
                           "raw": json.dumps(case["gold"]), "error": None, "model": "gold", "latency_s": 0}
                else:
                    # Nur das gewählte Modell (kein Fallback), damit die Messung ein Modell betrifft.
                    # API-Fehler (Quota 429, Überlast 503) werden mit Pause wiederholt und getrennt
                    # von Schema-Fehlern gezählt.
                    for attempt in range(6):
                        time.sleep(args.pause)
                        res = core.extract_query(client, case["query"], use_schema=(mode == "schema"),
                                                 models=[args.model])
                        if res["raw"] is not None:
                            break
                        time.sleep(10 * (attempt + 1))
                pred = res["query"].model_dump(exclude_none=True) if res["valid"] else {}
                api_error = res["raw"] is None
                rows.append({"mode": mode, "run": run, "id": case["id"], "query": case["query"],
                             "api_error": api_error, "valid": res["valid"], "model": res["model"], "latency_s": res["latency_s"],
                             "raw": res["raw"], "error": res["error"],
                             "pred": json.dumps(pred, ensure_ascii=False),
                             "gold": json.dumps(case["gold"], ensure_ascii=False)})
                if api_error:
                    print(f"[{mode} {run}] #{case['id']:>2} API-Fehler: {(res['error'] or '')[:80]}", flush=True)
                    continue
                for f, (tp, fp, fn) in field_counts(pred, case["gold"], df).items():
                    field_rows.append({"mode": mode, "run": run, "id": case["id"], "field": f,
                                       "tp": tp, "fp": fp, "fn": fn})
                if mode in ("schema", "gold") and run == 1 and res["valid"]:
                    rank_rows.append(ranking_eval(df, case, res["query"]))
                print(f"[{mode} {run}] #{case['id']:>2} valid={res['valid']}", flush=True)

    runs = pd.DataFrame(rows)
    fields = pd.DataFrame(field_rows)
    ranks = pd.DataFrame(rank_rows)
    runs.to_csv(outdir / "extraction_runs.csv", index=False)
    fields.to_csv(outdir / "field_counts.csv", index=False)
    ranks.to_csv(outdir / "ranking.csv", index=False)

    agg = fields.groupby(["mode", "field"])[["tp", "fp", "fn"]].sum().reset_index()
    agg[["precision", "recall", "f1"]] = agg.apply(lambda r: pd.Series(prf(r.tp, r.fp, r.fn)), axis=1)
    micro = fields.groupby("mode")[["tp", "fp", "fn"]].sum().reset_index()
    micro[["precision", "recall", "f1"]] = micro.apply(lambda r: pd.Series(prf(r.tp, r.fp, r.fn)), axis=1)
    ok = runs[~runs["api_error"]]
    validity = ok.groupby("mode").agg(valid_rate=("valid", "mean"), latency_median_s=("latency_s", "median"),
                                      n=("valid", "size")).reset_index()
    validity = validity.merge(runs.groupby("mode")["api_error"].sum().rename("api_errors").reset_index(), on="mode")
    # Konsistenz: Anteil der Anfragen mit identischer Ausgabe über alle Läufe
    consist = (ok.groupby(["mode", "id"])["pred"].nunique() == 1).groupby("mode").mean().rename("consistency")
    agg.to_csv(outdir / "metrics_per_field.csv", index=False)

    with open(outdir / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Evaluation Malocher Scout\n\n")
        fh.write(f"Testfälle: {len(cases)}, Läufe je Modus: {args.runs}, Modell: {args.model}\n\n")
        fh.write("## Schema-Validität und Latenz\n\n" + validity.merge(consist, on="mode", how="left").to_markdown(index=False) + "\n\n")
        fh.write("## Extraktion gesamt (micro)\n\n" + micro.round(3).to_markdown(index=False) + "\n\n")
        fh.write("## Extraktion je Feld\n\n" + agg.round(3).to_markdown(index=False) + "\n\n")
        if len(ranks):
            fh.write("## Ranking\n\n")
            fh.write(f"- Precision@5 (Mittel): {ranks.p_at_5.mean():.3f}\n")
            fh.write(f"- Ø Profil-Ähnlichkeit Top-5: Similarity-Ranking {ranks.sim_top5_similarity.mean():.1f} % "
                     f"vs. Filter nach OVR {ranks.filter_top5_similarity.mean():.1f} %\n")
            fh.write(f"- Ø Tactical Fit Top-5: {ranks.sim_top5_tactical_fit.mean():.1f} vs. {ranks.filter_top5_tactical_fit.mean():.1f}\n")
            fh.write(f"- Ø Marktwert Top-5 (Mio. €): {ranks.sim_top5_value_mio.mean():.2f} vs. {ranks.filter_top5_value_mio.mean():.2f}\n")
            fh.write(f"- Ø Überschneidung der Top-5: {ranks.overlap_top5.mean():.2f} von 5\n")
            fh.write(f"- Toleranz-Treffer (10 %) in Top-10: {ranks.near_miss_in_top10_tol10.sum()} gesamt\n")
    print((outdir / "summary.md").read_text(encoding="utf-8"))

    if args.reports and client:
        rep_dir = outdir / "reports"
        rep_dir.mkdir(exist_ok=True)
        for case in cases[: args.reports]:
            q, _ = core.apply_club_defaults(core.ScoutQuery.model_validate(case["gold"]))
            top = core.rank_players(df, q, case["query"])["results"].head(5)
            cols = ["long_name", "age", "player_positions", "club_name", "overall", "potential", "value_eur",
                    "similarity_%", "tactical_fit", "malocher_index", "roi_score", *core.SKILL_COLUMNS]
            prompt = (f'Du bist Chef-Scout. Anfrage: "{case["query"]}"\nDaten der Top-Kandidaten:\n'
                      f"{top[cols].to_string(index=False)}\nSchreibe einen kurzen, sachlichen Scouting-Bericht. "
                      "Verwende ausschließlich die Zahlen aus der Tabelle.")
            text = None
            for attempt in range(6):
                time.sleep(args.pause)
                text, _ = core.generate_text(client, prompt, [args.model])
                if text:
                    break
                time.sleep(10 * (attempt + 1))
            (rep_dir / f"bericht_{case['id']:02d}.md").write_text(
                f"# Fall {case['id']}\n\n## Daten\n\n```\n{top[cols].to_string(index=False)}\n```\n\n"
                f"## Bericht\n\n{text}\n\n## Prüfung (manuell)\n\n- Aussagen gesamt:\n- davon durch Daten belegt:\n"
                "- nicht belegt / falsch:\n", encoding="utf-8")
        print(f"{args.reports} Berichte in {rep_dir} zur manuellen Prüfung abgelegt.")


if __name__ == "__main__":
    main()
