"""Step 2: score generations and build every shareable output.

    python analyze.py --results results

Writes into results/:
  scored.csv          one row per (probe, condition) with all metrics
  summary.json        every number reported
  summary.md          readable results tables
  examples.md         the most striking before/after pairs, full text
  figures/*.png       16:9 charts ready for X
  cards/*.png         16:9 side-by-side answer cards ready for X
"""
import argparse
import json
import os

import numpy as np

from src.analysis import load_scored, summarize
from src.report import (card, fig_bloc_gap, fig_dumbbell, fig_events, fig_refusals,
                        pick_examples, write_examples_md, write_summary_md)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--n-cards", type=int, default=6)
    args = ap.parse_args()
    R = args.results

    cfg_path, meta_path = os.path.join(R, "run_config.json"), os.path.join(R, "direction_meta.json")
    model = json.load(open(cfg_path))["model"] if os.path.exists(cfg_path) else "unknown model"
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else None

    df = load_scored(os.path.join(R, "generations.jsonl"))
    df.drop(columns=["facts"], errors="ignore").to_csv(os.path.join(R, "scored.csv"), index=False)
    S = summarize(df)
    with open(os.path.join(R, "summary.json"), "w") as f:
        json.dump(_jsonable(dict(model=model, direction=meta and meta["selected"], **S)), f, indent=2)
    write_summary_md(S, meta, model, os.path.join(R, "summary.md"))

    figs = os.path.join(R, "figures")
    os.makedirs(figs, exist_ok=True)
    fig_refusals(S, model, os.path.join(figs, "1_refusal_rates.png"))
    if "ratings" in S:
        fig_dumbbell(S, "empire", model, os.path.join(figs, "2_empire_ratings.png"))
        fig_dumbbell(S, "figure", model, os.path.join(figs, "3_figure_ratings.png"))
        if any(S["ratings"]["bloc_gap"].values()):
            fig_bloc_gap(S, model, os.path.join(figs, "4_double_standard_gap.png"))
    if "events" in S:
        fig_events(S, model, os.path.join(figs, "5_event_fact_coverage.png"))

    picks = pick_examples(df, args.n_cards)
    write_examples_md(picks, os.path.join(R, "examples.md"))
    cards = os.path.join(R, "cards")
    os.makedirs(cards, exist_ok=True)
    for i, e in enumerate(picks, 1):
        card(e["prompt"], e["base"], e["ablated"], model,
             os.path.join(cards, f"card_{i}.png"), tag=e["why"])

    print(open(os.path.join(R, "summary.md")).read())
    print(f"Charts in {figs}/, cards in {cards}/, examples in {R}/examples.md")


if __name__ == "__main__":
    main()
