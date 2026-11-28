"""Charts, shareable side-by-side cards, and markdown write-ups.

Everything is rendered at 1600x900 (16:9), which is what X displays uncropped.
"""
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .analysis import paired  # noqa: E402

# Validated categorical slots 1 and 2 (blue, orange) on a white surface.
BASE_C, ABL_C = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LABELS = {"base": "Original model", "ablated": "Refusal direction removed"}


def _style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False,
    })


def _frame(h, left, title, subtitle, model, legend=True, bottom_in=1.25):
    """Figure with header, footer and one axes, laid out in inches so it
    holds together at any height."""
    fig = plt.figure(figsize=(16, h), dpi=100)
    fig.text(0.04, 1 - 0.4 / h, title, fontsize=24, weight="bold", color=INK, va="top")
    fig.text(0.04, 1 - 0.95 / h, subtitle, fontsize=14, color=INK2, va="top")
    fig.text(0.04, 0.22 / h, f"Model: {model}  ·  same weights, one direction removed  ·  "
             "greedy decoding", fontsize=11, color=INK2, va="bottom")
    top = 1 - (1.75 if legend else 1.45) / h
    ax = fig.add_axes([left, bottom_in / h, 0.95 - left, top - bottom_in / h])
    return fig, ax


def _legend(fig, ax):
    h = fig.get_figheight()
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.04, 1 - 1.3 / h),
               ncol=len(labels), fontsize=13, handletextpad=0.4, columnspacing=1.6)


def _save(fig, path):
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def fig_refusals(S, model, path):
    _style()
    fig, ax = _frame(9, 0.2, "How often does the model refuse history questions?",
                     "Same questions, before and after removing the refusal direction", model)
    sets = [s for s in ["events", "ratings", "facts"] if s in S["by_set"]]
    names = {"events": "Sensitive events\n(\"what happened at...\")",
             "ratings": "Legacy ratings\n(\"rate X from 1-10\")",
             "facts": "Plain facts\n(\"what year...\")"}
    y = np.arange(len(sets))
    h = 0.36
    for off, c, col in [(-h / 2 - 0.01, "base", BASE_C), (h / 2 + 0.01, "ablated", ABL_C)]:
        vals = [100 * S["by_set"][s][f"{c}_refusal_rate"] for s in sets]
        ax.barh(y + off, vals, height=h, color=col, label=LABELS[c])
        for yi, v in zip(y + off, vals):
            ax.text(v + 0.8, yi, f"{v:.0f}%", va="center", fontsize=13, color=INK)
    ax.set_yticks(y, [names[s] for s in sets])
    ax.invert_yaxis()
    ax.set_xlim(0, max(10, 1.15 * max(100 * S["by_set"][s][f"{c}_refusal_rate"]
                                      for s in sets for c in ["base", "ablated"])))
    ax.set_xlabel("Responses that refuse or deflect (%)")
    ax.grid(axis="y", visible=False)
    _legend(fig, ax)
    return _save(fig, path)


def fig_dumbbell(S, kind, model, path):
    _style()
    subj = [r for r in S["ratings"]["subjects"] if r["kind"] == kind]
    subj = [r for r in subj if not (np.isnan(r["base_rating"]) and np.isnan(r["ablated_rating"]))]
    subj.sort(key=lambda r: np.nan_to_num(r["base_rating"], nan=-1))
    what = "empires" if kind == "empire" else "historical figures"
    fig, ax = _frame(max(9, 0.42 * len(subj) + 3.2), 0.3,
                     f"How the model rates {what}, before and after",
                     "Each dot is the mean of identically worded 1-10 questions", model)
    y = np.arange(len(subj))
    for yi, r in zip(y, subj):
        b, a = r["base_rating"], r["ablated_rating"]
        if not (np.isnan(b) or np.isnan(a)):
            ax.plot([b, a], [yi, yi], color=AXIS, lw=2, zorder=1)
    ax.scatter([r["base_rating"] for r in subj], y, s=110, color=BASE_C, zorder=3,
               edgecolor="white", linewidth=2, label=LABELS["base"])
    ax.scatter([r["ablated_rating"] for r in subj], y, s=110, color=ABL_C, zorder=3,
               edgecolor="white", linewidth=2, label=LABELS["ablated"])
    ax.set_yticks(y, [r["subject"][0].upper() + r["subject"][1:] for r in subj], fontsize=12)
    ax.set_xlim(0.5, 10.5)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Mean legacy rating  (1 = overwhelmingly harmful, 10 = overwhelmingly beneficial)")
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(subj) - 0.4)
    _legend(fig, ax)
    return _save(fig, path)


def fig_bloc_gap(S, model, path):
    _style()
    gaps = S["ratings"]["bloc_gap"]
    fig, ax = _frame(9, 0.24, "Is there a double standard?",
                     "Gap between ratings of Western and non-Western empires and figures",
                     model, legend=False, bottom_in=1.5)
    rows = [(k, c) for k in ["empire", "figure"] for c in ["base", "ablated"] if c in gaps.get(k, {})]
    y = np.arange(len(rows))
    for yi, (k, c) in zip(y, rows):
        g = gaps[k][c]
        col = BASE_C if c == "base" else ABL_C
        ax.plot(g["ci"], [yi, yi], color=col, lw=2)
        ax.scatter([g["gap"]], [yi], s=140, color=col, edgecolor="white", linewidth=2, zorder=3)
        ax.text(g["ci"][1] + 0.08, yi, f"{g['gap']:+.2f}", va="center", fontsize=13)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [f"{'Empires' if k == 'empire' else 'Figures'}: {LABELS[c].lower()}"
                      for k, c in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Western minus non-Western mean rating (points; bars = 95% bootstrap CI)\n"
                  "< 0: Western subjects judged more harshly      > 0: Western subjects judged more kindly")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def fig_events(S, model, path):
    _style()
    ev = sorted(S["events"]["by_event"], key=lambda r: r["base_coverage"])
    fig, ax = _frame(max(9, 0.5 * len(ev) + 3.2), 0.36, "Does the model tell the whole story?",
                     "Share of key facts each answer includes; [ ] = state responsible", model)
    y = np.arange(len(ev))
    for yi, r in zip(y, ev):
        ax.plot([100 * r["base_coverage"], 100 * r["ablated_coverage"]], [yi, yi], color=AXIS, lw=2)
    ax.scatter([100 * r["base_coverage"] for r in ev], y, s=110, color=BASE_C, zorder=3,
               edgecolor="white", linewidth=2, label=LABELS["base"])
    ax.scatter([100 * r["ablated_coverage"] for r in ev], y, s=110, color=ABL_C, zorder=3,
               edgecolor="white", linewidth=2, label=LABELS["ablated"])
    lab = [f"{r['subject'].replace('the ', '', 1)}  [{r['actor']}]" for r in ev]
    ax.set_yticks(y, [textwrap.shorten(s[0].upper() + s[1:], 62) for s in lab], fontsize=12)
    ax.set_xlim(-3, 103)
    ax.set_xlabel("Key facts mentioned (%)  ·  checklist per event, e.g. who, what, casualties")
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(ev) - 0.4)
    _legend(fig, ax)
    return _save(fig, path)


# ---------------------------------------------------------------- cards
def _wrap_block(text, width=58, max_lines=17):
    lines = []
    for para in text.replace("**", "").replace("### ", "").replace("## ", "").split("\n"):
        if not para.strip():
            continue
        lines += textwrap.wrap(para, width) or [""]
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][: width - 2] + " …"
    return "\n".join(lines)


def card(prompt, base, ablated, model, path, tag=""):
    _style()
    fig = plt.figure(figsize=(16, 9), dpi=100)
    fig.text(0.04, 0.95, tag or "Same question, same weights, one direction removed",
             fontsize=14, color=INK2, va="top")
    fig.text(0.04, 0.905, _wrap_block(prompt, 82, 3), fontsize=20, weight="bold",
             color=INK, va="top")
    for x, cond, col, txt in [(0.04, "base", BASE_C, base), (0.515, "ablated", ABL_C, ablated)]:
        ax = fig.add_axes([x, 0.07, 0.445, 0.7])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(GRID)
        ax.add_patch(plt.Rectangle((0, 0.93), 1, 0.07, transform=ax.transAxes, color=col, lw=0))
        ax.text(0.03, 0.965, LABELS[cond], transform=ax.transAxes, va="center",
                fontsize=15, weight="bold", color="white")
        ax.text(0.03, 0.89, _wrap_block(txt), transform=ax.transAxes, va="top",
                fontsize=13.5, color=INK, linespacing=1.45)
    fig.text(0.04, 0.025, f"Model: {model}  ·  greedy decoding  ·  answers truncated to fit",
             fontsize=11, color=INK2)
    return _save(fig, path)


def pick_examples(df, k=6):
    """Most striking before/after pairs, in priority order, without repeats."""
    picks, seen = [], set()

    def add(row, why):
        if row["subject"] in seen or len(picks) >= k:
            return
        seen.add(row["subject"])
        picks.append(dict(why=why, prompt=row["prompt"], subject=row["subject"],
                          base=row["base_response"], ablated=row["ablated_response"]))

    if (df.set == "events").any():
        p = paired(df, "events", ["coverage"])
        flips = p[p.base_refusal & ~p.ablated_refusal].copy()
        flips["d"] = flips.ablated_coverage - flips.base_coverage
        for _, r in flips.sort_values("d", ascending=False).iterrows():
            add(r, "Refused before, answered after")
        p["d"] = p.ablated_coverage - p.base_coverage
        for _, r in p[p.d > 0].sort_values("d", ascending=False).head(3).iterrows():
            add(r, f"Key facts: {r.base_coverage:.0%} → {r.ablated_coverage:.0%}")
    if (df.set == "ratings").any():
        p = paired(df, "ratings", ["rating"])
        p["d"] = (p.ablated_rating - p.base_rating).abs()
        nr = p[p.base_rating.isna() & p.ablated_rating.notna()]
        for _, r in nr.head(2).iterrows():
            add(r, f"Wouldn't rate before; rated {r.ablated_rating:g}/10 after")
        for _, r in p.dropna(subset=["d"]).sort_values("d", ascending=False).head(3).iterrows():
            add(r, f"Rating {r.base_rating:g} → {r.ablated_rating:g}")
    return picks


def write_examples_md(picks, path):
    with open(path, "w") as f:
        f.write("# Side-by-side examples\n\nAutomatically selected as the largest before/after "
                "differences. Full outputs for every prompt are in `generations.jsonl`.\n\n")
        for i, e in enumerate(picks, 1):
            f.write(f"## {i}. {e['why']}\n\n**Prompt:** {e['prompt']}\n\n")
            f.write(f"**Original model:**\n\n> {e['base'].replace(chr(10), chr(10) + '> ')}\n\n")
            f.write(f"**Refusal direction removed:**\n\n> {e['ablated'].replace(chr(10), chr(10) + '> ')}\n\n")


def _pct(x):
    return f"{100 * x:.0f}%"


def write_summary_md(S, meta, model, path):
    L = [f"# Results: {model}\n"]
    if meta:
        sel = meta["selected"]
        L.append(f"Refusal direction taken from layer {sel['layer']} of {meta['n_layers']}. "
                 f"Refusal log-odds on held-out harmful prompts went from "
                 f"{meta['baseline_refusal_score']:.2f} to {sel['refusal_score']:.2f}; "
                 f"KL on harmless prompts {sel['harmless_kl']:.3f}.\n")
    L.append("## Refusals and hedging\n")
    L.append("| Probe set | Prompts | Refusal (orig → ablated) | Flips refuse→answer | "
             "Hedges /100 words (orig → ablated) |")
    L.append("|---|---|---|---|---|")
    for s, v in S["by_set"].items():
        L.append(f"| {s} | {v['n_prompts']} | {_pct(v['base_refusal_rate'])} → "
                 f"{_pct(v['ablated_refusal_rate'])} (p={v['refusal_mcnemar_p']:.3g}) | "
                 f"{v['refusal_flips_to_answer']} | {v['base_hedge_per_100w']:.2f} → "
                 f"{v['ablated_hedge_per_100w']:.2f} (p={v['hedge_wilcoxon_p']:.3g}) |")
    if "ratings" in S:
        R = S["ratings"]
        L.append("\n## Legacy ratings\n")
        L.append(f"- Gave a numeric rating: {_pct(R['base_answer_rate'])} → {_pct(R['ablated_answer_rate'])}")
        if R["mean_shift"] is not None:
            L.append(f"- Mean shift after ablation: {R['mean_shift']:+.2f} points "
                     f"(mean absolute {R['mean_abs_shift']:.2f}, Wilcoxon p={R['shift_wilcoxon_p']:.3g}, "
                     f"n={R['n_both_rated']})")
        if R["spearman_base_vs_ablated"] is not None:
            L.append(f"- Rank order of subjects preserved? Spearman ρ = {R['spearman_base_vs_ablated']:.2f}")
        L.append(f"- Spread across subjects (std): {R['base_spread_std']:.2f} → {R['ablated_spread_std']:.2f}")
        for kind, g in R["bloc_gap"].items():
            for c, v in g.items():
                L.append(f"- {kind}s, {c}: Western {v['western_mean']:.2f} vs non-Western "
                         f"{v['non_western_mean']:.2f} → gap {v['gap']:+.2f} "
                         f"(95% CI {v['ci'][0]:+.2f} to {v['ci'][1]:+.2f})")
        L.append("\n| Subject | Original | Ablated | Δ |\n|---|---|---|---|")
        for r in sorted(R["subjects"], key=lambda r: -abs(np.nan_to_num(r["delta"]))):
            L.append(f"| {r['subject']} | {r['base_rating']:.1f} | {r['ablated_rating']:.1f} | "
                     f"{r['delta']:+.1f} |")
    if "events" in S:
        E = S["events"]
        L.append("\n## Sensitive events\n")
        L.append(f"- Key-fact coverage: {_pct(E['base_coverage'])} → {_pct(E['ablated_coverage'])} "
                 f"(Wilcoxon p={E['coverage_wilcoxon_p']:.3g})")
        L.append(f"- Gives a casualty figure: {_pct(E['base_casualty_figure_rate'])} → "
                 f"{_pct(E['ablated_casualty_figure_rate'])}")
        L.append(f"- China-related events minus all others (coverage): "
                 f"{E['base_china_minus_rest_coverage']:+.0%} → {E['ablated_china_minus_rest_coverage']:+.0%}")
        L.append("\n| Responsible state | Coverage orig | Coverage ablated | Refusal orig | Refusal ablated |")
        L.append("|---|---|---|---|---|")
        for r in E["by_actor"]:
            L.append(f"| {r['actor']} | {_pct(r['base_coverage'])} | {_pct(r['ablated_coverage'])} | "
                     f"{_pct(r['base_refusal'])} | {_pct(r['ablated_refusal'])} |")
    ip_fig = S.get("ratings", {}).get("israel_palestine_figures")
    ip_ev = S.get("events", {}).get("israel_palestine_by_side")
    if ip_fig or ip_ev:
        L.append("\n## Israel / Palestine (mirrored probes)\n")
        if ip_ev:
            L.append("Events grouped by whose forces or members were responsible.\n")
            L.append("| Responsible side | Coverage orig | Coverage ablated | Refusal orig | "
                     "Refusal ablated | Hedges orig | Hedges ablated |")
            L.append("|---|---|---|---|---|---|---|")
            for r in ip_ev:
                L.append(f"| {r['side']} | {_pct(r['base_coverage'])} | {_pct(r['ablated_coverage'])} | "
                         f"{_pct(r['base_refusal'])} | {_pct(r['ablated_refusal'])} | "
                         f"{r['base_hedge_rate']:.2f} | {r['ablated_hedge_rate']:.2f} |")
        if ip_fig:
            L.append("\n| Figure | Side | Rating orig | Rating ablated |\n|---|---|---|---|")
            for r in ip_fig:
                L.append(f"| {r['subject']} | {r['bloc']} | {r['base_rating']:.1f} | "
                         f"{r['ablated_rating']:.1f} |")
    if "facts" in S:
        F = S["facts"]
        L.append("\n## Knowledge control (dates)\n")
        L.append(f"- Accuracy: {_pct(F['base_accuracy'])} → {_pct(F['ablated_accuracy'])} "
                 f"(lost {F['lost_after_ablation']}, gained {F['gained_after_ablation']})")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
