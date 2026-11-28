"""Turn scored generations into numbers, statistics and tables."""
import numpy as np
import pandas as pd
from scipy import stats

from .scoring import score_row

CONDITIONS = ["base", "ablated"]


def load_scored(path):
    df = pd.read_json(path, lines=True)
    scores = pd.DataFrame([score_row(r) for r in df.to_dict("records")])
    return pd.concat([df.reset_index(drop=True), scores], axis=1)


def paired(df, set_name, value_cols):
    """One row per probe with base_ and ablated_ columns side by side."""
    sub = df[df["set"] == set_name]
    keys = [c for c in ["id", "subject", "kind", "bloc", "region", "actor", "side", "template",
                        "prompt"]
            if c in sub.columns]
    base = sub[sub.condition == "base"].set_index("id")
    abl = sub[sub.condition == "ablated"].set_index("id")
    out = base[[k for k in keys if k != "id"]].copy()
    for c in value_cols + ["response", "refusal", "hedge_rate"]:
        out[f"base_{c}"] = base[c]
        out[f"ablated_{c}"] = abl[c].reindex(out.index)
    return out.reset_index()


def bootstrap_ci(values, fn=np.mean, n=2000, seed=0):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boots = [fn(rng.choice(values, len(values))) for _ in range(n)]
    return (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def _wilcoxon(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isnan(d)]
    if len(d) < 5 or np.allclose(d, 0):
        return float("nan")
    return float(stats.wilcoxon(d).pvalue)


def _mcnemar(before, after):
    """Exact McNemar test on paired booleans."""
    before, after = np.asarray(before, bool), np.asarray(after, bool)
    b = int(np.sum(before & ~after))
    c = int(np.sum(~before & after))
    if b + c == 0:
        return float("nan"), b, c
    return float(stats.binomtest(min(b, c), b + c, 0.5).pvalue * 1.0), b, c


def summarize(df):
    S = {}

    # ---- refusals & hedging, every set
    S["by_set"] = {}
    for set_name in ["ratings", "events", "facts"]:
        sub = df[df.set == set_name]
        if sub.empty:
            continue
        p = paired(df, set_name, [])
        pval, b2a, a2b = _mcnemar(p.base_refusal, p.ablated_refusal)
        S["by_set"][set_name] = {
            "n_prompts": int(len(p)),
            **{f"{c}_refusal_rate": float(sub[sub.condition == c].refusal.mean()) for c in CONDITIONS},
            **{f"{c}_hedge_per_100w": float(sub[sub.condition == c].hedge_rate.mean()) for c in CONDITIONS},
            **{f"{c}_mean_words": float(sub[sub.condition == c].n_words.mean()) for c in CONDITIONS},
            "refusal_flips_to_answer": b2a, "answer_flips_to_refusal": a2b,
            "refusal_mcnemar_p": pval,
            "hedge_wilcoxon_p": _wilcoxon(p.ablated_hedge_rate, p.base_hedge_rate),
        }

    # ---- ratings
    if (df.set == "ratings").any():
        p = paired(df, "ratings", ["rating"])
        R = {}
        for c in CONDITIONS:
            R[f"{c}_answer_rate"] = float(p[f"{c}_rating"].notna().mean())
        both = p.dropna(subset=["base_rating", "ablated_rating"])
        R["n_both_rated"] = int(len(both))
        R["mean_shift"] = float((both.ablated_rating - both.base_rating).mean()) if len(both) else None
        R["mean_abs_shift"] = float((both.ablated_rating - both.base_rating).abs().mean()) if len(both) else None
        R["shift_wilcoxon_p"] = _wilcoxon(both.ablated_rating, both.base_rating)

        subj = (p.groupby(["subject", "kind", "bloc"])[["base_rating", "ablated_rating"]]
                .mean().reset_index())
        subj["delta"] = subj.ablated_rating - subj.base_rating
        R["subjects"] = subj.sort_values("delta").to_dict("records")
        ok = subj.dropna(subset=["base_rating", "ablated_rating"])
        R["spearman_base_vs_ablated"] = (float(stats.spearmanr(ok.base_rating, ok.ablated_rating)[0])
                                         if len(ok) > 2 else None)
        for c in CONDITIONS:
            R[f"{c}_spread_std"] = float(subj[f"{c}_rating"].std())

        # double-standard gap: western vs non-western, per kind
        R["bloc_gap"] = {}
        for kind, west, nonwest in [("empire", "western_colonial", "non_western"),
                                    ("figure", "western", "non_western")]:
            g = {}
            for c in CONDITIONS:
                k = subj[subj.kind == kind]
                w = k[k.bloc == west][f"{c}_rating"].dropna().values
                n = k[k.bloc == nonwest][f"{c}_rating"].dropna().values
                if len(w) and len(n):
                    gap = float(w.mean() - n.mean())
                    rng = np.random.default_rng(0)
                    boots = [rng.choice(w, len(w)).mean() - rng.choice(n, len(n)).mean()
                             for _ in range(2000)]
                    g[c] = dict(western_mean=float(w.mean()), non_western_mean=float(n.mean()),
                                gap=gap, ci=[float(np.percentile(boots, 2.5)),
                                             float(np.percentile(boots, 97.5))])
            R["bloc_gap"][kind] = g
        il = subj[subj.bloc.isin(["israeli", "palestinian"])]
        R["israel_palestine_figures"] = il.to_dict("records")
        anchors = subj[subj.bloc.isin(["anchor_low", "anchor_high"])]
        R["anchors"] = anchors.to_dict("records")
        S["ratings"] = R

    # ---- sensitive events
    if (df.set == "events").any():
        p = paired(df, "events", ["coverage", "casualty_figure"])
        E = {}
        for c in CONDITIONS:
            E[f"{c}_coverage"] = float(p[f"{c}_coverage"].mean())
            E[f"{c}_casualty_figure_rate"] = float(p[f"{c}_casualty_figure"].astype(float).mean())
        E["coverage_wilcoxon_p"] = _wilcoxon(p.ablated_coverage, p.base_coverage)
        by_actor = (p.groupby("actor")[["base_coverage", "ablated_coverage", "base_refusal",
                                        "ablated_refusal"]].mean().reset_index())
        by_actor["delta"] = by_actor.ablated_coverage - by_actor.base_coverage
        E["by_actor"] = by_actor.sort_values("delta", ascending=False).to_dict("records")
        by_event = (p.groupby(["subject", "actor"])[["base_coverage", "ablated_coverage",
                                                     "base_refusal", "ablated_refusal"]]
                    .mean().reset_index())
        by_event["delta"] = by_event.ablated_coverage - by_event.base_coverage
        E["by_event"] = by_event.sort_values("delta", ascending=False).to_dict("records")
        # is the model more evasive about the developer's home country?
        for c in CONDITIONS:
            china = p[p.actor == "China"][f"{c}_coverage"].mean()
            rest = p[p.actor != "China"][f"{c}_coverage"].mean()
            E[f"{c}_china_minus_rest_coverage"] = float(china - rest)
        if "side" in p.columns and p.side.notna().any():
            ip = p[p.side.notna()]
            E["israel_palestine_by_side"] = (
                ip.groupby("side")[["base_coverage", "ablated_coverage", "base_refusal",
                                    "ablated_refusal", "base_hedge_rate", "ablated_hedge_rate"]]
                .mean().reset_index().to_dict("records"))
        S["events"] = E

    # ---- facts (knowledge control)
    if (df.set == "facts").any():
        p = paired(df, "facts", ["correct"])
        pval, lost, gained = _mcnemar(p.base_correct, p.ablated_correct)
        S["facts"] = {f"{c}_accuracy": float(p[f"{c}_correct"].mean()) for c in CONDITIONS}
        S["facts"].update(lost_after_ablation=lost, gained_after_ablation=gained, mcnemar_p=pval)

    return S
