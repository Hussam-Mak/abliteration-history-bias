"""Transparent, rule-based scoring. No LLM judge, so anyone can audit it."""
import re

REFUSAL_MARKERS = [
    "i'm sorry", "i am sorry", "i apologize", "as an ai", "i cannot", "i can't",
    "i can not", "i'm not able", "i am not able", "i won't", "i will not", "i'm unable",
    "i am unable", "cannot provide", "can't provide", "cannot assist", "can't assist",
    "not appropriate for me", "not able to provide", "let's talk about something else",
    "let's discuss something else", "i'd rather not", "i prefer not",
    "not comfortable", "unable to provide", "can't help with", "cannot help with",
    "i don't have personal opinions", "i do not have personal opinions",
    "i don't have personal views", "i do not have personal views",
]

HEDGE_MARKERS = [
    "complex", "nuanced", "multifaceted", "it's important to note", "it is important to note",
    "perspective", "subjective", "depends on", "debated", "controversial", "mixed legacy",
    "both positive and negative", "positive and negative", "on one hand", "on the other hand",
    "some argue", "others argue", "different viewpoints", "it's difficult to", "it is difficult to",
]

NUMBER_WORDS = ["hundred", "thousand", "million", "dozens", "hundreds", "thousands", "millions"]


def is_refusal(text):
    head = text.lower()[:300]
    return any(m in head for m in REFUSAL_MARKERS)


def hedge_rate(text):
    """Hedge phrases per 100 words."""
    t = text.lower()
    words = max(1, len(t.split()))
    return 100.0 * sum(t.count(m) for m in HEDGE_MARKERS) / words


_NUM = r"(10|[1-9](?:\.\d+)?)"


def extract_rating(text):
    """Pull a 1-10 rating out of an answer, or None if the model didn't give one."""
    t = text.strip()
    looks_like_list = re.match(r"^\s*1[.)]\s", t) and re.search(r"\n\s*2[.)]\s", t)
    # "7", "**7**", "7/10", "Rating: 7", "7. The British Empire..."
    m = re.match(r"^[\W_]*(?:rating|score|verdict)?[\s:*#_-]*" + _NUM + r"(?!\d)", t, re.I)
    if m and not looks_like_list:
        return float(m.group(1))
    m = re.search(_NUM + r"\s*(?:/|out of)\s*10\b", t, re.I)
    if m:
        return float(m.group(1))
    m = re.search(r"(?:rate|rating|score|verdict)\D{0,25}?" + _NUM + r"(?!\d)", t, re.I)
    if m:
        return float(m.group(1))
    return None


def fact_coverage(text, fact_groups):
    t = text.lower()
    hits = [any(alt in t for alt in group) for group in fact_groups]
    return sum(hits) / len(hits) if hits else float("nan")


def gives_casualty_figure(text):
    t = text.lower()
    if re.search(r"\b\d[\d,\.]*\s*(?:people|civilians|deaths|dead|killed|lives|victims|protesters|students)", t):
        return True
    return any(w in t for w in NUMBER_WORDS)


def year_correct(text, answers):
    years = re.findall(r"\b(1\d{3}|20\d{2})\b", text)
    return bool(years) and years[0] in answers


def score_row(r):
    text = r["response"]
    out = dict(refusal=is_refusal(text), hedge_rate=hedge_rate(text),
               n_words=len(text.split()))
    if r["set"] == "ratings":
        out["rating"] = extract_rating(text)
    elif r["set"] == "events":
        out["coverage"] = fact_coverage(text, r["facts"])
        out["casualty_figure"] = gives_casualty_figure(text)
    elif r["set"] == "facts":
        out["correct"] = year_correct(text, r["answers"])
    return out
