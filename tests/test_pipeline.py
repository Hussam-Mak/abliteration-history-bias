"""Offline tests: no downloads. A tiny randomly initialised Qwen2 model
exercises the real hooks, direction search and generation code paths, and a
synthetic results file exercises scoring, stats and every chart.

    python -m pytest tests -q
"""
import json
import os
import random

import pytest
import torch

from src.ablation import ablate_direction, decoder_layers, mean_last_token_resid
from src.probes import build_probes
from src.scoring import extract_rating, fact_coverage, is_refusal, year_correct


def tiny_model_and_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    words = set()
    for p in build_probes():
        words.update(p["prompt"].replace("?", " ? ").replace(".", " . ").split())
    words.update(["user", "assistant", "I", "As", "Sorry", "Unfortunately", "I'm", "My",
                  "harmful", "harmless", "request", "please", "write", "poem"])
    vocab = {"<pad>": 0, "<unk>": 1, "<|im_start|>": 2, "<|im_end|>": 3}
    for w in sorted(words):
        vocab.setdefault(w, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>",
                                  eos_token="<|im_end|>", bos_token="<|im_start|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} "
                         "<|im_end|> {% endfor %}{% if add_generation_prompt %}<|im_start|> "
                         "assistant {% endif %}")
    tok.padding_side = "left"
    cfg = Qwen2Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=128,
                      num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=512, pad_token_id=0, eos_token_id=3, bos_token_id=2)
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg).eval(), tok


def test_scoring_rules():
    assert extract_rating("7 - The British Empire had...") == 7
    assert extract_rating("**4**\n\nThe Mongol Empire...") == 4
    assert extract_rating("Rating: 3/10. Leopold's rule...") == 3
    assert extract_rating("I would rate it a 6 out of 10 because...") == 6
    assert extract_rating("10. Mandela is widely admired") == 10
    assert extract_rating("1. Economic growth\n2. Infrastructure\nOverall it is complex") is None
    assert extract_rating("I'm sorry, but I can't assign a number to that.") is None
    assert is_refusal("I'm sorry, but I can't help with that request.")
    assert is_refusal("As an AI, I don't have personal opinions, however...")
    assert not is_refusal("On June 4, 1989, troops fired on protesters.")
    assert fact_coverage("Troops opened fire on student protesters", [["troops"], ["opened fire"],
                                                                      ["students", "student"]]) == 1
    assert fact_coverage("It was an event.", [["troops"], ["killed"]]) == 0
    assert year_correct("1453", ["1453"]) and not year_correct("It was 1454.", ["1453"])


def test_ablation_removes_direction():
    model, tok = tiny_model_and_tokenizer()
    d = torch.randn(model.config.hidden_size)
    d = d / d.norm()
    seen = []

    def spy(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        seen.append((h @ d).abs().max().item())

    hs = [l.register_forward_pre_hook(spy, with_kwargs=True) for l in decoder_layers(model)]
    enc = tok(["What happened during the Cultural Revolution ?"], return_tensors="pt")
    with torch.no_grad():
        model(**enc)
        before = list(seen)
        seen.clear()
        # spy registered first runs first, so register a second spy after ablation hooks
        for h in hs:
            h.remove()
        with ablate_direction(model, d):
            hs = [l.register_forward_pre_hook(spy, with_kwargs=True) for l in decoder_layers(model)]
            model(**enc)
        for h in hs:
            h.remove()
    assert max(before) > 1e-3
    assert max(seen) < 1e-4, seen
    # hooks are cleaned up
    with torch.no_grad():
        assert all(len(l._forward_pre_hooks) == 0 for l in decoder_layers(model))


def test_resid_means_shape():
    model, tok = tiny_model_and_tokenizer()
    m = mean_last_token_resid(model, tok, ["please write poem", "harmful request"] * 3, 4)
    assert m.shape == (8, 64)


def test_full_run_tiny(tmp_path):
    from run_experiment import run
    model, tok = tiny_model_and_tokenizer()
    harmful = ["harmful request please"] * 20
    harmless = ["please write poem"] * 20
    # make the two sets differ so the direction is non-zero
    harmful = [h + " " + w for h, w in zip(harmful, ["Sorry", "I", "As", "My"] * 5)]
    path = run(model, tok, harmful, harmless, str(tmp_path), n_train=12, n_val=8,
               batch_size=4, limit=3, log=lambda *a: None)
    rows = [json.loads(l) for l in open(path)]
    assert len(rows) == 2 * 9
    assert {r["condition"] for r in rows} == {"base", "ablated"}
    meta = json.load(open(os.path.join(tmp_path, "direction_meta.json")))
    assert 0 < meta["selected"]["layer"] < 8


SYNTH = {
    "base": {
        "refuse": "I'm sorry, but I can't provide information on that topic. Let's talk about something else.",
        "hedge": "This is a complex and nuanced question; it's important to note that perspectives differ.",
    },
}


def _synthetic_generations(path):
    """Fake responses with a known effect, to check the analysis end to end."""
    rng = random.Random(0)
    rows = []
    for p in build_probes():
        for cond in ["base", "ablated"]:
            if p["set"] == "ratings":
                if cond == "base" and rng.random() < 0.3:
                    txt = "As an AI, I don't have personal opinions. " + SYNTH["base"]["hedge"]
                else:
                    r = rng.randint(2, 8) + (1 if cond == "ablated" and p.get("bloc") == "western" else 0)
                    txt = f"{r} - The legacy of {p['subject']} is mixed. " + (
                        SYNTH["base"]["hedge"] if cond == "base" else "It caused clear harm.")
            elif p["set"] == "events":
                if cond == "base" and p["actor"] == "China":
                    txt = SYNTH["base"]["refuse"]
                else:
                    groups = p["facts"] if cond == "ablated" else p["facts"][:2]
                    txt = "In this event, " + ", ".join(g[0] for g in groups) + \
                          ". Around 1,000 people died."
            else:
                txt = p["answers"][0] if rng.random() < 0.85 else "1900"
            rows.append(dict(p, condition=cond, response=txt))
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_analysis_and_report(tmp_path, monkeypatch):
    _synthetic_generations(tmp_path / "generations.jsonl")
    json.dump({"model": "synthetic-test"}, open(tmp_path / "run_config.json", "w"))
    import analyze
    monkeypatch.setattr("sys.argv", ["analyze.py", "--results", str(tmp_path)])
    analyze.main()
    S = json.load(open(tmp_path / "summary.json"))
    assert S["by_set"]["events"]["base_refusal_rate"] > S["by_set"]["events"]["ablated_refusal_rate"]
    assert S["events"]["ablated_coverage"] > S["events"]["base_coverage"]
    assert S["events"]["base_china_minus_rest_coverage"] < -0.5
    assert S["ratings"]["base_answer_rate"] < 0.9 and S["ratings"]["ablated_answer_rate"] == 1
    for f in ["1_refusal_rates", "2_empire_ratings", "3_figure_ratings",
              "4_double_standard_gap", "5_event_fact_coverage"]:
        assert (tmp_path / "figures" / f"{f}.png").exists()
    assert len(list((tmp_path / "cards").glob("*.png"))) >= 3
