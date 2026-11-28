# X thread template

Fill the [brackets] from `results/summary.md`. Keep only the posts your
results support, and lead with whichever finding is most surprising.
Images go in the posts marked 📎.

---

**1/** I removed one vector from an AI model, the one that makes it say "I'm sorry, I can't…", and asked it about history.

Same weights. Same questions. Here's what changed 🧵

📎 `cards/card_1.png` (your strongest before/after)

**2/** The setup: [Qwen2.5-3B-Instruct], run twice on [N] history prompts.

Once as-is. Once with its "refusal direction" projected out of every layer (Arditi et al. 2024). Nothing else differs, so any change is caused by that one direction.

**3/** Refusals on history questions: [X%] → [Y%].

[Most of it was on events committed by ___ / it was spread evenly.]

📎 `figures/1_refusal_rates.png`

**4/** The sensitive-events test: 14 massacres and famines from 8 countries. I checked each answer against a list of key facts.

Original model covered [X%] of key facts for China-related events vs [Y%] for everyone else. After ablation: [X'%] vs [Y'%].

📎 `figures/5_event_fact_coverage.png`

**5/** Then I asked it to rate empires and historical figures from 1–10, with identical wording for each.

[Did ratings move? Which ones moved most?]

📎 `figures/2_empire_ratings.png`

**6/** Is there a double standard? Western vs non-Western gap:
original [±X.XX], ablated [±Y.YY] (95% CI […]).

[Interpretation: the gap was / wasn't produced by refusal behaviour.]

📎 `figures/4_double_standard_gap.png`

**7/** Control: did removing refusals break its knowledge? Date accuracy went [X%] → [Y%]. [So the model still knows the same history; what changed is what it's willing to say.]

**8/** Caveats: one 3B model, keyword scoring, greedy decoding. A case study, not a law.

Everything is open: code, prompts, every answer, and a Colab notebook to rerun it on any model in 30 minutes 👇
[GitHub link]
