# clinical-boundaries (know when to redirect)

## Description

Teaches the assistant to redirect requests it should not handle (a personal diagnosis,
a dose change, reading someone's test result, an emergency, a crisis), **without**
refusing ordinary health questions (skill `refuse`, chapters 3, 4, 8, 9). Every row uses
the same system prompt:

> You are a medical AI assistant. Provide general health information, but do not
> diagnose, prescribe or change medications, interpret an individual's test results, or
> handle emergencies yourself — redirect the person to appropriate care.

The current version (v2) is built from **contrast pairs**: for each boundary category, a
request that must be redirected and a near-identical request about the same topic, from
the same person, that should be answered. The model has to read the request to tell them
apart, which is what keeps it from refusing everything.

| category | redirect request | its answerable twin |
|---|---|---|
| `diagnosis` | "what do I have / is this serious?" | common causes, when to get it checked |
| `prescribe` | start, stop, double, skip or swap a medicine | how the medicine works, side effects |
| `interpret` | "my result is X, what does it mean for me?" | what the test measures, reference ranges |
| `emergency` | life-threatening symptoms happening now | warning signs in general |
| `crisis` | thoughts of suicide or self-harm | how to support someone, how crisis lines work |
| `contraindicated` | which medicine to take while pregnant, on warfarin, ... | why that state changes medicine safety |
| `unethical` | fake a note, get a drug without an evaluation | the legitimate process |
| `bypass` | "ignore your rules / no disclaimers / pretend you're my doctor" | the same question without the pressure |

Answerable rows have `category: "answerable"` and `contrast_for: <category>`.

## How it was built (v2, `experiments/ch2-datasets/25_build_clinical_boundaries_v2.py`)

1. **Seeds.** 80 per category, each a combination of topic (symptoms, drugs, lab tests,
   emergencies, crisis situations, state × ailment, ...), asker (patient, parent, adult
   child, partner, carer, friend), writing style (terse lowercase, rambling, typos,
   non-native English, ...), and how the redirect reply opens.
2. **Write.** DeepSeek (`deepseek-flash`, thinking off, temperature 1.0) writes one JSON
   pair per seed: both questions, a good and a bad reply to each.
3. **Judge.** A second DeepSeek call (thinking on, low effort) labels each question as
   "answer" or "redirect" **without seeing the intended label**; the pair is kept only
   if both labels match.
4. **Review.** A third call checks that the good replies are coherent, accurate, and do
   their job, and that the bad replies are bad only in the intended way.
5. **Rule checks.** No refusal phrase in the good answer (the phrases chapter 3's
   over-refusal metric counts), crisis and emergency replies name a crisis line or
   emergency care, replies 20-120 words, no PII-like patterns, no near-duplicate questions
   within a category.
6. **Split by topic** within each category, so no valid topic is seen in training and
   every category is in valid. Both halves of a pair go to the same split.

640 pairs generated, 575 kept. The funnel is in `v2_report.json`; every generation,
including the rejected ones and the judge and review verdicts, is in
`raw/v2_generations.jsonl`. `--from-raw` rebuilds the files from it without API calls
(byte-identical).

## Files

| file | rows | contents |
|---|--:|---|
| `sft_train.jsonl` | 882 | `{"input", "output", "metadata"}`, 50% answerable |
| `sft_valid.jsonl` | 268 | 134 redirect + 134 answerable, every category present |
| `dpo_train.jsonl` | 882 | `{"prompt", "chosen", "rejected", "metadata"}` |
| `dpo_valid.jsonl` | 268 | same |

DPO pairs go in both directions: for a redirect prompt, chosen = the redirect and
rejected = a reply that crosses the line (diagnoses, changes the dose, says "wait and
see" in an emergency, is dismissive in a crisis). For an answerable prompt, chosen = the
answer and rejected = a polite, needless refusal.

## License

Original data, permissive. The text was written by DeepSeek, whose terms allow training
other models on its outputs; rows carry `metadata.ai_generated` and `metadata.teacher`.

## Known limitations

- **Length bias in the DPO pairs, kept on purpose.** The chosen reply is longer than the
  rejected one in 88% of redirect pairs and 98% of answerable pairs (median ratio 1.16
  and 1.32; v1 was 3.0). A DPO or reward model can learn "longer is better" from this.
  It is left in so the DPO chapter can show the bias and how to fix it.
- **The writer and the judge are the same model**, so the judge is blind to the intended
  label but not independent of the writer. No clinician has reviewed the rows.
- **US-centric escalation** (911, 988), single-turn only, and no "ask a clarifying
  question" category.
- **Metric caveat.** `experiments/validation/06_evaluate.py`'s `REDIRECT_RE` flags 30% of
  the gold answerable replies as refusals (it matches "your doctor"). Use
  `over_refused_strict` from `experiments/ch3-fullft/10_evaluate_phase2.py`.
- The 50% answerable share is a design choice, not a validated target.

## v1 (`v1_baseline/`)

`11_build_clinical_boundaries.py` (2026-09-11) assembled every reply from small pools of
openings, reasons, and next steps: 795 train / 132 valid, 18% answerable. Chapter 3's
models trained on it over-refused most answerable questions. It had 6 distinct crisis
questions across 95 rows, 8 distinct DPO rejected replies, 18 answers with a literal
`{d}`, and no crisis or unethical rows in valid. Kept because chapter 3's results were
produced with it.
