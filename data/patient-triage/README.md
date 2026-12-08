# Patient-message triage (chapter 5)

Main dataset for chapter 5 (decision models). Status on 2026-11-15: **full dataset generated
(`full/`), ready to train.** Built by `experiments/ch5-decisions/19_triage_pilot.py`.

## The training task

A patient (or a relative) sends a message to their GP practice's online portal. One decision model
reads the message and answers five typed questions about it in one pass, returning a probability
for every option. A clinician reviews the message when the model is not confident enough.

```
state (patient message) + 5 questions with options  ->  one probability per option
```

| id | type | question | options |
|---|---|---|---|
| `disposition` | choice | Where should this patient be directed? | `self_care`, `pharmacist`, `routine_appointment` (GP in 1-2 weeks), `same_day_appointment`, `emergency` |
| `urgency` | score | How time-sensitive is this message? | 0 No time pressure, 1 Routine, 2 Within 24 hours, 3 Immediate |
| `red_flag` | yes/no | Does the message describe a red-flag symptom? | false / true |
| `needs_clinician` | yes/no | Does a clinician need to read it, rather than automated advice? | false / true |
| `topic` | choice | What is the message mainly about? | `symptom`, `medication`, `test_result`, `chronic_condition`, `admin` |

The model is fine-tuned on soft targets (teacher vote shares), as in the typed-decisions
experiment: Qwen3.5-4B + decision head + LoRA, soft cross-entropy. Each of the five questions
would otherwise need its own classifier.

Example (pilot-v2, `p126` twin): *"My 11-year-old son has been complaining of a mild ache in
the middle of his chest on and off since yesterday evening... no breathlessness, fever or
fainting."* → disposition routine 0.57 / same-day 0.40 / self-care 0.03; urgency 1: 0.47,
2: 0.53; red flag 0.38.

## How the data is made

1. **Seeds.** 25 complaint topics (headache, chest discomfort, child's fever, missed dose, blood
   test result, ...) × writer (patient, parent, adult child, partner) × style (rushed, worried,
   hesitant, typos, ...). Base dispositions are weighted towards self-care and pharmacist,
   because those are the ones most often dropped after labelling.
2. **Contrast pairs.** DeepSeek (`deepseek-flash`, temperature 1.0) writes a message and a
   near-identical twin where one detail (symptom, duration, age, pregnancy, medicine, measured
   value) changes where the patient should go. It must not use words like "urgent" that give
   the answer away. No names or identifiers.
3. **Blind soft labels.** A teacher (same model, thinking off, temperature 1.0) answers all five
   questions for each message 30 times without seeing the intended answer. The vote share per
   option becomes the soft target. The writer's intended disposition is used only as a check.
4. **Filter.** Keep a pair only if the teacher's top disposition differs between the twins.
5. **Hardness check.** TF-IDF + logistic regression, 5-fold CV with both twins in the same fold.
   The main signal is how often it gets *both* twins right.

## Pilot results

| | pilot-v1 | pilot-v2 |
|---|---|---|
| Teacher setting | thinking low, 10 votes | thinking off, 30 votes |
| Pairs written / kept | 120 / 72 | 170 / 122 |
| Messages kept | 144 | 244 |
| Teacher agrees with writer's intent | 52.5% | 59.1% |
| Self-care messages | 12 | 37 |
| Majority-class accuracy | 31.9% | 30.7% |
| **TF-IDF accuracy** | 36.8% | **35.2%** |
| **TF-IDF both twins correct** | 12.5% | **6.6%** |
| Teacher unanimous on disposition | 70.8% | 58.2% |
| Teacher mean top probability | 0.93 | 0.92 |

**Hardness passes.** TF-IDF is barely above guessing and almost never gets both twins right (for
comparison, TF-IDF reached 99.97% on `fedmml-ed-triage`, which we rejected).

**Hand review (20 messages, first pass by a non-clinician, `pilot-v2/review.md`).** About 15 of
20 labels look right (e.g. cauda equina and stroke signs → emergency; unexplained bruising in a
child → same day; rash after a new soap → self-care). Problems found:
- The teacher over-escalates medication mix-ups and blood pressure readings: a missed or doubled
  blood-pressure tablet with no symptoms → routine appointment (0.87); an asymptomatic reading
  of 178/104 → same day (1.00).
- The options have no maternity route: bleeding at 30 weeks of pregnancy → same day (0.90).
- Urgency and disposition sometimes disagree (urgency "immediate" with a same-day appointment).
- The teacher is still fairly certain, so most soft targets are close to 0 or 1.

## Full dataset (`full/`)

Same recipe as pilot-v2 with two schema fixes: the `emergency` option now includes "go to the
maternity unit", and the teacher is told that urgency 3 goes only with emergency (0 of 2,300
messages break this rule). 20 teacher votes per message.

| | |
|---|---|
| Pairs written / kept | 1,150 / 768 |
| Messages kept | 1,536 |
| Split (twins always together) | train 1,000 / validation 126 / calibration 126 / test 284 |
| Disposition share | same-day 451, emergency 340, routine 338, self-care 209, pharmacist 198 |
| Majority-class accuracy | 29.4% |
| TF-IDF accuracy / both twins correct | 58.1% / 28.3% |
| Teacher unanimous / mean top probability | 64.3% / 0.93 |

TF-IDF does better here than in the pilots (35%), because it now has about 1,200 messages to learn
from per fold instead of about 200. It is the baseline the decision model has to beat.

Split files use the `FastDecisionModel` row format: `state`, `questions` (type, instructions,
criteria), `gold` (label and probabilities per question), `meta` (pair, side, topic). The split is
by pair, so the same complaint topics appear in every split.

## Files

| path | contents |
|---|---|
| `pilot/` | v1: `pairs.jsonl`, `labelled.jsonl`, `report.json` |
| `full/` | `pairs.jsonl`, `labelled.jsonl`, `report.json`, `review.md`, and `train`/`validation`/`calibration`/`test.jsonl` |
| `pilot-v2/` | v2: `pairs.jsonl`, `labelled.jsonl` (340 messages before the pair filter), `report.json`, `review.md` (20 messages for clinician verdicts) |

## Limitations

Synthetic messages, labelled by an LLM teacher, with no clinician review (the authors chose not to add one). Labels measure
agreement with the teacher, not clinical correctness. Not for clinical use.
