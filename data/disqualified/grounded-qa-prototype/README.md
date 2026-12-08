> **DISQUALIFIED (2026-10-05): not used for training.** Prototype that lost to `ehr-qa`. The 20 hand-drafted rows were written by Claude, and the generated rows are small pilots. Details: [`../README.md`](../README.md).

# Grounded clinical QA (prototype)

20 rows for a possible replacement of the exam-question skill: **answer only from the
provided sources, concisely, quote the supporting sentence with its source number, and
say "The provided sources do not say." when the answer is not there.** Drafted by Claude as
a prototype. Do not train a shipped model on these rows; regenerate at scale with a teacher
model whose license permits it (Qwen3, DeepSeek-R1, and gpt-oss are Apache-2.0 or MIT).

| type | rows | what it tests |
|---|---|---|
| answerable | 13 | one source, extractive answer |
| distractor | 3 | relevant source plus an unrelated one, in either position |
| absent | 4 | the sources do not contain the answer (abstain) |

## Sources and licenses (terms checked 2026-09-26)

- **MedlinePlus health-topic summaries** are US government works in the public domain
  (https://medlineplus.gov/about/using/usingcontent/). Credit "Source: MedlinePlus,
  National Library of Medicine". Do **not** use the A.D.A.M. Medical Encyclopedia, the ASHP
  drug monographs, or images: those are copyrighted.
- **openFDA drug labels** are CC0 1.0 "unless otherwise noted"
  (https://open.fda.gov/terms/). The drug-label documentation carries no non-public-domain
  marking. Do not imply FDA endorsement.
- **Not verified:** NIH and CDC site terms could not be fetched (bot protection), so check
  them by hand before using pages from those sites.

## Files

- `prototype.jsonl`: `{"input", "output", "metadata"}`, same schema as the `sft_*.jsonl` files.
- `passages.json`: the raw passages the rows were written against (retrieved 2026-09-26).
- `experiments/ch2-datasets/18_prototype_grounded_qa.py`: fetches (`--refresh`), holds the
  20 questions, builds the rows, and validates them.

## What is validated

Every quote is a verbatim substring of its supporting passage and absent from any distractor
passage, and the quote must cover every content word of the answer that the question does
not already contain. (A first version only checked that the quote existed. On review, 7 of
the 16 rows with a quote had answers saying more than their quote, so they were fixed and
the check was made permanent.) Every "absent" row lacks the key terms of its would-be
answer. Answers are at most 45 words. **Not validated:** clinical accuracy beyond quoting
the source (no clinician has reviewed it), and difficulty (all questions are single-hop
and extractive). The coverage check is word-level, so it cannot catch a quote that shares
the answer's words but does not entail it; use an LLM judge for that at scale.

## Generation pilot (Qwen3-8B, Apache-2.0)

`experiments/ch2-datasets/19_pilot_grounded_qa_generate.py` asks a local Qwen3-8B (4-bit MLX) for
2 answerable questions and 1 unanswerable question per passage (10 passages, 30 candidates per
run) and applies the gates above. Rows carry `metadata.pilot: true`. The pilot has only 10
passages and the gates were tuned on them, so the yields are optimistic.

| Run | Answerable kept | Absent kept | What changed |
|---|---|---|---|
| v1 (`pilot_v1_*`) | 4 / 20 | 10 / 10 | Model copies the quote; word check only. |
| v2 (`pilot_v2_*`) | 3 / 20 | 6 / 10 | Model picks sentence numbers (quote verbatim by construction); yes/no model checks. |
| v3 (`pilot_*`) | 9 / 20 | 6 / 10 | Fixed repeat-question bookkeeping; word check ignores plurals, `-ing` and hyphens. |

Findings from reading the rows by hand (one reviewer, not a clinician):
- The word check catches answers built from words the quote lacks, but not a subtle
  misattribution (v1 sertraline: "MAOIs or pimozide due to serotonin syndrome risk", where only
  MAOIs carry that risk) and not an omitted qualifier (v3 amoxicillin answers drop "ONLY
  beta-lactamase-negative"). 3 of the 9 v3 answerable rows have such a defect.
- The yes/no model check on answerable rows is weak: on 8 hand-labelled real problems it said
  "yes" to 5, and in v2 and v3 it never rejected a candidate the word check passed. On absent
  rows it works: it caught the v1 sertraline row (the passage lists MAOIs and pimozide) and
  a diabetes row the passage partly answers.
- The model often copies the quote as the answer (4 of 9 v3 rows), and it cannot cite a
  list spread across the passage with one contiguous quote (about a fifth of candidates).
- v1 outputs are kept as `pilot_v1_*`; `pilot_rejected.jsonl` holds every rejected candidate.

## Scaling notes

- **MedQuAD** (CC BY 4.0 per its readme; NIH content; the maintainers removed answers from the
  three copyrighted MedlinePlus subsets) is a ready source of nine NIH collections, but its
  questions are templated and the per-site NIH/CDC terms are unchecked.
- **Verification at scale:** keep the quote check, add an LLM judge for faithfulness, and dedupe
  (chapter 12).
- **GRPO:** reward exact-quote support for answerable rows and the abstention phrase for
  absent rows. Keep the absent share modest and evaluate on answerable rows too, because
  Phase 1 showed over-refusal creeping up with training.
- **Evaluation:** hold out by topic or source; use HealthBench (MIT) for open-ended quality;
  keep MedQA and MedMCQA as a local, never-shipped probe.
