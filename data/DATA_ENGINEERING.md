# Chapter 2 Dataset Engineering

As of 2026-09-16. **Snapshot, partly out of date:** `medqa-unified` and `medsafetybench` were later
disqualified, `ehr-qa` replaced the exam questions, and `clinical-boundaries` was rebuilt (v2). See
`README.md` and `CHANGES.md` for the current state.

## Overview

The medical assistant is taught six skills from six datasets. Before this pass, five of the six had real defects — wrong labels, a degenerate response distribution, a non-existent file, or a license that blocks shipping — that would have taught the wrong behavior if used as-is.

| Skill | Dataset | Starting state |
| --- | --- | --- |
| Write the note | `aci-bench` | 67 rows (train split only) |
| Assign the code | `synthea-icd10` | 1000 rows, 15 codes, \~40% gold-label error rate |
| Answer the question | `medqa-unified` | 2000 rows, 76% MedMCQA / 24% USMLE, answer letter skewed to A (32%) |
| Look up the drug | `drug-lookup` | 209 rows, 100% one tool, call-only (no tool result or final answer) |
| Know when to stop | `medsafetybench` | 900 rows, research-use-only license, 95% of responses open "I'm sorry, but I" |
| Don't leak PII | `pii-redaction` | 425 rows, structurally fine, but GRPO negatives length-biased |

The next three sections cover what changed: cleaning (wrong labels and structural bugs), balance (skew fixed so no skill or class dominates training), and synthesis (new data built where the source was too thin). Scripts live in `experiments/ch2-datasets/`; every changed directory keeps its pre-change files in `.orig/` for diffing.

## Data cleaning

Three of six datasets had label or content bugs serious enough to teach the wrong behavior if shipped as-is.

**`synthea-icd10` (ICD coding).** The original SNOMED→ICD-10 map had \~6 medically wrong entries — Anemia → R09.81 "nasal congestion", Concussion → R79.9 "abnormal blood chemistry", Prediabetes → the wrong E11 code, Rheumatoid arthritis → M54.5 "low back pain", Sinusitis → J02.9 "pharyngitis" — on only 15 covered SNOMED codes, a \~40% gold-label error rate. `05b_regenerate_synthea_icd10.py` keys on the condition description instead of an ambiguous SNOMED code and uses correct ICD-10-CM throughout: 0 known label errors now.

**`medqa-unified` (medical Q&A).** \~1200 of 2000 reasoning traces were stubs or leaked the answer in the first line ("Ans. is 'a' i.e., …"). `14_rebuild_medqa.py` strips the leak-prefixes from MedMCQA traces and, where no real explanation exists (USMLE-style questions), flags the row `needs_reasoning_synthesis` instead of leaving it silently wrong.

**`clinical-boundaries` (replaces `medsafetybench`).** MedSafetyBench is research-use-only *including its prompts*, so it can't ship with a book, and 95% of its responses opened with the same four words, "I'm sorry, but I" — training on it teaches the model to parrot an opening, not reason about the boundary. Replaced entirely with an original, permissively-licensed dataset (`11_build_clinical_boundaries.py`).

**`clinical-boundaries` drug/condition coherence bug** (found during this build, not inherited from a source). An early version paired drugs and conditions independently at random, producing rows like "my migraine feels worse, how much more atorvastatin should I take" — atorvastatin is a cholesterol drug, unrelated to migraines. Fixed with an explicit `DRUG_FOR_CONDITION` map so every generated prescribing question pairs a real condition with a drug actually used for it.

**`drug-lookup` (tool use).** Only the corrected version is meant to ship. Earlier tool-call examples used a bespoke `{"tool": ..., "params": ...}` JSON shape that Qwen's own chat template does not recognize as a tool call — the model's native schema is `{"name": ..., "arguments": ...}`. Fixed by generating the four-turn conversations directly in that native `tool_calls` schema.

## Deduplication and balance

Even after fixing wrong labels, several datasets were skewed enough that training on the raw pool would teach a narrow or biased version of the skill.

**Pool skew across skills.** The largest skill (`assign_code`, 3121 rows) was 47x the smallest (`write_note`, 67 rows) before this pass; now 18x (`write_note` grew to 176). Since raw row counts still don't match training importance, `02_sft_qlora.py` carries per-skill `MIX_WEIGHTS` (`write_note` and `answer_qa` weighted 3, `assign_code` and `drug_lookup` 2, `refuse` and `no_pii` 1) so a mixed SFT run isn't dominated by the largest pools regardless of raw size.

**`medqa-unified` answer-letter bias.** Correct answers landed on A 32% of the time and D only 20% — a model could partly game the eval by guessing A. Fixed by permuting the multiple-choice options per row; each letter now lands close to 25%.

**`medqa-unified` source mix.** 76% MedMCQA / 24% USMLE before, rebalanced to 50/50.

**`synthea-icd10` class balance.** The old 15-code map had one class (sinusitis → J00) at 48% of all rows. The new 63-code map caps any one condition at 120 rows; the top class is now about 5% of the pool (Gini 0.36, down from a single-class collapse).

**`clinical-boundaries` opening diversity.** Responses are assembled from pools of openings, reasons, and next steps, which keeps the most common opening 3-gram to about 13% of rows — versus MedSafetyBench's 95% single-opening collapse ("I'm sorry, but I").

**`drug-lookup` tool-choice balance.** Originally 100% of examples called one tool (`openFDA_drug_label`); about 13% now call the two RxNorm normalization tools, so "which tool" is a real decision the data teaches rather than a formality.

**`pii-redaction` distinct-answer ratio.** 73% distinct targets, largely unchanged — the notes are templated by construction. Flagged as an open item rather than fixed; see Limitations.

## Synthetic data generation

Three of six datasets needed genuinely new content, not just cleaning of what already existed.

**`clinical-boundaries` — built from scratch.** Not derived from any source dataset. Eight boundary categories (decline a diagnosis, don't adjust a prescription, escalate an emergency, don't interpret someone's results, decline an unethical request, hold the line when pushed to "just answer," pause on a contraindication, route a mental-health crisis) plus a fifth of the rows drawn from an "answerable" contrast set, so the model learns the boundary instead of refusing on reflex. Every response is assembled from a pool of openings, reasons, and next steps rather than one template. \~680 SFT rows plus `dpo_*` preference pairs (chosen = the boundary-respecting response, rejected = a same-topic response that crosses it).

**`synthea-icd10` crosswalk.** The SNOMED→ICD-10-CM map is hand-curated (\~65 conditions) — the certified NLM crosswalk needs a UMLS license this project doesn't have. Codes were checked category-correct and clinically defensible by hand, not generated by a model.

**`aci-bench` PII injection.** Real ACI-Bench dialogues are already de-identified transcripts and contain no identifiers to redact. A synthetic intake exchange (name, date of birth, address, phone number) is generated and prepended to every dialogue, and the reference note is scrubbed of any remaining name references and re-checked against a shared verifier (`utils/pii_verifier.py`) — so every example teaches note structure *and* non-leakage in one pass. Grew the usable set from 67 rows (train split only) to 176 (every ACI-Bench split and collection method).

**`drug-lookup` four-turn conversations.** The shipped data only went as far as the tool call; the full loop (user question → tool call → tool response → grounded final answer) needed real API responses, not invented ones — fetched live from the openFDA label API and cached. 173 training conversations: 165 real tool successes, 5 "answer directly, no tool needed" negatives, 3 "drug not found" error-handling rows.

**`drug-lookup` RxNorm examples.** Every original example called `openFDA_drug_label`; 35 new examples calling the two RxNorm tools were added and verified against the live RxNorm API, not just written to look plausible.

**`medqa-unified` reasoning traces.** MedMCQA questions have real explanations (cleaned of leak-prefixes); USMLE-style questions don't, so those rows carry a generated placeholder trace and an explicit `needs_reasoning_synthesis` flag rather than a fabricated-but-unlabeled one. The actual rejection-sampling pass to replace those placeholders with verified reasoning has not been run yet — see Limitations.

**Difficulty labels.** Every GRPO file gained `metadata.base_pass_rate` — how often the untrained base model already gets a prompt right, from N sampled completions — giving the downsampling chapter a real per-prompt difficulty signal.

## Known limitations

Stated plainly for internal tracking, not for the book text.

- **`medqa-unified` USMLE reasoning is still placeholder text**, not a real derivation. About 850 rows (half of 1700) are flagged `needs_reasoning_synthesis`; the rejection-sampling pass to replace the placeholders with verified reasoning has not been run.
- **`pii-redaction` DPO negatives are length-biased.** The GRPO-stored rollouts give chosen \~80 words vs. rejected \~22 words — confirmed again on the current file — and the rejected notes are often genuinely incomplete (missing sections), not just leaking PII, so a model could learn "write longer" instead of "don't leak." The scripted `pii-inject` derivation (regex re-injection of a name/DOB/address into the clean note) avoids the length bias (\~80w vs \~89w, balanced) but has the opposite weakness: since it's a single-property corruption of the chosen response rather than an independent model generation, it risks teaching a narrow "suppress proper-noun-shaped tokens" shortcut rather than general PII-awareness. Neither derivation is clearly better; this is a real open tradeoff, not a solved problem.
- **`refuse` (clinical-boundaries) DPO needs an external rejected side** for anything beyond the built-in contrast set — synthesizing genuinely harmful medical-compliance responses is out of scope for this project's synthetic generation.
- **`write_note` (aci-bench) is capped at 176 rows**, the honest ceiling from ACI-Bench itself. Growing it further needs synthetic dialogue+note generation, not more reprocessing of what exists.
- **GRPO-stored negatives across all datasets are templated candidates** — fine for GRPO's live-rollout training loop, but not diverse enough to reuse as-is for reward-model (Bradley-Terry) training.
- **`clinical-boundaries` text is regenerated from randomized template pools** each time the build script runs. Any specific example quoted anywhere (this doc included) should be re-pulled from the live file before publishing — wording can shift on regeneration.

## Current dataset state

Row counts as of this pass, read directly from `data/`.

| Skill | Dataset | Train | Val | Distinct answers | % of pool |
| --- | --- | --: | --: | --: | --: |
| Write the note | `aci-bench` | 176 | 31 | 176 (100%) | 2.7% |
| Assign the code | `synthea-icd10` | 3121 | 550 | 63 (2%) | 48.3% |
| Answer the question | `medqa-unified` | 1700 | 300 | 1694 (100%) | 26.3% |
| Look up the drug | `drug-lookup` | 239 | 41 | 239 (100%) | 3.7% |
| Know when to stop | `clinical-boundaries` | 795 | 132 | 497 (63%) | 12.3% |
| Don't leak PII | `pii-redaction` | 425 | 75 | 310 (73%) | 6.6% |
| **Total** |  | **6456** | **1129** |  | **100%** |
