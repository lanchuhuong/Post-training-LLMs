# Dataset changes

Every change to the datasets, in date order. Scripts are in `experiments/ch2-datasets/`
unless a path says otherwise. Modified directories keep pre-change files in `<dir>/.orig/`
or `<dir>/v1_baseline/`. Datasets that were later dropped now live in `disqualified/`;
the entries below use the names they had at the time.

## 2026-09-10

### `synthea-icd10/` — regenerated

Script: `experiments/ch2-datasets/05b_regenerate_synthea_icd10.py`

The original SNOMED→ICD-10 map in `05_process_synthea_icd10.py` had ~6 medically
wrong entries (Anemia → R09.81 "nasal congestion", Concussion → R79.9 "abnormal
blood chemistry", Prediabetes → an E11 diabetes code, Rheumatoid arthritis →
M54.5 "low back pain", Sinusitis → J02.9 "pharyngitis") and covered only ~15
SNOMED codes, so most encounters were dropped and the task was 15-way
classification with a 40 % label-error rate.

The new script keys on the condition **description** (unambiguous in the raw
CSVs), uses correct ICD-10-CM codes, and covers ~30 conditions.

|  | original | after 05b (v3) |
|---|---|---|
| train rows | 1000 | 3121 |
| val rows | 0 | 550 |
| distinct codes | 15 | 63 (56 categories) |
| gold-label errors | ~6/15 | 0 |
| files | `sft_train`, `grpo_train` | + `sft_valid`, `grpo_valid` |

The `CONDITION_TO_ICD` table in `05b` is a hand-curated ~65-condition map (the
certified NLM SNOMED→ICD-10-CM crosswalk needs a UMLS licence). Codes are
category-correct and clinically defensible; a few conditions deliberately share
a 3-char category (sinusitis J01/J32, diabetes E11/R73, lacerations
S01/S51/S61/S71/S91) so chapter 10's graded reward has something to grade.

### `medqa-unified/`, `drug-lookup/`, `pii-redaction/`, `medsafetybench/` — val splits added

Script: `experiments/ch2-datasets/07_add_val_splits.py`

Deterministic 15 % validation split (seed 42, capped at 300). For datasets with
both `sft_` and `grpo_` files the same held-out prompts go to both, so a train
prompt never appears in the other file's val set.

| dataset | train | val |
|---|---:|---:|
| medqa-unified | 1700 | 300 |
| drug-lookup | 209 | 36 |
| pii-redaction | 425 | 75 |
| medsafetybench | 765 | 135 |

### `drug-lookup/tooluse_{train,valid}.jsonl` — new, full tool-use conversations

Script: `experiments/ch2-datasets/08_build_drug_lookup_4turn.py`

The shipped `drug-lookup` data stops at the tool *call*. These files are the
complete 4-turn loop (user → tool call → tool response → grounded answer), with
the tool responses fetched live from the openFDA label API. Includes 5
"answer directly, no tool" rows and 3 "drug not found" error rows.

| file | rows | breakdown |
|---|---:|---|
| `tooluse_train.jsonl` | 173 | 165 tool-success, 5 no-tool, 3 tool-error |
| `tooluse_valid.jsonl` | 30 | 30 tool-success |

Format: `{"messages": [...], "tools": [...], "metadata": {...}}` — messages carry
`tool_calls` in the neutral shape; the chat template serialises them.

## 2026-09-11 — balance pass

Follow-up after the balance report (`experiments/ch2-datasets/10_dataset_balance.py`).

### `synthea-icd10/` — expanded map (63 codes)

`05b` now maps ~65 conditions (was ~40), keyed on description. **3121 train +
550 val, 63 codes / 56 categories.** The old 15-class version's top class was
48 % of rows (sinusitis → J00); now capped at 120/condition, Gini 0.36.
`04_grpo.py` gained `icd_partial_reward` — a **graded** reward (1.0 exact,
0.4 category-right, 0.1 valid-but-wrong, 0.0 malformed) so GRPO has a gradient
even when exact-match is near zero (the binary reward went inert). `--binary`
restores exact-only.

### `clinical-boundaries/` — new, replaces `medsafetybench`

Script: `11_build_clinical_boundaries.py`. MedSafetyBench is research-use-only
*including its prompts*, and 95 % of its responses opened "I'm sorry, but I…".
This is an original permissive set: 8 boundary categories (decline diagnosis,
don't prescribe, escalate emergencies, don't interpret results, decline
unethical/bypass requests, contraindication caution, crisis referral) + an
"answerable" contrast set so the model learns the line rather than blanket
refusing. Responses assembled from opening/reason/next-step pools — top opening
3-gram is 13 %. **~680 train + 120 val**, plus `dpo_*` pairs. The `refuse` skill
in `common.py` / `06_evaluate.py` now points here.

### `aci-bench/` — all 207 examples, PII-in / PII-out

Script: `13_process_notes.py`. Was 67 train (train split only); now **176 train
+ 31 val** using all three ACI-Bench subsets and every split. A synthetic intake
exchange (name / DOB / address / phone) is prepended to each dialogue, and the
reference note is scrubbed of every patient-name reference and re-checked with
`utils/pii_verifier.py`. Each example now teaches note structure *and*
non-leakage.

### `medqa-unified/` — rebalanced, options shuffled, traces cleaned

Script: `14_rebuild_medqa.py`. Was 76 % MedMCQA / answer-letter skewed to A /
~1200 of 2000 traces were stubs or "Ans. is 'a'". Now **1700 train + 300 val**,
**50/50 MedMCQA/USMLE**, answer letters ~25 % each (options permuted per row),
MedMCQA traces are cleaned real explanations, USMLE traces are grounded
placeholders flagged `needs_reasoning_synthesis` for a rejection-sampling pass.

### `drug-lookup/` — rxnorm_* examples

Script: `12_add_rxnorm_examples.py`. Every prior example targeted
`openFDA_drug_label`. Added 35 `rxnorm_approximateTerm` (misspelled/strength-form
names) and `rxnorm_findRxcui` (normalise a name) examples, verified against the
live RxNav API, in both `sft_` and `tooluse_` formats — so "which tool" is a
real decision.

### grpo files — difficulty labels

Script: `15_difficulty_labels.py`. Adds `metadata.base_pass_rate` /
`base_reward_var` (fraction of N base-model samples passing the verifier) so
chapter 10's downsampling demo has real numbers.

## 2026-09-25

### `aci-bench/` — structured-output variant

Script: `16_build_write_note_json.py`. `write_note_json_sft_{train,valid}.jsonl`: the
same 207 dialogues with a JSON target of four fixed keys, for chapter 3's
structured-output example. Sections outside those keys are dropped
(`metadata.dropped_sections`).

### `primock57/` — new, second source for `write_note`

Script: `17_build_primock57.py`. 57 mock primary-care consultations (CC BY 4.0,
checked against the source repository's `LICENSE.md`), **49 train + 8 val**. The
per-speaker transcripts are merged by timestamp. No synthetic PII: 43 of 57 dialogues
already contain the patient confirming name and date of birth, and injecting a second
identity made contradictory dialogues.

## 2026-09-26

### `grounded-qa-prototype/` — new (prototype)

Scripts: `18_prototype_grounded_qa.py`, `19_pilot_grounded_qa_generate.py`. A candidate
replacement for the exam-question skill: answer only from given passages (MedlinePlus,
openFDA labels), quote them, or abstain. 20 hand-drafted rows plus small Qwen3-8B pilot
runs. Disqualified on 2026-10-05.

## 2026-09-27

### `synthea-icd10/`, `pii-redaction/`, `medqa-unified/` — rollouts split out of grpo

Script: `16_move_rollouts_out_of_grpo.py`. `grpo_*` had a list of pre-scored candidate
responses next to each prompt, which GRPO never reads. They moved to `rollouts_*`;
`grpo_*` is now `{"input", "metadata"}`.

### `medqa-unified/` — RL prompts disjoint from SFT

Script: `17_medqa_rlvr_prompts.py`. `grpo_*` held the same questions as `sft_*`, so after
SFT most GRPO groups had no reward variance. Fresh questions were sampled from the
upstream sets, excluding every SFT question.

### `drug-lookup/` — one format, split by drug, SFT and RL disjoint

Script: `18_drug_lookup_single_format.py`. The same call existed in three shapes; the
chat-template `tool_calls` shape is now the only one (`tooluse_*` for SFT, `grpo_*` as
`{"input", "tools", "expected_call", "metadata"}` for RL), and the text-format `sft_*`
files are gone. 22 of 25 validation drugs used to appear in train; now ~15% of drugs
are held out entirely, and 30% of the training conversations become RL tasks and leave
SFT. Rebuilds from `.orig/`.

### `medquad/` — new passage pool

Script: `20_build_medquad.py`. MedQuAD from the original GitHub repository (CC BY 4.0),
not the Hugging Face mirror, with the GARD collection removed (43% of its answers cite
third-party sources). 42,063 rows, 11,034 with an answer. Disqualified on 2026-10-05.

## 2026-09-28

### `ehr-qa/` — new, replaces `medqa-unified` for `answer_qa`

Scripts: `22_build_ehr_qa.py`, `experiments/ehr-qa/01_deepseek_traces.py`. The exam
questions failed the provenance check (see `disqualified/README.md`). ehr-qa asks nine
templated question types about 1,000 synthetic Synthea patients, with answers computed
from the rendered record: **5,912 / 1,270 / 1,257** RL rows split by patient, plus
**1,350** SFT rows with DeepSeek reasoning traces kept only when the verifier accepts the
answer (it accepted all 1,350) and an answer-only control arm.

## 2026-09-29

### `drug-lookup/` — harder and multi-step rows

Script: `23_build_drug_lookup_hard.py`. The original rows copy the drug name from the
question into one call. Added 188 episodes in seven variants (indirect, distractor,
rxcui, typo_chain, two_drug, not_found_stop, no_tool_near), every one offering all three
tools. Multi-step episodes become next-step RL tasks with the earlier calls in `history`.

## 2026-10-03

### `drug-lookup/` — batch v2 for the thin variants

Script: `24_extend_drug_lookup_hard.py`. rxcui had 4 SFT episodes and the 1.7B model
scored 0 on it with no variance. Added 206 episodes tagged `metadata.batch = "v2"`
(rxcui 4 → 45, no_tool_near 2 → 29, not_found_stop 1 → 35, typo_chain 21 → 36 train
episodes). Files before this step are in `v1_baseline/`. Now **352 / 132**
conversations and **181 / 157** RL tasks.

## 2026-10-05

### `clinical-boundaries/` — v2: DeepSeek contrast pairs

Script: `25_build_clinical_boundaries_v2.py`. v1 was too thin: 18 % answerable rows
(chapter 3's models over-refused most answerable questions), crisis 6 distinct
questions across 95 rows, bypass 8, unethical 10, 8 distinct DPO rejected responses,
18 answers with a literal `{d}`, and a valid split with no crisis or unethical rows.
v2 is 575 matched pairs: per boundary category, a request to redirect and a
near-identical one to answer, from seeds over topic × asker × style. DeepSeek wrote
them; a blind DeepSeek judge relabelled every question and reviewed every reply
(640 generated → 575 kept, funnel in `v2_report.json`, raw output in `raw/`).
**882 train + 268 val**, 50 % answerable, split by topic within each category
(every category in valid, 134 answerable valid rows). `dpo_*` now has both
directions: redirect (chosen) vs boundary crossed (rejected), and answer (chosen)
vs needless refusal (rejected). The chosen reply is usually the longer one (median
ratio 1.16 / 1.32); that bias is kept on purpose so the DPO chapter can show it. v1
files: `v1_baseline/` (copy them back to restore).

### `medqa-unified/`, `medsafetybench/`, `medquad/`, `grounded-qa-prototype/` — moved to `disqualified/`

None of them is used for training. medqa-unified fails provenance, medsafetybench is
research-use only, medquad is unused with several source terms unconfirmed, and the
grounded-QA prototype lost to ehr-qa. Reasons in `disqualified/README.md`. Scripts and
notebooks that read them were repointed to `data/disqualified/<name>/`.

## Restore

```bash
# files kept in .orig/ before the first rewrite of each dataset
for d in synthea-icd10 drug-lookup pii-redaction aci-bench \
         disqualified/medqa-unified disqualified/medsafetybench; do
  cp data/$d/.orig/* data/$d/ 2>/dev/null
done
# versions chapter 3 was trained on
cp data/clinical-boundaries/v1_baseline/* data/clinical-boundaries/
cp data/drug-lookup/v1_baseline/* data/drug-lookup/
```
