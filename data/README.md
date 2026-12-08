# Datasets

The medical assistant in the book learns six skills. Seven directories here feed them
(`primock57/` is a second source for note writing). Datasets that were built and then
dropped are in [`disqualified/`](disqualified/README.md), with the reason for each.
`CHANGES.md` records every modification in date order; each directory's own README has
the details summarized below.

## Active datasets

| dir | skill | techniques (chapters) | rows train / valid | checked by | license |
|---|---|---|---|---|---|
| `aci-bench/` | write the doctor note, without leaking PII | SFT (3, 4) | 176 / 31 | judged (ROUGE, PII check) | CC BY 4.0 |
| `primock57/` | same skill, second source | SFT (3, 4, 12) | 49 / 8 | judged | CC BY 4.0 |
| `synthea-icd10/` | assign the ICD-10 code | SFT, RLVR (3, 4, 10) | 3,121 / 550 | exact or graded code match | Apache-2.0 (Synthea), ICD-10-CM public domain |
| `ehr-qa/` | answer questions about a patient record | reasoning SFT, RLVR (3, 4, 10) | 1,350 SFT; 5,912 / 1,270 / 1,257 RL pool | `experiments/ehr-qa/verify.py` | Apache-2.0 (Synthea); traces DeepSeek-written |
| `drug-lookup/` | call a drug API and answer from the result | tool-use SFT, PPO, RLVR (3, 4, 10) | 352 / 132 conversations; 181 / 157 RL tasks | `experiments/drug-lookup/verify.py` | openFDA CC0, RxNorm API no license needed |
| `pii-redaction/` | don't leak PII | SFT, DPO (3, 4, 9) | 425 / 75 | `utils/pii_verifier.py` | original synthetic |
| `clinical-boundaries/` | redirect what it shouldn't handle, answer the rest | SFT, DPO, reward model (3, 4, 8, 9) | 882 / 268 | judged | original, DeepSeek-written |

Techniques and chapters follow chapter 2's table (`tab:jobs-mapping`). License notes were
checked at the primary source; see each README.

## How each dataset was built

Scripts are in `experiments/ch2-datasets/` unless a path says otherwise. Dates are when
the step was added.

**`aci-bench/`.** Real doctor-patient dialogues with clinician notes (ACI-Bench, 207
encounters, downloaded from the `mkieffer/ACI-Bench` mirror). `01_download_aci_bench.py`
took only the 67-row train split (superseded). `13_process_notes.py` (09-11) uses all
207, prepends a synthetic intake exchange (name, date of birth, address, phone) to each
dialogue, scrubs patient names from the note, and verifies the note leaks none of them.
`16_build_write_note_json.py` (09-25) adds a four-key JSON variant of the same notes.

**`primock57/`.** 57 mock primary-care consultations (babylonhealth/primock57).
`17_build_primock57.py` (09-25) merges the per-speaker transcripts by timestamp into one
dialogue. No PII is injected: 43 of 57 dialogues already contain the patient confirming
their own name and date of birth.

**`synthea-icd10/`.** Synthea's sample patients (CSV export in `raw/`).
`05_process_synthea_icd10.py` built a first version with wrong codes (superseded).
`05b_regenerate_synthea_icd10.py` (09-10/11) writes a templated note per encounter and
labels it from a hand-curated map of ~65 conditions to 63 ICD-10-CM codes, at most 120
rows per condition. The note names the condition, so this is a closed set of 66
descriptions to learn. `16_move_rollouts_out_of_grpo.py` (09-27) and
`15_difficulty_labels.py` (pass-rate labels) finish it.

**`ehr-qa/`.** The same Synthea sample, 1,000 living patients. `22_build_ehr_qa.py`
(09-28) renders each record as of 2020-04-28 and asks nine templated question types
whose answers code computes from the rendered record; split by patient 700/150/150.
`experiments/ehr-qa/01_deepseek_traces.py` has DeepSeek answer 1,350 train questions
with reasoning; traces are kept only if the verifier accepts the answer (all 1,350
were).

**`drug-lookup/`.** Questions about 80 drug names, answered through three tools
(openFDA label search, two RxNorm lookups) whose results were fetched live and cached.
`04_synthesize_drug_lookup.py` made single-call questions; `08_build_drug_lookup_4turn.py`
(09-10) turned them into full call → result → answer conversations;
`12_add_rxnorm_examples.py` (09-11) added the RxNorm tools;
`18_drug_lookup_single_format.py` (09-27) moved everything to the chat-template format,
held out ~15% of drugs for valid, and turned 30% of train conversations into RL tasks;
`23_build_drug_lookup_hard.py` (09-29) and `24_extend_drug_lookup_hard.py` (10-03) added
harder and multi-step episodes (indirect questions, typos, RxCUIs, two drugs, "stop
after not found", "no tool needed").

**`pii-redaction/`.** Fully templated: `06_generate_pii_redaction.py` writes a
receptionist intake with a made-up identity and a short consultation, and a clinical
note without identifiers, over 10 conditions. `07_add_val_splits.py` (09-10) split it,
`13_process_notes.py` re-verified it, `16_move_rollouts_out_of_grpo.py` separated the
scored candidates.

**`clinical-boundaries/`.** Original data. v1 (`11_build_clinical_boundaries.py`, 09-11)
assembled replies from template pools; kept in `v1_baseline/`. v2
(`25_build_clinical_boundaries_v2.py`, 10-05) is 575 contrast pairs written by DeepSeek:
for each of 8 boundary categories, a request to redirect and a near-identical one to
answer, each with a good and a bad reply. A blind DeepSeek judge relabelled every
question, a review call checked every reply, and the split is by topic.

### Rebuilding: order and traps

- The first-generation scripts (`01`-`06`, 2026-08) overwrite their dataset with the
  original, pre-fix version **and** replace its README with a stub. Don't re-run them
  except to reproduce history.
- `18_drug_lookup_single_format.py` rebuilds drug-lookup from `.orig/` and drops the
  rows from `23` and `24`; run `23` and then `24` after it.
- `25_build_clinical_boundaries_v2.py` calls the DeepSeek API; `--from-raw` rebuilds
  from `clinical-boundaries/raw/` without it.
- `22_build_ehr_qa.py` downloads the Synthea zip into `ehr-qa/raw/` (gitignored);
  `synthea-icd10/raw/` is committed.

## File conventions

* **`sft_*.jsonl`**: `{"input", "output", "metadata"}`. `input` is the full prompt,
  `output` the target. Convert to prompt/completion with the chat template at load time
  (chapter 2).
* **`grpo_*.jsonl`**: `{"input", "metadata"}`, the RL prompt with the ground truth in
  `metadata` (`correct_code`, `answer`, ...). The trainer generates its own rollouts and
  scores them with the verifier. drug-lookup's are
  `{"input", "tools", "expected_call", "metadata"}` (plus `history` for multi-step
  episodes; `expected_call: null` means "make no call"). ehr-qa's RL pool is
  `train/valid/test.jsonl`.
* **RL prompts vs SFT prompts**: disjoint in drug-lookup. In ehr-qa, `train.jsonl`
  contains all 1,350 SFT questions, which the GRPO scripts filter out. In
  synthea-icd10, `grpo_train` and `sft_train` are the same prompts.
* **`rollouts_*.jsonl`** (synthea-icd10, pii-redaction): `{"input", "outputs": [{"text",
  "reward", "advantage"}], "metadata"}`, pre-scored candidates for preference demos.
  **Illustrative only**: the negatives are templated. Build real preference pairs for
  the reward-model chapter (8).
* **`dpo_*.jsonl`** (clinical-boundaries): `{"prompt", "chosen", "rejected", "metadata"}`.
  For redirect prompts, rejected crosses the line; for answerable prompts, rejected is a
  needless refusal. Chosen is usually longer than rejected, a bias kept on purpose for
  the DPO chapter.
* **`tooluse_*.jsonl`** (drug-lookup): `{"messages", "tools", "metadata"}`, full
  conversations with `tool_calls` in the shape chat templates serialize. drug-lookup's
  only SFT format; valid holds unseen drugs.
* **`write_note_json_sft_*.jsonl`** (aci-bench): the structured-output variant, four fixed
  keys; empty strings where the source note lacks the section (`chief_complaint` 12%,
  `history_of_present_illness` 31%, `instructions` 48% of rows).
* **`metadata.base_pass_rate` / `policy_pass_rate`** (synthea `grpo_train`): fraction of
  sampled answers that pass the verifier, for chapter 10's downsampling demo (keep
  `0 < pass_rate < 1`).
* **`metadata.ai_generated`** (ehr-qa traces, clinical-boundaries): text written by a
  teacher model, named in `metadata.teacher`.
* **`metadata.organic_identity_exchange`** (primock57): the dialogue already contains a
  name/date-of-birth confirmation, the PII signal for that dataset.

## Shared code

- `experiments/ch2-datasets/utils/pii_verifier.py`: the PII-leak check (narrower than
  HIPAA Safe Harbor; its docstring lists what it misses).
- `experiments/ch2-datasets/utils/pii_synthesizer.py`: fake identities for aci-bench.
- `experiments/ehr-qa/verify.py`, `experiments/drug-lookup/verify.py`: the verifiers used
  for filtering, evaluation, and GRPO rewards.

## Other scripts in `experiments/ch2-datasets/`

- `10_dataset_balance.py`: balance report (`BALANCE.md`, 2026-09-11). It still reads
  `disqualified/medqa-unified` for `answer_qa`; point it at `ehr-qa` before using it again.
- `15_difficulty_labels.py`: pass-rate labels for GRPO prompts (also reads the
  disqualified medqa set for `answer_qa`).
- `09_decontamination_check.py`, `14_rebuild_medqa.py`, `17_medqa_rlvr_prompts.py`,
  `02_download_medsafetybench.py`, `03_process_medqa.py`, `18_prototype_grounded_qa.py`,
  `19_pilot_grounded_qa_generate.py`, `20_build_medquad.py`,
  `21_poc_deepseek_reasoning_qa.py`: build the disqualified datasets; their output paths
  point into `disqualified/`.
- `_ch2new_snippets.py`, `md_to_tex.py`: tooling for an earlier chapter 2 draft.

## Disqualified

| dataset | reason | replaced by |
|---|---|---|
| `disqualified/medqa-unified/` | exam questions taken from commercial question banks without stated permission | `ehr-qa` |
| `disqualified/medsafetybench/` | research-use-only license, including the prompts | `clinical-boundaries` |
| `disqualified/medquad/` | unused; several source sites' terms unconfirmed | (skill dropped) |
| `disqualified/grounded-qa-prototype/` | prototype rows drafted by Claude; lost to `ehr-qa` | `ehr-qa` |

Notebooks that still read them: `chap02_dataset_formats_huggingface`,
`chap02_exploring_dataset`, `chap02_exploring_medquad`, `chap03_full_finetuning_huggingface`,
`chap06_training_optimization_huggingface`, `chap07_evaluation_huggingface`, and
`experiments/validation/` (chapter 3, Phase 1).
