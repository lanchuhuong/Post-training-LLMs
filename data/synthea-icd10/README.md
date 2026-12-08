# Synthea ICD-10 Coding Dataset

## Description

A medical coding dataset derived from Synthea synthetic patient data.

The task is to assign the correct ICD-10-CM diagnosis code given a clinical
note describing a patient encounter. This mirrors real-world medical coding
workflows where human coders review documentation to assign billing codes.

Each note is a short template filled from one Synthea encounter (date, patient, age,
encounter type, chief complaint, history, assessment, plan). The chief complaint is the
condition's description verbatim, so the task is mapping a description to its code:
66 distinct complaints map one-to-one to 63 ICD-10-CM codes (56 three-character
categories), and every complaint in valid also appears in train. Treat it as a closed
set of codes to learn, not a test of coding unseen conditions.

## License

Synthea: Apache-2.0 (synthetic patient data generator)
ICD-10-CM: Public domain (US government work)

Combined dataset can be used freely with attribution.

## Citation

Synthea:
Walonoski J, et al. Synthea: An approach, method, and software mechanism
for generating synthetic patients and the synthetic electronic health care
record. J Am Med Inform Assoc. 2018;25(3):230-238.

ICD-10-CM:
Centers for Medicare & Medicaid Services. ICD-10-CM Official Guidelines
for Coding and Reporting. https://www.cms.gov/medicare/coding-billing/icd-10-codes

## How it was built

1. `05_process_synthea_icd10.py` (2026-08) downloaded the Synthea sample CSV export
   (`synthea_sample_data_csv_apr2020.zip`) into `raw/` (`patients`, `encounters`,
   `conditions`) and built a first version with a SNOMED-keyed map that had ~6 wrong
   codes over 15 classes. Superseded.
2. `05b_regenerate_synthea_icd10.py` (2026-09-10/11) keys on the condition description
   and uses a hand-curated map of ~65 conditions to correct ICD-10-CM codes (the
   certified NLM crosswalk needs a UMLS license). At most 120 rows per condition; a
   shuffled 15% goes to valid. Some conditions deliberately share a category
   (sinusitis J01/J32, diabetes E11/R73, lacerations) so a graded reward has something
   to grade.
3. `16_move_rollouts_out_of_grpo.py` (2026-09-27) moved the pre-scored candidate
   answers out of `grpo_*` into `rollouts_*`, leaving `grpo_*` as prompt + gold code.
4. `15_difficulty_labels.py` wrote `base_pass_rate` / `base_reward_var` (and
   `policy_pass_rate` / `policy_reward_var` from a trained checkpoint) into the
   `grpo_train` metadata, for chapter 10's downsampling demo.

Rewards: exact match, or the graded `icd_partial_reward` in
`experiments/validation/04_grpo.py` (1.0 exact, 0.4 right category, 0.1 valid but wrong).

## Statistics

| file | rows |
|---|--:|
| `sft_train.jsonl` / `grpo_train.jsonl` / `rollouts_train.jsonl` | 3,121 each |
| `sft_valid.jsonl` / `grpo_valid.jsonl` / `rollouts_valid.jsonl` | 550 each |

## Known issues

- `grpo_train` uses the same prompts as `sft_train` (3,120 of 3,121), so GRPO after SFT
  trains on prompts the model has already been supervised on. Held-out evaluation on
  `sft_valid` is still clean.
- Valid is a random 15% of rows, not split by condition (see the closed-set note above).
- The stored rollouts are illustrative; build real preference pairs for chapter 8.
