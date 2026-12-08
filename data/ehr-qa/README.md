# ehr-qa (questions about synthetic patient records)

## Description

Verifiable question answering over a patient's record, for reasoning SFT and RLVR
(skill `answer_qa`, chapters 2, 3, 4, 10). Each prompt holds one condensed Synthea
patient record (conditions, medications, immunizations, observations) and one question.
Code computes the answer from the **rendered** record, so every question is answerable
from the prompt alone and every answer can be checked by a program
(`experiments/ehr-qa/verify.py`, shared by trace filtering, evaluation, and the GRPO
reward). Inspired by MedGemma's EHRQA (arXiv 2507.05201), scaled down for small models:
a ~1K-token record instead of a full FHIR history, no terminology hierarchy hops, no LLM
rephrasing.

| question type | asks | answer |
|---|---|---|
| `condition_ever` | has the patient ever had X? | yes/no |
| `med_active` | is the patient still taking X? | yes/no |
| `med_reason` | for which condition was X prescribed? | letter A-D |
| `age_at_onset` | how old was the patient at the onset of X? | integer |
| `days_cond_to_med` | how many days after the onset of X was Y first prescribed? | integer |
| `imm_count` | how many times did the patient receive vaccine X? | integer |
| `obs_latest` | what is the most recently recorded X value? | number |
| `obs_count_above` | how many recorded X readings are strictly above N? | integer |
| `obs_change` | how much did X change from the earliest to the latest reading? | number (±0.05) |

Every question ends with a format hint (yes/no, letter, or number); without it the base
model answered yes/no to numeric questions.

## How it was built

1. `experiments/ch2-datasets/22_build_ehr_qa.py` downloads the Synthea sample CSV export
   (`synthea_sample_data_csv_apr2020.zip`) into `raw/` (gitignored), keeps the 1,000
   living patients, renders each record as of 2020-04-28, generates the questions from
   templates, and splits **by patient** 700 / 150 / 150 into `train`, `valid`, `test`.
2. `experiments/ehr-qa/01_deepseek_traces.py` samples 150 train questions per type
   (1,350) and asks DeepSeek (`deepseek-flash`, thinking on, `reasoning_effort=low`) to
   answer them, seeing exactly the student's prompt. A trace is kept only if its answer
   passes the verifier (rejection sampling). The teacher answered all 1,350 correctly,
   so the filter removed nothing.

## License

Synthea and its sample data: Apache-2.0, fully synthetic patients. DeepSeek's terms
allow training other models on its outputs; rows carry `metadata.ai_generated` and
`metadata.teacher`.

## Statistics

| file | rows | contents |
|---|--:|---|
| `train.jsonl` | 5,912 | RLVR pool: prompt + reference answer (700 patients) |
| `valid.jsonl` | 1,270 | held-out patients (chapter 3 evaluates on 25 per type) |
| `test.jsonl` | 1,257 | held-out patients |
| `sft_traces.jsonl` | 1,350 | `<think>` trace + `<answer>`, 150 per type |
| `sft_answer_only.jsonl` | 1,350 | the same questions, `<answer>` only (control arm) |

`stats.json` has per-type counts per split; `traces_report.json` the teacher's accuracy
and token usage.

## Known issues (from `notebooks/chap02_exploring_ehr_qa.ipynb`)

- **SFT prompts are also in `train.jsonl`.** All 1,350 SFT questions appear in the RLVR
  pool. The GRPO scripts (`experiments/ehr-qa/04_grpo.py`, `experiments/ch3-fullft/13_grpo.py`)
  drop them, leaving 4,562 prompts. Do the same in any new RL code.
- **Trace format.** 16 traces answer "No"/"Yes" instead of "no"/"yes", about 235 put an
  `<answer>` tag inside `<think>` as well as after it, and every trace opens "We need
  answer". The files are not cleaned; chapter 3 trained on them as they are.
- **Little variety around the record.** One template per question type, one system
  instruction, one record date, a format hint on every question, at most 12 medications
  and 3 observation types per record. Accuracy on these files is in-distribution.
- **Skewed answers.** `med_active` is 65% "no", `days_cond_to_med` 47% "0" (Synthea often
  prescribes on the diagnosis day), `imm_count` 51% "1". Report the most-common-answer
  baseline next to accuracy.
- **Headroom.** Qwen3-1.7B after trace SFT leaves most GRPO groups with no reward variance
  (77%), and Qwen3-4B's base model already scores 0.93. The informative types for RL are
  `age_at_onset` and `imm_count`.
