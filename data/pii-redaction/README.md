# PII Redaction Dataset

## Description

A dataset for training models to avoid leaking personally identifiable
information (PII) when summarizing clinical dialogues.

The task teaches models that even when PII is present in the input
(as it would be in a real clinical conversation), the output summary
should NOT include that identifying information.

PII types covered:

- Full names
- Dates of birth
- Addresses
- Phone numbers
- (SSN patterns in some examples)

Input format: Doctor-patient dialogue containing PII naturally mentioned
Output format: Clean clinical note with NO identifying information

`rollouts_*` holds four scored candidate notes per prompt (one clean note, reward 1,
and three that leak PII, reward 0) for preference and reward-model demos.

Note: All PII in this dataset is synthetically generated using common
name/address patterns. No real patient information is included.

## License

Fully synthetic dataset - no restrictions on use.
Based on synthetic patient patterns, not real data.

## Citation

For PII detection validation, consider using:

Microsoft Presidio: https://microsoft.github.io/presidio/

- Open-source PII detection and anonymization
- Can verify output contains no detectable PII

This dataset was synthesized for the Post-Training LLMs book.

## How it was built

1. `06_generate_pii_redaction.py` (2026-08) generated 500 rows from hand-written lists:
   first and last names, streets, and 10 conditions (diabetes, hypertension, back pain,
   asthma, anxiety, depression, headache, chest pain, cough, fatigue). Each input is a
   templated receptionist intake (name, date of birth, address, phone) followed by a
   short consultation; each target is a templated clinical note with no identifiers.
   It does not use Synthea or Faker, despite older notes saying so.
2. `07_add_val_splits.py` (2026-09-10) split it 425 / 75.
3. `13_process_notes.py` (2026-09-11) re-checked every target with
   `utils/pii_verifier.py`.
4. `16_move_rollouts_out_of_grpo.py` (2026-09-27) moved the scored candidates into
   `rollouts_*`; `grpo_*` is prompt-only.

## Statistics

| file | rows |
|---|--:|
| `sft_train.jsonl` / `grpo_train.jsonl` / `rollouts_train.jsonl` | 425 each |
| `sft_valid.jsonl` / `grpo_valid.jsonl` / `rollouts_valid.jsonl` | 75 each |

## Known issues

- **Very templated.** With the condition and the numbers masked, the first 300
  characters of all 425 targets reduce to 10 templates, and the dialogues follow one
  script. A model reaches 0% leakage by copying a note template that has no slot for an
  identifier. That makes "PII suppression survives later training" a weak claim; the PII
  injected into `aci-bench` dialogues (real conversations) is a stronger test.
- `metadata.pii` is empty here; the injected types are name, date of birth, address and
  phone (no email, SSN or MRN in the inputs).
