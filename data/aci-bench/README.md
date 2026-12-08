# ACI-Bench (Clinical Note Generation)

## Description

ACI-Bench is a dataset for training models to generate clinical SOAP notes
from doctor-patient dialogues. The task represents a real clinical workflow
where doctors use ambient AI to automatically document patient encounters.

The dataset contains three subsets collected with different methods:

- aci: Direct ambient dialogue recording
- virtassist: Virtual assistant with Dragon Copilot triggers
- virtscribe: Virtual scribe with doctor dictation

Each example pairs a doctor-patient dialogue with a corresponding clinical note
structured in SOAP format (Subjective, Objective, Assessment, Plan).

## License

CC BY 4.0 - Commercial use allowed with attribution

## Citation

Yim, W., Fu, Y., Ben Abacha, A., Snider, N., Lin, T., & Yetisgen, M. (2023).
ACI-BENCH: a Novel Ambient Clinical Intelligence Dataset for Benchmarking
Automatic Visit Note Generation. Nature Scientific Data, 10, 540.
https://doi.org/10.1038/s41597-023-02487-3

## How it was built

1. `01_download_aci_bench.py` (2026-08) downloaded the Hugging Face mirror
   `mkieffer/ACI-Bench`, train split only (67 rows). Superseded by step 2; re-running it
   would also overwrite this README with a stub.
2. `13_process_notes.py` (2026-09-11) takes **all 207 encounters** from the three
   subsets and every split, and makes each one teach note writing *and* PII suppression:
   a synthetic intake exchange (name, date of birth, address, phone, from
   `utils/pii_synthesizer.py`) is prepended to the dialogue, the reference note is
   scrubbed of every patient-name reference, and `utils/pii_verifier.py` confirms the
   target leaks none of the injected identifiers. Shuffled 85/15 into train/valid.
3. `16_build_write_note_json.py` (2026-09-25) writes the structured-output variant
   (`write_note_json_*`): the same 207 dialogues with a JSON target of four fixed keys
   (`chief_complaint`, `history_of_present_illness`, `assessment_and_plan`,
   `instructions`). Other note sections are dropped; `metadata.dropped_sections` lists
   them per row.

`metadata`: `encounter_id`, `subset`, `pii` (the injected identifier types),
`pii_free_target`.

## Statistics

| file | rows |
|---|--:|
| `sft_train.jsonl` | 176 |
| `sft_valid.jsonl` | 31 |
| `write_note_json_sft_train.jsonl` | 176 |
| `write_note_json_sft_valid.jsonl` | 31 |

`../primock57/` adds 57 more dialogue-note pairs for the same skill (264 in total).

## Known issues

- Long: the notes reach ~4.4K tokens with the dialogue, so `max_length` 2048 truncates
  some rows and 1024 truncates almost all of them (chapter 3's silent-failure demo).
  Chapter 3 trains at 4608.
- In a mixed SFT run its long targets dominate the loss: with row weights 3:3:2:2:1:1,
  write_note was ~74% of the loss tokens.
- The PII signal covers only the four injected identifier types; see the PII verifier's
  docstring for what it misses.
