# PriMock57 (Clinical Note Generation)

## Description

PriMock57 is a dataset of 57 simulated primary-care telehealth consultations
(doctor-patient roleplay), each with an audio transcript and a clinician-written
note. Used here as a second source for the same `write_note` skill as `aci-bench`
(same task, same input/output shape) -- see `../aci-bench/` for the primary source
and `../CHANGES.md` for why this was added.

The source ships transcripts as two separate per-speaker `.TextGrid` (Praat
annotation format) files per consultation rather than one merged dialogue;
`experiments/ch2-datasets/17_build_primock57.py` merges the doctor and patient
tracks by timestamp into a single `[doctor] ... / [patient] ...` dialogue, matching
`aci-bench`'s format.

Unlike `aci-bench`, about 75% of these dialogues (43/57) already contain their own
scripted identity-verification exchange (the doctor asks the patient to confirm
name/DOB, a real telehealth data-protection step), so no synthetic PII is injected
here -- doing so on a first pass produced dialogues with two contradictory patient
identities and was reverted. `metadata.organic_identity_exchange` flags which rows
have it (best-effort regex, not exhaustive). The note target is still checked
against the shared identity-agnostic PII patterns (DOB/phone/SSN/MRN/street address)
in `experiments/ch2-datasets/utils/pii_verifier.py`.

## License

CC BY 4.0 - Commercial use allowed with attribution. Verified directly against the
`LICENSE.md` in the source repo (`babylonhealth/primock57` on GitHub), not just a
mirror's license tag.

## Citation

Papadopoulos Korfiatis, A., Moramarco, F., Sarac, R., & Savkov, A. (2022).
PriMock57: A Dataset Of Primary Care Mock Consultations.
Proceedings of the 60th Annual Meeting of the Association for Computational
Linguistics (Volume 2: Short Papers), 588-598.

## Statistics

- Training examples: 49
- Validation examples: 8
- Formats: SFT
- 43/57 rows carry an organic in-dialogue identity-verification exchange (real PII
  signal, not synthetic); the rest are plain note-writing examples.

## Files

- `sft_train.jsonl` - Supervised fine-tuning format
- `sft_valid.jsonl` - Validation set

## Regeneration

```
experiments/ch2-datasets/17_build_primock57.py
```
