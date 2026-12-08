> **DISQUALIFIED (2026-10-05): not used for training.** Exam questions taken from commercial question banks and exam sites without stated permission. The "License" section below repeats the mirrors' labels, which do not cover that content. Replaced by `ehr-qa`. Details: [`../README.md`](../README.md).

# Medical QA Unified (MedMCQA + MedQA-USMLE)

## Description

A unified medical question-answering dataset combining:

1. MedMCQA: Questions from AIIMS and NEET PG medical entrance exams (India)

   - Covers 21 medical subjects
   - Many questions include expert explanations
   - Source: openlifescienceai/medmcqa

1. MedQA-USMLE: Questions from USMLE Step 1, 2 & 3 exams (USA)

   - Clinical case-based questions
   - Higher difficulty, longer clinical vignettes
   - Source: GBaker/MedQA-USMLE-4-options

Both datasets are 4-option multiple choice questions. The unified format uses:

- <think>...</think> tags for step-by-step reasoning
- <answer>X</answer> tags for the final answer (A, B, C, or D)

SFT format trains the model to generate correct answers with reasoning.
GRPO format provides multiple candidate answers with rewards for correct choices.

## License

MedMCQA: Apache 2.0 (commercial use allowed)
MedQA-USMLE: CC-BY-4.0 (attribution required)

Combined dataset inherits the most restrictive terms (CC-BY-4.0).
Attribution required for both source datasets.

## Citation

MedMCQA:
Pal, A., et al. (2022). MedMCQA: A Large-scale Multi-Subject Multi-Choice
Dataset for Medical domain Question Answering. CHIL 2022.

MedQA:
Jin, D., et al. (2021). What Disease does this Patient Have? A Large-scale
Open Domain Question Answering Dataset from Medical Exams. Applied Sciences.

## Statistics

- Training examples: 2000
- Validation examples: 0
- Formats: SFT, GRPO

## Files

- `sft_train.jsonl` - Supervised fine-tuning format
- `grpo_train.jsonl` - GRPO format with rewards
