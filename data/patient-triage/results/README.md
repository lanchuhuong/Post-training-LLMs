# Saved chapter 5 runs

Compact copies of the result files behind chapter 5's figures and tables
(source repo: `experiments/ch5-decisions/triage/results-240/`). The notebook
`notebooks/ch05_decision_models.ipynb` recomputes the book's numbers from them on a CPU.

| File | Run |
|---|---|
| `clef_lora-seed{17,29}.json` | Qwen3.5-4B + CLEF decision head + LoRA, 240 steps, H200 (`21_triage_modal.py`) |
| `token_lora-seed{17,29}.json` | Qwen3.5-4B + LoRA, label-token scoring (standard fine-tuning), same recipe |
| `modernbert_large-seed{17,29}.json` | ModernBERT-large, five heads, lr 1e-4, 8 epochs, L4 (`25_modernbert_triage.py`) |

Each file has run metadata (trainable parameters, training minutes, latency medians, temperatures)
and one row per decision for the 284 test messages (`test`) and, for the Qwen runs, the 126
calibration messages (`calibration`): `case_id`, `group` (twin pair), `task` (question), `kind`,
`label` (index of the teacher's top option), `target` (soft label) and the raw `logits`
(rounded to 5 decimals). Only the original prompt variant is kept (the robustness variants are
dropped).
