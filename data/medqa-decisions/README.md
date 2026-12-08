# MedQA decisions (chapter 5)

MedQA-USMLE 4-option questions converted into Unsloth `FastDecisionModel` rows by
`experiments/ch5-decisions/10_convert_medqa.py` (seed 17).

**License status: unresolved.** `data/disqualified/medqa-unified` was disqualified on 2026-10-05
because the questions come from commercial question banks and exam sites without stated
permission. The authors chose MedQA for chapter 5 on 2026-11-15; confirm with Manning before
publishing and do not print full questions verbatim. Source: `GBaker/MedQA-USMLE-4-options`
(card says CC BY 4.0; the original repo jind11/MedQA says MIT). Cite Jin et al. (2020),
arXiv:2009.13081.

## Row format

```json
{"state": "<patient vignette>",
 "questions": {"clinical_decision": {"type": "choice",
                                     "instructions": "<final question>",
                                     "criteria": {"A": "...", "B": "...", "C": "...", "D": "..."}}},
 "gold": {"clinical_decision": "B"},
 "meta": {"source": "GBaker/MedQA-USMLE-4-options", "step": "step2&3"}}
```

`build_dataset` reads only `state`, `questions` and `gold`; `meta` is ignored.

## Splits

| split | rows | from |
|---|---:|---|
| train | 3,613 | MedQA train |
| validation | 451 | 10% of MedQA train (checkpoint selection) |
| calibration | 451 | 10% of MedQA train (temperature fit) |
| test | 588 | MedQA test |

Only `step2&3` questions (clinical management) are kept: 6,308 `step1` questions dropped, 37
without a final question, 3 with long or duplicate options. Options are shuffled per row, so the
correct letter is close to 25% for each of A-D.
