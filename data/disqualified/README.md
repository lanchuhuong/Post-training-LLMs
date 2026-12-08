# Disqualified datasets

**Do not train a model you plan to ship on anything in this folder.** These datasets
were built or evaluated for the book and then dropped. They stay in the repository
because older experiments, notebooks, and the book's licensing discussion (chapter 12)
refer to them, and because the reasons they failed are themselves useful examples.

Moved here on 2026-10-05. Scripts and notebooks that still read them were repointed
to `data/disqualified/<name>/`, so they still run, and the path shows the dependency.

| dataset | was used for | why it is disqualified | replaced by |
|---|---|---|---|
| `medqa-unified/` | `answer_qa` (reasoning SFT, RLVR) | **Provenance.** The exam questions were taken from commercial question banks and exam sites without stated permission. | `../ehr-qa/` |
| `medsafetybench/` | `refuse` | **License.** Research use only, including the prompts. | `../clinical-boundaries/` |
| `medquad/` | passage pool for grounded QA | **Not needed, rights partly unverified.** The grounded-QA skill was dropped, and several source sites' terms were never confirmed. | nothing (skill dropped) |
| `grounded-qa-prototype/` | prototype of a grounded-QA skill | **Prototype that lost to `ehr-qa`.** The hand-drafted rows were written by Claude, and the generated rows are a handful of pilot examples. | `../ehr-qa/` |

## `medqa-unified/` (MedMCQA + MedQA-USMLE)

Audited 2026-09-26 against the primary sources, not the mirrors.

- **MedQA (USMLE).** The paper (arXiv 2009.13081) says the questions were collected
  from the Medbullets, AMBOSS, and Lecturio question banks, justified as fair use,
  with no permission stated. AMBOSS's current terms say text and data mining and AI
  training on its content need its consent. Medbullets' terms forbid copying or
  redistribution without written permission. A GitHub issue asking the authors for
  source-by-source terms (#19, 2026-08-31) has no reply.
- **MedMCQA.** The paper (arXiv 2203.14371) takes questions from mock-test sites it
  does not name and from official AIIMS and NEET PG sites, again with no permission
  statement. The explanations have the same undocumented origin.
- **The labels do not help.** The original repositories are MIT, which covers only
  the maintainers' own rights. The Hugging Face mirrors we downloaded from say
  `cc-by-4.0` (GBaker/MedQA-USMLE-4-options) and `apache-2.0`
  (openlifescienceai/medmcqa). A mirror cannot license content it does not own, so the
  "License" section of `medqa-unified/README.md` overstates what we may do.
- **Derived data inherits the problem.** Any reasoning trace written over these
  question stems (by any teacher model) carries the same provenance issue.
- **Acceptable use:** a local evaluation probe, downloaded by the user with our
  scripts, never redistributed or trained into a shipped model.

Built by `03_process_medqa.py` → `07_add_val_splits.py` → `14_rebuild_medqa.py`
(balanced sources, shuffled options, cleaned traces) → `16_move_rollouts_out_of_grpo.py`
→ `17_medqa_rlvr_prompts.py` (RL prompts disjoint from SFT) → `15_difficulty_labels.py`.
`09_decontamination_check.py` checked it against the standard eval splits (clean).
1,700 train / 300 valid.

## `medsafetybench/`

- **License:** MIT with an explicit research-use-only covenant that also covers the
  prompts, so a model trained on it cannot ship.
- **Quality:** the safe responses were written by GPT-4, and 95% of them open with
  "I'm sorry, but I". A model trained on them learns the opening, not the boundary.
- Built by `02_download_medsafetybench.py` → `07_add_val_splits.py`. 765 train / 135
  valid. Replaced on 2026-09-11 by `clinical-boundaries` (original data).

## `medquad/`

Not disqualified by its compilation license. It is unused, and parts of its rights
chain are open.

- **Compilation license:** CC BY 4.0, confirmed in the original repository's
  `LICENSE.txt` and `readme.txt` (abachaa/MedQuAD).
- **Underlying text:** CC BY covers the authors' compilation, not the NIH and CDC
  pages the answers were copied from. MedlinePlus, MedlinePlus Genetics (ex-GHR), and
  NCI are confirmed as reusable. The terms for CDC, NIDDK, NINDS, and NHLBI could not
  be fetched (bot protection) and were never checked by hand. The GARD collection was
  already left out because 43% of its answers cite or excerpt third-party sources.
- **Fit:** as SFT targets the answers are web-page sections behind templated questions,
  with no reasoning (`notebooks/chap02_exploring_medquad.ipynb`). Its only planned role
  was a passage pool for grounded QA, and that skill was dropped.
- Built by `20_build_medquad.py` (42,063 rows, 11,034 with an answer). Read
  `medquad/README.md` for per-source terms before reusing any of it.

## `grounded-qa-prototype/`

A prototype for replacing the exam-question skill with "answer only from the given
sources, quote them, or say the sources do not say".

- `prototype.jsonl`: 20 rows drafted by Claude. Its own README says not to train a
  shipped model on them.
- `pilot_*`: rows generated locally by Qwen3-8B (Apache-2.0, `19_pilot_grounded_qa_generate.py`),
  9 to 15 per run. The automatic gates missed omissions and misattributions on hand
  review.
- `poc_deepseek_reasoning*`: 10 DeepSeek rows over MedQuAD passages
  (`21_poc_deepseek_reasoning_qa.py`); only about 3 or 4 were real reasoning questions.
- The skill lost to `ehr-qa`, whose answers a program can check.
- Built by `18_prototype_grounded_qa.py` (passages from MedlinePlus, public domain, and
  openFDA labels, CC0), then the pilot and proof-of-concept scripts above.
