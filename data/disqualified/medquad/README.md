> **DISQUALIFIED (2026-10-05): not used for training.** Unused: the grounded-QA skill it fed was dropped, and the terms of several source sites (CDC, NIDDK, NINDS, NHLBI) were never confirmed. Details: [`../README.md`](../README.md).

# MedQuAD (passage pool, GARD removed)

## Description

MedQuAD is a collection of 47,457 medical question-answer pairs that Asma Ben Abacha
and Dina Demner-Fushman built from 12 NIH websites (cancer.gov, NIDDK, NINDS, NHLBI,
CDC, Genetics Home Reference, MedlinePlus and others). Each answer is a section of the
source web page, and each question is generated from a template ("What is (are) X ?",
"What are the symptoms of X ?"), with 16 question types among the answered rows.

It is **not a skill dataset** and has no `sft_*` splits. We use it as source text for
the grounded clinical QA skill: the model is shown a passage and a question and must
answer from the passage, quote it, or say "The provided sources do not say." The
answers here become those passages. We do not train on the answers directly: they are
long (median 125 words, up to 4,281), the questions are templated, and training a
small model to recall them from memory is knowledge injection, which chapter 12
argues does not work well. MedQuAD also contains no reasoning or explanations.

## Where the data comes from

- **Downloaded from** the original repository, `abachaa/MedQuAD` on GitHub (master
  branch), by `experiments/ch2-datasets/20_build_medquad.py`. The XML is flattened to
  one JSONL row per question-answer pair. Answer text is verbatim apart from
  whitespace (lines stripped, blank-line runs collapsed).
- **Not** from the `lavita/MedQuAD` Hugging Face mirror. The mirror is a faithful
  conversion, but it declares no license, its card wrongly says GARD answers were
  removed (they are present), and it drops 16 NINDS pairs stored in a lowercase XML
  variant. Those 16 pairs are included here.
- **License of the compilation:** CC BY 4.0, per the repository's `readme.txt` and
  `LICENSE.txt` (copied into this folder). Credit: Ben Abacha and Demner-Fushman,
  2019 (citation below).
- **License of the underlying text:** CC BY covers the authors' compilation, not
  the web pages it was taken from, so each source's own terms apply as well. Checked
  on 2026-09-27:

| Source | Answers | Terms |
|---|--:|---|
| GHR (now MedlinePlus Genetics) | 5,430 | Public domain (MedlinePlus "Using content" page lists Genetics summaries). |
| MedlinePlus Health Topics | 981 | Public domain (health topic summaries). |
| CancerGov | 729 | NCI: text is "free of copyright and may be reused without our permission"; credit NCI. |
| NIDDK, NINDS, NHLBI, CDC, NIHSeniorHealth | 3,894 | US federal works, so probably public domain; their policy pages refused automated access (403/404), so **not verified**. |
| A.D.A.M., MedlinePlus Drugs, Herbs & Supplements | 0 | Question-only rows. The original authors removed these answers to respect MedlinePlus copyright; we keep the rows exactly as shipped (`answer == ""`). |

When using this text, credit the source agency as well as MedQuAD, and do not imply
NIH, NLM or NCI endorsement.

## Why GARD was removed

The GARD collection (Genetic and Rare Diseases Information Center, 2,685 documents,
5,389 answers) is left out entirely. In an audit of the Hugging Face mirror, 2,340 of
its 5,389 answers (43%) cited or excerpted third-party sources: Orphanet frequency
data, GeneReviews citations, Mayo Clinic, Medscape and eMedicine links. That text is
not necessarily the NIH's own work, so the CC BY license on the compilation does not
settle the rights to it, and filtering row by row would be guesswork. The other
collections have few such mentions (GHR 28, NIDDK 6, CDC 4 answers out of 11,034),
mostly links in resource lists rather than excerpted text.

## Known issues

- **Genetics skew:** GHR is about half of the answered rows.
- **GHR "treatment" answers are link lists** (all 1,086 of them: "These resources
  address the diagnosis or management of ..."), not treatment information. Skip them
  as passages.
- **Age:** collected around 2017 to 2019. URLs are stale and NIHSeniorHealth has been
  retired. Use current MedlinePlus and openFDA text for anything about drugs or
  treatment.
- **Duplicates:** 48 answered rows repeat another row's question and answer.
- **IDs:** `question_id` is the original id and is not unique (one CancerGov file
  reuses its ids across seven sub-topics). Use `id` (`collection/file/position`).

## Statistics

- 42,063 rows, 11,034 with answers (GARD removed; 31,029 question-only rows from the
  three copyright-removed collections).
- Answer length: median 125 words, 90th percentile 396.

## Files

- `medquad.jsonl`: one row per question-answer pair with `id`, `question_id`,
  `question_type`, `question`, `answer`, `focus`, `category`, `synonyms`, `umls_cuis`,
  `umls_semantic_types`, `umls_semantic_group`, `document_id`, `source`, `collection`,
  `url`.
- `LICENSE.txt`: the CC BY 4.0 license file from the original repository.

## Citation

Asma Ben Abacha and Dina Demner-Fushman. "A Question-Entailment Approach to Question
Answering." BMC Bioinformatics 20, 511 (2019).

## Regeneration

```
notebooks/.venv/bin/python experiments/ch2-datasets/20_build_medquad.py
```
