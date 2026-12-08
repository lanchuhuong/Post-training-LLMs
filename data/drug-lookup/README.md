# Drug Lookup Tool-Calling Dataset

## Description

A synthesized dataset for training models to use drug information APIs
instead of relying on memorized (potentially outdated) drug knowledge.

The dataset teaches models to:

1. Recognize when a drug lookup is needed
1. Select the appropriate API (openFDA vs RxNorm)
1. Construct correct API queries
1. Extract relevant information from responses

Available tools:

- openFDA_drug_label: Search FDA drug label database
- rxnorm_findRxcui: Normalize drug names to RxNorm IDs
- rxnorm_approximateTerm: Fuzzy matching for misspelled drugs

Query types covered:

- Indications and usage
- Side effects / adverse reactions
- Contraindications
- Dosage and administration
- Drug interactions
- Pregnancy safety
- Warnings and precautions

SFT data is full tool-use conversations (`tooluse_*`): user question, tool call, tool
result, grounded answer, in the chat-template `tool_calls` shape. RL data (`grpo_*`) is
next-step tasks with one expected call each, checked by `experiments/drug-lookup/verify.py`.

## Harder and multi-step rows

`experiments/ch2-datasets/23_build_drug_lookup_hard.py` adds rows whose metadata has a `variant`.
Each offers all three tools, and results are cached live API responses.

| variant | what it tests | calls |
| --- | --- | --- |
| `indirect` | no query keywords in the question | 1 |
| `distractor` | two drugs named, the question is about one | 1 |
| `rxcui` | the user gives an RxCUI, search field is `openfda.rxcui` | 1 |
| `typo_chain` | typo or brand+strength, `rxnorm_approximateTerm`, then the label of the resolved drug | 2 |
| `two_drug` | two label lookups, one combined answer | 2 |
| `not_found_stop` | real name with no US label; after `NOT_FOUND` make no further call | 1 |
| `no_tool_near` | a drug is mentioned but no lookup is needed | 0 |

`typo_chain` questions ask for label content. Questions that only ask what a misspelled name
is stay single-step (the original `rxnorm_approximateTerm` rows), so the two do not conflict.

For RL, every call step becomes a next-step task
`{input, history, tools, expected_call, metadata}`. `history` holds the earlier gold calls and
tool results, so the single-call verifier still applies. `expected_call` is `null` when the
right behaviour is to make no call; `metadata.step` is the 0-based step and `metadata.n_calls`
the number of calls in the full episode. Held-out drugs never appear in train rows, and an
episode is either SFT or RL, never both. Run the script after `18_drug_lookup_single_format.py`.

## License

Synthesized dataset based on two public FDA/NLM sources (terms checked 2026-09-26):

- openFDA API: public domain under CC0 1.0 "unless otherwise noted"
  (https://open.fda.gov/terms/). Some third-party works on openFDA may not be public
  domain; they are supposed to be marked in the documentation, and the drug-label
  documentation carries no such marking. Do not imply FDA endorsement.
- RxNorm API: no license is needed to call it (the one exception, SNOMED CT inside
  RxClass, is not used here). NLM-created identifiers (RXCUIs) are public domain, and
  NLM asks for acknowledgement. The full RxNorm downloads contain proprietary source
  data and need a UMLS license, so never redistribute them. Do not imply NLM
  endorsement or use the NLM name or logo
  (https://lhncbc.nlm.nih.gov/RxNav/TermsofService.html,
  https://www.nlm.nih.gov/research/umls/rxnorm/docs/termsofservice.html).

The `tooluse_*` files embed cached live API responses for a small set of drugs. No
full openFDA or RxNorm data files are included.

## Citation

This is a synthesized dataset. If used in research, please cite:

openFDA: https://open.fda.gov/
RxNorm: Nelson SJ, et al. Normalized names for clinical drugs: RxNorm at 6 years.
J Am Med Inform Assoc. 2011;18(4):441-448.

## How it was built

1. `04_synthesize_drug_lookup.py` (2026-08): templated questions about 80 drug names (40 brand, 40
   generic) and 7 query types, each answered with one `openFDA_drug_label` call in a custom text format.
2. `07_add_val_splits.py` (2026-09-10): first train/valid split.
3. `08_build_drug_lookup_4turn.py` (2026-09-10): full conversations, with the tool result
   fetched live from openFDA and a final answer written from it; adds "answer directly"
   and "drug not found" rows.
4. `12_add_rxnorm_examples.py` (2026-09-11): `rxnorm_approximateTerm` (misspelled or
   strength-suffixed names) and `rxnorm_findRxcui` rows, results fetched live from RxNav,
   so choosing the tool is a real decision.
5. `18_drug_lookup_single_format.py` (2026-09-27): one format (chat `tool_calls`), the
   text-format `sft_*` files removed; ~15% of drugs held out so every valid row is about
   an unseen drug; 30% of tool-calling train conversations become RL tasks and leave
   SFT. Rebuilds from `.orig/`, so it deletes anything added by steps 6-7.
6. `23_build_drug_lookup_hard.py` (2026-09-29): the harder and multi-step variants in
   the table above, every row offering all three tools, results from
   `.openfda_cache_hard.json`.
7. `24_extend_drug_lookup_hard.py` (2026-10-03): more episodes for the variants that were
   too small to learn or measure (rxcui 4 → 45, no_tool_near 2 → 29, not_found_stop 1 → 35,
   typo_chain 21 → 36 train episodes), tagged `metadata.batch = "v2"`.

`v1_baseline/` holds the files after step 6 (what chapter 3's order/mixing runs used);
`.orig/` holds the files as they stood before step 5; step 5 always rebuilds from them.

## Statistics

| file | rows | original rows | hard variants | of which batch v2 |
|---|--:|--:|--:|--:|
| `tooluse_train.jsonl` (SFT conversations) | 352 | 131 | 221 | 117 |
| `tooluse_valid.jsonl` | 132 | 53 | 79 | 39 |
| `grpo_train.jsonl` (next-step tasks) | 181 | 54 | 127 | 68 |
| `grpo_valid.jsonl` | 157 | 53 | 104 | 52 |

45 distinct drugs in train, 10 held-out drugs in valid. `tool_schemas.json` defines
the three tools.

## Known issues

- The v2 valid rows use the same question templates as the v2 train rows (only the
  drugs differ), so a high score shows the behavior was learned, not that it
  generalizes to new phrasings.
- The RL reward accepts exactly one next call, so a reasonable alternative (try the label
  search, see "not found", then fuzzy-match) scores 0.
- After SFT on v2 most GRPO groups have no reward variance (87-99%); the remaining
  failures (typo_chain first call) are systematic, so they need SFT data, not RL.
