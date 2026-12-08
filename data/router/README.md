# Router dataset (chapter 13)

These files are generated. Do not edit them by hand; rebuild with:

```bash
python experiments/ch13-serving/build_router_data.py      # stdlib only, a few seconds, seed 0
```

It trains the chapter 13 router: chapter 5's decision model, picking one of five routes for a
request plus whatever is attached:

| Route | Adapter | Request | Attached payload |
|---|---|---|---|
| `write_note` | `notes-v1` | hand-written wordings ("Draft the visit note.") | visit dialogue (aci-bench, primock57) |
| `assign_code` | `codes-v1` | hand-written wordings ("Primary dx code?") | clinical note (synthea-icd10) |
| `answer_qa` | `qa-v1` | the record question from ehr-qa | EHR record (ehr-qa) |
| `drug_lookup` | `drug-v1` | the first user question from drug-lookup | usually none |
| `clarify` | none (the app asks the user) | unclear, two-task or off-scope wordings; clinical-boundaries patient questions | any or none |

What the build does to the source data:
- **Strips the template instruction** that starts every notes, codes and QA prompt. Otherwise the
  router learns to read that fixed first sentence instead of the request.
- **Attaches another behavior's payload to 25% of requests** (all routes except `answer_qa`), so the
  router has to read the request, not the shape of the attachment.
- **Splits train-side files by record** (encounter, condition, patient, question, pair) into
  train/calibration/policy, 70/15/15. Test comes from the held-out files. Codes are the exception:
  synthea's own splits share every condition, so whole conditions are held out instead.
  `stats.json` → `group_overlap` must be all zeros.
- **Puts each family of hand-written paraphrases in one split**, so test wordings are new.
- **Balances every split**: each route is trimmed to the smallest route's count.
- **Drops clinical-boundaries questions that name a drug from the drug-lookup set**, because those
  belong to `drug_lookup`.

| Split | Rows per route | Use |
|---|---|---|
| `train.jsonl` | 322 | fit the LoRA + decision head |
| `calibration.jsonl` | 50 | temperature scaling |
| `policy.jsonl` | 46 | choose the confidence threshold |
| `test.jsonl` | 98 | report (per-route recall, coverage, misroutes) |

Row fields: `id, label, request, payload, payload_kind, state, source, group, family`. `state` is
what the router reads: `User request: …\n\nAttached:\n<payload, first 1,500 chars or (nothing)>`.

Licenses follow the source datasets; see each source folder's README.
