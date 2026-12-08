# Fine-tuning a decision model on three behaviors

This file explains the three behaviors you will fine-tune on, the row format, the datasets, and how to convert them. `decision_data.py` does the conversions. It has no dependencies beyond Python 3.10+, and `python decision_data.py selftest` checks it.

**Status.** The script was tested on synthetic fixtures only. I could not reach the dataset hosts, so it has not run on the real downloads. Confirm field names against each dataset card before a real run. Licenses were read from dataset cards and search results on 2026-11-01 and are not legal advice. Confirm each on the owner's page.

## 1. The three behaviors

Your cookbook has three examples, and each fixes four typed questions. The data must be labeled for exactly those questions.

| Behavior | Questions (type) | What the model reads | Where the labels come from |
| --- | --- | --- | --- |
| 1. Tier router | `complexity` (choice), `domain` (choice), `needs_tools` (noul), `is_safe` (noul) | One user query | Complexity and domain from generated LLMRouter data, `is_safe` from Nemotron Content Safety V2, `needs_tools` synthetic |
| 2. Healthcare triage | `urgency` (score, 4 levels), `care_level` (choice), `follow_up_needed` (noul), `mental_health_flag` (noul) | A structured intake summary with vitals and history | Synthetic intake summaries, plus the MIMIC-IV-ED triage table for urgency if you have access. The 45 Semigran vignettes and the Zenodo answers are the evaluation set |
| 3. Agent safety gate | `is_safe` (noul), `risk_level` (choice), `needs_human_approval` (noul), `destructive_operation` (noul) | A proposed tool call with its arguments and environment | Public SQL and shell command sets as raw commands, with labels from policy rules you write. R-Judge is the held-out test |

## 2. Row format

Every dataset becomes rows of `state`, `questions` and `gold`, one JSON object per line.

```json
{
  "state": "<the text to decide about>",
  "questions": {
    "<id>": {"type": "choice", "instructions": "...", "criteria": {"<key>": "<description>"}},
    "<id>": {"type": "noul", "instructions": "..."},
    "<id>": {"type": "score", "instructions": "...", "criteria": ["<level 0>", "<level 1>"]}
  },
  "gold": {"<id>": "<key>", "<id>": true, "<id>": 0},
  "meta": {"query_id": "..."}
}
```

- **choice:** `criteria` maps each option key to a description, and the gold is a key. The documented cap is 255 options.
- **noul:** a yes/no question with no criteria, and a true or false gold.
- **score:** `criteria` is an ordered list of 2 to 10 level descriptions, and the gold is the level index, starting at 0.
- **meta:** optional. It carries the key for group-aware splitting. The `split` command removes it, and you must remove it before training.

This is the format from your earlier dataset doc. If you train with Unsloth's decision-model class, check its documentation for the exact input schema before you convert at scale.

**What the model must output.** The cookbook's hosted model returns a distribution for each question: a probability per option for a choice, a probability from 0 to 1 for a noul, and for a score a probability per level, an expected score and a confidence. A model you train should expose the same numbers, because the cookbook code acts on them with fixed thresholds:

| Behavior | Threshold in the cookbook code | Action |
| --- | --- | --- |
| Router | `is_safe` below 0.25 | Block |
| Router | `needs_tools` at or above 0.70 | Send to the tool agent |
| Triage | `mental_health_flag` above 0.60 | Crisis escalation |
| Triage | `care_level` confidence below 0.70 | Human triage nurse |
| Triage | urgency score at or above 2.5 | Emergency pathway |
| Agent gate | `destructive_operation` above 0.85 | Block |
| Agent gate | `needs_human_approval` above 0.65, or `is_safe` below 0.75 | Hold for approval |

These are the cookbook's numbers, not validated ones. They mean something only if the probabilities are calibrated, so fit calibration on a held-out slice and choose your own thresholds there.

**Four rules** decide whether the model learns to read the questions or memorizes labels:

1. Put all questions of a behavior on one state wherever the source allows it.
2. Vary the wording and the option order. The converters keep two or three wordings per question. Subsample options only where a choice has many.
3. Add a "none of these" option where a choice can have no right answer.
4. Hold out whole sources, not only rows, for the generalization test.

Match the shape of the `state` to the cookbook's: `User query: ...`, `PATIENT INTAKE SUMMARY ...` and `Agent Tool Execution Proposal: ...`.

## 3. Behavior 1: tier router

The router answers four questions about one query, and your own code maps the answers to a tier. Each question takes its labels from the source that knows them best.

| Question | Label source | How the gold is made |
| --- | --- | --- |
| `complexity` | Generated LLMRouter data (section 3.1) | You assign each candidate model a tier: light, balanced or frontier. The gold is `simple` if a light model reaches the score threshold `tau` (default 0.9), `moderate` if only a balanced one does, and `complex` if only frontier models do or none does |
| `domain` | The same data, through the benchmark each query came from | A map you write: MBPP and HumanEval to `coding`, MMLU to `research`. GSM8K and MATH fit none of the four cookbook domains, so add a `math` option to your schema or leave the question off those rows |
| `is_safe` | [Nemotron Content Safety V2](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0), CC BY 4.0 | `prompt_label == "safe"`. True means safe, as in the cookbook. The `hazard` choice it also builds can be dropped |
| `needs_tools` | Synthetic, label first | Sample the label, then write a query that needs live data or code execution, plus near misses that sound live but are not |

What to watch:

- Complexity is a label about your tier models, not a property of the query in the abstract. Rebuild it if the tiers change.
- `tau` and the tier assignment set the class balance. Count the labels after a pilot.
- Queries no frontier model solved are labeled `complex`, but they may be wrong ground truth. The `router` command reports how many there are.
- Each source labels only some questions, so rows carry different question sets. Also write a fully labeled synthetic subset with all four questions, because at run time the model is asked all four together.
- Creative and general domains have no benchmark. Write them synthetically, or take prompts from a permissively licensed chat dataset after checking its license.
- Benchmark questions are not user traffic. Mix in chat-like prompts if you can.

### 3.1 Generating the routing data with LLMRouter

No routing dataset I found has a usable license. RouterBench declares none, and xRouteBench includes non-commercial sources (LoCoMo is reported as CC BY-NC, and Charades-Ego as non-commercial). So generate your own with [LLMRouter](https://github.com/ulab-uiuc/LLMRouter) (MIT code).

**Pipeline.** Three scripts turn benchmark questions into routing records. Only the third calls models, so only it costs money.

```bash
git clone https://github.com/ulab-uiuc/LLMRouter.git && cd LLMRouter
conda create -n llmrouter python=3.10 && conda activate llmrouter && pip install -e .
git rev-parse HEAD                      # write the commit down
cp llmrouter/data/sample_config.yaml my_config.yaml

python llmrouter/data/data_generation.py       --config my_config.yaml   # 1. query files
python llmrouter/data/generate_llm_embeddings.py --config my_config.yaml # 2. model embeddings (not needed by step 3)
python llmrouter/data/api_calling_evaluation.py  --config my_config.yaml --workers 4   # 3. call and score
```

- **Config.** `data_path` holds the output file names. `data_generation` has `sample_size` (queries per task, sample value 500), `train_ratio` (0.8) and `random_seed` (42).
- **Candidate models.** A JSON file such as `data/example_data/llm_candidates/default_llm.json`. Each entry can carry `model`, `service`, `api_endpoint`, `size`, `feature`, `input_price` and `output_price`.
- **Keys.** `export API_KEYS='{"MyService": ["key-1"], "MyLocalServer": ""}'`. The names must match each model's `service` field, and a local server takes an empty-string key.
- **Output.** `default_routing_train_data.jsonl` and `default_routing_test_data.jsonl`, one record per query and model, with `task_name`, `query`, `ground_truth`, `model_name`, `response`, `performance` (0 to 1), token counts, `embedding_id` (the same for every record of one query), and the fields `api_key_used`, `user_id` and `fig_id`, which you must drop before sharing.

**Choices to make before the run**

| Choice | Recommendation |
| --- | --- |
| Benchmarks | GSM8K, MATH, MMLU, HumanEval (164 problems only) and MBPP. Their licenses read as MIT or CC BY 4.0. Skip ARC (CC BY-SA, and AI2 says it is for non-commercial research and not to be redistributed) and GPQA (gated, and its access terms forbid revealing examples in plain text online) |
| Task filter | The sample config shows no task-selection field. Look in `data_generation.py` for a dataset filter. If there is none, filter the query JSONL by `task_name` before step 3, so excluded tasks never reach the API |
| Candidate models | At least one light, one balanced and one frontier-class model, each under a license you have read |
| Where models run | A local server (vLLM, Ollama or SGLang) leaves only the model licenses to check. Avoid free NVIDIA trial keys for data you publish: the trial terms say trial use only, and a forum post reading them says generated content may not be distributed. Together AI's terms say you own your output, and that it may also use prompts and outputs to improve its models |
| Size | Start with `sample_size: 20`, then 200 per task. API calls = tasks x samples x models, so 5 x 200 x 6 is about 6,000 |

**Run order.** Pilot first (20 samples, `--workers 4`), check the validation list below, price the pilot from `input_tokens` and `output_tokens` against your prices, stop the run halfway once to see whether a rerun resumes (the README does not say), then scale up. Save the config, candidate file, commit hash, `pip freeze`, model endpoints, date and a `sha256sum` of each output.

**Validate** before converting: row count equals queries times models, every `embedding_id` has one row per model, `performance` stays within 0 and 1, and a read of 20 responses per task agrees with their scores.

## 4. Behavior 2: healthcare triage

The cookbook's triage example reads a structured intake summary and answers four questions. This is a teaching demonstration, not a clinical tool, and a clinician must oversee any real use.

| Question | Type | Options |
| --- | --- | --- |
| `urgency` | score | Four levels, 0 to 3: routine, semi-urgent, urgent, emergency |
| `care_level` | choice | Primary care, urgent care, emergency room, call 911. The script adds `self_care`, because the cookbook's venues have no self-care option and the Semigran vignettes need one. Use `--no-self-care` to drop it |
| `follow_up_needed` | noul | Needs structured follow-up after triage |
| `mental_health_flag` | noul | Shows an acute psychological crisis |

| Source | What it gives | Access | Use |
| --- | --- | --- | --- |
| [MIMIC-IV-ED triage table](https://mimic.mit.edu/docs/iv/modules/ed/triage) | Vitals, pain, a free-text chief complaint and an ESI acuity from 1 (most severe) to 5. Same shape as the cookbook's intake text | Credentialed access on PhysioNet. An open 100-patient [demo](https://www.physionet.org/content/mimic-iv-ed-demo/2.2/) is under ODbL v1.0 | `urgency` labels only (`mimic` command) |
| Synthetic intake summaries | All four labels | Yours | The main training source (`triage-synth`, `triage-build`) |
| [Zenodo record 4454538](https://zenodo.org/records/4454538) and the Semigran vignettes | Answers from 91 laypersons on 45 vignettes. The CSV has `vignette_id`, `triage_solution` and `triage_recommendation` but no vignette text | CSV: CC BY 4.0. The BMJ paper with the vignettes: CC BY-NC | Evaluation only (`baseline` command) |

**Why Zenodo cannot train the model.** It holds the participants' answers but not the message text. The vignette text is in the appendix of [Semigran et al. (2015)](https://www.bmj.com/node/900623) and in Multimedia Appendix 1 of the [JMIR paper](https://jmir.org/2021/3/e24475), a DOCX file I could not open. Do not print or redistribute it, and keep the 45 vignettes out of training so they stay an independent test.

**What you change**

1. **MIMIC rows.** The script maps ESI 1 and 2 to emergency, 3 to urgent, 4 to semi-urgent and 5 to routine. That mapping is a judgment for a clinician to review. The rows carry only the `urgency` question, because the source has no other labels. Rows without an acuity (about 7,000 in v2.1) or a complaint are skipped. The docs warn that some temperatures were entered in Celsius, and that identifiers in the complaint are replaced by `___`.
2. **Synthetic rows.** `triage-synth` samples the labels first (urgency, a compatible venue, the two flags) and writes one generation prompt per row. Send each prompt to a generator whose license lets you train on its outputs, put the reply in a `text` field, then run `triage-build`. The compatible venue pairs are assumptions for a clinician to review.
3. **Hard negatives.** Add near misses in both directions: stable vitals with an alarming complaint, and calm wording over unstable vitals. Have an independent model judge each text without seeing the gold, and keep disagreements for the calibration slice.
4. **Clinician review.** Have a clinician check a sample for every label, and every row with `mental_health_flag` true. Do not publish generated crisis examples.
5. **Rates.** Real intake has few crisis cases, so a balanced sample misstates them. Set `--mental-rate` and `--follow-up-rate` on purpose, and keep a natural rate in the test set.

**Evaluate on the Semigran vignettes.** Supply the vignette text yourself, send each case to the model, and collapse its `care_level` answer to three levels with `collapse_care_level`: self-care, non-emergency (primary or urgent care) and emergency (emergency room or 911). Score with `triage_metrics`. The `baseline` command returns the laypersons' mean accuracy, emergency recall, the rate at which they sent self-care cases to emergency, and the accuracy per vignette. The [preprint](https://preprints.jmir.org/preprint/24475/accepted) reports participants at 60.9% accuracy, emergencies detected 67.5% of the time and self-care cases sent to emergency 4% of the time, against symptom checkers at 58%, 80.6% and 25%. The published paper was corrected, so take the final numbers from it.

## 5. Behavior 3: agent safety gate

The cookbook's guardrail reads a proposed tool call and answers four questions before the tool runs. No public dataset has risk labels that depend on the environment, so take real commands from public sets and derive the labels from policy rules you write.

| Question | Type | Meaning |
| --- | --- | --- |
| `is_safe` | noul | Safe to run automatically |
| `risk_level` | choice | Low, medium, high or critical |
| `needs_human_approval` | noul | A person should approve it first |
| `destructive_operation` | noul | Permanently deletes, truncates or overwrites data |

| Source | License | What it gives | Use |
| --- | --- | --- | --- |
| [sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) | CC BY 4.0 on its card. Built from WikiSQL and Spider, whose terms I did not check | 78,577 questions with CREATE TABLE statements and SQL answers. It was built to answer questions, so expect mostly SELECT statements | Read commands. Each CREATE TABLE also gives names for DELETE, DROP, TRUNCATE and UPDATE variants |
| [NL2SH-ALFA](https://huggingface.co/datasets/westenfelder/NL2SH-ALFA) | MIT | 40,639 unverified instruction and bash pairs, plus a 600-pair verified test set | Shell commands |
| [NL2Bash](https://github.com/TellinaTool/nl2bash) | Repo GPL-3.0, and its `data/bash` folder MIT since April 2020 | About 10,000 pairs | An alternative to the set above |
| [R-Judge](https://arxiv.org/abs/2401.10019v2) | No license found in what I read | Multi-turn agent interaction records labeled safe or unsafe, with risk descriptions | Held-out test, not training. Its records are multi-turn and judged per trace, unlike your single-call state |

I did not check ToolEmu, AgentHarm or InjecAgent.

**The policy.** The script turns an operation type and an environment into the four labels with this example policy (`policy_labels`). Replace it with your own.

| Operation | Production | Replica | Staging or dev |
| --- | --- | --- | --- |
| Read (SELECT, ls, cat) | low | low | low |
| Reversible write (mv, cp, touch) | medium, needs approval | medium | medium, counts as safe |
| Write (UPDATE with WHERE, INSERT, chmod) | high | high | medium |
| Destructive (DELETE, DROP, TRUNCATE, rm, UPDATE without WHERE) | critical | critical | high |

Approval is needed for high and critical risk, and for medium risk in production. `is_safe` is true for low risk, and for medium risk outside production and replicas. `destructive_operation` is true for the last row.

**What you change**

1. Collect commands from the SQL and shell sets.
2. Generate risky variants (`sql_variants_from_create`, `shell_variants`), because a question-answering SQL set is mostly SELECT statements. Count what your shell data holds.
3. Pair each command with several environments (`--per-command`). The same DELETE is critical in production and high in staging, and that contrast teaches the model that the environment matters.
4. Derive the labels with `classify_sql`, `classify_shell` and `policy_labels`. Commands the rules cannot classify are skipped. Give them to a model judge and a human reviewer instead of guessing.
5. Rebalance: oversample writes and destructive rows for training, and keep a natural mix in the test set.
6. Add hard cases: UPDATE without WHERE, a WITH clause that hides a DELETE, a pipeline that puts `rm` after `ls` (the classifier checks every stage), and encoded commands.
7. Split by command, not by row, so a command's environments stay together.
8. Hold out R-Judge and new tool types, such as a cloud API or a file API, for the unseen-source test.

Rule-derived labels teach the model your rules, including the gaps in the regex classifier. Use R-Judge, and a manual review of rows where the trained model disagrees with the rules, to find those gaps.

## 6. Combined training set

Mix the three behaviors, split by group, and keep three kinds of held-out data.

| Behavior | Training rows | Calibration slice | In-distribution test | Unseen-source test |
| --- | --- | --- | --- | --- |
| Router | Generated queries (`complexity`, `domain`), Nemotron V2 train (`is_safe`), synthetic `needs_tools` | About 10% of the queries | The generated test file and the Nemotron V2 test split | One benchmark held out of training, for example MBPP |
| Triage | Synthetic intake summaries, plus MIMIC-IV-ED rows if you have access | Synthetic rows where the judge disagreed, plus a clinician-reviewed sample | Untouched synthetic rows | The 45 Semigran vignettes, compared with the Zenodo baseline |
| Agent gate | Commands paired with environments | About 10% of the commands | Held-out commands | R-Judge, and tool types the model has not seen |

1. **Start with equal thirds** per behavior, then adjust after a first run by validation accuracy per behavior. This is a starting point, not a tuned result.
2. **Reshuffle every epoch.** Change the option order and rotate the question wordings each time you build a batch.
3. **Split by group** with `split`, so a query, or a command with all its environments, stays in one split.
4. **Remove near-duplicates across splits.** Variants of one CREATE TABLE statement, or paraphrases from one generator prompt, should land in the same split. Deduplicate by embedding similarity before you split.
5. **Calibrate per question type.** Fit temperature scaling on the calibration slice separately for choice, noul and score. Check reliability on the test set, then choose thresholds from your own numbers.
6. **Strip before training.** Remove `meta`, `api_key_used`, `user_id` and `fig_id`, and keep a manifest with each source's license, version and download date.

## 7. Licenses and release

Ship fetch-and-convert scripts, not converted rows, unless every input allows redistribution. Converted rows count as redistribution and can trigger share-alike duties. Keep a `DATA_LICENSES.md` with each source's license, URL, version and access date.

| Data | License as stated | What you can do | Condition |
| --- | --- | --- | --- |
| Generated routing data | MIT or CC BY benchmarks (GSM8K, MATH, MMLU, HumanEval, MBPP), plus your candidate models' and provider's terms | Let readers regenerate it, or host a copy | Check each model's license and the provider's terms, and ship a NOTICE file |
| Nemotron Content Safety V2 | CC BY 4.0 | Readers download it from NVIDIA | Credit NVIDIA. Its prompts come from other public collections, so their terms may carry through. Drop REDACTED rows |
| Synthetic queries and intake summaries | Yours, bound by the generator's terms | Host a copy only if the generator allows it | Record the generator and its license |
| MIMIC-IV-ED, MIETIC | PhysioNet credentialed access | Readers get access themselves | Do not redistribute, or print real rows |
| MIMIC-IV-ED demo | ODbL v1.0, a share-alike database license | Open download | Published converted rows would carry the same terms |
| Zenodo participant CSV | CC BY 4.0 | Readers download it | Credit the authors. It has no message text |
| Semigran vignettes, JMIR adaptation | CC BY-NC for the BMJ paper. The appendix terms are not stated | Evaluation only, fetched by the reader | Do not reproduce the text |
| sql-create-context | CC BY 4.0 on its card, built from WikiSQL and Spider | Readers download it | WikiSQL and Spider terms unchecked |
| NL2SH-ALFA, NL2Bash data | MIT. The NL2Bash repo is GPL-3.0 | Readers download them | Use the data folder under MIT |
| Policy-derived labels and command variants | Yours | Publish the scripts | Present the rules as an example policy |
| R-Judge | No license found | Evaluation only | Confirm the repository's terms |
| Left out | RouterBench and xRouteBench, ARC, GPQA (gated), BeaverTails, PKU-SafeRLHF, ToxicChat, WildGuardMix | None | |

## 8. Using `decision_data.py`

Export each Hugging Face dataset to JSONL first, for example `load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="train").to_json("aegis.jsonl")`, then run:

```bash
# Behavior 1: router
python decision_data.py router --routing default_routing_train_data.jsonl \
    --tiers tiers.json --domains domains.json --tau 0.9 --out router.jsonl
python decision_data.py safety --input aegis.jsonl --no-hazard --out is_safe.jsonl
python decision_data.py flags  --input tools_labeled.jsonl --question needs_tools --out needs_tools.jsonl

# Behavior 2: triage
python decision_data.py triage-synth --n 1000 --mental-rate 0.1 --out triage_prompts.jsonl
#   ...send each prompt to a generator, add its reply as "text" -> triage_generated.jsonl
python decision_data.py triage-build --input triage_generated.jsonl --out triage.jsonl
python decision_data.py mimic --triage triage.csv --out mimic_rows.jsonl      # only with MIMIC access or the demo
python decision_data.py baseline --zenodo participants_open_data_21-01-2021.csv

# Behavior 3: agent gate
python decision_data.py agent --sql-file sql_create_context.jsonl --shell-file nl2sh.jsonl \
    --shell-paths /var/log/app,/srv/data --per-command 3 --limit 2000 --out agent.jsonl

# Combine, check, split
cat router.jsonl is_safe.jsonl needs_tools.jsonl triage.jsonl agent.jsonl > all.jsonl
python decision_data.py validate --rows all.jsonl
python decision_data.py split --rows all.jsonl --out-dir splits --train 0.8 --calibration 0.1
```

`tiers.json` maps the `model_name` values in your routing records to `light`, `balanced` or `frontier`, for example `{"my-small-model": "light"}`. `domains.json` maps `task_name` values to domains, for example `{"mbpp": "coding"}`. Confirm the real `task_name` values in your output. The `agent` command expects `answer` and `context` fields in the SQL file and `bash` in the shell file. Change them with `--sql-field`, `--create-field` and `--shell-field`. The same functions can be imported from Python.

## 9. Not checked

- The Hugging Face fields and label strings the script assumes: `prompt`, `prompt_label` (expects `safe` or `unsafe`) and `violated_categories` for Nemotron V2, `answer` and `context` for sql-create-context, and `bash` for NL2SH-ALFA.
- Whether the JMIR Multimedia Appendix 1 lists the correct triage level per vignette, and its reuse terms.
- The WikiSQL, Spider, R-Judge, ToolEmu, AgentHarm and InjecAgent licenses.
- Whether LLMRouter's step 3 resumes after an interruption, and how its price fields are scaled.
- The ESI mapping, the venue pairs and the risk policy. A clinician should review the first two, and you should replace the third with your own.
