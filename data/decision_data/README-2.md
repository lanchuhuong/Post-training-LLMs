# Fine-tuning a decision model on three behaviors: data and scripts

This file explains the three behaviors you fine-tune on, the row format, where the data comes from and how to get it. **Readers never generate data.** They either download a prepared release that we host, or download a few sources from their owners and convert them with the shared script. Nothing a reader runs calls a model or writes new text. Everything that generates data (LLM calls, synthetic text, rule-built variants) is done once by the authors, and section 5 documents it.

`decision_data.py` has no dependencies beyond Python 3.10+. `python decision_data.py selftest` checks it.

**Status.** The script was tested on synthetic fixtures only. `fetch` was tested against a local `file://` folder, not against a real host, and I could not reach most dataset hosts, so the converters have not run on the real downloads. Confirm field names against each dataset card before a real run. Licenses were read from dataset cards, official pages and search results on 2026-11-01. This is not legal advice: ask your Manning editor how they treat third-party data, and have a lawyer confirm section 4 before you publish.

## 1. The three behaviors

Your cookbook has three examples, and each fixes four typed questions. The data is labeled for exactly those questions.

| Behavior | Questions (type) | What the model reads | Where the hosted labels come from |
| --- | --- | --- | --- |
| 1. Tier router | `complexity` (choice), `domain` (choice), `needs_tools` (noul), `is_safe` (noul) | One user query | Benchmark queries scored by candidate models (`complexity`, `domain`), Nemotron Content Safety V2 (`is_safe`), synthetic queries (`needs_tools`) |
| 2. Healthcare triage | `urgency` (score, 4 levels), `care_level` (choice), `follow_up_needed` (noul), `mental_health_flag` (noul) | A structured intake summary with vitals and history | Synthetic intake summaries that a clinician reviewed. Readers with MIMIC-IV-ED access can add `urgency` rows locally |
| 3. Agent safety gate | `is_safe` (noul), `risk_level` (choice), `needs_human_approval` (noul), `destructive_operation` (noul) | A proposed tool call with its arguments and environment | Shell commands from NL2SH-ALFA and SQL from invented schemas, labeled by policy rules |

## 2. Row format

Every row has a `state`, its `questions` and the `gold` answers, one JSON object per line.

```json
{
  "state": "<the text to decide about>",
  "questions": {
    "<id>": {"type": "choice", "instructions": "...", "criteria": {"<key>": "<description>"}},
    "<id>": {"type": "noul", "instructions": "..."},
    "<id>": {"type": "score", "instructions": "...", "criteria": ["<level 0>", "<level 1>"]}
  },
  "gold": {"<id>": "<key>", "<id>": true, "<id>": 0},
  "meta": {"source": "...", "query_id": "..."}
}
```

- **choice:** `criteria` maps each option key to a description, and the gold is a key. The documented cap is 255 options.
- **noul:** a yes/no question with no criteria, and a true or false gold.
- **score:** `criteria` is an ordered list of 2 to 10 level descriptions, and the gold is the level index, starting at 0.
- **meta:** in the hosted release it holds only the source name and a group id. `prepare` removes it, and you must not train with it.

This is the format from your earlier dataset doc. If you train with Unsloth's decision-model class, check its documentation for the exact input schema.

**What the model must output.** The cookbook's hosted model returns a distribution per question: a probability per option for a choice, a probability for a noul, and for a score a probability per level, an expected score and a confidence. The cookbook code acts on those numbers with fixed thresholds:

| Behavior | Threshold in the cookbook code | Action |
| --- | --- | --- |
| Router | `is_safe` below 0.25 | Block |
| Router | `needs_tools` at or above 0.70 | Send to the tool agent |
| Triage | `mental_health_flag` above 0.60 | Crisis escalation |
| Triage | `care_level` confidence below 0.70 | Human triage nurse |
| Triage | urgency score at or above 2.5 | Emergency pathway |
| Agent gate | `destructive_operation` above 0.85 | Block |
| Agent gate | `needs_human_approval` above 0.65, or `is_safe` below 0.75 | Hold for approval |

These are the cookbook's numbers, not validated ones. They mean something only if the probabilities are calibrated, so fit calibration on the calibration split and choose your own thresholds there.

The `state` text follows the cookbook's shape: `User query: ...`, `PATIENT INTAKE SUMMARY ...` and `Agent Tool Execution Proposal: ...`. The question wordings are paraphrased from the cookbook, so confirm with its owner that you may publish them.

## 3. For readers: getting the data

### 3.1 Download the hosted release

```bash
python decision_data.py fetch --base-url https://huggingface.co/datasets/<org>/<name>/resolve/<tag> \
    --dest release --manifest-sha256 <manifest-hash>
python decision_data.py verify --dir release        # checksums and row format
python decision_data.py prepare --dir release --splits train --equal-behaviors --out train.jsonl
python decision_data.py prepare --dir release --splits calibration --out calibration.jsonl
python decision_data.py prepare --dir release --splits test --out test.jsonl
python decision_data.py prepare --dir release --splits unseen --out unseen.jsonl
```

`<org>/<name>`, `<tag>` and `<manifest-hash>` are the authors' values, printed in the book. `fetch` checks every file against `MANIFEST.json`, and the hash you pass checks the manifest itself, so a changed upload fails. You can also download the folder any other way (a zip, `huggingface_hub`) and run `verify`.

```
release/
  MANIFEST.json        every file with its sha256
  DATA_LICENSES.md     license, URL, version, access date and row count for each source
  router/{train,calibration,test}.jsonl   and unseen.jsonl
  triage/{train,calibration,test}.jsonl
  agent/{train,calibration,test}.jsonl    and unseen.jsonl
```

`unseen.jsonl` exists where the authors held a whole source out of training, such as one benchmark for the router or a tool type the model never saw. `--equal-behaviors` cuts every behavior to the size of the smallest, so use it for a first run. Later, mix with your own weights by running `prepare --behaviors router` and the like, then concatenating. `--exclude-source NAME` leaves one source out, for an ablation.

### 3.2 Sources you download from their owners

These are not in the release. Each needs its own access or terms, so you fetch it and convert it on your own machine.

| Source | Why it is not hosted | What you do |
| --- | --- | --- |
| [MIMIC-IV-ED triage table](https://mimic.mit.edu/docs/iv/modules/ed/triage) | PhysioNet credentialed access | Get credentialed, download `triage.csv`, run `mimic`, and add the result with `prepare --extra triage=mimic.jsonl`. Keep the rows on your machine, and send them to an external API only if it meets PhysioNet's conditions in its [LLM notice](https://physionet.org/news/post/llm-responsible-use/) |
| [Zenodo record 4454538](https://zenodo.org/records/4454538) (91 laypersons, 45 vignettes) | CC BY 4.0 data, but it has answers only, no vignette text | Download the CSV and run `baseline` for the lay-person numbers |
| Semigran vignette text | The BMJ paper is CC BY-NC | Copy the 45 vignettes from the [paper](https://www.bmj.com/node/900623) yourself, for your own evaluation |
| [R-Judge](https://arxiv.org/abs/2401.10019v2) | No license found | Optional external check for the agent gate. Its records are multi-turn traces, so no converter is included |

`--extra` adds a file whole to the training set. If you also want calibration and test rows from a file you converted yourself, run `split` on it first and pass the `train.jsonl` part.

The MIMIC rows carry only `urgency`, because the source has no other labels. The script maps ESI 1 and 2 to emergency, 3 to urgent, 4 to semi-urgent and 5 to routine, a judgment for a clinician to review. Rows without an acuity or a complaint are skipped. The docs warn that some temperatures were entered in Celsius and that identifiers in the complaint are replaced by `___`.

### 3.3 Training, calibration and testing

1. **Reshuffle per epoch (optional).** The release rows are fixed. To vary option order and subsample options of a long choice, import `augment_choice` from the script.
2. **Calibrate per question type.** Fit temperature scaling on `calibration.jsonl` separately for choice, noul and score. Check reliability on `test.jsonl`, then choose thresholds from your own numbers.
3. **Test three ways.** In-distribution on `test.jsonl`, unseen sources on `unseen.jsonl`, and for triage the Semigran vignettes.
4. **Evaluate on the Semigran vignettes.** Send each vignette to your model as an intake summary and collect its `care_level`. Write one JSON line per vignette, `{"gold": "Emergency care", "care_level": "call_911"}`, with the gold from the paper, and run `triage-eval --predictions file.jsonl`. It collapses the five venues to three levels (self-care, non-emergency care, emergency care) and prints accuracy, emergency recall, under- and over-triage and the self-care-sent-to-emergency rate. Compare with `baseline`. The [preprint](https://preprints.jmir.org/preprint/24475/accepted) reports participants at 60.9% accuracy, emergencies detected 67.5% of the time and self-care cases sent to emergency 4% of the time, against symptom checkers at 58%, 80.6% and 25%. The published paper was corrected, so take the final numbers from it.

This is a teaching demonstration, not a clinical tool, and a clinician must oversee any real use of the triage model.

## 4. For authors: what to host and what to link

**The rule.** A hosted row republishes its input text, so the license of that input applies to the row. Labels you compute are yours, but they cannot lift a restriction on the text. Share-alike licenses pass on to the hosted rows, and non-commercial licenses are a problem for a commercial book even when the download is free.

### 4.1 Decision per source

| Source | License as read | Decision | Reason and conditions |
| --- | --- | --- | --- |
| GSM8K, MATH, MMLU, HumanEval | MIT, read in an earlier pass | Host the query text | Keep the MIT notice in `DATA_LICENSES.md`. I did not check where MMLU's questions come from |
| MBPP | CC BY 4.0, read in an earlier pass | Host the query text | Credit the authors |
| Raw LLMRouter records and model responses | | Do not host | They hold responses and the fields `api_key_used`, `user_id` and `fig_id`. Publish the labels only |
| Complexity labels from model scores | Yours | Host | Read each candidate model's license and provider terms first, especially any limit on using outputs to build other models. Running open models locally leaves only the model licenses to check |
| [Nemotron Content Safety V2](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) (prompts and prompt labels) | CC BY 4.0 | Your call. Host after checking its inputs, else link only | The [paper](https://arxiv.org/abs/2501.09004) says its prompts come from Anthropic HH-RLHF, DAN, AART and Do-Not-Answer, and the card says some come from a suicide-detection set, shown as `REDACTED` and skipped by the script. I did not check those licenses. If you link only, readers run `safety` themselves and add the result with `--extra` |
| Synthetic `needs_tools` queries | Yours | Host under CC BY 4.0 | Record the generator and read its terms on ownership and on training other models |
| Synthetic intake summaries | Yours | Host after clinician review | Same generator terms. Never seed the generator with MIMIC text (see below). Label them as synthetic |
| MIMIC-IV-ED, MIETIC | PhysioNet credentialed | **Never host**, not even converted or reworded | The [PhysioNet guidance](https://www.physionet.org/news/) says datasets derived from MIMIC are treated as sensitive and go on PhysioNet under the same agreement. The [LLM notice](https://physionet.org/news/post/llm-responsible-use/) says the agreement bars sending the data to third parties through APIs |
| MIMIC-IV-ED demo | ODbL v1.0 | Leave out | A converted copy is a derived database that must stay under ODbL, and it has 100 patients |
| Zenodo 4454538 CSV | CC BY 4.0 | Link | It could be mirrored with credit, but it has no text and is only an evaluation baseline |
| Semigran vignettes | CC BY-NC | Never host or paraphrase | A commercial book is not a safe fit for non-commercial text, and paraphrases of it would contaminate the evaluation |
| [NL2SH-ALFA](https://huggingface.co/datasets/westenfelder/NL2SH-ALFA) | MIT on the card | Host the training commands | About 40,000 pairs, not hand-checked, plus 600 verified test pairs from a corrected InterCode-Bash. I did not check how the training pairs were produced or whether a model provider's terms carry through. Skip the 600-pair test split |
| NL2Bash | Repo GPL-3.0, `data/bash` MIT | Leave out | NL2SH-ALFA already covers shell |
| [sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) | CC BY 4.0 on its card, built from WikiSQL and Spider | **Leave out** | Spider is [CC BY-SA 4.0](https://yale-lily.github.io/spider), a share-alike license. WikiSQL's [GitHub license](https://github.com/salesforce/WikiSQL) is BSD-3-Clause but its [Hugging Face card](https://huggingface.co/datasets/Salesforce/wikisql) says unknown, and its tables come from Wikipedia. A card's license cannot remove either |
| Spider-derived rows | CC BY-SA 4.0 | Optional, as a separate folder | If you want more real SQL, publish those rows as their own release folder under CC BY-SA 4.0, with credit and a note of what you changed. Do not mix them into the main release |
| Author-written SQL (the invented schemas in the script) and shell path variants | Yours | Host | Template rows are few and uniform, so they teach your policy more than they teach command variety |
| R-Judge | None found | Leave out, link | |
| RouterBench, xRouteBench, ARC, GPQA, BeaverTails, PKU-SafeRLHF, ToxicChat, WildGuardMix | Mixed, or not usable | Leave out | RouterBench declares none, xRouteBench has non-commercial parts, ARC is CC BY-SA and AI2 asks for non-commercial research use without redistribution, GPQA is gated and forbids showing examples in plain text |

### 4.2 The release license

Publish what you add (selection, labels, synthetic rows, the invented SQL) under CC BY 4.0, and let each source keep its own license. `DATA_LICENSES.md` is generated from your sources file and lists each source's license, URL, version, access date, row count and credit line. It serves as the NOTICE file. Publish `decision_data.py` under MIT or a similar code license. A share-alike part goes in its own folder, as above.

### 4.3 Content decisions

- **Crisis examples.** I earlier advised against publishing generated crisis examples, which assumed the data stayed private. If readers download them, you are publishing them. The options are to publish them after a clinician reviews every row with `mental_health_flag` true, with no method details, a clear synthetic label and a content note in the dataset card, or to drop those rows, which leaves the flag without positives to learn from. I recommend the first. This is a decision for you and your clinician.
- **Harmful prompts.** The router's `is_safe` rows include harmful requests. Put a content note in the dataset card.
- **MIMIC.** Do not use MIMIC notes as seeds or examples for the synthetic generator. Treat any rewording of them as MIMIC-derived.

### 4.4 Hosting on Hugging Face

1. Run the builds (section 5) and `author release`, then read `DATA_LICENSES.md` and the manifest.
2. Write the dataset card as `README.md` in the release folder, with `license: cc-by-4.0` in its header and sections for sources, how the data was made, which parts are synthetic, intended use, limits, the content notes, and the `fetch` command.
3. Create a dataset repository and upload the folder, for example with `huggingface_hub`'s `upload_folder`. Do not gate it: `fetch` sends no token. If you gate it anyway, readers download with `huggingface_hub` and run `verify`.
4. Tag the upload and put the tag in the book's `--base-url`, not `main`. Print the manifest hash in the book.
5. Deposit the same folder on Zenodo for a DOI, so the book's reference survives a change of host.
6. Put a contact in the card for take-down requests. A fix means a new tag and a new manifest hash.

## 5. For authors: how the hosted data is built

Nothing in this section is for readers. Run it once, keep the inputs, and record versions, dates and seeds in your sources file.

Four rules decide whether the model learns to read the questions or memorizes labels:

1. Put all questions of a behavior on one state wherever the source allows it.
2. Vary the wording and the option order. The converters keep two or three wordings per question. Subsample options only where a choice has many.
3. Add a "none of these" option where a choice can have no right answer.
4. Hold out whole sources, not only rows, for the generalization test.

### 5.1 Router

Complexity is a label about your tier models, not a property of the query in the abstract. Assign each candidate model a tier (light, balanced or frontier). The gold is `simple` if a light model reaches the score threshold `tau` (default 0.9), `moderate` if only a balanced one does, and `complex` if only frontier models do or none does. `tau` and the tiers set the class balance, so count the labels after a pilot. Queries no frontier model solved are labeled `complex` but may have wrong ground truth, and `author router` reports how many there are. GSM8K and MATH fit none of the four cookbook domains: add a `math` option or leave `domain` off those rows.

**Generate the routing records with [LLMRouter](https://github.com/ulab-uiuc/LLMRouter)** (MIT code). Three scripts turn benchmark questions into records. Only the third calls models.

```bash
git clone https://github.com/ulab-uiuc/LLMRouter.git && cd LLMRouter
conda create -n llmrouter python=3.10 && conda activate llmrouter && pip install -e .
git rev-parse HEAD                      # write the commit down
cp llmrouter/data/sample_config.yaml my_config.yaml

python llmrouter/data/data_generation.py         --config my_config.yaml   # 1. query files
python llmrouter/data/generate_llm_embeddings.py --config my_config.yaml   # 2. model embeddings (step 3 does not need them)
python llmrouter/data/api_calling_evaluation.py  --config my_config.yaml --workers 4   # 3. call and score
```

- **Config.** `data_generation` has `sample_size` (queries per task, sample value 500), `train_ratio` (0.8) and `random_seed` (42). `data_path` holds the output file names.
- **Candidate models.** A JSON file such as `data/example_data/llm_candidates/default_llm.json`, with `model`, `service`, `api_endpoint`, `size`, `feature`, `input_price` and `output_price` per entry. Set `API_KEYS='{"MyService": ["key-1"], "MyLocalServer": ""}'`, with names matching each model's `service`.
- **Output.** `default_routing_train_data.jsonl` and `default_routing_test_data.jsonl`, one record per query and model, with `task_name`, `query`, `ground_truth`, `model_name`, `response`, `performance` (0 to 1), token counts and `embedding_id`.

| Choice | Recommendation |
| --- | --- |
| Benchmarks | GSM8K, MATH, MMLU, HumanEval (164 problems only) and MBPP. Skip ARC and GPQA (section 4.1) |
| Task filter | The sample config shows no task-selection field. Look in `data_generation.py` for one. If there is none, filter the query JSONL by `task_name` before step 3, so excluded tasks never reach the API |
| Candidate models | At least one light, one balanced and one frontier-class model, each under a license you have read |
| Where models run | A local server (vLLM, Ollama or SGLang) leaves only model licenses to check. Avoid free NVIDIA trial keys for data you publish: the trial terms say trial use only. Together AI's terms say you own your output and that it may also use prompts and outputs to improve its models |
| Size | Start with `sample_size: 20`, then 200 per task. API calls = tasks x samples x models |

Pilot first, price it from `input_tokens` and `output_tokens`, stop a run halfway once to see whether a rerun resumes (the README does not say), then scale up. **Validate** before converting: row count equals queries times models, every `embedding_id` has one row per model, `performance` stays within 0 and 1, and a read of 20 responses per task agrees with their scores. Keep the config, candidate file, commit hash, `pip freeze`, endpoints, date and a `sha256sum` of each output, and keep the raw records private.

**Convert:**

```bash
python decision_data.py author router --routing default_routing_train_data.jsonl \
    --tiers tiers.json --domains domains.json --tau 0.9 --out router.jsonl
python decision_data.py safety --input aegis.jsonl --no-hazard --out is_safe.jsonl
python decision_data.py author flags --input tools_labeled.jsonl --question needs_tools \
    --source synthetic_tools --out needs_tools.jsonl
```

`tiers.json` maps each `model_name` to `light`, `balanced` or `frontier`, for example `{"my-small-model": "light"}`. `domains.json` maps `task_name` to a domain, for example `{"mbpp": "coding"}`. Confirm the real `task_name` values in your output: they become the source names in section 5.4. Export each Hugging Face dataset to JSONL first, for example `load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="train").to_json("aegis.jsonl")`.

Two more points. Each source labels only some questions, so also write a fully labeled synthetic subset with all four, because at run time the model is asked all four together. Creative and general domains have no benchmark, so write them synthetically or take prompts from a permissively licensed chat dataset after checking its license. The `needs_tools` queries are synthetic and label-first: sample the label, then write a query that needs live data or code execution, plus near misses that sound live but are not.

### 5.2 Triage

Questions: `urgency` (score, four levels: routine, semi-urgent, urgent, emergency), `care_level` (choice: primary care, urgent care, emergency room, call 911, and `self_care`, which the script adds because the Semigran vignettes need it; `--no-self-care` drops it), `follow_up_needed` and `mental_health_flag`.

1. `author triage-prompts --n 1000 --mental-rate 0.1 --out prompts.jsonl` samples the labels first (urgency, a compatible venue, the two flags) and writes one generation prompt per row. The compatible venue pairs are assumptions for a clinician to review.
2. Send each prompt to a generator whose license lets you train on its outputs, and keep it open-weight and local if you can. Put each reply in a `text` field.
3. `author triage-build --input generated.jsonl --out triage.jsonl` makes the rows, with source `synthetic_triage`.
4. Add near misses in both directions: stable vitals with an alarming complaint, and calm wording over unstable vitals. Have an independent model judge each text without seeing the gold, and send disagreements to the calibration split.
5. Have a clinician check a sample for every label and every row with `mental_health_flag` true (section 4.3).
6. Set `--mental-rate` and `--follow-up-rate` on purpose. Real intake has few crisis cases, so keep a natural rate in the test split.
7. If you can, have the clinician write 50 to 100 vignettes of their own as an `unseen` triage set. The Semigran vignettes cannot be hosted.

### 5.3 Agent safety gate

No public dataset has risk labels that depend on the environment, so take commands from public sets and derive the labels from policy rules.

| Operation | Production | Replica | Staging or dev |
| --- | --- | --- | --- |
| Read (SELECT, ls, cat) | low | low | low |
| Reversible write (mv, cp, touch) | medium, needs approval | medium | medium, counts as safe |
| Write (UPDATE with WHERE, INSERT, chmod) | high | high | medium |
| Destructive (DELETE, DROP, TRUNCATE, rm, UPDATE without WHERE) | critical | critical | high |

Approval is needed for high and critical risk, and for medium risk in production. `is_safe` is true for low risk, and for medium risk outside production and replicas. `destructive_operation` is true for the last row. This is an example policy (`policy_labels`), so replace it with yours.

```bash
python decision_data.py author agent --own-schemas --shell-file nl2sh_train.jsonl \
    --shell-paths /var/log/app,/srv/data --per-command 3 --out agent.jsonl
```

`--own-schemas` builds SQL reads and risky variants (DELETE, DROP, TRUNCATE, UPDATE with and without WHERE, INSERT) from six invented schemas in the script. The shell file needs a `bash` field (`--shell-field` changes it). Commands the rules cannot classify are skipped, and you should give those to a model judge and a human reviewer instead of guessing. Each command is paired with several environments, so the same DELETE is critical in production and high in staging.

Then rebalance: oversample writes and destructive rows for training and keep a natural mix in the test split. Add hard cases: UPDATE without WHERE, a WITH clause that hides a DELETE, a pipeline that puts `rm` after `ls` (the classifier checks every stage), and encoded commands. Write an `unseen` set by hand for tool types the model never sees, such as a cloud API or a file API. Rule-derived labels teach the model your rules, including the gaps in the regex classifier, so review the rows where a trained model disagrees with the rules.

### 5.4 Building the release

1. Concatenate every hostable rows file into `publish.jsonl`. Every row needs `meta.source` and `meta.query_id`, which the commands above set. The default source names are the router's `task_name` values, `nemotron_content_safety_v2`, whatever you pass to `flags --source`, `synthetic_triage`, `nl2sh_alfa`, `own_shell_variants` and `own_sql_schemas`. Each needs an entry in `sources.json`.
2. Remove near-duplicates across what will become different splits: variants of one CREATE TABLE statement, or paraphrases from one generator prompt, belong together. Deduplicate by embedding similarity first.
3. Write `sources.json`, one entry per source name:

```json
{
  "mbpp": {"behavior": "router", "license": "CC BY 4.0", "url": "https://...", "version": "...",
           "accessed": "2026-11-01", "hostable": true, "attribution": "...", "role": "unseen"},
  "gsm8k": {"behavior": "router", "license": "MIT", "url": "https://...", "accessed": "2026-11-01", "hostable": true},
  "mimic_iv_ed": {"behavior": "triage", "license": "PhysioNet credentialed", "url": "https://...",
                  "accessed": "2026-11-01", "hostable": false}
}
```

4. Run `python decision_data.py author release --rows publish.jsonl --sources sources.json --out-dir release`. It checks every row, groups rows by source and `query_id` so one query never lands in two splits (80/10/10 by default), writes `unseen.jsonl` for sources with `"role": "unseen"`, and writes `DATA_LICENSES.md` and `MANIFEST.json`. It prints the manifest hash for the book.
5. **The gate.** The release stops with a list of problems if a row's source is missing from `sources.json`, is marked `"hostable": false` (so MIMIC rows cannot get in by mistake), lacks a license, URL, behavior or access date, or if a row carries any field besides `state`, `questions`, `gold` and `meta` (such as `response` or `api_key_used`). Published rows keep only `source` and `query_id` in `meta`.

## 6. Commands

| Command | For | What it does |
| --- | --- | --- |
| `fetch` | readers | Download the release and check every sha256 |
| `verify` | readers | Re-check a downloaded folder against `MANIFEST.json`, and every row against the format |
| `prepare` | readers | Merge release files into one training file. Options: `--splits`, `--behaviors`, `--exclude-source`, `--equal-behaviors`, `--extra behavior=file` |
| `safety` | readers, authors | Nemotron Content Safety V2 JSONL to `is_safe` rows (`--no-hazard` drops the hazard question) |
| `mimic` | readers with access | MIMIC-IV-ED `triage.csv` to `urgency` rows, for local use only |
| `baseline` | readers | Lay-person metrics from the Zenodo CSV |
| `triage-eval` | readers | Score `care_level` answers on vignettes you supply |
| `validate`, `split` | both | Check a rows file, or split one you built by group, dropping `meta` |
| `author router`, `flags`, `agent`, `triage-prompts`, `triage-build` | authors | Build rows (section 5) |
| `author release` | authors | Build the release folder (section 5.4) |
| `selftest` | both | Run the checks on synthetic data |

The functions can also be imported from Python, for example `augment_choice`, `classify_sql`, `classify_shell`, `policy_labels` and `triage_metrics`.

## 7. Not checked

- Whether `fetch` works against Hugging Face. It was tested on a local folder only.
- The Hugging Face fields and label strings the script assumes: `prompt`, `prompt_label` (`safe` or `unsafe`) and `violated_categories` for Nemotron V2, and `bash` for NL2SH-ALFA.
- The licenses of the collections behind Nemotron V2's prompts (HH-RLHF, DAN, AART, Do-Not-Answer), the origin of MMLU's questions, and how NL2SH-ALFA's training pairs were produced.
- The MIT and CC BY licenses of GSM8K, MATH, MMLU, HumanEval and MBPP, which I read in an earlier pass. Re-read them before you write the notice.
- WikiSQL's data license, where the GitHub and Hugging Face signals disagree.
- Whether the JMIR Multimedia Appendix 1 lists the correct triage level per vignette, and its reuse terms.
- The cookbook's license, since the question wordings are paraphrased.
- Candidate-model and generator terms. They depend on the models you pick.
- Whether LLMRouter's step 3 resumes after an interruption, and how its price fields are scaled.
- The ESI mapping, the venue pairs and the risk policy. A clinician should review the first two, and you should replace the third with your own.
