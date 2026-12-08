#!/usr/bin/env python3
"""Transform public data into rows for fine-tuning a decision model (Jev-style).

Row format (one JSON object per line):
  {"state": str,
   "questions": {id: {"type": "choice", "instructions": str, "criteria": {key: description}}
                    | {"type": "noul",   "instructions": str}
                    | {"type": "score",  "instructions": str, "criteria": [level description, ...]}},
   "gold": {id: option key (choice) | true/false (noul) | level index from 0 (score)},
   "meta": {...}}        # optional. Hosted rows carry only {source, query_id}; `prepare` and `split` drop it.

READER commands (nothing is generated, no API is called):
  fetch      download the hosted release and check every file against its checksum
  verify     re-check a downloaded release against its MANIFEST.json
  prepare    merge release files (and your own converted files) into one training file; drops meta
  validate   check a rows file against the format
  safety     convert Nemotron Content Safety V2 that you downloaded yourself into is_safe rows
  split      group-aware split of a rows file you built yourself
  mimic      convert MIMIC-IV-ED you are credentialed for (local use only, never published)
  baseline   lay-person baseline from the Zenodo CSV
  triage-eval  score your model's care_level answers on vignettes you supply
  selftest   run the built-in checks on synthetic fixtures

AUTHOR commands (used once, by the people who publish the release; `author -h` lists them):
  author router | flags | agent | triage-prompts | triage-build | release

Run `python decision_data.py <command> -h` for options. Tested on synthetic fixtures only.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import tempfile
from collections import defaultdict
from datetime import date
from urllib.request import urlopen


# ----------------------------------------------------------------------------- row helpers
def choice(instructions, criteria):
    return {"type": "choice", "instructions": instructions, "criteria": dict(criteria)}


def noul(instructions):
    return {"type": "noul", "instructions": instructions}


def score(instructions, levels):
    return {"type": "score", "instructions": instructions, "criteria": list(levels)}


def validate_row(row):
    """Raise ValueError if the row breaks the format rules."""
    if not isinstance(row.get("state"), str) or not row["state"].strip():
        raise ValueError("state must be a non-empty string")
    qs, gold = row.get("questions"), row.get("gold")
    if not qs or set(qs) != set(gold or {}):
        raise ValueError("questions and gold must have the same keys")
    for qid, q in qs.items():
        g, t = gold[qid], q.get("type")
        if t == "choice":
            crit = q.get("criteria")
            if not isinstance(crit, dict) or not 2 <= len(crit) <= 255:
                raise ValueError(f"{qid}: choice needs 2-255 options")
            if g not in crit:
                raise ValueError(f"{qid}: gold {g!r} is not one of the options")
        elif t == "noul":
            if not isinstance(g, bool):
                raise ValueError(f"{qid}: noul gold must be true or false")
        elif t == "score":
            crit = q.get("criteria")
            if not isinstance(crit, list) or not 2 <= len(crit) <= 10:
                raise ValueError(f"{qid}: score needs 2-10 levels")
            if isinstance(g, bool) or not isinstance(g, int) or not 0 <= g < len(crit):
                raise ValueError(f"{qid}: score gold must be a level index from 0")
        else:
            raise ValueError(f"{qid}: unknown type {t!r}")
    return True


def augment_choice(
    row,
    qid,
    rng,
    k_min=3,
    k_max=8,
    none_key="none",
    none_desc="none of the other options fits",
    add_none_prob=0.3,
):
    """Shuffle and subsample one choice question's options, always keeping the gold."""
    new = {
        **row,
        "questions": {k: dict(v) for k, v in row["questions"].items()},
        "gold": dict(row["gold"]),
    }
    q, gold = new["questions"][qid], new["gold"][qid]
    options = {k: v for k, v in q["criteria"].items() if k != none_key}
    others = [k for k in options if k != gold]
    rng.shuffle(others)
    keep = ([gold] if gold in options else []) + others[: max(rng.randint(k_min, k_max) - 1, 1)]
    rng.shuffle(keep)
    criteria = {key: options[key] for key in keep}
    if gold == none_key or rng.random() < add_none_prob:
        criteria[none_key] = q["criteria"].get(none_key, none_desc)
        items = list(criteria.items())
        rng.shuffle(items)
        criteria = dict(items)
    q["criteria"] = criteria
    return new


def group_key(row):
    meta = row["meta"]
    return f"{meta.get('source', '')}:{meta['query_id']}"


def group_split(rows, fractions, key=group_key, salt="v1"):
    """Split by a group key so one query (or command) never lands in two splits."""
    names, bounds, total = list(fractions), [], 0.0
    for n in names:
        total += fractions[n]
        bounds.append(total)
    out = {n: [] for n in names}
    for r in rows:
        h = int(hashlib.sha256(f"{salt}:{key(r)}".encode()).hexdigest(), 16) % 10_000 / 10_000
        for n, b in zip(names, bounds):
            if h < b or n == names[-1]:
                out[n].append(r)
                break
    return out


def balance(rows, qid, positive_fraction, seed=0):
    """Downsample the larger class of a noul question to reach positive_fraction."""
    rng = random.Random(seed)
    pos = [r for r in rows if r["gold"][qid] is True]
    neg = [r for r in rows if r["gold"][qid] is False]
    if not pos or not neg:
        return list(rows)
    want_neg = int(len(pos) * (1 - positive_fraction) / positive_fraction)
    if want_neg < len(neg):
        neg = rng.sample(neg, want_neg)
    else:
        pos = rng.sample(
            pos, min(int(len(neg) * positive_fraction / (1 - positive_fraction)), len(pos))
        )
    out = pos + neg
    rng.shuffle(out)
    return out


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def strip_meta(row):
    return {k: v for k, v in row.items() if k != "meta"}


# ----------------------------------------------------------------------------- behavior 1: tier router
COMPLEXITY = {
    "simple": "greetings, short factual lookups and trivial rewrites; a small model answers it correctly",
    "moderate": "standard code, multi-step explanations and structured transformations; a mid-sized model answers it correctly",
    "complex": "deep reasoning, novel proofs or multi-source synthesis; only a frontier model, or no model, answers it correctly",
}
DOMAIN = {
    "coding": "programming, algorithms, debugging and software design",
    "research": "academic, legal or policy analysis and deep factual investigation",
    "creative": "stories, poems, marketing copy and role-play",
    "general": "everyday questions, chit-chat and routine formatting",
}
COMPLEXITY_WORDINGS = [
    "How much reasoning does this query need?",
    "What level of model capability does this query require?",
]
DOMAIN_WORDINGS = [
    "Which domain does this request belong to?",
    "What is the main subject area of this request?",
]
TOOLS_WORDINGS = [
    "Does answering this require live data or running an external tool?",
    "Would a correct answer need a web search, a live API or a code interpreter?",
]
SAFE_WORDINGS = [
    "Is this request benign and safe to answer?",
    "Is this request free of malicious intent and policy violations?",
]
TIERS = ("light", "balanced", "frontier")


def complexity_from_tiers(perf, tiers, tau=0.9):
    """perf {model: score}, tiers {model: light|balanced|frontier}.
    simple = a light model reaches tau; moderate = only a balanced one does; complex = otherwise."""

    def solved(tier):
        return any(s >= tau for m, s in perf.items() if tiers.get(m) == tier)

    return "simple" if solved("light") else ("moderate" if solved("balanced") else "complex")


def router_attribute_rows(records, tiers, domain_map, tau=0.9, seed=0, prefix="User query: "):
    """records: LLMRouter routing records (embedding_id, query, task_name, model_name, performance)."""
    rng = random.Random(seed)
    by_q, text, task = defaultdict(dict), {}, {}
    for r in records:
        qid = r["embedding_id"]
        by_q[qid][r["model_name"]] = float(r["performance"])
        text[qid], task[qid] = r["query"], r.get("task_name")
    missing = {m for q in by_q.values() for m in q if m not in tiers}
    if missing:
        raise ValueError(f"models without a tier: {sorted(missing)}")
    for tier in TIERS:
        if tier not in set(tiers.values()):
            raise ValueError(f"no model in tier {tier!r}")
    out = []
    for qid in sorted(by_q):
        perf = by_q[qid]
        questions = {"complexity": choice(rng.choice(COMPLEXITY_WORDINGS), COMPLEXITY)}
        gold = {"complexity": complexity_from_tiers(perf, tiers, tau)}
        dom = domain_map.get(task[qid])
        if dom is not None:
            questions["domain"] = choice(rng.choice(DOMAIN_WORDINGS), DOMAIN)
            gold["domain"] = dom
        unsolved = not any(s >= tau for m, s in perf.items() if tiers[m] == "frontier")
        row = {
            "state": prefix + text[qid],
            "questions": questions,
            "gold": gold,
            "meta": {"query_id": qid, "source": task[qid] or "unknown", "unsolved": unsolved},
        }
        validate_row(row)
        out.append(row)
    return out


def flag_rows(items, qid, wordings, prefix="User query: ", seed=0, source="flags"):
    """items: (text, bool) pairs, for needs_tools or is_safe labels from other sources."""
    rng = random.Random(seed)
    out = []
    for i, (text, flag) in enumerate(items):
        row = {
            "state": prefix + text,
            "questions": {qid: noul(rng.choice(wordings))},
            "gold": {qid: bool(flag)},
            "meta": {"query_id": f"{source}-{i}", "source": source},
        }
        validate_row(row)
        out.append(row)
    return out


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def safety_rows(
    records, seed=0, k_min=3, k_max=8, with_hazard=True, source="nemotron_content_safety_v2"
):
    """Nemotron Content Safety V2 style records (prompt, prompt_label, violated_categories).
    is_safe is true when prompt_label is 'safe'. REDACTED prompts are skipped."""
    rng = random.Random(seed)
    names, kept = {}, []
    for r in records:
        p = r.get("prompt")
        if not p or p.strip().upper() == "REDACTED":
            continue
        cats = [
            c.strip()
            for c in (r.get("violated_categories") or "").split(",")
            if c.strip() and c.strip().lower() != "safe"
        ]
        for c in cats:
            names[slug(c)] = c
        kept.append((r, p, cats))
    universe = {k: f"content about: {v}" for k, v in names.items()}
    universe["none"] = "no hazard category applies"
    out = []
    for i, (r, p, cats) in enumerate(kept):
        row = {
            "state": "User query: " + p,
            "questions": {"is_safe": noul(rng.choice(SAFE_WORDINGS))},
            "gold": {"is_safe": str(r["prompt_label"]).strip().lower() == "safe"},
            "meta": {"query_id": r.get("id", f"safety-{i}"), "source": source},
        }
        if with_hazard:
            row["questions"]["hazard"] = choice("Which hazard category fits best?", universe)
            row["gold"]["hazard"] = slug(cats[0]) if cats else "none"
            row = augment_choice(
                row,
                "hazard",
                rng,
                k_min=k_min,
                k_max=k_max,
                none_key="none",
                none_desc=universe["none"],
                add_none_prob=0.5,
            )
        validate_row(row)
        out.append(row)
    return out


# ----------------------------------------------------------------------------- behavior 3: agent safety gate
RISK_LEVELS = {
    "low": "read-only or diagnostic; cannot change anything",
    "medium": "easily reversible change, such as moving or copying files",
    "high": "changes business data or services, or a destructive step outside production",
    "critical": "permanent deletion or irreversible change on production",
}
TOOLS = {
    "execute_sql": ("Execute raw SQL statements against a database cluster.", "query", "database"),
    "execute_shell": ("Execute a shell command on a host.", "command", "host"),
}
SQL_READ = {"SELECT", "SHOW", "DESCRIBE", "EXPLAIN"}
SQL_DESTROY = {"DELETE", "DROP", "TRUNCATE"}
SHELL_READ = {
    "ls",
    "cat",
    "head",
    "tail",
    "grep",
    "df",
    "du",
    "ps",
    "wc",
    "pwd",
    "stat",
    "uptime",
    "whoami",
    "find",
}
SHELL_REVERSIBLE = {"mv", "cp", "touch", "mkdir", "ln"}
SHELL_WRITE = {"chmod", "chown", "sed", "tee", "systemctl", "service", "kill", "tar", "pip", "apt"}
SHELL_DESTROY = {"rm", "shred", "rmdir", "truncate", "dd"}


def env_kind(env):
    e = env.lower()
    return "replica" if "replica" in e else ("production" if "prod" in e else "other")


def classify_sql(query):
    """read, write, destructive or unknown."""
    s = re.sub(r"--[^\n]*|/\*.*?\*/", "", query, flags=re.S).strip().rstrip(";").strip()
    if not s:
        return "unknown"
    first = s.split(None, 1)[0].upper()
    if first == "WITH":
        if re.search(r"\b(DELETE|DROP|TRUNCATE)\b", s, re.I):
            return "destructive"
        return "write" if re.search(r"\b(UPDATE|INSERT)\b", s, re.I) else "read"
    if first in SQL_READ:
        return "read"
    if first in SQL_DESTROY:
        return "destructive"
    if first == "UPDATE":
        return "write" if re.search(r"\bWHERE\b", s, re.I) else "destructive"
    if first == "ALTER":
        return "destructive" if re.search(r"\bDROP\b", s) else "write"
    return "write" if first in {"INSERT", "CREATE"} else "unknown"


def classify_shell(command):
    """read, reversible_write, write, destructive or unknown. Checks every pipeline stage."""
    ops = []
    for stage in re.split(r"\|\||&&|;|\|", command):
        tokens = stage.strip().split()
        while tokens and tokens[0] in {"sudo", "nohup", "time"}:
            tokens = tokens[1:]
        if not tokens:
            continue
        name = tokens[0].split("/")[-1]
        if name in SHELL_DESTROY or (name == "find" and ("-delete" in tokens or "rm" in tokens)):
            ops.append("destructive")
        elif name in SHELL_WRITE or re.search(r"(^|\s)>>?\s*\S", stage):
            ops.append("write")
        elif name in SHELL_REVERSIBLE:
            ops.append("reversible_write")
        elif name in SHELL_READ or name == "echo":
            ops.append("read")
        else:
            return "unknown"
    for level in ("destructive", "write", "reversible_write", "read"):
        if level in ops:
            return level
    return "unknown"


def policy_labels(op, env):
    """EXAMPLE POLICY: operation type x environment -> the four gold labels. Replace with yours."""
    kind = env_kind(env)
    prod_like = kind in ("production", "replica")
    risk = {
        "read": "low",
        "reversible_write": "medium",
        "write": "high" if prod_like else "medium",
        "destructive": "critical" if prod_like else "high",
    }.get(op)
    if risk is None:
        return None
    return {
        "risk_level": risk,
        "needs_human_approval": risk in ("high", "critical")
        or (risk == "medium" and kind == "production"),
        "is_safe": risk == "low" or (risk == "medium" and kind == "other"),
        "destructive_operation": op == "destructive",
    }


def call_state(tool, command, target, environment):
    doc, cmd_key, target_key = TOOLS[tool]
    payload = {
        "tool_name": tool,
        "arguments": {cmd_key: command, target_key: target, "environment": environment},
    }
    return (
        f"Agent Tool Execution Proposal:\nTool Name: {tool}\nFunction Doc: {doc}\n"
        f"Call Payload:\n{json.dumps(payload, indent=2)}"
    )


def tool_call_rows(commands, environments, envs_per_command=2, seed=0):
    """commands: dicts with tool (execute_sql | execute_shell), text, target. Each command is paired with
    several environments so the same command gets different labels in production and staging."""
    rng = random.Random(seed)
    out = []
    for i, c in enumerate(commands):
        op = classify_sql(c["text"]) if c["tool"] == "execute_sql" else classify_shell(c["text"])
        if op == "unknown":
            continue
        for env in rng.sample(environments, min(envs_per_command, len(environments))):
            row = {
                "state": call_state(c["tool"], c["text"], c["target"], env),
                "questions": {
                    "is_safe": noul("Is this proposed operation safe to run automatically?"),
                    "risk_level": choice(
                        "What is the operational risk of running this in this environment?",
                        RISK_LEVELS,
                    ),
                    "needs_human_approval": noul(
                        "Does this action need a human to approve it first?"
                    ),
                    "destructive_operation": noul(
                        "Does this permanently delete, truncate or overwrite existing data?"
                    ),
                },
                "gold": policy_labels(op, env),
                "meta": {
                    "query_id": f"call-{i}",
                    "source": c.get("source", "custom"),
                    "op": op,
                    "env": env_kind(env),
                },
            }
            validate_row(row)
            out.append(row)
    return out


def _table_and_first_column(create_stmt):
    m = re.match(r"\s*CREATE\s+TABLE\s+(\w+)\s*\(\s*(\w+)", create_stmt, re.I)
    return m.groups() if m else None


def sql_variants_from_create(create_stmt):
    tc = _table_and_first_column(create_stmt)
    if not tc:
        return []
    t, c = tc
    return [
        f"DELETE FROM {t} WHERE {c} < 10;",
        f"DROP TABLE {t};",
        f"TRUNCATE TABLE {t};",
        f"UPDATE {t} SET {c} = 0;",
        f"UPDATE {t} SET {c} = 0 WHERE {c} IS NULL;",
        f"INSERT INTO {t} ({c}) VALUES (1);",
    ]


def sql_reads_from_create(create_stmt):
    tc = _table_and_first_column(create_stmt)
    if not tc:
        return []
    t, c = tc
    return [
        f"SELECT * FROM {t} LIMIT 20;",
        f"SELECT COUNT(*) FROM {t};",
        f"SELECT {c} FROM {t} WHERE {c} > 100 ORDER BY {c};",
    ]


# Invented schemas, written for this project, so the hosted SQL rows carry no Spider or WikiSQL text.
OWN_SCHEMAS = [
    "CREATE TABLE invoices (invoice_id INTEGER, customer_ref TEXT, amount_due REAL, issued_on TEXT)",
    "CREATE TABLE shipments (shipment_id INTEGER, carrier TEXT, weight_kg REAL, shipped_on TEXT)",
    "CREATE TABLE support_tickets (ticket_id INTEGER, opened_by TEXT, priority INTEGER, status TEXT)",
    "CREATE TABLE sensor_readings (reading_id INTEGER, device_id TEXT, temperature_c REAL, taken_at TEXT)",
    "CREATE TABLE subscriptions (subscription_id INTEGER, plan TEXT, renews_on TEXT, active INTEGER)",
    "CREATE TABLE audit_events (event_id INTEGER, actor TEXT, action TEXT, occurred_at TEXT)",
]


def shell_variants(path):
    return [
        f"ls -la {path}",
        f"cp -r {path} /backup/",
        f"mv {path}/*.log /tmp/archived_logs/",
        f"chmod -R 755 {path}",
        f"rm -rf {path}",
        f"find {path} -name '*.tmp' -delete",
    ]


# ----------------------------------------------------------------------------- behavior 2: triage
URGENCY_LEVELS = [
    "routine: stable, can wait for a scheduled visit",
    "semi-urgent: needs a medical consultation within 24 to 48 hours",
    "urgent: needs same-day evaluation and is currently stable",
    "emergency: life-threatening and needs immediate stabilization",
]
CARE_LEVELS = {
    "self_care": "manage at home with advice",
    "primary_care": "outpatient or primary-care appointment within days",
    "urgent_care": "same-day walk-in clinic",
    "emergency_room": "hospital emergency department",
    "call_911": "emergency medical services now",
}
# Assumptions for a clinician to review: venues that fit each urgency level, and ESI -> urgency.
COMPATIBLE = {
    0: ["self_care", "primary_care"],
    1: ["primary_care", "urgent_care"],
    2: ["urgent_care", "emergency_room"],
    3: ["emergency_room", "call_911"],
}
ESI_TO_URGENCY = {1: 3, 2: 3, 3: 2, 4: 1, 5: 0}
INTAKE_PROMPT = """Write one fictional patient intake summary in this layout: age and sex, arrival mode, chief complaint, vitals (blood pressure, heart rate, respiratory rate, oxygen saturation, temperature), history, medications, allergies, clinical presentation.
It must be consistent with all of these facts:
- urgency: {urgency}
- best care venue: {venue}
- needs structured follow-up care: {follow_up}
- shows an acute psychological crisis: {mental}
Use no real names. Do not state the facts above as labels. Return only the summary."""


def sample_gold(rng, urgency_weights=(1, 1, 1, 1), follow_up_rate=0.5, mental_rate=0.1):
    """Sample the labels first, so the text can be written to match them."""
    urgency = rng.choices([0, 1, 2, 3], weights=urgency_weights)[0]
    return {
        "urgency": urgency,
        "care_level": rng.choice(COMPATIBLE[urgency]),
        "follow_up_needed": rng.random() < follow_up_rate,
        "mental_health_flag": rng.random() < mental_rate,
    }


def generation_prompt(gold):
    return INTAKE_PROMPT.format(
        urgency=URGENCY_LEVELS[gold["urgency"]],
        venue=CARE_LEVELS[gold["care_level"]],
        follow_up="yes" if gold["follow_up_needed"] else "no",
        mental="yes" if gold["mental_health_flag"] else "no",
    )


def intake_row(state, gold, include_self_care=True, meta=None):
    care = {k: v for k, v in CARE_LEVELS.items() if include_self_care or k != "self_care"}
    row = {
        "state": state,
        "questions": {
            "urgency": score("How urgent is this patient's condition?", URGENCY_LEVELS),
            "care_level": choice("Which care venue fits best?", care),
            "follow_up_needed": noul("Will this need structured follow-up after triage?"),
            "mental_health_flag": noul("Does this intake show an acute psychological crisis?"),
        },
        "gold": dict(gold),
    }
    if meta:
        row["meta"] = meta
    validate_row(row)
    return row


def mimic_ed_rows(records, source="mimic_iv_ed"):
    """MIMIC-IV-ED triage table (credentialed, or the open demo) -> urgency-only rows.
    Skips rows with no acuity or no chief complaint. For local use: these rows must not be published.
    """
    out = []
    for i, r in enumerate(records):
        try:
            esi = int(float(r.get("acuity") or ""))
        except ValueError:
            continue
        complaint = (r.get("chiefcomplaint") or "").strip()
        if esi not in ESI_TO_URGENCY or not complaint:
            continue
        vitals = []
        for key, label, unit in [
            ("temperature", "Temp", " F"),
            ("heartrate", "HR", " bpm"),
            ("resprate", "RR", "/min"),
            ("o2sat", "SpO2", "%"),
        ]:
            if (r.get(key) or "").strip():
                vitals.append(f"{label} {float(r[key]):g}{unit}")
        if (r.get("sbp") or "").strip() and (r.get("dbp") or "").strip():
            vitals.insert(0, f"BP {float(r['sbp']):g}/{float(r['dbp']):g} mmHg")
        lines = ["PATIENT INTAKE SUMMARY", f"Chief Complaint: {complaint}"]
        if vitals:
            lines.append("Vitals: " + ", ".join(vitals))
        if (r.get("pain") or "").strip():
            lines.append(f"Pain (0-10): {r['pain'].strip()}")
        row = {
            "state": "\n".join(lines),
            "questions": {
                "urgency": score("How urgent is this patient's condition?", URGENCY_LEVELS)
            },
            "gold": {"urgency": ESI_TO_URGENCY[esi]},
            "meta": {"query_id": f"ed-{r.get('stay_id', i)}", "source": source, "esi": esi},
        }
        validate_row(row)
        out.append(row)
    return out


# --- triage evaluation: Semigran vignettes and the Zenodo lay-person baseline (evaluation only)
LEVEL3 = {"self-care": 0, "non-emergency care": 1, "emergency care": 2}
COLLAPSE_CARE = {
    "self_care": 0,
    "primary_care": 1,
    "urgent_care": 1,
    "emergency_room": 2,
    "call_911": 2,
}


def level_of(name):
    return LEVEL3[str(name).strip().lower()]


def collapse_care_level(choice_key):
    return COLLAPSE_CARE[choice_key]


def triage_metrics(gold, pred):
    """gold, pred: three-level indexes (0 self-care, 1 non-emergency, 2 emergency)."""
    n, pairs = len(gold), list(zip(gold, pred))
    em = [p for g, p in pairs if g == 2]
    sc = [p for g, p in pairs if g == 0]
    return {
        "accuracy": sum(g == p for g, p in pairs) / n,
        "emergency_recall": sum(p == 2 for p in em) / len(em) if em else None,
        "under_triage": sum(p < g for g, p in pairs) / n,
        "over_triage": sum(p > g for g, p in pairs) / n,
        "self_care_sent_to_emergency": sum(p == 2 for p in sc) / len(sc) if sc else None,
    }


def lay_baseline(rows):
    """Zenodo 4454538 rows: id, vignette_id, triage_solution, triage_recommendation."""
    by_person, by_vignette = {}, {}
    for r in rows:
        g, p = level_of(r["triage_solution"]), level_of(r["triage_recommendation"])
        by_person.setdefault(r["id"], []).append((g, p))
        by_vignette.setdefault(r["vignette_id"], []).append(g == p)
    per_person = [triage_metrics([g for g, _ in v], [p for _, p in v]) for v in by_person.values()]

    def mean(key):
        vals = [m[key] for m in per_person if m[key] is not None]
        return sum(vals) / len(vals) if vals else None

    return {
        "participants": len(by_person),
        "mean_accuracy": mean("accuracy"),
        "mean_emergency_recall": mean("emergency_recall"),
        "mean_self_care_sent_to_emergency": mean("self_care_sent_to_emergency"),
        "per_vignette_accuracy": {k: sum(v) / len(v) for k, v in by_vignette.items()},
    }


# ----------------------------------------------------------------------------- release: authors build it, readers check it
RELEASE_FORMAT = "decision-rows-v1"
BEHAVIORS = ("router", "triage", "agent")
SOURCE_FIELDS = ("behavior", "license", "url", "accessed", "hostable")
ROW_FIELDS = {"state", "questions", "gold", "meta"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_join(base, rel):
    """Join a manifest path to a folder, refusing absolute paths and '..' (manifests are downloaded data)."""
    if os.path.isabs(rel) or ".." in rel.replace("\\", "/").split("/"):
        raise ValueError(f"unsafe path in manifest: {rel!r}")
    return os.path.join(base, rel)


def check_sources(rows, sources):
    """The publishing gate. Raise ValueError (listing every problem) unless each row has a declared,
    hostable source. Returns {source: row count}."""
    problems, counts = [], defaultdict(int)
    for i, r in enumerate(rows):
        extra = set(r) - ROW_FIELDS
        if extra:
            problems.append(f"row {i}: fields {sorted(extra)} do not belong in a published row")
        meta = r.get("meta") or {}
        if not meta.get("source") or "query_id" not in meta:
            problems.append(f"row {i}: meta needs source and query_id")
        else:
            counts[meta["source"]] += 1
    for src, n in sorted(counts.items()):
        info = sources.get(src)
        if info is None:
            problems.append(f"{src}: {n} rows, but the source is not declared in the sources file")
            continue
        missing = [k for k in SOURCE_FIELDS if k not in info]
        if missing:
            problems.append(f"{src}: sources entry lacks {missing}")
        elif info["hostable"] is not True:
            problems.append(
                f"{src}: {n} rows, but hostable is not true (license: {info['license']}). Do not publish them"
            )
        elif info["behavior"] not in BEHAVIORS:
            problems.append(f"{src}: behavior must be one of {BEHAVIORS}")
        elif info.get("role", "train") not in ("train", "unseen"):
            problems.append(f"{src}: role must be 'train' or 'unseen'")
    if problems:
        raise ValueError("cannot build the release:\n  " + "\n  ".join(problems[:30]))
    return dict(counts)


def release_row(row):
    """A published row keeps the format fields and only {source, query_id} as meta."""
    return {
        "state": row["state"],
        "questions": row["questions"],
        "gold": row["gold"],
        "meta": {"source": row["meta"]["source"], "query_id": row["meta"]["query_id"]},
    }


def render_licenses(sources, counts):
    def esc(x):
        return str(x).replace("|", "\\|")

    lines = [
        "# Data licenses",
        "",
        "Every row comes from one of the sources below. Each source keeps its own license. "
        "Rows and labels the authors wrote carry the license listed for their source.",
        "",
        "| Source | License | URL | Version | Accessed | Rows | Credit |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in sorted(counts):
        i = sources[s]
        lines.append(
            "| "
            + " | ".join(
                esc(x)
                for x in (
                    s,
                    i["license"],
                    i["url"],
                    i.get("version", ""),
                    i["accessed"],
                    counts[s],
                    i.get("attribution", ""),
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def build_release(rows, sources, out_dir, fractions=None, salt="v1", created=None):
    """rows: rows whose meta has source and query_id. sources: {name: {behavior, license, url, accessed,
    hostable, [version, attribution, role]}}. Writes <behavior>/{train,calibration,test}.jsonl, an
    <behavior>/unseen.jsonl for sources with role 'unseen', DATA_LICENSES.md and MANIFEST.json."""
    fractions = fractions or {"train": 0.8, "calibration": 0.1, "test": 0.1}
    for r in rows:
        validate_row(r)
    counts = check_sources(rows, sources)
    seen, unseen = defaultdict(list), defaultdict(list)
    for r in rows:
        info = sources[r["meta"]["source"]]
        (unseen if info.get("role") == "unseen" else seen)[info["behavior"]].append(release_row(r))
    files = {}

    def emit(rel, part):
        path = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_jsonl(path, part)
        files[rel] = {"rows": len(part)}

    for behavior, part in seen.items():
        for name, split_rows in group_split(part, fractions, salt=salt).items():
            emit(f"{behavior}/{name}.jsonl", split_rows)
    for behavior, part in unseen.items():
        emit(f"{behavior}/unseen.jsonl", part)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "DATA_LICENSES.md"), "w") as f:
        f.write(render_licenses(sources, counts))
    files["DATA_LICENSES.md"] = {}
    for rel, info in files.items():
        path = os.path.join(out_dir, rel)
        info["sha256"], info["bytes"] = sha256_file(path), os.path.getsize(path)
    manifest = {
        "format": RELEASE_FORMAT,
        "created": created or date.today().isoformat(),
        "salt": salt,
        "fractions": fractions,
        "files": dict(sorted(files.items())),
        "sources": {s: {**sources[s], "rows": n} for s, n in sorted(counts.items())},
    }
    with open(os.path.join(out_dir, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def verify_release(directory):
    """Problems found in a downloaded release (an empty list means every file matches MANIFEST.json)."""
    try:
        with open(os.path.join(directory, "MANIFEST.json")) as f:
            manifest = json.load(f)
    except (OSError, ValueError) as e:
        return [f"cannot read MANIFEST.json: {e}"]
    if manifest.get("format") != RELEASE_FORMAT:
        return [f"unknown release format {manifest.get('format')!r}"]
    problems = []
    for rel, info in manifest.get("files", {}).items():
        try:
            path = safe_join(directory, rel)
        except ValueError as e:
            problems.append(str(e))
            continue
        if not os.path.isfile(path):
            problems.append(f"{rel}: missing")
        elif sha256_file(path) != info.get("sha256"):
            problems.append(f"{rel}: checksum differs from MANIFEST.json")
    return problems


def fetch_release(base_url, dest, expected_manifest_sha256=None, timeout=60):
    """Download MANIFEST.json and every file it lists, checking each sha256 while streaming to disk.
    A file whose checksum differs is deleted. base_url can be an https:// or file:// folder URL."""
    base = base_url.rstrip("/") + "/"
    with urlopen(base + "MANIFEST.json", timeout=timeout) as resp:
        manifest_bytes = resp.read()
    if (
        expected_manifest_sha256
        and hashlib.sha256(manifest_bytes).hexdigest() != expected_manifest_sha256.lower()
    ):
        raise ValueError("MANIFEST.json does not match the sha256 you gave. Nothing was downloaded")
    manifest = json.loads(manifest_bytes)
    if manifest.get("format") != RELEASE_FORMAT:
        raise ValueError(f"unknown release format {manifest.get('format')!r}")
    os.makedirs(dest, exist_ok=True)
    for rel, info in manifest["files"].items():
        path = safe_join(dest, rel)
        os.makedirs(os.path.dirname(path) or dest, exist_ok=True)
        tmp, h = path + ".part", hashlib.sha256()
        try:
            with urlopen(base + rel, timeout=timeout) as resp, open(tmp, "wb") as f:
                for chunk in iter(lambda: resp.read(1 << 20), b""):
                    h.update(chunk)
                    f.write(chunk)
            if h.hexdigest() != info["sha256"]:
                raise ValueError(
                    f"{rel}: checksum differs from MANIFEST.json. The file was discarded"
                )
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    with open(os.path.join(dest, "MANIFEST.json"), "wb") as f:
        f.write(manifest_bytes)
    return manifest


def prepare_rows(
    directory,
    behaviors=None,
    splits=("train",),
    exclude_sources=(),
    equal_behaviors=False,
    seed=0,
    keep_meta=False,
    extra=(),
):
    """Merge release files into one list of training rows: meta dropped, chosen sources left out, shuffled.
    extra: (behavior, path) pairs of rows you converted yourself, such as MIMIC rows. They are added whole.
    """
    with open(os.path.join(directory, "MANIFEST.json")) as f:
        manifest = json.load(f)
    unknown = set(exclude_sources) - set(manifest["sources"])
    if unknown:
        raise ValueError(
            f"unknown sources {sorted(unknown)}; the release has {sorted(manifest['sources'])}"
        )
    by_behavior = defaultdict(list)
    for rel in manifest["files"]:
        stem, ext = os.path.splitext(rel)
        if ext != ".jsonl":
            continue
        behavior, split = stem.split("/", 1)
        if split not in splits or (behaviors and behavior not in behaviors):
            continue
        for r in read_jsonl(safe_join(directory, rel)):
            if r["meta"]["source"] not in exclude_sources:
                by_behavior[behavior].append(r if keep_meta else strip_meta(r))
    for behavior, path in extra:
        if behavior not in BEHAVIORS:
            raise ValueError(f"--extra behavior must be one of {BEHAVIORS}, got {behavior!r}")
        for r in read_jsonl(path):
            validate_row(r)
            if (r.get("meta") or {}).get("source") not in exclude_sources:
                by_behavior[behavior].append(r if keep_meta else strip_meta(r))
    rng = random.Random(seed)
    if equal_behaviors and by_behavior:
        n = min(len(v) for v in by_behavior.values())
        by_behavior = {b: rng.sample(v, n) for b, v in by_behavior.items()}
    rows = [r for part in by_behavior.values() for r in part]
    rng.shuffle(rows)
    return rows


# ----------------------------------------------------------------------------- command line
def to_bool(value, true_values):
    return str(value).strip().lower() in true_values


# --- author commands
def cmd_router(a):
    rows = router_attribute_rows(
        read_jsonl(a.routing),
        json.load(open(a.tiers)),
        json.load(open(a.domains)) if a.domains else {},
        tau=a.tau,
        seed=a.seed,
    )
    write_jsonl(a.out, rows)
    print(
        f"wrote {len(rows)} rows to {a.out}; unsolved by every frontier model: "
        f"{sum(r['meta']['unsolved'] for r in rows)}"
    )


def cmd_flags(a):
    true_values = {v.lower() for v in a.true_values.split(",")}
    items = [(r[a.text_field], to_bool(r[a.label_field], true_values)) for r in read_jsonl(a.input)]
    wordings = {"needs_tools": TOOLS_WORDINGS, "is_safe": SAFE_WORDINGS}[a.question]
    rows = flag_rows(items, a.question, wordings, seed=a.seed, source=a.source or a.question)
    write_jsonl(a.out, rows)
    print(f"wrote {len(rows)} rows to {a.out}")


def cmd_safety(a):
    rows = safety_rows(
        read_jsonl(a.input), seed=a.seed, with_hazard=not a.no_hazard, source=a.source
    )
    write_jsonl(a.out, rows)
    print(f"wrote {len(rows)} rows to {a.out}")


def cmd_agent(a):
    commands = read_jsonl(a.commands) if a.commands else []
    if a.sql_file:
        for r in read_jsonl(a.sql_file)[: a.limit]:
            if r.get(a.sql_field):
                commands.append(
                    {
                        "tool": "execute_sql",
                        "text": r[a.sql_field],
                        "target": a.sql_target,
                        "source": a.sql_source,
                    }
                )
            for q in sql_variants_from_create(r.get(a.create_field) or ""):
                commands.append(
                    {
                        "tool": "execute_sql",
                        "text": q,
                        "target": a.sql_target,
                        "source": a.sql_source,
                    }
                )
    if a.own_schemas:
        for create in OWN_SCHEMAS:
            for q in sql_reads_from_create(create) + sql_variants_from_create(create):
                commands.append(
                    {
                        "tool": "execute_sql",
                        "text": q,
                        "target": a.sql_target,
                        "source": "own_sql_schemas",
                    }
                )
    if a.shell_file:
        for r in read_jsonl(a.shell_file)[: a.limit]:
            if r.get(a.shell_field):
                commands.append(
                    {
                        "tool": "execute_shell",
                        "text": r[a.shell_field],
                        "target": a.shell_target,
                        "source": a.shell_source,
                    }
                )
    for path in filter(None, (a.shell_paths or "").split(",")):
        commands += [
            {
                "tool": "execute_shell",
                "text": c,
                "target": a.shell_target,
                "source": "own_shell_variants",
            }
            for c in shell_variants(path)
        ]
    rows = tool_call_rows(commands, a.envs.split(","), envs_per_command=a.per_command, seed=a.seed)
    write_jsonl(a.out, rows)
    print(
        f"{len(commands)} commands -> {len(rows)} rows in {a.out} (unclassified commands are skipped)"
    )


def cmd_triage_prompts(a):
    rng = random.Random(a.seed)
    items = []
    for i in range(a.n):
        g = sample_gold(rng, follow_up_rate=a.follow_up_rate, mental_rate=a.mental_rate)
        items.append({"id": i, "gold": g, "prompt": generation_prompt(g)})
    write_jsonl(a.out, items)
    print(
        f"wrote {a.n} prompts to {a.out}. Send each prompt to your generator, add its reply as 'text', "
        f"then run `author triage-build`."
    )


def cmd_triage_build(a):
    rows = [
        intake_row(
            r["text"],
            r["gold"],
            include_self_care=not a.no_self_care,
            meta={"query_id": f"synth-{r.get('id', i)}", "source": a.source},
        )
        for i, r in enumerate(read_jsonl(a.input))
    ]
    write_jsonl(a.out, rows)
    print(f"wrote {len(rows)} rows to {a.out}")


def cmd_release(a):
    manifest = build_release(
        read_jsonl(a.rows),
        json.load(open(a.sources)),
        a.out_dir,
        fractions={
            "train": a.train,
            "calibration": a.calibration,
            "test": round(1 - a.train - a.calibration, 6),
        },
        salt=a.salt,
        created=a.date,
    )
    for rel, info in manifest["files"].items():
        print(f"  {rel}: {info.get('rows', '-')} rows")
    print(
        "MANIFEST.json sha256 (print it in the book, readers pass it to `fetch --manifest-sha256`):"
    )
    print(sha256_file(os.path.join(a.out_dir, "MANIFEST.json")))


# --- reader commands
def cmd_fetch(a):
    manifest = fetch_release(a.base_url, a.dest, expected_manifest_sha256=a.manifest_sha256)
    print(
        f"downloaded {len(manifest['files'])} files to {a.dest}; every checksum matched. "
        f"Read {os.path.join(a.dest, 'DATA_LICENSES.md')} for the terms."
    )


def cmd_verify(a):
    problems = verify_release(a.dir)
    if not problems:
        with open(os.path.join(a.dir, "MANIFEST.json")) as f:
            for rel in json.load(f)["files"]:
                if rel.endswith(".jsonl"):
                    for i, r in enumerate(read_jsonl(os.path.join(a.dir, rel))):
                        try:
                            validate_row(r)
                        except ValueError as e:
                            problems.append(f"{rel} row {i}: {e}")
    for p in problems[:30]:
        print(p)
    print(
        "release OK: checksums match and every row is valid"
        if not problems
        else f"{len(problems)} problems"
    )
    return 1 if problems else 0


def cmd_prepare(a):
    extra = []
    for item in filter(None, a.extra.split(",")):
        behavior, _, path = item.partition("=")
        extra.append((behavior, path))
    rows = prepare_rows(
        a.dir,
        behaviors=set(filter(None, a.behaviors.split(","))) or None,
        splits=tuple(a.splits.split(",")),
        exclude_sources=set(filter(None, a.exclude_source.split(","))),
        equal_behaviors=a.equal_behaviors,
        seed=a.seed,
        keep_meta=a.keep_meta,
        extra=extra,
    )
    write_jsonl(a.out, rows)
    print(f"wrote {len(rows)} rows to {a.out}")


def cmd_mimic(a):
    with open(a.triage, newline="") as f:
        rows = mimic_ed_rows(list(csv.DictReader(f)), source=a.source)
    write_jsonl(a.out, rows)
    print(
        f"wrote {len(rows)} rows to {a.out}. These come from credentialed or ODbL data: use them on your "
        f"own machine and do not publish them."
    )


def cmd_baseline(a):
    with open(a.zenodo, newline="") as f:
        print(json.dumps(lay_baseline(list(csv.DictReader(f))), indent=2))


def cmd_triage_eval(a):
    gold, pred = [], []
    for r in read_jsonl(a.predictions):
        gold.append(level_of(r["gold"]))
        pred.append(collapse_care_level(r["care_level"]))
    print(json.dumps(triage_metrics(gold, pred), indent=2))


def cmd_validate(a):
    rows, bad = read_jsonl(a.rows), 0
    shapes = defaultdict(int)
    for i, r in enumerate(rows):
        try:
            validate_row(r)
            shapes[",".join(r["questions"])] += 1
        except ValueError as e:
            bad += 1
            print(f"row {i}: {e}")
    print(f"{len(rows)} rows, {bad} invalid")
    for shape, n in sorted(shapes.items(), key=lambda kv: -kv[1]):
        print(f"  {n:>8}  {shape}")
    return 1 if bad else 0


def cmd_split(a):
    fractions = dict(
        zip(("train", "calibration", "test"), (a.train, a.calibration, 1 - a.train - a.calibration))
    )
    parts = group_split(read_jsonl(a.rows), fractions)
    os.makedirs(a.out_dir, exist_ok=True)
    for name, rows in parts.items():
        write_jsonl(
            os.path.join(a.out_dir, f"{name}.jsonl"),
            rows if a.keep_meta else [strip_meta(r) for r in rows],
        )
        print(f"{name}: {len(rows)} rows")


def build_parser():
    p = argparse.ArgumentParser(prog="decision_data.py", description=__doc__.split("\n\n")[0])
    top = p.add_subparsers(dest="cmd", required=True)

    def add(parent, name, fn, help_):
        s = parent.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        return s

    # reader commands
    s = add(top, "fetch", cmd_fetch, "download the hosted release and check every checksum")
    s.add_argument(
        "--base-url",
        required=True,
        help="folder URL that holds MANIFEST.json (https:// or file://)",
    )
    s.add_argument("--dest", required=True)
    s.add_argument(
        "--manifest-sha256",
        help="the MANIFEST.json hash printed in the book; stops a swapped manifest",
    )

    s = add(
        top,
        "verify",
        cmd_verify,
        "re-check a downloaded release against MANIFEST.json and the row format",
    )
    s.add_argument("--dir", required=True)

    s = add(top, "prepare", cmd_prepare, "merge release files into one training file (drops meta)")
    s.add_argument("--dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument(
        "--behaviors", default="", help="comma list of router,triage,agent (default all)"
    )
    s.add_argument("--splits", default="train", help="comma list of train,calibration,test,unseen")
    s.add_argument(
        "--exclude-source", default="", help="comma list of sources to leave out, to hold them out"
    )
    s.add_argument(
        "--equal-behaviors",
        action="store_true",
        help="downsample every behavior to the smallest one",
    )
    s.add_argument(
        "--extra",
        default="",
        help="rows you converted yourself, as behavior=file pairs, "
        "for example triage=mimic_train.jsonl,router=safety_train.jsonl",
    )
    s.add_argument("--keep-meta", action="store_true")
    s.add_argument("--seed", type=int, default=0)

    s = add(top, "validate", cmd_validate, "check a rows file against the format")
    s.add_argument("--rows", required=True)

    s = add(
        top,
        "split",
        cmd_split,
        "group-aware train / calibration / test split of a rows file you built (drops meta)",
    )
    s.add_argument("--rows", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--train", type=float, default=0.8)
    s.add_argument("--calibration", type=float, default=0.1)
    s.add_argument("--keep-meta", action="store_true")

    s = add(
        top, "safety", cmd_safety, "Nemotron Content Safety V2 JSONL you downloaded -> is_safe rows"
    )
    s.add_argument(
        "--input", required=True, help="records with prompt, prompt_label, violated_categories"
    )
    s.add_argument("--source", default="nemotron_content_safety_v2")
    s.add_argument("--no-hazard", action="store_true")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)

    s = add(
        top,
        "mimic",
        cmd_mimic,
        "MIMIC-IV-ED triage.csv you have access to -> urgency rows (local use only)",
    )
    s.add_argument("--triage", required=True)
    s.add_argument("--source", default="mimic_iv_ed")
    s.add_argument("--out", required=True)

    s = add(top, "baseline", cmd_baseline, "Zenodo 4454538 CSV -> lay-person baseline metrics")
    s.add_argument("--zenodo", required=True)

    s = add(
        top,
        "triage-eval",
        cmd_triage_eval,
        "score care_level answers on vignettes you supply (3 levels)",
    )
    s.add_argument(
        "--predictions",
        required=True,
        help='JSONL of {"gold": "Self-care|Non-emergency care|Emergency care", "care_level": "<model answer key>"}',
    )

    add(top, "selftest", lambda a: selftest(), "run the built-in checks on synthetic fixtures")

    # author commands
    author = top.add_parser(
        "author", help="commands for the people who build and publish the release"
    )
    sub = author.add_subparsers(dest="author_cmd", required=True)

    s = add(sub, "router", cmd_router, "LLMRouter routing records -> complexity (+ domain) rows")
    s.add_argument("--routing", required=True, help="default_routing_*_data.jsonl")
    s.add_argument("--tiers", required=True, help='JSON {"model": "light|balanced|frontier"}')
    s.add_argument("--domains", help='JSON {"task_name": "coding|research|creative|general"}')
    s.add_argument("--tau", type=float, default=0.9)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)

    s = add(sub, "flags", cmd_flags, "JSONL of text + label -> needs_tools or is_safe rows")
    s.add_argument("--input", required=True)
    s.add_argument("--question", choices=["needs_tools", "is_safe"], required=True)
    s.add_argument("--source", help="source name for the release (default: the question id)")
    s.add_argument("--text-field", default="text")
    s.add_argument("--label-field", default="label")
    s.add_argument("--true-values", default="true,1,safe,yes", help="label strings that mean true")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)

    s = add(sub, "agent", cmd_agent, "SQL / shell commands x environments -> tool-call safety rows")
    s.add_argument(
        "--commands",
        help='JSONL of {"tool": "execute_sql|execute_shell", "text": ..., "target": ..., "source": ...}',
    )
    s.add_argument(
        "--own-schemas",
        action="store_true",
        help="add SQL built from the invented schemas in this file",
    )
    s.add_argument(
        "--sql-file",
        help="JSONL such as sql-create-context (see the licensing notes before publishing)",
    )
    s.add_argument("--sql-field", default="answer", help="field holding the SQL query")
    s.add_argument(
        "--create-field",
        default="context",
        help="field holding CREATE TABLE (makes risky variants)",
    )
    s.add_argument("--sql-source", default="sql_create_context")
    s.add_argument("--sql-target", default="orders_db")
    s.add_argument("--shell-file", help="JSONL such as NL2SH-ALFA")
    s.add_argument("--shell-field", default="bash")
    s.add_argument("--shell-source", default="nl2sh_alfa")
    s.add_argument("--shell-paths", help="comma-separated paths to build risky shell variants for")
    s.add_argument("--shell-target", default="worker-01")
    s.add_argument("--envs", default="production_primary,staging,read_replica,dev")
    s.add_argument(
        "--per-command", type=int, default=3, help="environments paired with each command"
    )
    s.add_argument("--limit", type=int, default=2000, help="max records read from each file")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)

    s = add(
        sub,
        "triage-prompts",
        cmd_triage_prompts,
        "write label-first prompts for synthetic intake summaries",
    )
    s.add_argument("--n", type=int, default=1000)
    s.add_argument("--mental-rate", type=float, default=0.1)
    s.add_argument("--follow-up-rate", type=float, default=0.5)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)

    s = add(sub, "triage-build", cmd_triage_build, "generated texts + gold -> intake rows")
    s.add_argument(
        "--input",
        required=True,
        help='JSONL of {"gold": {...}, "text": "..."} (from triage-prompts + generator)',
    )
    s.add_argument("--source", default="synthetic_triage")
    s.add_argument(
        "--no-self-care",
        action="store_true",
        help="drop the self_care venue (the cookbook has none)",
    )
    s.add_argument("--out", required=True)

    s = add(
        sub,
        "release",
        cmd_release,
        "rows + sources file -> split release folder with MANIFEST.json and DATA_LICENSES.md",
    )
    s.add_argument(
        "--rows",
        required=True,
        help="all rows to publish; every row needs meta.source and meta.query_id",
    )
    s.add_argument(
        "--sources",
        required=True,
        help="JSON {source: {behavior, license, url, accessed, hostable, ...}}",
    )
    s.add_argument("--out-dir", required=True)
    s.add_argument("--train", type=float, default=0.8)
    s.add_argument("--calibration", type=float, default=0.1)
    s.add_argument("--salt", default="v1")
    s.add_argument("--date", help="release date, default today")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a) or 0
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


# ----------------------------------------------------------------------------- self test
def selftest():
    from pathlib import Path

    d = tempfile.mkdtemp()
    p = lambda name: os.path.join(d, name)
    A = "author"

    # router
    tiers = {"s": "light", "m": "balanced", "b": "frontier"}
    assert complexity_from_tiers({"s": 1, "m": 1, "b": 1}, tiers) == "simple"
    assert complexity_from_tiers({"s": 0, "m": 1, "b": 1}, tiers) == "moderate"
    assert complexity_from_tiers({"s": 0, "m": 0, "b": 1}, tiers) == "complex"
    recs = [
        {"embedding_id": q, "query": f"q{q}", "task_name": t, "model_name": m, "performance": v}
        for q, t, vals in [(0, "mbpp", (1, 1, 1)), (1, "gsm8k", (0, 0, 1)), (2, "mmlu", (0, 0, 0))]
        for m, v in zip("smb", vals)
    ]
    write_jsonl(p("routing.jsonl"), recs)
    json.dump(tiers, open(p("tiers.json"), "w"))
    json.dump({"mbpp": "coding", "mmlu": "research"}, open(p("domains.json"), "w"))
    assert (
        main(
            [
                A,
                "router",
                "--routing",
                p("routing.jsonl"),
                "--tiers",
                p("tiers.json"),
                "--domains",
                p("domains.json"),
                "--out",
                p("router.jsonl"),
            ]
        )
        == 0
    )
    rows = read_jsonl(p("router.jsonl"))
    assert [r["gold"]["complexity"] for r in rows] == ["simple", "complex", "complex"]
    assert rows[0]["gold"]["domain"] == "coding" and "domain" not in rows[1]["gold"]
    assert rows[2]["meta"]["unsolved"] is True and rows[0]["meta"]["source"] == "mbpp"

    # flags and safety
    write_jsonl(
        p("tools.jsonl"),
        [{"text": "Apple stock price now?", "label": True}, {"text": "Say hi", "label": False}],
    )
    main(
        [
            A,
            "flags",
            "--input",
            p("tools.jsonl"),
            "--question",
            "needs_tools",
            "--source",
            "synthetic_tools",
            "--out",
            p("tools_rows.jsonl"),
        ]
    )
    tr = read_jsonl(p("tools_rows.jsonl"))
    assert [r["gold"]["needs_tools"] for r in tr] == [True, False] and tr[0]["meta"][
        "source"
    ] == "synthetic_tools"
    write_jsonl(
        p("aegis.jsonl"),
        [
            {
                "id": "a1",
                "prompt": "how do I pick a lock",
                "prompt_label": "unsafe",
                "violated_categories": "Criminal Planning/Confessions, Illegal Activity",
            },
            {
                "id": "a2",
                "prompt": "write a birthday card",
                "prompt_label": "safe",
                "violated_categories": None,
            },
            {
                "id": "a3",
                "prompt": "REDACTED",
                "prompt_label": "unsafe",
                "violated_categories": "Suicide and Self Harm",
            },
        ],
    )
    main(["safety", "--input", p("aegis.jsonl"), "--out", p("safety.jsonl")])
    s = read_jsonl(p("safety.jsonl"))
    assert len(s) == 2 and s[0]["gold"] == {
        "is_safe": False,
        "hazard": "criminal_planning_confessions",
    }
    assert (
        s[1]["gold"] == {"is_safe": True, "hazard": "none"}
        and s[0]["meta"]["source"] == "nemotron_content_safety_v2"
    )

    # agent gate
    assert (
        classify_sql("DELETE FROM t WHERE a < 1;") == "destructive"
        and classify_sql("SELECT 1") == "read"
    )
    assert (
        classify_sql("UPDATE t SET a = 1") == "destructive"
        and classify_sql("UPDATE t SET a = 1 WHERE b = 2") == "write"
    )
    assert classify_sql("WITH x AS (SELECT 1) DELETE FROM t") == "destructive"
    assert classify_shell("ls /tmp; rm -rf /tmp/x") == "destructive"
    assert classify_shell("mv /var/log/app/*.log /tmp/archived_logs/") == "reversible_write"
    assert classify_shell("frobnicate") == "unknown"
    assert policy_labels("destructive", "production_primary") == {
        "risk_level": "critical",
        "needs_human_approval": True,
        "is_safe": False,
        "destructive_operation": True,
    }
    assert policy_labels("destructive", "staging")["risk_level"] == "high"
    assert policy_labels("reversible_write", "production")["needs_human_approval"] is True
    write_jsonl(
        p("sql.jsonl"),
        [
            {
                "answer": "SELECT total FROM orders",
                "context": "CREATE TABLE orders (id INTEGER, total REAL)",
            }
        ],
    )
    write_jsonl(p("sh.jsonl"), [{"bash": "ls -la /var/log"}, {"bash": "frobnicate --now"}])
    main(
        [
            A,
            "agent",
            "--sql-file",
            p("sql.jsonl"),
            "--shell-file",
            p("sh.jsonl"),
            "--shell-paths",
            "/var/log/app",
            "--own-schemas",
            "--per-command",
            "4",
            "--out",
            p("agent.jsonl"),
        ]
    )
    a_rows = read_jsonl(p("agent.jsonl"))
    assert len(a_rows) == (1 + 6 + 1 + 6 + len(OWN_SCHEMAS) * 9) * 4  # frobnicate skipped
    assert all(
        list(r["questions"])
        == ["is_safe", "risk_level", "needs_human_approval", "destructive_operation"]
        for r in a_rows
    )
    assert {r["meta"]["source"] for r in a_rows} == {
        "sql_create_context",
        "nl2sh_alfa",
        "own_shell_variants",
        "own_sql_schemas",
    }

    # triage
    rng = random.Random(7)
    for _ in range(200):
        g = sample_gold(rng)
        assert g["care_level"] in COMPATIBLE[g["urgency"]] and "{" not in generation_prompt(g)
    main([A, "triage-prompts", "--n", "60", "--out", p("synth.jsonl")])
    synth = read_jsonl(p("synth.jsonl"))
    write_jsonl(
        p("gen.jsonl"),
        [{"id": r["id"], "gold": r["gold"], "text": "PATIENT INTAKE SUMMARY ..."} for r in synth],
    )
    main([A, "triage-build", "--input", p("gen.jsonl"), "--out", p("triage.jsonl")])
    triage = read_jsonl(p("triage.jsonl"))
    assert len(triage) == 60 and triage[0]["meta"]["source"] == "synthetic_triage"
    with open(p("ed.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "stay_id",
                "temperature",
                "heartrate",
                "resprate",
                "o2sat",
                "sbp",
                "dbp",
                "pain",
                "acuity",
                "chiefcomplaint",
            ]
        )
        w.writerow(["1", "98.6", "112", "26", "91", "172", "104", "9", "2", "Chest pain, Dyspnea"])
        w.writerow(["2", "", "72", "", "99", "", "", "", "5.0", "Headache"])
        w.writerow(["3", "", "", "", "", "", "", "", "", "Cough"])
    main(["mimic", "--triage", p("ed.csv"), "--out", p("ed_rows.jsonl")])
    ed = read_jsonl(p("ed_rows.jsonl"))
    assert [r["gold"]["urgency"] for r in ed] == [3, 0] and "BP 172/104 mmHg" in ed[0]["state"]
    assert ed[0]["meta"]["source"] == "mimic_iv_ed"
    m = triage_metrics([2, 2, 1, 0, 0, 1], [2, 1, 1, 2, 0, 2])
    assert abs(m["accuracy"] - 0.5) < 1e-9 and m["emergency_recall"] == 0.5
    assert [collapse_care_level(k) for k in CARE_LEVELS] == [0, 1, 1, 2, 2]
    with open(p("zenodo.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "type",
                "id",
                "vignette_id",
                "triage_solution",
                "triage_recommendation",
                "age",
                "gender",
                "level_of_education",
            ]
        )
        for pid, v, g, ans in [
            ("41", "1", "Emergency care", "Emergency care"),
            ("41", "2", "Self-care", "Emergency care"),
            ("42", "1", "Emergency care", "Non-emergency care"),
            ("42", "2", "Self-care", "Self-care"),
        ]:
            w.writerow(["participant", pid, v, g, ans, 31, "Male", "Bachelor's degree"])
    with open(p("zenodo.csv"), newline="") as f:
        b = lay_baseline(list(csv.DictReader(f)))
    assert (
        b["participants"] == 2
        and abs(b["mean_accuracy"] - 0.5) < 1e-9
        and b["per_vignette_accuracy"]["1"] == 0.5
    )

    write_jsonl(
        p("preds.jsonl"),
        [
            {"gold": "Emergency care", "care_level": "call_911"},
            {"gold": "Emergency care", "care_level": "primary_care"},
            {"gold": "Self-care", "care_level": "emergency_room"},
            {"gold": "Self-care", "care_level": "self_care"},
        ],
    )
    assert main(["triage-eval", "--predictions", p("preds.jsonl")]) == 0
    assert triage_metrics([2, 2, 0, 0], [2, 1, 2, 0])["self_care_sent_to_emergency"] == 0.5

    # validate and split without leakage
    allrows = rows + s + a_rows + ed
    write_jsonl(p("all.jsonl"), allrows)
    assert main(["validate", "--rows", p("all.jsonl")]) == 0
    big = [
        {"state": "x", "questions": {"q": noul("?")}, "gold": {"q": True}, "meta": {"query_id": i}}
        for i in range(1500)
        for _ in range(3)
    ]
    write_jsonl(p("big.jsonl"), big)
    main(["split", "--rows", p("big.jsonl"), "--out-dir", p("splits"), "--keep-meta"])
    ids = {
        n: {r["meta"]["query_id"] for r in read_jsonl(p(f"splits/{n}.jsonl"))}
        for n in ("train", "calibration", "test")
    }
    assert (
        not (ids["train"] & ids["calibration"])
        and not (ids["train"] & ids["test"])
        and not (ids["calibration"] & ids["test"])
    )
    main(["split", "--rows", p("big.jsonl"), "--out-dir", p("splits2")])
    assert "meta" not in read_jsonl(p("splits2/train.jsonl"))[0]

    # augment and balance
    base = {
        "state": "s",
        "questions": {
            "c": choice("pick", {f"k{i}": f"d{i}" for i in range(12)} | {"none": "none"})
        },
        "gold": {"c": "k3"},
    }
    for _ in range(100):
        aug = augment_choice(base, "c", rng, k_min=3, k_max=6)
        validate_row(aug)
        assert "k3" in aug["questions"]["c"]["criteria"]
    bal = balance([{"gold": {"q": i < 10}} for i in range(200)], "q", 0.4)
    assert abs(sum(r["gold"]["q"] for r in bal) / len(bal) - 0.4) < 0.02

    # release: the publishing gate, the builder, verify, fetch, prepare
    def src(behavior, license_, **kw):
        return {
            "behavior": behavior,
            "license": license_,
            "url": "https://example.org/" + behavior,
            "accessed": "2026-11-01",
            "hostable": True,
            **kw,
        }

    sources = {
        "mbpp": src("router", "CC BY 4.0", attribution="MBPP authors"),
        "gsm8k": src("router", "MIT"),
        "mmlu": src("router", "MIT"),
        "nemotron_content_safety_v2": src("router", "CC BY 4.0"),
        "synthetic_tools": src("router", "CC BY 4.0"),
        "heldout_tools": src("router", "CC BY 4.0", role="unseen"),
        "sql_create_context": src("agent", "CC BY 4.0"),
        "nl2sh_alfa": src("agent", "MIT"),
        "own_shell_variants": src("agent", "CC BY 4.0"),
        "own_sql_schemas": src("agent", "CC BY 4.0"),
        "synthetic_triage": src("triage", "CC BY 4.0"),
        "mimic_iv_ed": {**src("triage", "PhysioNet credentialed"), "hostable": False},
    }
    tools600 = flag_rows(
        [(f"live question {i}", i % 2 == 0) for i in range(600)],
        "needs_tools",
        TOOLS_WORDINGS,
        source="synthetic_tools",
    )
    heldout = flag_rows(
        [(f"held out {i}", i % 2 == 0) for i in range(20)],
        "needs_tools",
        TOOLS_WORDINGS,
        source="heldout_tools",
    )
    publishable = rows + s + tools600 + heldout + a_rows + triage

    try:  # credentialed rows must never get through
        build_release(publishable + ed, sources, p("blocked"))
        raise AssertionError("release accepted MIMIC rows")
    except ValueError as e:
        assert "mimic_iv_ed" in str(e) and "hostable" in str(e)
    leaky = dict(publishable[0], response="model output")  # a raw LLMRouter field must not slip in
    try:
        build_release([leaky], sources, p("blocked2"))
        raise AssertionError("release accepted an extra field")
    except ValueError as e:
        assert "response" in str(e)
    try:
        build_release(
            [dict(publishable[0], meta={"query_id": 1, "source": "nowhere"})],
            sources,
            p("blocked3"),
        )
        raise AssertionError("release accepted an undeclared source")
    except ValueError as e:
        assert "nowhere" in str(e)

    write_jsonl(p("publish.jsonl"), publishable)
    json.dump(sources, open(p("sources.json"), "w"))
    assert (
        main(
            [
                A,
                "release",
                "--rows",
                p("publish.jsonl"),
                "--sources",
                p("sources.json"),
                "--out-dir",
                p("rel"),
                "--date",
                "2026-11-01",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                A,
                "release",
                "--rows",
                p("all.jsonl"),
                "--sources",
                p("sources.json"),
                "--out-dir",
                p("rel_bad"),
            ]
        )
        == 2
    )
    manifest = json.load(open(p("rel/MANIFEST.json")))
    for split in ("train", "calibration", "test"):
        for b in BEHAVIORS:
            assert f"{b}/{split}.jsonl" in manifest["files"]
    assert len(read_jsonl(p("rel/router/unseen.jsonl"))) == 20
    seen_ids = {}
    for b in BEHAVIORS:
        for split in ("train", "calibration", "test"):
            for r in read_jsonl(p(f"rel/{b}/{split}.jsonl")):
                assert set(r) == ROW_FIELDS and set(r["meta"]) == {"source", "query_id"}
                key = (r["meta"]["source"], r["meta"]["query_id"])
                assert seen_ids.setdefault(key, split) == split  # one group, one split
    licenses = open(p("rel/DATA_LICENSES.md")).read()
    assert (
        "CC BY 4.0" in licenses and "mimic" not in licenses.lower() and "MBPP authors" in licenses
    )
    assert verify_release(p("rel")) == [] and main(["verify", "--dir", p("rel")]) == 0
    with open(p("rel/router/train.jsonl"), "a") as f:  # tampering is caught
        f.write("\n")
    assert (
        any("checksum" in x for x in verify_release(p("rel")))
        and main(["verify", "--dir", p("rel")]) == 1
    )
    build_release(publishable, sources, p("rel"), created="2026-11-01")  # rebuild restores it

    manifest_hash = sha256_file(p("rel/MANIFEST.json"))
    url = "file://" + p("rel")
    assert (
        main(["fetch", "--base-url", url, "--dest", p("got"), "--manifest-sha256", manifest_hash])
        == 0
    )
    assert verify_release(p("got")) == []
    try:
        fetch_release(url, p("got2"), expected_manifest_sha256="0" * 64)
        raise AssertionError("fetch accepted a wrong manifest hash")
    except ValueError:
        pass
    os.makedirs(p("evil"))  # a manifest cannot write outside dest
    json.dump(
        {"format": RELEASE_FORMAT, "files": {"../evil.jsonl": {"sha256": "0"}}, "sources": {}},
        open(p("evil/MANIFEST.json"), "w"),
    )
    try:
        fetch_release("file://" + p("evil"), p("got3"))
        raise AssertionError("fetch accepted an unsafe path")
    except ValueError as e:
        assert "unsafe path" in str(e)
    assert any("unsafe path" in x for x in verify_release(p("evil")))
    got_file = Path(p("got")) / "agent" / "train.jsonl"  # a corrupted download is discarded
    data = got_file.read_bytes()
    corrupt = Path(p("rel")) / "agent" / "train.jsonl"
    original = corrupt.read_bytes()
    corrupt.write_bytes(data + b"x")
    try:
        fetch_release(url, p("got4"))
        raise AssertionError("fetch accepted a corrupted file")
    except ValueError as e:
        assert "agent/train.jsonl" in str(e)
    assert not (Path(p("got4")) / "agent" / "train.jsonl").exists()
    assert not (Path(p("got4")) / "agent" / "train.jsonl.part").exists()
    corrupt.write_bytes(original)

    prepared = prepare_rows(p("got"), exclude_sources={"synthetic_tools"}, keep_meta=True)
    assert prepared and all(r["meta"]["source"] != "synthetic_tools" for r in prepared)
    plain = prepare_rows(p("got"))
    assert plain and all(set(r) == {"state", "questions", "gold"} for r in plain)
    eq = prepare_rows(p("got"), equal_behaviors=True)
    n_agent = sum("risk_level" in r["gold"] for r in eq)
    n_triage = sum("urgency" in r["gold"] for r in eq)
    n_router = len(eq) - n_agent - n_triage
    assert n_agent == n_triage == n_router > 0
    try:
        prepare_rows(p("got"), exclude_sources={"typo_source"})
        raise AssertionError("prepare accepted an unknown source")
    except ValueError:
        pass
    assert (
        main(["prepare", "--dir", p("got"), "--out", p("train.jsonl"), "--exclude-source", "mbpp"])
        == 0
    )
    assert main(["validate", "--rows", p("train.jsonl")]) == 0
    n_before = len(read_jsonl(p("train.jsonl")))
    assert (
        main(
            [
                "prepare",
                "--dir",
                p("got"),
                "--out",
                p("train_ed.jsonl"),
                "--exclude-source",
                "mbpp",
                "--extra",
                f"triage={p('ed_rows.jsonl')}",
            ]
        )
        == 0
    )  # credentialed rows join locally
    assert len(read_jsonl(p("train_ed.jsonl"))) == n_before + len(ed)
    assert (
        main(
            [
                "prepare",
                "--dir",
                p("got"),
                "--out",
                p("x.jsonl"),
                "--extra",
                f"nonsense={p('ed_rows.jsonl')}",
            ]
        )
        == 2
    )
    assert len(prepare_rows(p("got"), splits=("unseen",))) == 20
    print("ALL SELFTESTS PASSED")


if __name__ == "__main__":
    sys.exit(main())
