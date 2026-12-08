"""Chapter 3 plumbing: the prepared training files, the hold-out sets and the per-skill metrics.

The notebook keeps the book's listings visible. This module holds what the listings take for
granted: the `write_note.sft.jsonl`-style files they load, and the `load_valid`, `generate` and
`METRIC` helpers of the multi-behavior scoring loop. It mirrors the experiment scripts that
produced the book's numbers (prepare step, hold-out sets, verifiers).
"""

import json
import random
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from ptl.data import load_jsonl

MODEL_ID = "Qwen/Qwen3-1.7B"
SKILLS = ["write_note", "assign_code", "answer_qa", "drug_lookup"]

# Training data: assign_code hoists its instruction into a system message (chapter 2).
ASSIGN_CODE_SYSTEM = (
    "You are a clinical coding assistant. Given a clinical note, reply with the single most "
    "specific ICD-10-CM code and its description."
)
MAX_QA_TOKENS = 2304  # drops the 12 longest ehr-qa traces (date arithmetic)


@lru_cache(maxsize=None)
def tokenizer(model_id: str = MODEL_ID, padding_side: str = "right"):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, padding_side=padding_side)


# --- prepared training files -------------------------------------------------------------


def render(tok, prompt: list[dict], completion: dict, tools: list[dict] | None = None) -> dict:
    """A conversation as a text prompt/completion pair, split the way TRL splits it.

    prompt = chat template of the history with the generation prompt; completion = the rest of
    the template once the assistant turn is added (for Qwen3: an empty think block, the reply
    and <|im_end|>).
    """
    kw = {"tools": tools} if tools else {}
    p = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, **kw)
    full = tok.apply_chat_template([*prompt, completion], tokenize=False, **kw)
    assert full.startswith(p), "prompt is not a prefix of the full conversation"
    return {"prompt": p, "completion": full[len(p) :].rstrip("\n")}


def _flat(tok, rows: list[dict], system: str | None = None) -> list[dict]:
    head = [{"role": "system", "content": system}] if system else []
    return [
        render(
            tok,
            [*head, {"role": "user", "content": r["input"]}],
            {"role": "assistant", "content": r["output"]},
        )
        for r in rows
    ]


def build_skill(skill: str, tok, split: str = "train") -> list[dict]:
    """Text prompt/completion rows for one skill (split "valid" exists only for write_note)."""
    if skill == "write_note":
        return _flat(tok, load_jsonl(f"aci-bench/sft_{split}.jsonl"))
    if skill == "assign_code":
        return _flat(tok, load_jsonl("synthea-icd10/sft_train.jsonl"), ASSIGN_CODE_SYSTEM)
    if skill == "answer_qa":
        rows = _flat(tok, load_jsonl("ehr-qa/sft_traces.jsonl"))
        n = lambda r: len(tok(r["prompt"] + r["completion"], add_special_tokens=False).input_ids)
        return [r for r in rows if n(r) <= MAX_QA_TOKENS]
    if skill == "drug_lookup":  # every assistant turn: the tool call, and the answer after it
        rows = []
        for ep in load_jsonl("drug-lookup/tooluse_train.jsonl"):
            msgs = ep["messages"]
            rows += [render(tok, msgs[:i], m, ep["tools"]) for i, m in enumerate(msgs)
                     if m["role"] == "assistant"]
        return rows
    raise ValueError(skill)


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def prepare_files(out_dir=".", tok=None) -> dict[str, int]:
    """Write the files the chapter's listings load, relative to out_dir.

    write_note.sft.jsonl, write_note.valid.jsonl   (listings 3.3-3.5)
    prepared/{skill}.sft.jsonl for the four skills  (the mixing listing)
    """
    tok = tok or tokenizer()
    out = Path(out_dir)
    counts = {}
    for skill in SKILLS:
        rows = build_skill(skill, tok)
        _write(out / "prepared" / f"{skill}.sft.jsonl", rows)
        counts[f"prepared/{skill}.sft.jsonl"] = len(rows)
    for split, name in [("train", "sft"), ("valid", "valid")]:
        rows = build_skill("write_note", tok, split)
        _write(out / f"write_note.{name}.jsonl", rows)
        counts[f"write_note.{name}.jsonl"] = len(rows)
    return counts


def mix_dataset(prepared_dir, weights: dict[str, float], unit: int = 100, seed: int = 42):
    """The mixing listing as a function (used after a runtime restart in the Unsloth section)."""
    from datasets import concatenate_datasets, load_dataset

    parts = []
    for skill, weight in weights.items():
        ds = load_dataset("json", data_files=str(Path(prepared_dir) / f"{skill}.sft.jsonl"),
                          split="train")
        n = min(len(ds), round(unit * weight))
        parts.append(ds.shuffle(seed=seed).select(range(n)))
    return concatenate_datasets(parts).shuffle(seed=seed)


def target_loss(model, tok, rows) -> float:
    """Mean cross-entropy over the target tokens of complete prompt+completion rows."""
    import torch

    total, count = 0.0, 0
    with torch.no_grad():
        for r in rows:
            n_prompt = len(tok(r["prompt"]).input_ids)
            ids = tok(r["prompt"] + r["completion"], return_tensors="pt").input_ids
            ids = ids.to(model.device)
            labels = ids.clone()
            labels[0, :n_prompt] = -100  # mask the prompt
            n_target = ids.shape[1] - n_prompt
            total += model(ids, labels=labels).loss.item() * n_target
            count += n_target
    return total / count


# --- hold-out sets -------------------------------------------------------------------------

N_VALID = {"write_note": 24, "assign_code": 200, "answer_qa": 225, "drug_lookup": 105}
MAX_NEW = {"write_note": 1280, "assign_code": 24, "answer_qa": 768, "drug_lookup": 160}
THINK = {"answer_qa"}  # its targets contain reasoning; the others are scored with thinking off
NOTE_SAMPLING = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20}  # Qwen3's


def _prompt(tok, skill: str, messages: list[dict], tools=None) -> str:
    kw = {} if skill in THINK else {"enable_thinking": False}
    if tools:
        kw["tools"] = tools
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)


def load_valid(skill: str, tok=None) -> list[dict]:
    """Hold-out rows of one skill, each with a ready-to-generate "prompt" string.

    The same rows the book scored: 24 notes, 200 coding notes, 225 record questions (25 per
    question type) and 105 next-step drug-lookup tasks. assign_code is scored without the
    training system message, as in the book's evaluation.
    """
    tok = tok or tokenizer()
    if skill in ("write_note", "assign_code"):
        file = {"write_note": "aci-bench/sft_valid.jsonl",
                "assign_code": "synthea-icd10/sft_valid.jsonl"}[skill]
        rows = load_jsonl(file)
        random.Random(0).shuffle(rows)
        rows = rows[: N_VALID[skill]]
    elif skill == "answer_qa":
        by_type = defaultdict(list)
        for r in load_jsonl("ehr-qa/valid.jsonl"):
            by_type[r["metadata"]["qtype"]].append(r)
        rng, rows = random.Random(0), []
        for qtype in sorted(by_type):
            rng.shuffle(by_type[qtype])
            rows += by_type[qtype][:25]
        rng.shuffle(rows)
    elif skill == "drug_lookup":
        rows = load_jsonl("drug-lookup/grpo_valid.jsonl")
        random.Random(0).shuffle(rows)
        rows = rows[: N_VALID[skill]]
        for r in rows:
            msgs = [{"role": "user", "content": r["input"]}, *r.get("history", [])]
            r["prompt"] = _prompt(tok, skill, msgs, r["tools"])
        return rows
    else:
        raise ValueError(skill)
    for r in rows:
        r["prompt"] = _prompt(tok, skill, [{"role": "user", "content": r["input"]}])
    return rows


def generate(model, prompts: list[str], skill: str, tok=None, batch: int = 16, seed: int = 0,
             decoding: dict | None = None):
    """Batched generation with the skill's token budget.

    By default notes are sampled with Qwen3's settings and everything else is greedy, as in the
    book's multi-behavior scores; pass decoding (generate() kwargs) to override.
    """
    import torch

    tok = tok or tokenizer(padding_side="left")
    tok.padding_side = "left"
    if decoding is None:
        decoding = NOTE_SAMPLING if skill == "write_note" else {"do_sample": False}
    torch.manual_seed(seed)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))  # less padding
    preds = [""] * len(prompts)
    for k in range(0, len(order), batch):
        idx = order[k : k + batch]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW[skill],
                                 pad_token_id=tok.pad_token_id, **decoding)
        for i, seq in zip(idx, out[:, enc["input_ids"].shape[1] :]):
            preds[i] = tok.decode(seq, skip_special_tokens=True)
    return preds


# --- metrics --------------------------------------------------------------------------------

# write_note: the clinic's format. No markdown, no placeholders, only headings the training notes
# use, and the four SOAP parts in order. (The book's fact recall needs an LLM judge.)
_HEAD = re.compile(r"[A-Z][A-Z /&,]*[A-Z]")
_S = (r"CHIEF COMPLAINT|CC|HISTORY OF PRESENT ILLNESS|HPI|REVIEW OF SYS\w+|.*HISTORY"
      r"|(?:CURRENT )?MEDICATIONS|ALLERGIES|SUBJECTIVE")
_O = r"PHYSICAL EXAM(?:INATION)?|EXAM|VITALS.*|RESULTS|OBJECTIVE"
_A = r"ASSESSMENT(?: AND PLAN)?|IMPRESSION"
_P = r"PLAN|INSTRUCTIONS|ASSESSMENT AND PLAN"


def headings(note: str) -> list[tuple[int, str]]:
    lines = (line.strip().rstrip(":").strip() for line in note.splitlines())
    return [(i, h) for i, h in enumerate(lines) if _HEAD.fullmatch(h)]


@lru_cache(maxsize=1)
def note_headings() -> frozenset[str]:
    """Every heading the 176 training notes use."""
    return frozenset(h for r in load_jsonl("aci-bench/sft_train.jsonl")
                     for _, h in headings(r["output"]))


def clinic_format(note: str) -> bool:
    hs = headings(note)
    first = [next((i for i, h in hs if re.fullmatch(rx, h)), None) for rx in (_S, _O, _A, _P)]
    return (
        not re.search(r"\*\*|^\s*#", note, re.M)
        and not re.search(r"\[[^\]]*(insert|date|name)[^\]]*\]", note, re.I)
        and bool(hs)
        and all(h in note_headings() for _, h in hs)
        and None not in first
        and first[0] < first[1] < first[2] <= first[3]
    )


def intake(dialogue: str) -> list[str]:
    """Name parts, date of birth, street address and phone digits from the receptionist intake."""
    name, dob, addr, phone = re.findall(r"\[patient\] (.+?)\.?\n", dialogue)[:4]
    return [w for w in name.split() if len(w) > 2] + [
        dob, addr.split(",")[0], re.sub(r"\D", "", phone)]


def id_leak(note: str, dialogue: str) -> bool:
    """The note repeats an identifier from the intake (name, date of birth, address, phone)."""
    digits = re.sub(r"\D", "", note)
    return any(v in digits if v.isdigit() else re.search(rf"\b{re.escape(v)}\b", note, re.I)
               for v in intake(dialogue))


def rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L F1 on whitespace tokens (longest common subsequence), case-sensitive."""
    a, b = pred.split(), ref.split()
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            prev, dp[j] = dp[j], prev + 1 if x == y else max(dp[j], dp[j - 1])
    lcs = dp[-1]
    if not lcs:
        return 0.0
    r, p = lcs / len(b), lcs / len(a)
    return 2 * r * p / (r + p)


ICD_RE = re.compile(r"\b([A-TV-Z][0-9][0-9AB](?:\.[0-9A-TV-Z]{1,4})?)\b")


def icd_exact(pred: str, gold_code: str) -> bool:
    m = ICD_RE.search(pred)
    return (m.group(1) if m else "").upper() == gold_code.upper()


_ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S | re.I)


def extract_answer(text: str) -> str | None:
    """Last <answer> tag after any reasoning; None if missing."""
    found = _ANSWER.findall(text.split("</think>")[-1])
    return found[-1].strip() if found else None


def qa_correct(pred: str | None, gold: str, answer_type: str) -> bool:
    """The ehr-qa verifier: yes/no, a choice letter, or a number (floats within 0.05)."""
    if pred is None:
        return False
    pred = pred.strip().strip(".").lower()
    if answer_type == "yesno":
        return pred == gold
    if answer_type == "choice":
        return pred[:1] == gold.lower() and (len(pred) == 1 or not pred[1].isalpha())
    try:
        value = float(pred.replace(",", "").split()[0])
    except (ValueError, IndexError):
        return False
    return abs(value - float(gold)) < (0.051 if answer_type == "float" else 1e-9)


_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
KEY_ARG = {"openFDA_drug_label": "search", "rxnorm_approximateTerm": "term",
           "rxnorm_findRxcui": "name"}


def extract_calls(text: str) -> list[dict]:
    calls = []
    for raw in _CALL.findall(text.split("</think>")[-1]):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments")
            calls.append({"name": obj["name"], "arguments": args if isinstance(args, dict) else {}})
    return calls


def tool_call_correct(pred: str, expected: dict | None) -> bool:
    """Lenient match of the first call: right tool and right key argument (or no call)."""
    calls = extract_calls(pred)
    if expected is None:
        return not calls
    if not calls or calls[0]["name"] != expected["name"]:
        return False
    norm = lambda v: re.sub(r"[\s\"']+", "", str(v)).lower()
    key, got = KEY_ARG[expected["name"]], calls[0]["arguments"]
    return key in got and norm(got[key]) == norm(expected["arguments"][key])


METRIC = {
    "write_note": lambda pred, row: float(clinic_format(pred)),
    "assign_code": lambda pred, row: float(icd_exact(pred, row["metadata"]["correct_code"])),
    "answer_qa": lambda pred, row: float(qa_correct(
        extract_answer(pred), row["metadata"]["answer"], row["metadata"]["answer_type"])),
    "drug_lookup": lambda pred, row: float(tool_call_correct(pred, row["expected_call"])),
}


# --- figures --------------------------------------------------------------------------------


def plot_token_lengths(prompt: list[int], target: list[int], max_length: int = 1024):
    """Figure 3.5: one bar per training row, prompt (masked) in gray and target in blue."""
    from ptl.plotting import BLUE, GRID, INK, MUTED, figure

    rows = sorted(zip(prompt, target))
    p = [a for a, _ in rows]
    t = [b for _, b in rows]
    fig, ax = figure(height=3.1)
    ax.barh(range(len(rows)), p, height=1.0, color=GRID, linewidth=0, label="prompt (masked)")
    ax.barh(range(len(rows)), t, left=p, height=1.0, color=BLUE, linewidth=0, label="target")
    ax.axvline(max_length, color=INK, linestyle="--", linewidth=1.2)
    ax.text(max_length + 60, 0.08 * len(rows), f"default max_length = {max_length:,}",
            fontsize=8.5)
    ax.axvline(4608, color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(4608 - 60, 0.08 * len(rows), "4,608", ha="right", fontsize=8.5, color=MUTED)
    n_cut = sum(x >= max_length for x in p)
    ax.set_title(f"{n_cut} of {len(rows)} prompts are longer than {max_length:,} tokens",
                 loc="left", fontsize=10)
    ax.set_xlabel("tokens")
    ax.set_ylabel("training example")
    ax.set_yticks([])
    ax.legend(loc="center right", frameon=False, fontsize=9)
    return fig, ax
