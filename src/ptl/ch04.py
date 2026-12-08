"""Chapter 4 plumbing: the four behaviors as training rows, and batches for multi-LoRA.

The rows are the ones chapter 3's mixed-precision runs and chapter 4's LoRA runs trained on
(experiments/ch3-fullft/09_prepare_phase2_data.py): each example is rendered to text with the
Qwen3 chat template and split into a prompt and a completion, so SFTTrainer masks the prompt.

Nothing here imports transformers at module level, so the notebook can import it before Unsloth.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from ptl.data import load_jsonl

MODEL_ID = "Qwen/Qwen3-1.7B"
SKILLS = ["write_note", "assign_code", "answer_qa", "drug_lookup"]
# Rows per skill in the mix, x 100 (chapter 3, listing "Mixing the behaviors with sampling weights")
MIX_WEIGHTS = {"write_note": 3, "answer_qa": 3, "assign_code": 2, "drug_lookup": 2}
CODE_SYSTEM = (
    "You are a clinical coding assistant. Given a clinical note, reply with the "
    "single most specific ICD-10-CM code and its description."
)
MAX_QA_TOKENS = 2304  # ehr-qa's own limit; drops the 12 longest date-arithmetic traces


def load_tokenizer(model_id: str = MODEL_ID):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id)


def render(tokenizer, prompt: list[dict], completion: dict, tools=None) -> dict:
    """One chat example -> {"prompt": text, "completion": text}, split where the reply starts."""
    kw = {"tools": tools} if tools else {}
    p = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, **kw)
    full = tokenizer.apply_chat_template([*prompt, completion], tokenize=False, **kw)
    assert full.startswith(p), "prompt is not a prefix of the full conversation"
    # TRL appends EOS unless the completion already ends with it; drop the template's "\n"
    return {"prompt": p, "completion": full[len(p) :].rstrip("\n")}


def _flat(tokenizer, file: str, system: str | None = None) -> list[dict]:
    rows = []
    for r in load_jsonl(file):
        prompt = [{"role": "system", "content": system}] if system else []
        prompt.append({"role": "user", "content": r["input"]})
        rows.append(render(tokenizer, prompt, {"role": "assistant", "content": r["output"]}))
    return rows


def prepare(skill: str, tokenizer=None) -> list[dict]:
    """All training rows of one behavior as prompt/completion text."""
    tokenizer = tokenizer or load_tokenizer()
    if skill == "write_note":
        return _flat(tokenizer, "aci-bench/sft_train.jsonl")
    if skill == "assign_code":
        return _flat(tokenizer, "synthea-icd10/sft_train.jsonl", CODE_SYSTEM)
    if skill == "answer_qa":
        rows = [
            render(
                tokenizer,
                [{"role": "user", "content": r["input"]}],
                {"role": "assistant", "content": r["output"]},
            )
            for r in load_jsonl("ehr-qa/sft_traces.jsonl")
        ]
        n = lambda r: len(tokenizer(r["prompt"] + r["completion"])["input_ids"])  # noqa: E731
        return [r for r in rows if n(r) <= MAX_QA_TOKENS]
    if skill == "drug_lookup":  # every assistant turn of every episode: tool calls and answers
        rows = []
        for ep in load_jsonl("drug-lookup/tooluse_train.jsonl"):
            msgs = ep["messages"]
            for i, m in enumerate(msgs):
                if m["role"] == "assistant":
                    rows.append(render(tokenizer, msgs[:i], m, ep["tools"]))
        return rows
    raise ValueError(f"unknown skill {skill!r}; choose from {SKILLS}")


def build_dataset(target: str = "write_note", seed: int = 0, tokenizer=None):
    """A Hugging Face Dataset with the rows of one skill, or "mix": the four skills sampled with
    MIX_WEIGHTS and shuffled (the data behind the book's LoRA vs FullFT comparison)."""
    from datasets import Dataset, concatenate_datasets

    tokenizer = tokenizer or load_tokenizer()
    if target != "mix":
        return Dataset.from_list(prepare(target, tokenizer))
    parts = []
    for skill, weight in MIX_WEIGHTS.items():
        ds = Dataset.from_list(prepare(skill, tokenizer))
        n = round(100 * weight)
        if len(ds) > n:
            ds = ds.shuffle(seed=seed).select(range(n))
        parts.append(ds)
    return concatenate_datasets(parts).shuffle(seed=seed)


def tokenize(row: dict, tokenizer, max_length: int) -> dict:
    """input_ids and labels (-100 on the prompt). A row longer than max_length keeps its
    completion (cut to leave at least 64 prompt tokens) and loses the middle of its prompt, so
    the chat header, instructions and the end of the prompt survive."""
    p = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
    c = tokenizer(row["completion"], add_special_tokens=False)["input_ids"]
    if tokenizer.eos_token_id is not None and (not c or c[-1] != tokenizer.eos_token_id):
        c = c + [tokenizer.eos_token_id]
    if len(p) + len(c) > max_length:
        c = c[: max_length - min(len(p), 64)]
        budget = max_length - len(c)
        if len(p) > budget:
            p = p[: budget // 2] + p[len(p) - (budget - budget // 2) :]
    return {"input_ids": p + c, "labels": [-100] * len(p) + c}


def make_batches(
    rows: list[dict],
    tokenizer,
    max_length: int,
    batch_size: int = 8,
    seed: int = 0,
    device: str = "cpu",
) -> Iterator[dict]:
    """Endless batches of batch_size rows, reshuffled every epoch, each padded on the right to
    max_length so batches of different jobs can be concatenated. Yields input_ids,
    attention_mask and labels as tensors on device."""
    import torch

    data = [tokenize(r, tokenizer, max_length) for r in rows]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    rng = random.Random(seed)
    while True:
        order = list(range(len(data)))
        rng.shuffle(order)
        for k in range(0, len(order) - batch_size + 1, batch_size):
            ids, mask, labels = [], [], []
            for i in order[k : k + batch_size]:
                n = len(data[i]["input_ids"])
                ids.append(data[i]["input_ids"] + [pad] * (max_length - n))
                mask.append([1] * n + [0] * (max_length - n))
                labels.append(data[i]["labels"] + [-100] * (max_length - n))
            yield {
                "input_ids": torch.tensor(ids, device=device),
                "attention_mask": torch.tensor(mask, device=device),
                "labels": torch.tensor(labels, device=device),
            }
