"""Chapter 2 plumbing: the ehr-qa verifier, label recomputation, the chapter 3 skill pools, and
the code that draws the chapter's data figures in the book style.

The analysis itself (what is counted and compared) stays in the notebook.
"""

from __future__ import annotations

import re
from datetime import date

import numpy as np

from ptl.data import load_jsonl
from ptl.plotting import BLUE, GRID, INK, LIGHT_BLUE, MUTED, ORANGE, figure

# --- the ehr-qa verifier (experiments/ehr-qa/verify.py) ---------------------------------------

ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S | re.I)


def extract(text: str) -> str | None:
    """The last <answer>...</answer> after any reasoning; None if there is none."""
    text = text.split("</think>")[-1]
    found = ANSWER.findall(text)
    return found[-1].strip() if found else None


def is_correct(pred: str | None, gold: str, answer_type: str) -> bool:
    """Compare a predicted answer with the reference: yes/no and letters exactly, numbers by value."""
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


def wrong_answer(gold: str, answer_type: str) -> str:
    """A plausible wrong answer, to check that the verifier rejects it."""
    if answer_type == "yesno":
        return "no" if gold == "yes" else "yes"
    if answer_type == "choice":
        return "A" if gold != "A" else "B"
    return str(float(gold) + 1)


# --- reading an ehr-qa prompt back ------------------------------------------------------------


def record(prompt: str) -> str:
    """The patient record part of an ehr-qa prompt."""
    return prompt.split("=== Patient record ===")[1].split("=== End of record ===")[0]


def question(prompt: str) -> str:
    """The question part of an ehr-qa prompt."""
    return prompt.split("=== End of record ===")[1].replace("Question:", "").strip()


def parse_record(rec: str) -> dict:
    """Read the facts back out of the rendered record text."""
    out = {"conditions": {}, "meds": {}, "imm": [], "obs": {}}
    section = None
    for line in rec.strip().splitlines():
        if line.startswith("Patient:"):
            out["born"] = date.fromisoformat(re.search(r"born (\S+)", line).group(1))
        elif line.endswith(":") and not line.startswith("-"):
            section = line[:-1]
        elif line.startswith("- ") and section == "Conditions":
            m = re.match(r"- (.*): onset (\S+), (?:resolved \S+|active)$", line)
            out["conditions"][m.group(1).lower()] = date.fromisoformat(m.group(2))
        elif line.startswith("- ") and section == "Medications":
            m = re.match(
                r"- (.*): first prescribed (\S+), (active|stopped \S+)(?:, reason: (.*))?$", line
            )
            out["meds"][m.group(1)] = {
                "start": date.fromisoformat(m.group(2)),
                "active": m.group(3) == "active",
                "reason": m.group(4),
            }
        elif line.startswith("- ") and section == "Immunizations":
            out["imm"].append(line[2:].split(": ", 1)[1])
        elif line.startswith("- ") and section == "Observations":
            m = re.match(r"- (.*) \(.*?\): (.*)$", line)
            out["obs"][m.group(1).lower()] = [float(x.split()[1]) for x in m.group(2).split("; ")]
    return out


def recompute_answer(prompt: str, qtype: str) -> str:
    """Compute the answer to an ehr-qa question from the record text alone."""
    r, q = parse_record(record(prompt)), question(prompt)
    if qtype == "condition_ever":
        return "yes" if re.search(r"ever had (.*)\?", q).group(1) in r["conditions"] else "no"
    if qtype == "med_active":
        return "yes" if r["meds"][re.search(r"still taking (.*)\?", q).group(1)]["active"] else "no"
    if qtype == "med_reason":
        reason = r["meds"][re.search(r"was (.*) prescribed\?", q).group(1)]["reason"]
        return next(line[0] for line in q.splitlines() if line[3:] == reason)
    if qtype == "age_at_onset":
        onset, born = r["conditions"][re.search(r"onset of (.*)\?", q).group(1)], r["born"]
        return str(onset.year - born.year - ((onset.month, onset.day) < (born.month, born.day)))
    if qtype == "days_cond_to_med":
        cond, med = re.search(r"onset of (.*?) was (.*) first prescribed\?", q).groups()
        return str((r["meds"][med]["start"] - r["conditions"][cond]).days)
    if qtype == "imm_count":
        return str(r["imm"].count(re.search(r'vaccine "(.*?)"', q).group(1)))
    if qtype == "obs_latest":
        return f'{r["obs"][re.search(r"recorded (.*) value", q).group(1)][-1]:g}'
    if qtype == "obs_count_above":
        name, cut = re.search(r"recorded (.*) readings are strictly above (\S+)\?", q).groups()
        return str(sum(v > float(cut) for v in r["obs"][name]))
    if qtype == "obs_change":
        values = r["obs"][re.search(r"patient's (.*) change", q).group(1)]
        return f"{round(values[-1] - values[0], 1):g}"
    raise ValueError(qtype)


def same_value(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return a == b


# --- chapter 3's SFT pools (experiments/ch3-fullft/09_prepare_phase2_data.py) -------------

SKILL_FILES = {
    "drug_lookup": "drug-lookup/tooluse_train.jsonl",
    "assign_code": "synthea-icd10/sft_train.jsonl",
    "write_note": "aci-bench/sft_train.jsonl",
    "answer_qa": "ehr-qa/sft_traces.jsonl",
}
MAX_TOKENS = {"answer_qa": 2304}  # chapter 3 drops the 12 longest ehr-qa traces


def render(tokenizer, prompt: list[dict], completion: dict, tools=None) -> dict:
    """Split a conversation into prompt and completion text the way TRL does."""
    kw = {"tools": tools} if tools else {}
    p = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, **kw)
    full = tokenizer.apply_chat_template([*prompt, completion], tokenize=False, **kw)
    assert full.startswith(p), "prompt is not a prefix of the full conversation"
    return {"prompt": p, "completion": full[len(p) :].rstrip("\n")}


def n_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def skill_pool(tokenizer, skill: str) -> list[dict]:
    """One skill's SFT rows as rendered prompt/completion text, as chapter 3 trains on them."""
    rows = load_jsonl(SKILL_FILES[skill])
    if skill == "drug_lookup":  # every assistant turn of every conversation is a target
        return [
            render(tokenizer, ep["messages"][:i], m, ep["tools"])
            for ep in rows
            for i, m in enumerate(ep["messages"])
            if m["role"] == "assistant"
        ]
    pool = [
        render(
            tokenizer,
            [{"role": "user", "content": r["input"]}],
            {"role": "assistant", "content": r["output"]},
        )
        for r in rows
    ]
    if skill in MAX_TOKENS:
        limit = MAX_TOKENS[skill]
        pool = [r for r in pool if n_tokens(tokenizer, r["prompt"] + r["completion"]) <= limit]
    return pool


# --- figures ----------------------------------------------------------------------------------


def plot_token_lengths(inputs, answers, traces):
    """Figure 2.10: token lengths of the ehr-qa input, answer-only target, and trace target."""
    fig, axes = figure(1, 3, height=2.8)
    panels = [
        (inputs, "Input (patient record)", 30),
        (answers, "Target: answer only", np.arange(4.5, 13.5)),
        (traces, "Target: reasoning trace", np.logspace(np.log10(30), np.log10(3000), 40)),
    ]
    for ax, (values, title, bins) in zip(axes, panels):
        ax.hist(values, bins=bins, color=BLUE)
        median = np.median(values)
        ax.axvline(median, color=ORANGE, linestyle="--", label=f"median = {median:.0f}")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("tokens")
        ax.legend(loc="upper right", frameon=False, fontsize=7.5)
    axes[2].set_xscale("log")
    axes[0].set_ylabel("examples")
    fig.tight_layout()
    return fig


def plot_answer_balance(split, spike, labels):
    """Figure 2.11. split: answer shares per categorical type (rows = types, columns = answers).
    spike: DataFrame with "share" and "most common answer" per numeric type. labels: type -> text."""
    fig, (top, bottom) = figure(2, 1, height=3.9, height_ratios=[3, 6])
    fig.subplots_adjust(left=0.48, right=0.98, top=0.91, bottom=0.01, hspace=0.36)
    for i, (_, row) in enumerate(split.iterrows()):
        left = 0
        for j, (answer, share) in enumerate(row.dropna().items()):
            top.barh(i, share, left=left, height=0.65, color=[BLUE, LIGHT_BLUE][j % 2])
            top.text(left + share / 2, i, f"{answer} {share:.0%}", ha="center", va="center",
                     fontsize=8.5, color=["white", INK][j % 2])
            left += share
    bottom.barh(range(len(spike)), spike["share"], height=0.65, color=BLUE)
    for i, (s, a) in enumerate(zip(spike["share"], spike["most common answer"])):
        bottom.annotate(f'{s:.0%}  always "{a}"', (s, i), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=MUTED)
    for ax, rows, title in [
        (top, split.index, "Yes/no and multiple choice: how the answers split"),
        (bottom, spike.index, "Counts and numbers: share of the most common value"),
    ]:
        ax.set_yticks(range(len(rows)), [labels[q] for q in rows], fontsize=8.5, color=INK)
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.annotate(title, (0.01, 1), xycoords=("figure fraction", "axes fraction"),
                    xytext=(0, 8), textcoords="offset points", fontsize=9.5, fontweight="bold")
    return fig


def plot_skill_mix(shares):
    """Figure 2.12: share of rows vs share of loss tokens per skill.
    shares: DataFrame indexed by skill name with "share of rows" and "share of loss tokens"."""
    fig, ax = figure(height=3.2)
    s = shares.iloc[::-1]
    y = np.arange(len(s))
    ax.barh(y + 0.2, s["share of rows"], 0.4, label="share of rows", color=BLUE)
    ax.barh(y - 0.2, s["share of loss tokens"], 0.4, label="share of loss tokens", color=ORANGE)
    for i, (r, t) in enumerate(zip(s["share of rows"], s["share of loss tokens"])):
        ax.text(r, i + 0.2, f" {r:.0%}", va="center", fontsize=8)
        ax.text(t, i - 0.2, f" {t:.0%}", va="center", fontsize=8)
    ax.set_yticks(y, s.index)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("share of chapter 3's SFT mix")
    ax.set_title("Balanced by rows is not balanced by loss", pad=24, fontsize=10)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    return fig

