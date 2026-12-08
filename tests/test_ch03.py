"""Chapter 3: prepared files, hold-out sets, metrics and the chat-template behavior they rely on."""

import json

import pytest

from ptl import ch03
from ptl.data import load_jsonl

# --- metrics on known inputs (no model needed) ---------------------------------------------


def test_rouge_l():
    assert ch03.rouge_l("a b c d", "a c d e") == pytest.approx(0.75)
    assert ch03.rouge_l("same words", "same words") == 1.0
    assert ch03.rouge_l("", "x") == 0.0


def test_clinic_format_on_references_and_base_style():
    refs = [r["output"] for r in load_jsonl("aci-bench/sft_valid.jsonl")]
    assert sum(map(ch03.clinic_format, refs)) >= 30  # 24/24 of the hold-out set pass
    base_style = "**SOAP Note**\n\n**Subjective:**\n- pain\n**Plan:**\n- splint\n[Insert Date]"
    assert not ch03.clinic_format(base_style)


def test_icd_exact():
    assert ch03.icd_exact("E11.9 - Type 2 diabetes mellitus without complications", "E11.9")
    assert not ch03.icd_exact("ICD-10-CM Code: E11.0\n\nDescription: ...", "E11.9")


def test_qa_verifier():
    text = "<think>maybe <answer>no</answer></think>\n<answer>yes</answer>"
    assert ch03.extract_answer(text) == "yes"
    assert ch03.extract_answer("The answer is yes.") is None
    assert ch03.qa_correct("C. Asthma", "C", "choice")
    assert not ch03.qa_correct("Cough", "C", "choice")
    assert ch03.qa_correct("1.26", "1.3", "float") and not ch03.qa_correct("1.4", "1.3", "float")
    assert ch03.qa_correct("23", "23", "int") and not ch03.qa_correct("23.5", "23", "int")


def test_tool_call_check():
    expected = {"name": "openFDA_drug_label",
                "arguments": {"search": 'openfda.brand_name:"Xanax"', "limit": 1}}

    def call(tool, **args):
        return f"<tool_call>\n{json.dumps({'name': tool, 'arguments': args})}\n</tool_call>"

    assert ch03.tool_call_correct(call("openFDA_drug_label", search="openfda.brand_name:xanax",
                                       limit=5), expected)
    assert not ch03.tool_call_correct(call("rxnorm_findRxcui", name="Xanax"), expected)
    assert ch03.tool_call_correct("No tool needed.", None)
    assert not ch03.tool_call_correct("<think><tool_call>{}</tool_call></think>", expected)


def test_id_leak():
    row = load_jsonl("aci-bench/sft_valid.jsonl")[3]
    assert ch03.intake(row["input"])[:2] == ["Nancy", "Brooks"]
    assert ch03.id_leak("Patient: Nancy Brooks", row["input"])
    assert not ch03.id_leak(row["output"], row["input"])


def test_bf16_rounding_listing():
    import torch

    w_bf16 = torch.tensor(0.02, dtype=torch.bfloat16)
    w_fp32 = torch.tensor(0.02, dtype=torch.float32)
    for _ in range(100):
        w_bf16 += 2e-5
        w_fp32 += 2e-5
    assert f"{w_bf16.item():.6f}" == "0.020020"
    assert f"{w_fp32.item():.6f}" == "0.022000"


# --- data prep and hold-out sets with the Qwen3 tokenizer ------------------------------------


@pytest.fixture(scope="module")
def tok():
    return ch03.tokenizer()


@pytest.mark.network
def test_render_splits_like_trl(tok):
    row = load_jsonl("synthea-icd10/sft_train.jsonl")[2]
    r = ch03._flat(tok, [row], ch03.ASSIGN_CODE_SYSTEM)[0]
    assert r["prompt"].startswith("<|im_start|>system\nYou are a clinical coding assistant.")
    assert r["prompt"].endswith("ICD-10-CM Code:<|im_end|>\n<|im_start|>assistant\n")
    assert r["completion"] == (
        "<think>\n\n</think>\n\nE11.9 - Type 2 diabetes mellitus without complications<|im_end|>"
    )


@pytest.mark.network
def test_write_note_files_and_lengths(tok, tmp_path):
    rows = ch03.build_skill("write_note", tok)
    assert len(rows) == 176 and len(ch03.build_skill("write_note", tok, "valid")) == 31
    prompt = [len(tok(r["prompt"])["input_ids"]) for r in rows]
    total = [len(tok(r["prompt"] + r["completion"])["input_ids"]) for r in rows]
    assert (min(prompt), max(prompt), max(total)) == (935, 3386, 4588)
    assert sum(p >= 1024 for p in prompt) == 172


@pytest.mark.network
@pytest.mark.parametrize("skill,n", [("assign_code", 3121), ("drug_lookup", 719)])
def test_prepared_row_counts(tok, skill, n):
    rows = ch03.build_skill(skill, tok)
    assert len(rows) == n
    assert all(r["completion"].endswith("<|im_end|>") for r in rows)
    if skill == "drug_lookup":
        assert sum("<tool_call>" in r["completion"] for r in rows) > 300


@pytest.mark.network
def test_answer_qa_length_filter(tok):
    assert len(ch03.build_skill("answer_qa", tok)) == 1338


@pytest.mark.network
@pytest.mark.parametrize("skill", ch03.SKILLS)
def test_load_valid_and_gold_scores(tok, skill):
    rows = ch03.load_valid(skill, tok)
    assert len(rows) == ch03.N_VALID[skill]
    if skill in ch03.THINK:
        assert rows[0]["prompt"].endswith("<|im_start|>assistant\n")
    else:  # thinking off: the template adds an empty think block to the prompt
        assert rows[0]["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def gold(r):
        if skill in ("write_note", "assign_code"):
            return r["output"]
        if skill == "answer_qa":
            return f"<answer>{r['metadata']['answer']}</answer>"
        e = r["expected_call"]
        return "" if e is None else f"<tool_call>\n{json.dumps(e)}\n</tool_call>"

    assert all(ch03.METRIC[skill](gold(r), r) == 1.0 for r in rows)


@pytest.mark.network
def test_mix_dataset(tmp_path, tok):
    for skill in ch03.SKILLS:
        ch03._write(tmp_path / f"{skill}.sft.jsonl", ch03.build_skill(skill, tok)[:400])
    ds = ch03.mix_dataset(tmp_path, {"write_note": 3, "answer_qa": 3, "assign_code": 2,
                                     "drug_lookup": 2})
    assert len(ds) == 176 + 300 + 200 + 200
    assert set(ds.column_names) == {"prompt", "completion"}
