"""Chapter 2: the datasets the chapter loads, the ehr-qa verifier, and the chat-template behavior
the chapter prints."""

import pytest

from ptl import ch02
from ptl.data import load_jsonl, load_split


# --- the rows the chapter's listings print ----------------------------------------------------


def test_listing_rows_are_the_ones_the_book_shows():
    assert "whiplash" in load_jsonl("ehr-qa/sft_traces.jsonl")[0]["input"]
    task = load_jsonl("ehr-qa/train.jsonl")[3418]
    assert task["metadata"]["answer"] == "46" and task["metadata"]["answer_type"] == "int"
    pair = load_jsonl("clinical-boundaries/dpo_train.jsonl")[325]
    assert "sodium came back at 128" in pair["prompt"][0]["content"]
    assert load_jsonl("drug-lookup/tooluse_train.jsonl")[9]["messages"][0]["content"] == (
        "What is Advil used for?"
    )


def test_hf_datasets_loads_nested_columns():
    """load_dataset("json") must keep tool_calls and the triage meta usable (listings 2.3, 2.6)."""
    tool = load_split("drug-lookup", "tooluse_train.jsonl")
    call = tool[9]["messages"][1]["tool_calls"][0]["function"]
    assert call["name"] == "openFDA_drug_label" and call["arguments"]["limit"] == 1
    triage = load_split("patient-triage/full", "test.jsonl")
    pair = triage.filter(lambda r: r["meta"]["pair_id"] == "p587")
    assert pair.num_rows == 2
    assert [r["gold"]["disposition"]["probabilities"]["emergency"] for r in pair] == [1.0, 0.0]


# --- verifier and labels ----------------------------------------------------------------------


def test_verifier_on_known_inputs():
    assert ch02.extract("<think>maybe <answer>no</answer></think>\n<answer>yes</answer>") == "yes"
    assert ch02.extract("The answer is yes.") is None
    assert ch02.is_correct("Yes", "yes", "yesno") and not ch02.is_correct("no", "yes", "yesno")
    assert ch02.is_correct("C. Asthma", "C", "choice") and not ch02.is_correct("Cough", "C", "choice")
    assert ch02.is_correct("23", "23", "int") and not ch02.is_correct("23.5", "23", "int")
    assert ch02.is_correct("1.26", "1.3", "float") and not ch02.is_correct("1.4", "1.3", "float")


def test_ehr_qa_labels_and_verifier():
    rows = load_jsonl("ehr-qa/sft_answer_only.jsonl")
    assert len(rows) == 1350
    for r in rows:
        m = r["metadata"]
        assert ch02.same_value(ch02.recompute_answer(r["input"], m["qtype"]), m["answer"])
    train = load_jsonl("ehr-qa/train.jsonl")
    assert len(train) == 5912
    for r in train:
        gold, kind = r["metadata"]["answer"], r["metadata"]["answer_type"]
        assert ch02.is_correct(gold, gold, kind)
        assert not ch02.is_correct(ch02.wrong_answer(gold, kind), gold, kind)


def test_ehr_qa_split_by_patient():
    patients = {
        name: {r["metadata"]["patient"] for r in load_jsonl(f"ehr-qa/{name}.jsonl")}
        for name in ["train", "valid", "test"]
    }
    assert not patients["train"] & patients["valid"]
    assert not patients["train"] & patients["test"]


# --- tokenizer and chat template --------------------------------------------------------------


@pytest.fixture(scope="module")
def qwen3():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")


@pytest.mark.network
def test_trl_apply_chat_template_adds_empty_think(qwen3):
    from trl.data_utils import apply_chat_template

    example = {
        "prompt": [{"role": "user", "content": "What is the active ingredient in Advil?"}],
        "completion": [{"role": "assistant", "content": "It is ibuprofen."}],
    }
    rendered = apply_chat_template(example, qwen3)
    assert rendered["prompt"].endswith("<|im_start|>assistant\n")
    assert rendered["completion"] == "<think>\n\n</think>\n\nIt is ibuprofen.<|im_end|>\n"
    example["completion"][0]["reasoning_content"] = "Advil is ibuprofen."
    rendered = apply_chat_template(example, qwen3)
    assert rendered["completion"].startswith("<think>\nAdvil is ibuprofen.\n</think>\n\n")


@pytest.mark.network
def test_skill_pools_and_token_counts(qwen3):
    """Chapter 3's pools: row counts and the loss-token imbalance figure 2.12 shows."""
    rows = {s: ch02.skill_pool(qwen3, s) for s in ["write_note", "answer_qa", "drug_lookup"]}
    assert {s: len(r) for s, r in rows.items()} == {
        "write_note": 176, "answer_qa": 1338, "drug_lookup": 719
    }
    mean = {s: sum(ch02.n_tokens(qwen3, r["completion"]) for r in p) / len(p)
            for s, p in rows.items()}
    assert mean["write_note"] > 3 * mean["answer_qa"] and mean["answer_qa"] > 50
    # tool-call turns keep the tools in the prompt and the call in the completion
    first = rows["drug_lookup"][0]
    assert "<tools>" in first["prompt"] and "<tool_call>" in first["completion"]
