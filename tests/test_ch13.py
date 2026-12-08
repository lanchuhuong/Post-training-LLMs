"""Chapter 13: specialist prompts, router data, GPU memory math, router metrics, load-test summary."""

import json
from collections import Counter

import pytest

from ptl.ch13 import (
    ADAPTERS,
    CODE_PREFIX,
    NOTE_PREFIX,
    QA_PREFIX,
    QUESTIONS,
    build_messages,
    check_adapters,
    choose_threshold,
    drug_tools,
    kv_bytes_per_token,
    request_options,
    router_state,
    summarize_load,
    summarize_routes,
)
from ptl.data import DATA_DIR, load_jsonl


# --- data the chapter depends on -----------------------------------------------------------------
@pytest.mark.parametrize("split,per_route", [("train", 322), ("calibration", 50), ("policy", 46),
                                             ("test", 98)])  # fmt: skip
def test_router_splits_are_balanced(split, per_route):
    rows = load_jsonl(f"router/{split}.jsonl")
    assert Counter(r["label"] for r in rows) == {r: per_route for r in [*ADAPTERS, "clarify"]}
    assert set(rows[0]) >= {"id", "label", "request", "payload", "state"}


def test_router_state_matches_data():
    stats = json.loads((DATA_DIR / "router" / "stats.json").read_text())
    assert not any(stats["group_overlap"].values())
    for r in load_jsonl("router/test.jsonl")[:50]:
        assert router_state(r["request"], r["payload"], stats["payload_chars"]) == r["state"]


def test_router_questions_cover_every_route():
    assert set(QUESTIONS["route"]["criteria"]) == {*ADAPTERS, "clarify"}


# --- build_messages rebuilds the prompts the adapters were trained on -----------------------------
@pytest.mark.parametrize("route,file,prefix", [
    ("write_note", "aci-bench/sft_valid.jsonl", NOTE_PREFIX),
    ("write_note", "primock57/sft_valid.jsonl", NOTE_PREFIX),
    ("assign_code", "synthea-icd10/sft_valid.jsonl", CODE_PREFIX),
])  # fmt: skip
def test_note_and_code_prompts_match_training_data(route, file, prefix):
    for row in load_jsonl(file)[:20]:
        attachment = row["input"][len(prefix) :]
        assert build_messages(route, "anything", attachment) == [
            {"role": "user", "content": row["input"]}
        ]


def test_qa_prompt_matches_training_data():
    for row in load_jsonl("ehr-qa/valid.jsonl"):
        text = row["input"]
        record = text[len(QA_PREFIX) : text.index("\n\nQuestion: ")]
        question = "\n".join(
            line
            for line in text.split("Question: ", 1)[1].splitlines()
            if not line.startswith("Answer with")
        )
        assert build_messages("answer_qa", question, record)[0]["content"] == text


def test_drug_tools_match_training_data():
    tools = drug_tools()
    assert [t["function"]["name"] for t in tools] == [
        "openFDA_drug_label", "rxnorm_findRxcui", "rxnorm_approximateTerm"
    ]  # fmt: skip
    trained = [r["tools"] for r in load_jsonl("drug-lookup/tooluse_valid.jsonl")]
    assert tools in trained


def test_build_messages_rejects_clarify():
    with pytest.raises(ValueError):
        build_messages("clarify", "Help me with this.", "")


def test_request_options_per_route():
    assert set(ADAPTERS) == {"write_note", "assign_code", "answer_qa", "drug_lookup"}
    assert request_options("assign_code")["extra_body"]["chat_template_kwargs"] == {
        "enable_thinking": False
    }
    assert request_options("drug_lookup")["tool_choice"] == "none"


def test_check_adapters(tmp_path):
    for alias in ADAPTERS.values():
        (tmp_path / alias).mkdir()
        cfg = {"base_model_name_or_path": "Qwen/Qwen3-1.7B", "r": 16}
        (tmp_path / alias / "adapter_config.json").write_text(json.dumps(cfg))
    check_adapters(tmp_path)
    (tmp_path / "qa-v1" / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3-1.7B", "r": 32})
    )
    with pytest.raises(ValueError):
        check_adapters(tmp_path)


# --- GPU memory math ------------------------------------------------------------------------------
def test_kv_cache_llama_70b_matches_chapter():
    per_token = kv_bytes_per_token(layers=80, kv_heads=8, head_dim=128, bytes_per_value=2)
    assert per_token == 327_680 == 320 * 1024
    assert per_token * 128 * 1024 == 40 * 2**30


@pytest.mark.network
def test_qwen3_1_7b_config():
    from transformers import AutoConfig

    from ptl.ch13 import count_parameters, kv_bytes_per_token_from_config

    config = AutoConfig.from_pretrained("Qwen/Qwen3-1.7B")
    assert kv_bytes_per_token_from_config(config) == 112 * 1024
    assert 1.70e9 < count_parameters(config) < 1.75e9


@pytest.mark.network
def test_qwen3_chat_template_no_think_and_tools():
    """Notes/codes are sent with thinking off; drug lookup needs the tools in the prompt."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    msgs = build_messages("assign_code", "Code it.", "CLINICAL NOTE\n...")
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)  # fmt: skip
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    text = tok.apply_chat_template(
        build_messages("drug_lookup", "Uses of metformin?", ""),
        tools=drug_tools(),
        tokenize=False,
        add_generation_prompt=True,
    )
    assert "<tools>" in text and "rxnorm_findRxcui" in text


# --- router metrics and load-test summary ---------------------------------------------------------
def test_summarize_routes_and_threshold():
    examples = [
        ("write_note", "write_note", 0.9),
        ("answer_qa", "drug_lookup", 0.4),  # a low-confidence misroute
        ("clarify", "clarify", 0.8),
        ("assign_code", "assign_code", 0.95),
    ]
    s = summarize_routes(examples, threshold=0.0)
    assert s["coverage"] == 0.75 and s["misroutes"] == 1
    assert s["routed_precision"] == pytest.approx(2 / 3)
    t = choose_threshold(examples, target=0.95)
    assert t == 0.8  # the lowest cut that drops the 0.4 misroute
    assert summarize_routes(examples, t)["routed_precision"] == 1.0


def test_summarize_load():
    recs = [{"ttft": 0.05, "e2e": 1.05, "out_tokens": 101},
            {"ttft": 0.10, "e2e": 2.10, "out_tokens": 101}]  # fmt: skip
    s = summarize_load(recs, seconds=2.0)
    assert s["itl_p50_ms"] == pytest.approx(15.0)
    assert s["output_tokens_per_s"] == pytest.approx(101.0)
    assert s["ttft_p50_ms"] == pytest.approx(75.0)
