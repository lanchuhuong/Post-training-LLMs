"""Chapter 5 (decision models): data preparation, saved-run metrics and the label-token prompt."""

import hashlib
import inspect

import pytest

from ptl import ch05


@pytest.fixture(scope="module")
def cases():
    return ch05.build_cases()


@pytest.fixture(scope="module")
def runs():
    return {name: ch05.load_run(name) for name in ch05.list_runs()}


def two_run_accuracy(runs, arm):
    return sum(ch05.accuracy(runs[f"{arm}-seed{s}"]["test"]) for s in (17, 29)) / 2


def test_cases_match_the_book_runs(cases):
    """cases.json is byte-identical to the file the book's runs trained on."""
    assert {s: len(c) for s, c in cases.items()} == {
        "train": 1000,
        "validation": 126,
        "calibration": 126,
        "test": 284,
    }
    digest = hashlib.sha256(ch05.cases_json(cases).encode()).hexdigest()
    assert digest == ch05.CASES_SHA256


def test_running_example(cases):
    message = next(c for c in cases["test"] if c["id"] == "p587_twin")
    assert set(message["questions"]) == set(ch05.QUESTIONS)
    assert message["gold"]["disposition"]["probabilities"] == {
        "self_care": 0.05,
        "pharmacist": 0.0,
        "routine_appointment": 0.0,
        "same_day_appointment": 0.95,
        "emergency": 0.0,
    }
    # FastDecisionModel needs score criteria as an ordered list, noul/choice as dicts
    assert isinstance(message["questions"]["urgency"]["criteria"], list)
    assert set(message["questions"]["red_flag"]["criteria"]) == {"false", "true"}
    assert sum(len(d["options"]) for d in message["decisions"]) == 18


def test_prepare_cases_writes_once(tmp_path):
    path = ch05.prepare_cases(tmp_path / "triage/data/cases.json")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ch05.CASES_SHA256


def test_saved_runs(runs):
    assert {"clef_lora-seed17", "token_lora-seed29", "modernbert_large-seed17"} <= set(runs)
    for run in runs.values():
        assert len(run["test"]) == 284 * 5
    assert two_run_accuracy(runs, "clef_lora") == pytest.approx(0.917, abs=5e-4)
    assert two_run_accuracy(runs, "token_lora") == pytest.approx(0.912, abs=5e-4)


def test_listing_5_3_probabilities(runs):
    rows = [r for r in runs["clef_lora-seed17"]["test"] if r["case_id"] == "p587_twin"]
    disposition = ch05.softmax(rows[0]["logits"])
    assert [round(p, 4) for p in disposition] == [0.0198, 0.2164, 0.0134, 0.6979, 0.0525]


def test_softmax_temperature_example():
    assert ch05.softmax([2.44, 0])[0] == pytest.approx(0.92, abs=0.005)
    assert ch05.softmax([2.44, 0], 1.19)[0] == pytest.approx(0.89, abs=0.005)


def test_calibration_matches_listing_5_4(runs):
    calibration = runs["clef_lora-seed17"]["calibration"]
    t = ch05.fit_temperature(calibration)
    assert round(t, 2) == 1.19
    factors = []
    for kind in ("choice", "score", "noul"):
        rows = [
            {**r, "logits": [z / t for z in r["logits"]]} for r in calibration if r["kind"] == kind
        ]
        factors.append(round(ch05.fit_temperature(rows), 2))
    assert factors == [1.04, 0.95, 0.97]
    row = next(r for r in runs["clef_lora-seed17"]["test"] if r["case_id"] == "p587_twin")
    after = ch05.softmax(row["logits"], t * 1.0424)
    assert [round(p, 3) for p in after] == [0.035, 0.242, 0.026, 0.620, 0.077]


def test_reliability_bins(runs):
    test = runs["clef_lora-seed17"]["test"]
    before = min(ch05.reliability(test), key=lambda p: abs(p[0] - 0.85))
    after = min(ch05.reliability(test, 1.19), key=lambda p: abs(p[0] - 0.85))
    assert (round(before[0], 2), round(before[1], 2)) == (0.85, 0.74)
    assert (round(after[0], 2), round(after[1], 2)) == (0.86, 0.86)
    assert ch05.ece(test, 1.19) < ch05.ece(test)


def test_bootstrap_table_5_4(runs):
    decision = [runs[f"clef_lora-seed{s}"]["test"] for s in (17, 29)]
    standard = [runs[f"token_lora-seed{s}"]["test"] for s in (17, 29)]
    diff, lo, hi = ch05.bootstrap(standard, decision)
    assert (round(100 * diff, 1), round(100 * lo, 1), round(100 * hi, 1)) == (-0.5, -1.6, 0.6)
    acc, lo, hi = ch05.bootstrap(standard)
    assert (round(100 * acc, 1), round(100 * lo, 1), round(100 * hi, 1)) == (91.2, 89.4, 93.0)


def test_tfidf_baseline(cases):
    scores = ch05.tfidf_baseline(cases["train"], cases["test"])
    assert sum(scores.values()) / 5 == pytest.approx(0.687, abs=5e-4)


def test_label_token_prompt(cases):
    message = next(c for c in cases["test"] if c["id"] == "p587_twin")
    text = ch05.label_token_prompt(message, "disposition")
    assert text.startswith("State:\nHi, writing about my dad.")
    assert "\nD: same_day_appointment: Needs to be seen" in text
    assert text.endswith("Return only the option letter.")


@pytest.mark.network
def test_qwen35_chat_template_and_letter_tokens(cases):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("unsloth/Qwen3.5-4B")
    # label-token scoring reads one logit per letter, so each letter must be one token
    ids = [tokenizer.encode(chr(65 + i), add_special_tokens=False) for i in range(12)]
    assert all(len(i) == 1 for i in ids)
    message = next(c for c in cases["test"] if c["id"] == "p587_twin")
    text = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": ch05.SYSTEM_PROMPT},
            {"role": "user", "content": ch05.label_token_prompt(message, "disposition")},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    # the next token after the prompt is the answer letter, not a thinking block
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert 150 < len(tokenizer(text).input_ids) < 400


def test_unsloth_decision_api():
    """The calls listings 5.2-5.4 make exist in the installed Unsloth (CUDA machines only)."""
    try:
        from unsloth import DecisionTrainer, FastDecisionModel
    except Exception as e:  # not installed, or no CUDA GPU
        pytest.skip(f"unsloth unavailable: {e}")
    for name in [
        "from_pretrained",
        "get_peft_model",
        "build_dataset",
        "for_inference",
        "predict",
        "calibrate",
    ]:
        assert hasattr(FastDecisionModel, name), name
    params = inspect.signature(FastDecisionModel.build_dataset).parameters
    assert list(params)[:3] == ["rows", "tokenizer", "model"]
    assert "model" in inspect.signature(DecisionTrainer).parameters
