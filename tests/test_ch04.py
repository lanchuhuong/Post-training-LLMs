"""Chapter 4: data prep, multi-LoRA batches, and the PEFT behavior the chapter relies on.

Tests marked network load the Qwen3-1.7B tokenizer/config (cached locally; HF_HUB_OFFLINE=1).
The others build a tiny random Qwen3 from a config, so they need no download.
"""

import pytest
import torch

from ptl import ch04

JOBS = ["notes", "codes", "qa", "drug"]


class CharTokenizer:
    """One token per character; enough to test truncation, masking and padding."""

    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) for ch in text]}


@pytest.fixture(scope="module")
def tok():
    return ch04.load_tokenizer()


# --- data prep on the real data ---------------------------------------------------------------


@pytest.mark.network
@pytest.mark.parametrize(
    "skill, rows",
    [("write_note", 176), ("assign_code", 3121), ("answer_qa", 1338), ("drug_lookup", 719)],
)
def test_prepare_rows(tok, skill, rows):
    data = ch04.prepare(skill, tok)
    assert len(data) == rows
    for r in data[:50]:
        assert set(r) == {"prompt", "completion"}
        assert r["prompt"].endswith("<|im_start|>assistant\n")
        assert r["completion"].endswith("<|im_end|>")
        # Qwen3's template opens the last assistant reply with a think block (empty except for
        # answer_qa, whose traces keep their reasoning)
        assert r["completion"].startswith("<think>\n")
        if skill != "answer_qa":
            assert r["completion"].startswith("<think>\n\n</think>\n\n")


@pytest.mark.network
def test_prepare_details(tok):
    code = ch04.prepare("assign_code", tok)[0]
    assert code["prompt"].startswith("<|im_start|>system\n" + ch04.CODE_SYSTEM)
    drug = ch04.prepare("drug_lookup", tok)
    assert any("<tool_call>" in r["completion"] for r in drug)  # tool calls are trained on
    assert all("<tools>" in r["prompt"] for r in drug)  # the tool schemas are in the prompt
    qa = ch04.prepare("answer_qa", tok)
    assert max(len(tok(r["prompt"] + r["completion"])["input_ids"]) for r in qa) <= 2304


@pytest.mark.network
def test_build_dataset(tok):
    assert len(ch04.build_dataset("write_note", tokenizer=tok)) == 176
    mix = ch04.build_dataset("mix", tokenizer=tok)
    assert len(mix) == 176 + 300 + 200 + 200  # write_note is capped at its 176 rows
    assert mix.column_names == ["prompt", "completion"]
    assert mix[0] == ch04.build_dataset("mix", tokenizer=tok)[0]  # deterministic
    with pytest.raises(ValueError):
        ch04.prepare("refuse", tok)


@pytest.mark.network
def test_completion_only_loss_masks_prompt(tok, tmp_path):
    """TRL's completion mask must cover exactly the completion text, as the chapter assumes."""
    from trl import SFTConfig, SFTTrainer
    from transformers import AutoModelForCausalLM

    rows = ch04.build_dataset("write_note", tokenizer=tok).select(range(2))
    model = AutoModelForCausalLM.from_config(_tiny_config(len(tok)))
    cfg = SFTConfig(
        output_dir=str(tmp_path),
        max_length=4608,
        completion_only_loss=True,
        report_to="none",
        bf16=False,
    )
    ex = SFTTrainer(model=model, args=cfg, train_dataset=rows, processing_class=tok).train_dataset[
        0
    ]
    if "completion_mask" in ex:
        n_loss = sum(ex["completion_mask"])
    else:
        n_loss = sum(x != -100 for x in ex["labels"])
    ours = ch04.tokenize(rows[0], tok, 4608)
    assert n_loss == sum(x != -100 for x in ours["labels"])
    assert len(ex["input_ids"]) == len(ours["input_ids"])


# --- multi-LoRA batches ------------------------------------------------------------------------


def test_tokenize_masks_prompt_and_adds_eos():
    t = ch04.tokenize({"prompt": "abc", "completion": "xy"}, CharTokenizer(), 100)
    assert t["input_ids"] == [97, 98, 99, 120, 121, 1]
    assert t["labels"] == [-100, -100, -100, 120, 121, 1]


def test_tokenize_truncates_middle_of_prompt():
    row = {"prompt": "H" * 50 + "M" * 200 + "T" * 50, "completion": "c" * 30}
    t = ch04.tokenize(row, CharTokenizer(), 128)
    assert len(t["input_ids"]) == 128
    assert sum(x != -100 for x in t["labels"]) == 31  # the whole completion plus EOS
    prompt = "".join(chr(x) for x in t["input_ids"][:97])
    assert prompt.startswith("H" * 48) and prompt.endswith("T" * 49)
    long = ch04.tokenize({"prompt": "p" * 10, "completion": "c" * 500}, CharTokenizer(), 128)
    assert len(long["input_ids"]) == 128 and long["labels"].count(-100) == 10


def test_make_batches_pads_to_a_fixed_length():
    rows = [{"prompt": "p" * (i + 1), "completion": "c" * (i % 3 + 1)} for i in range(20)]
    it = ch04.make_batches(rows, CharTokenizer(), max_length=32, batch_size=8)
    for _ in range(5):  # endless: 20 rows give 2 batches per epoch
        b = next(it)
        assert {k: tuple(v.shape) for k, v in b.items()} == {
            "input_ids": (8, 32),
            "attention_mask": (8, 32),
            "labels": (8, 32),
        }
        assert ((b["labels"] != -100) <= (b["attention_mask"] == 1)).all()  # no loss on pads
        assert ((b["labels"] != -100).sum(dim=1) > 0).all()


@pytest.mark.network
def test_make_batches_real_data(tok):
    it = ch04.make_batches(ch04.prepare("write_note", tok), tok, max_length=512)
    b = next(it)
    assert b["input_ids"].shape == (8, 512)
    assert ((b["labels"] != -100).sum(dim=1) > 100).all()  # notes keep most of their completion


# --- PEFT behavior the chapter relies on --------------------------------------------------------


def _tiny_config(vocab=256):
    from transformers import Qwen3Config

    return Qwen3Config(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )


def _multi_adapter_model():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(_tiny_config())
    # random B, so every adapter changes the output and A gets a gradient
    config = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, target_modules="all-linear", init_lora_weights=False
    )
    model = get_peft_model(model, config, adapter_name=JOBS[0])
    for job in JOBS[1:]:
        model.add_adapter(job, config)
    return model


def test_lora_parameter_count_formula():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    cfg = _tiny_config()
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    trainable, _ = get_peft_model(
        model, LoraConfig(r=4, target_modules=targets)
    ).get_nb_trainable_parameters()
    h, i, kv = cfg.hidden_size, cfg.intermediate_size, cfg.num_key_value_heads * cfg.head_dim
    q = cfg.num_attention_heads * cfg.head_dim
    per_rank = (h + q) + 2 * (h + kv) + (q + h) + 2 * (h + i) + (i + h)
    assert trainable == 4 * per_rank * cfg.num_hidden_layers


@pytest.mark.network
def test_qwen3_1_7b_adapter_size():
    """The chapter's 17.4M trainable weights (rank 16, all seven projections) and table 4.1."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(ch04.MODEL_ID)
    attn = ["q_proj", "k_proj", "v_proj", "o_proj"]
    mlp = ["gate_proj", "up_proj", "down_proj"]
    counts = {}
    for name, targets, r in [("attn", attn, 44), ("mlp", mlp, 25), ("all", attn + mlp, 16)]:
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg)
        counts[name] = get_peft_model(model, LoraConfig(r=r, target_modules=targets))
        counts[name] = counts[name].get_nb_trainable_parameters()[0]
    assert counts == {"attn": 17_661_952, "mlp": 17_203_200, "all": 17_432_576}


def test_sequential_multilora_trains_only_the_active_adapter():
    """Listing 4.3: set_adapter(job) makes only that adapter run and receive gradients."""
    model = _multi_adapter_model()
    optimizers = {
        job: torch.optim.AdamW([p for n, p in model.named_parameters() if f".{job}." in n], lr=1e-2)
        for job in JOBS
    }
    before = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}
    ids = torch.randint(2, 256, (8, 16))
    model.set_adapter("codes")
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    optimizers["codes"].step()
    for n, p in model.named_parameters():
        if "lora_" in n:
            assert torch.equal(p, before[n]) != (".codes." in n), n


def test_batched_multilora_gradients_match_solo():
    """Listing 4.4: with adapter_names in eval mode, each adapter's gradient from the shared pass
    equals the gradient of training it alone on its own rows."""
    import torch.nn.functional as F

    model = _multi_adapter_model()
    for name, p in model.named_parameters():
        p.requires_grad = "lora_" in name
    model.eval()
    ids = torch.randint(2, 256, (8, 12))  # 2 rows per job
    labels = ids.clone()
    labels[:, :4] = -100  # a masked prompt
    names = [job for job in JOBS for _ in range(2)]

    logits = model(input_ids=ids, adapter_names=names).logits
    tl = F.cross_entropy(logits[:, :-1].transpose(1, 2), labels[:, 1:], reduction="none")
    loss = 0
    for job in JOBS:
        rows = [i for i, n in enumerate(names) if n == job]
        loss += tl[rows][labels[rows, 1:] != -100].mean()
    loss.backward()
    batched = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()

    for k, job in enumerate(JOBS):
        model.set_adapter(job)
        rows = slice(2 * k, 2 * k + 2)
        model(input_ids=ids[rows], labels=labels[rows]).loss.backward()
        for n, p in model.named_parameters():
            if f".{job}." in n:
                torch.testing.assert_close(p.grad, batched[n], rtol=1e-4, atol=1e-6)
        model.zero_grad()


def test_adapter_names_refused_in_training_mode():
    """Why listing 4.4 calls model.eval(). If PEFT starts allowing it, the listing can drop it."""
    model = _multi_adapter_model()
    model.train()
    with pytest.raises(ValueError):
        model(input_ids=torch.randint(2, 256, (4, 8)), adapter_names=JOBS)


def test_multilora_save_layout(tmp_path):
    """Chapter 13 loads the adapters from runs/multilora/<job>/; PEFT must keep that layout."""
    _multi_adapter_model().save_pretrained(tmp_path)
    for job in JOBS:
        assert (tmp_path / job / "adapter_config.json").is_file()
        assert (tmp_path / job / "adapter_model.safetensors").is_file()
