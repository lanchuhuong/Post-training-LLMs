"""Two optimizer steps of the book's training setups on a tiny model, on CPU.

These download a model, so they are marked `network`. Locally, point PTL_TEST_MODEL at a model
in your Hugging Face cache and set HF_HUB_OFFLINE=1.
"""

import pytest

from ptl.data import load_jsonl

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def tiny_prompt_completion():
    from datasets import Dataset

    rows = load_jsonl("synthea-icd10/sft_train.jsonl")[:8]
    data = [{"prompt": r["input"], "completion": " " + r["output"]} for r in rows]
    return Dataset.from_list(data)


def _sft_config(tmp_path, **overrides):
    from trl import SFTConfig

    kwargs = dict(
        output_dir=str(tmp_path),
        max_steps=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_steps=1,
        completion_only_loss=True,
        max_length=512,
        logging_steps=1,
        report_to="none",
        use_cpu=True,
    )
    kwargs.update(overrides)
    return SFTConfig(**kwargs)


def test_full_finetuning_two_steps(tmp_path, test_model, tiny_prompt_completion):
    from trl import SFTTrainer

    trainer = SFTTrainer(
        model=test_model, args=_sft_config(tmp_path), train_dataset=tiny_prompt_completion
    )
    trainer.train()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    assert len(losses) == 2


def test_lora_two_steps(tmp_path, test_model, tiny_prompt_completion):
    from peft import LoraConfig
    from trl import SFTTrainer

    peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear")
    trainer = SFTTrainer(
        model=test_model,
        args=_sft_config(tmp_path, learning_rate=1e-3),
        train_dataset=tiny_prompt_completion,
        peft_config=peft_config,
    )
    trainer.train()
    trainable = [n for n, p in trainer.model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
