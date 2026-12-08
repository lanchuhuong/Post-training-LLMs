"""Chapter 13 plumbing: specialist prompts, GPU memory math, server start-up, router, load test.

The notebook keeps the book's listings visible; this module holds what they call but do not show.
Sources: experiments/ch13-serving/{shared,app,train_router,loadtest}.py and
experiments/ch3-fullft/09_prepare_phase2_data.py (how the four adapters were trained).

The router needs Unsloth and the server needs vLLM, which pin different library versions. So the
router runs in its own Python environment and process, as in the experiments:

    python -m ptl.ch13 train-router --out artifacts/router       # Unsloth environment
    python -m ptl.ch13 serve-router --router-dir artifacts/router --port 8100
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import time
import urllib.request
from collections import Counter
from pathlib import Path

from ptl.data import data_path, load_jsonl

BASE_MODEL = "Qwen/Qwen3-1.7B"
ADAPTERS = {"write_note": "notes-v1", "assign_code": "codes-v1", "answer_qa": "qa-v1",
            "drug_lookup": "drug-v1"}  # fmt: skip
CLARIFY = "Would you like a SOAP note or an ICD-10-CM code for this?"

# --- specialist prompts ---------------------------------------------------------------------------
# The fixed instruction each adapter was trained with (data/*/sft_*.jsonl "input"). The router data
# strips it from the request, so the application adds it back once it knows the route.
NOTE_PREFIX = (
    "Generate a clinical SOAP note from the following doctor-patient dialogue. Do not include any"
    " patient identifiers (name, date of birth, address, phone number) in the note.\n\nDialogue:\n"
)
CODE_PREFIX = (
    "Assign the appropriate ICD-10-CM diagnosis code for the primary condition\n"
    "in the following clinical note.\n\n"
)
QA_PREFIX = (
    "You are a clinical assistant answering questions about a patient's electronic health record."
    " Use only the record below. Put the final answer in <answer></answer> tags: yes or no for a"
    " yes/no question, the letter for a multiple-choice question, and a number without units for a"
    " numeric question.\n\n"
)
YES_NO_STARTS = ("Has ", "As ", "Is ", "Was ", "Did ", "Does ", "Do ", "Are ", "Were ")


def answer_format(question: str) -> str:
    """The answer-format line ehr-qa puts after each question (the router data drops it)."""
    if re.search(r"^A\. ", question, re.M):
        return "Answer with the letter of one option."
    if question.startswith(YES_NO_STARTS):
        return "Answer with yes or no."
    return "Answer with a number."


def drug_tools() -> list[dict]:
    """The three drug-lookup tools, in the OpenAI `tools` format the adapter was trained with."""
    schemas = json.loads(data_path("drug-lookup", "tool_schemas.json").read_text())
    return [{"type": "function", "function": s} for s in schemas.values()]


def build_messages(route: str, request: str, attachment: str) -> list[dict]:
    """The chat messages for one specialist, in the format its adapter was trained on."""
    if route == "write_note":  # the request wording doesn't matter, the instruction is fixed
        content = NOTE_PREFIX + attachment
    elif route == "assign_code":
        content = CODE_PREFIX + attachment
    elif route == "answer_qa":
        content = f"{QA_PREFIX}{attachment}\n\nQuestion: {request}\n{answer_format(request)}"
    elif route == "drug_lookup":  # trained on the bare question, with tools in the template
        content = request
    else:
        raise ValueError(f"no specialist for route {route!r}")
    return [{"role": "user", "content": content}]


def request_options(route: str) -> dict:
    """Extra arguments for client.chat.completions.create, as the experiments sent them.

    Notes and codes were trained with thinking off and evaluated with these settings (ch4); QA was
    trained on reasoning traces and drug lookup on tool calls, so both keep the default template.
    """
    no_think = {"chat_template_kwargs": {"enable_thinking": False}}
    return {
        "write_note": {"max_tokens": 1280, "temperature": 0.7, "top_p": 0.8,
                       "extra_body": {**no_think, "top_k": 20}},
        "assign_code": {"max_tokens": 24, "temperature": 0.0, "extra_body": no_think},
        "answer_qa": {"max_tokens": 2048, "temperature": 0.0},
        # tool_choice "none": the tools go into the prompt and the tool call comes back as text,
        # so the server needs no tool-call parser flags
        "drug_lookup": {"max_tokens": 512, "temperature": 0.0, "tools": drug_tools(),
                        "tool_choice": "none"},
    }[route]  # fmt: skip


# --- GPU memory math (13.2.1) --------------------------------------------------------------------
def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, bytes_per_value: int = 2) -> int:
    """One Key and one Value vector per layer and KV head: 2 x layers x kv_heads x head_dim x bytes."""
    return 2 * layers * kv_heads * head_dim * bytes_per_value


def kv_bytes_per_token_from_config(config, bytes_per_value: int = 2) -> int:
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    return kv_bytes_per_token(config.num_hidden_layers, kv_heads, head_dim, bytes_per_value)


def count_parameters(config) -> int:
    """Parameter count of a Hugging Face config, without allocating any weights (meta device)."""
    import torch
    from transformers import AutoModelForCausalLM

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    return sum(p.numel() for p in model.parameters())  # tied embeddings are counted once


def human_bytes(n: float) -> str:
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if n < 1024 or unit == "TiB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1024


# --- adapters and servers -------------------------------------------------------------------------
def check_adapters(directory: Path | str, aliases=tuple(ADAPTERS.values()), max_rank: int = 16):
    """Fail early if an adapter is missing, was trained on another base, or has a too large rank."""
    directory = Path(directory)
    for alias in aliases:
        cfg_path = directory / alias / "adapter_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"{cfg_path} is missing; train and save {alias} first")
        cfg = json.loads(cfg_path.read_text())
        base = cfg.get("base_model_name_or_path", "")
        if not base.endswith("Qwen3-1.7B"):
            raise ValueError(f"{alias} was trained on {base!r}, not {BASE_MODEL}")
        if cfg["r"] > max_rank:
            raise ValueError(f"{alias} has rank {cfg['r']} > --max-lora-rank {max_rank}")
        print(f"{alias}: r={cfg['r']}, base={base}")


def start_server(command: str, ready_url: str, log_path: str, names=(), timeout: float = 900):
    """Start a server command in the background and wait until ready_url answers (and, for an
    OpenAI-compatible /v1/models URL, until every name in `names` is registered)."""
    log = open(log_path, "w")
    proc = subprocess.Popen(["bash", "-c", command], stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)  # fmt: skip
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(ready_url, timeout=2) as r:
                body = r.read().decode()
            served = {m["id"] for m in json.loads(body).get("data", [])} if names else set()
            if set(names) <= served:
                print(f"ready after {timeout - (deadline - time.monotonic()):.0f} s: {ready_url}")
                return proc
        except (OSError, ValueError):
            pass
        time.sleep(3)
    tail = "\n".join(Path(log_path).read_text(errors="replace").splitlines()[-30:])
    stop_server(proc)
    raise RuntimeError(f"server did not become ready; last log lines:\n{tail}")


def stop_server(proc) -> None:
    """Stop a server from start_server and every process it started (it runs in its own group)."""
    import os
    import signal

    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)


# --- router (chapter 5's decision model, five routes) ---------------------------------------------
ROUTER_BASE = "unsloth/Qwen3-0.6B"
ROUTER_REVISION = "db4e90b8359f816f09bf5c944797ce116f26da3c"
LORA_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
QUESTIONS = {"route": {
    "type": "choice",
    "instructions": "Which single workflow does the user request? Decide from the request, "
                    "using the attachment as context.",
    "criteria": {
        "write_note": "Draft or restructure a clinical note from a visit dialogue.",
        "assign_code": "Return the ICD-10-CM code for the documented diagnosis.",
        "answer_qa": "Answer a question about the attached patient record.",
        "drug_lookup": "Look up drug information: uses, dosing, warnings, interactions.",
        "clarify": "The request is unclear, asks for more than one workflow, or is outside "
                   "these workflows.",
    },
}}  # fmt: skip
SPLITS = ["train", "calibration", "policy", "test"]


def router_state(request: str, attachment: str, payload_chars: int = 1500) -> str:
    """What the router reads, exactly as in data/router/*.jsonl."""
    return f"User request: {request}\n\nAttached:\n{attachment[:payload_chars] or '(nothing)'}"


def route_label(label: str, confidence: float, threshold: float) -> str:
    return label if label in ADAPTERS and confidence >= threshold else "clarify"


def summarize_routes(examples: list[tuple[str, str, float]], threshold: float) -> dict:
    """examples: (gold, predicted label, confidence). Coverage, routed precision, misroutes."""
    outcomes = [(gold, route_label(lab, conf, threshold)) for gold, lab, conf in examples]
    sent = [(g, p) for g, p in outcomes if p in ADAPTERS]
    errors = sum(g != p for g, p in sent)
    recall = {r: sum(g == p == r for g, p in outcomes) / max(1, sum(g == r for g, _ in outcomes))
              for r in [*ADAPTERS, "clarify"]}  # fmt: skip
    return {
        "examples": len(examples),
        "auto_routed": len(sent),
        "coverage": len(sent) / len(examples),
        "routed_precision": 1 - errors / len(sent) if sent else None,
        "misroutes": errors,
        "recall": recall,
        "confusion": {f"{g} -> {p}": c for (g, p), c in sorted(Counter(outcomes).items())},
    }


def choose_threshold(examples, target: float = 0.95) -> float:
    """The lowest confidence at which auto-routed requests reach the target precision."""
    for t in sorted({0.0, *(c for _, _, c in examples)}):
        p = summarize_routes(examples, t)["routed_precision"]
        if p is not None and p >= target:
            return t
    return 1.01  # never reached: route nothing automatically


def train_router(out: Path, steps: int = 400, max_len: int = 768, seed: int = 3407,
                 target_precision: float = 0.95) -> dict:  # fmt: skip
    """experiments/ch13-serving/train_router.py: LoRA r=8 + CLEF head, calibrated, thresholded."""
    import os

    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
    from unsloth import DecisionTrainer, FastDecisionModel  # noqa: I001  (Unsloth first)
    import torch
    from transformers import TrainingArguments, set_seed

    set_seed(seed)
    rows = {s: load_jsonl(f"router/{s}.jsonl") for s in SPLITS}
    stats = json.loads(data_path("router", "stats.json").read_text())
    bf16 = torch.cuda.is_bf16_supported()
    model, processor = FastDecisionModel.from_pretrained(
        model_name=ROUTER_BASE, revision=ROUTER_REVISION, max_seq_length=max_len,
        dtype=torch.bfloat16 if bf16 else torch.float16, load_in_4bit=False, random_state=seed,
    )  # fmt: skip
    model = FastDecisionModel.get_peft_model(
        model, r=8, lora_alpha=16, lora_dropout=0, target_modules=LORA_MODULES, random_state=seed
    )
    packed = {}
    for split in ("train", "calibration"):
        decision_rows = [
            {"state": r["state"], "questions": QUESTIONS, "gold": {"route": {"label": r["label"]}}}
            for r in rows[split]
        ]
        items, audit = FastDecisionModel.build_dataset(decision_rows, processor, model)
        if len(items) != len(rows[split]) or audit["skipped"] or audit["truncated"]:
            raise ValueError(f"router dataset audit for {split}: {audit}")
        packed[split] = items
    trainer = DecisionTrainer(
        model=model, processing_class=processor, train_dataset=packed["train"],
        args=TrainingArguments(
            output_dir=str(Path(out).parent / "router-train"), per_device_train_batch_size=8,
            gradient_accumulation_steps=2, max_steps=steps, learning_rate=2e-4,
            warmup_steps=steps // 20, bf16=bf16, fp16=not bf16, save_strategy="no",
            logging_steps=20, report_to="none", seed=seed,
        ),
    )  # fmt: skip
    trainer.train()
    FastDecisionModel.for_inference(model)
    FastDecisionModel.calibrate(model, processor, packed["calibration"], batch_size=8)

    def predict(split):
        out = []
        for r in rows[split]:
            ans = FastDecisionModel.predict(model, processor, r["state"], QUESTIONS)["route"]
            out.append((r["label"], ans["answer"], float(ans["probabilities"][ans["answer"]])))
        return out

    threshold = choose_threshold(predict("policy"), target_precision)
    model.save_pretrained(out)
    policy = {"questions": QUESTIONS, "threshold": threshold, "adapter_aliases": ADAPTERS,
              "payload_chars": stats["payload_chars"], "max_len": max_len,
              "test_metrics": summarize_routes(predict("test"), threshold)}  # fmt: skip
    (Path(out) / "router_policy.json").write_text(json.dumps(policy, indent=2))
    return policy


def serve_router(directory: Path, port: int = 8100) -> None:
    """Load the trained router and answer POST /route {"request", "attachment"} on a port."""
    import os
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
    from unsloth import FastDecisionModel

    policy = json.loads((Path(directory) / "router_policy.json").read_text())
    model, processor = FastDecisionModel.from_pretrained(
        model_name=str(directory), max_seq_length=policy["max_len"], load_in_4bit=False
    )
    FastDecisionModel.for_inference(model)

    def route(request: str, attachment: str) -> dict:
        t0 = time.perf_counter()
        state = router_state(request, attachment, policy["payload_chars"])
        ans = FastDecisionModel.predict(model, processor, state, policy["questions"])["route"]
        probs = {k: float(v) for k, v in ans["probabilities"].items()}
        label = ans["answer"]
        return {"predicted": label, "confidence": probs[label], "probabilities": probs,
                "route": route_label(label, probs[label], policy["threshold"]),
                "router_ms": (time.perf_counter() - t0) * 1000}  # fmt: skip

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802  (readiness check)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps(route(body["request"], body["attachment"])).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    route("warm up", "")
    print(f"router listening on :{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


class RouterClient:
    """router.route(request, attachment) in the notebook, answered by the router process."""

    def __init__(self, url: str = "http://127.0.0.1:8100/route"):
        self.url = url

    def route(self, request: str, attachment: str) -> dict:
        body = json.dumps({"request": request, "attachment": attachment}).encode()
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())


# --- load test (13.4.3) ---------------------------------------------------------------------------
def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[round(q) - 1]


def summarize_load(records: list[dict], seconds: float) -> dict:
    """records: {"ttft", "e2e", "out_tokens"} per request (seconds). ITL = gap between tokens."""
    ok = [r for r in records if r["ttft"] is not None and r["out_tokens"] > 1]
    itl = [(r["e2e"] - r["ttft"]) / (r["out_tokens"] - 1) for r in ok]
    return {
        "requests": len(records),
        "ttft_p50_ms": percentile([r["ttft"] * 1e3 for r in ok], 50),
        "ttft_p95_ms": percentile([r["ttft"] * 1e3 for r in ok], 95),
        "itl_p50_ms": percentile([x * 1e3 for x in itl], 50),
        "output_tokens_per_s": sum(r["out_tokens"] for r in records) / seconds,
    }


def load_test(base_url: str, jobs: list[tuple[str, list[dict], dict]], users: int,
              requests_per_user: int = 4) -> dict:  # fmt: skip
    """`users` simulated users, each sending its next request when the previous one finished.
    jobs: (adapter name, messages, request options) cycled through by every user. Streams every
    request so TTFT is the time to the first content chunk. Runs its own event loop in a thread,
    so it also works inside Jupyter, whose loop is already running."""
    from concurrent.futures import ThreadPoolExecutor

    import asyncio

    with ThreadPoolExecutor(1) as pool:
        coro = _load_test(base_url, jobs, users, requests_per_user)
        return pool.submit(asyncio.run, coro).result()


async def _load_test(base_url, jobs, users, requests_per_user) -> dict:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=base_url, api_key="unused")
    records = []

    async def one(model, messages, options):
        t0 = time.perf_counter()
        rec = {"ttft": None, "out_tokens": 0}
        stream = await client.chat.completions.create(
            model=model, messages=messages, stream=True,
            stream_options={"include_usage": True}, **options,
        )  # fmt: skip
        async for chunk in stream:
            if chunk.usage:
                rec["out_tokens"] = chunk.usage.completion_tokens
            if (
                chunk.choices
                and rec["ttft"] is None
                and (chunk.choices[0].delta.content or chunk.choices[0].delta.tool_calls)
            ):
                rec["ttft"] = time.perf_counter() - t0
        rec["e2e"] = time.perf_counter() - t0
        records.append(rec)

    async def user(u):
        for i in range(requests_per_user):
            await one(*jobs[(u * requests_per_user + i) % len(jobs)])

    import asyncio

    t0 = time.perf_counter()
    await asyncio.gather(*(user(u) for u in range(users)))
    return {"users": users, **summarize_load(records, time.perf_counter() - t0)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-router")
    t.add_argument("--out", type=Path, default=Path("artifacts/router"))
    t.add_argument("--steps", type=int, default=400)
    s = sub.add_parser("serve-router")
    s.add_argument("--router-dir", type=Path, default=Path("artifacts/router"))
    s.add_argument("--port", type=int, default=8100)
    args = ap.parse_args()
    if args.cmd == "train-router":
        print(json.dumps(train_router(args.out, args.steps)["test_metrics"], indent=2))
    else:
        serve_router(args.router_dir, args.port)


if __name__ == "__main__":
    main()
