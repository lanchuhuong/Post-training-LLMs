# Post-Training LLMs in Action: code companion

Notebooks for the book _Post-Training LLMs in Action_ (Manning). Each chapter
with code has its own notebook. The notebooks hold every code listing from the
chapter, in the chapter's section order, plus the details a listing leaves out
(data preparation, evaluation helpers, full configs) so you can run them end to
end.

| Notebook                                  | Chapter                             | GPU                                        |
| ----------------------------------------- | ----------------------------------- | ------------------------------------------ |
| `notebooks/ch02_building_a_dataset.ipynb` | 2. Building a post-training dataset | none                                       |
| `notebooks/ch03_full_finetuning.ipynb`    | 3. Supervised full fine-tuning      | A100 40 GB for the full runs               |
| `notebooks/ch04_peft.ipynb`               | 4. Parameter-efficient fine-tuning  | T4 (free tier) for QLoRA, L4/A100 for LoRA |
| `notebooks/ch05_decision_models.ipynb`    | 5. Fine-tuning decision models      | A100 for Qwen3.5-4B                        |

Cells that will not fit on the free Colab tier (a 15 GB T4) say so in a warning
above them.

## Running on Google Colab

Open a notebook in Colab and run the first code cell. It clones this repository
into `/content/companion` for the datasets and installs `post-training-llm-book`
from PyPI alongside the chapter's pinned dependencies.

## Running locally

Clone this repository and install the dependencies with
[uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # CPU/MPS: data, plots, tokenizers, small models
uv sync --extra gpu     # Linux + CUDA: adds Unsloth and bitsandbytes
uv sync --extra serving # Linux + CUDA: adds vLLM (chapter 13); conflicts with --extra gpu
uv run jupyter lab      # or open the notebooks in your editor with the .venv kernel
```

The first cell of every notebook does nothing outside Colab.

## Using the helpers in your own code

The helpers the notebooks import are also on PyPI.

```bash
python -m pip install post-training-llm-book
```

Import chapter helpers from `ptl`. For example, plot three sets of token lengths
from chapter 2.

```python
from ptl.ch02 import plot_token_lengths

fig = plot_token_lengths(inputs=[200, 400], answers=[5, 6], traces=[70, 120])
fig.savefig("token-lengths.png")
```

The datasets are not part of the package. To use helpers that load them, run
Python from a checkout of this repository, or set `PTL_DATA_DIR` to the
checkout's `data/` directory before starting Python.

## Repository layout

```
data/        every dataset the book uses (see data/README.md for sources and licenses)
notebooks/   one notebook per chapter
src/ptl/     helpers the notebooks import: data paths, plot style, GPU checks,
             and per-chapter code (ptl/ch03.py, ...)
```

## If something breaks

The notebooks pin their library versions, and a weekly check catches library
updates that break the code. If a cell fails for you anyway, please open an
issue with the notebook name, the cell, and the error message.
