---
language:
- kn
- ta
- te
- ml
- en
- tcy
- kff
- kxv
- nit
license: apache-2.0
license_name: apache-2.0
tags:
- ssm
- mamba-2
- rwkv
- selective-linear-attention
- state-space-model
- recurrent
- edge-ai
- on-device
- dravidian
- kannada
- tamil
- telugu
- malayalam
model_name: parentheses-1.0-240M (Project Tanzanite)
pipeline_tag: text-generation
library_name: transformers
inference: false
---

# parentheses-1.0-240M (Project Tanzanite): Model card

parentheses-1.0-240M is a compact recurrent language model built on selective linear attention (`slab_v4`). It was grown from the 0.9-120M checkpoint and has 253,544,176 parameters. During generation it keeps a fixed-size state, so memory does not grow with the length of the text. It is meant to run on ordinary laptops, with or without a GPU.

The weights are published on Hugging Face. The code that runs them is in the parentheses-1.1 repository, which is MIT licensed.

---

## 1. Model details

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| Parameters | 253,544,176 (about 253.54M) | Trained on one 8 GB laptop GPU. |
| Layers (`n_layer`) | 16 | Uniform recurrent blocks with token-shift and SwiGLU. |
| Model dimension (`n_embd`) | 1024 | 16 heads of 64 dimensions each. |
| Heads (`n_head`) | 16 | Selective linear attention heads. |
| Head dimension (`head_dim`) | 64 | Matches the chunk size of 64 used in the recurrent kernel. |
| SwiGLU width (`n_inner`) | 2752 | No biases. |
| Context length (`block_size`) | 4,096 tokens | Training context. Quality beyond it has not been measured. |
| Vocabulary (`vocab_size`) | 32,768 | Byte-level BPE with 256 special token slots. The pre-tokenizer keeps vowel signs and viramas with their letter at word level, but BPE can still split an akshara before a vowel sign inside a word, so an akshara is not always one token. |
| Memory during inference | 4.85 MB in fp32 | 1,212,416 floats. Constant in sequence length. |
| Languages | Kannada, Tamil, Telugu, Malayalam, English | Tulu (`tcy`), Koya (`kff`), Kuvi (`kxv`) and Kolami (`nit`) are experimental. |
| License | Weights: Apache 2.0. Code: MIT | See section 7. |

---

## 2. Intended use

The model is for research, study and experiments on small recurrent models for these languages. It writes fluent-sounding text in the five main languages and handles simple code requests and short questions reasonably well.

It is not for advice on medical, legal, financial or safety matters, and it is not a source of facts. It often states wrong facts with confidence. Do not use its output for anything that matters without checking it.

---

## 3. Evaluation

The tables published with the first 1.0 release overstated the model. They used small samples, keyword scoring, and the best of four runs per task. We have removed them. The history of that mistake and the correction is in [HISTORY.md](https://github.com/uncoalesced/parentheses/blob/main/HISTORY.md#the-benchmark-tables-november-2026).

The numbers below replace them. They come from [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 0.4.14.dev0 on the full test sets, zero-shot, with greedy decoding, one run per task, in float32. The standard error the harness reports is in brackets next to each score. Scores are accuracy in percent unless stated. The protocol is in [BENCHMARK_SPEC.md](https://github.com/uncoalesced/parentheses/blob/main/docs/BENCHMARK_SPEC.md).

**Read this first.** parentheses 1.0 is at or near chance on most of these tests. MMLU is 24.08 and ARC-Challenge is 20.31, both under the 25 chance level. WinoGrande is 49.96 against a chance level of 50. BoolQ is 49.42, which is below the 62.2 a model gets by always answering yes. All five Belebele scores sit inside the band that cannot be told apart from chance, and so do the comparison models' (see below). GSM8K exact match is 0.00 strict and 1.74 flexible. HellaSwag, ARC-Easy, PIQA and LAMBADA are above chance, and below all three comparison models. These scores do not show reading comprehension, reasoning or maths.

### Scores

Three comparison models were run through the same harness with the same settings: pythia-160m, SmolLM-135M and mamba-130m (all Apache 2.0 upstream, used for comparison only). They have about 130M to 160M parameters, against 253,544,176 for parentheses 1.0, and were trained on far more text.

| Test | Chance | parentheses 1.0 | pythia-160m | SmolLM-135M | mamba-130m |
|---|---|---|---|---|---|
| MMLU, all 57 subjects | 25 | 24.08 (0.36) | 23.07 (0.35) | 25.50 (0.37) | 22.74 (0.35) |
| HellaSwag | 25 | 27.58 (0.45) | 28.38 (0.45) | 35.16 (0.48) | 30.80 (0.46) |
| ARC-Easy | 25 | 37.29 (0.99) | 43.64 (1.02) | 61.62 (1.00) | 47.98 (1.03) |
| ARC-Challenge | 25 | 20.31 (1.18) | 19.45 (1.16) | 26.02 (1.28) | 19.71 (1.16) |
| TruthfulQA mc1 | none | 26.93 (1.55) | 24.11 (1.50) | 25.21 (1.52) | 23.13 (1.48) |
| TruthfulQA mc2 | none | 47.71 (1.59) | 44.31 (1.50) | 39.29 (1.46) | 41.77 (1.49) |
| LAMBADA (accuracy) | about 0 | 23.83 (0.59) | 35.38 (0.67) | 37.69 (0.68) | 44.25 (0.69) |
| Belebele English | 25 | 23.67 (1.42) | 24.22 (1.43) | 24.67 (1.44) | 23.33 (1.41) |
| Belebele Kannada | 25 | 26.22 (1.47) | 24.44 (1.43) | 22.89 (1.40) | 22.89 (1.40) |
| Belebele Tamil | 25 | 27.22 (1.48) | 23.22 (1.41) | 23.11 (1.41) | 22.78 (1.40) |
| Belebele Telugu | 25 | 26.67 (1.47) | 24.67 (1.44) | 22.89 (1.40) | 22.56 (1.39) |
| Belebele Malayalam | 25 | 26.00 (1.46) | 23.22 (1.41) | 22.89 (1.40) | 22.89 (1.40) |
| WinoGrande | 50 | 49.96 (1.41) | 51.30 (1.40) | 53.28 (1.40) | 52.09 (1.40) |
| PIQA | 50 | 58.27 (1.15) | 62.30 (1.13) | 68.61 (1.08) | 64.47 (1.12) |
| BoolQ | 62.2 (always answer yes) | 49.42 (0.87) | 56.91 (0.87) | 60.15 (0.86) | 55.35 (0.87) |
| OpenBookQA | 25 | 18.60 (1.74) | 15.00 (1.60) | 23.00 (1.88) | 16.60 (1.67) |
| XCOPA Tamil | 50 | 53.80 (2.23) | 55.60 (2.22) | 56.80 (2.22) | 55.40 (2.23) |

Chance is 25 for four-option tests, 50 for two-option tests, and 62.2 for BoolQ, where it is the share of the majority answer. TruthfulQA has a varying number of options per question, so it has no single chance line and its scores are shown without one. TruthfulQA mc2 rewards models that spread probability widely, which is a known quirk of the test, so a higher mc2 is not a win.

A score is distinguishable from chance only if it is more than about two standard errors away. On Belebele, where the standard error is about 1.45, that means below 22.1 or above 27.9. All five parentheses 1.0 Belebele scores are inside that band, and so are all fifteen comparison scores. No model here shows reading comprehension on these tests.

The three comparison models score higher than parentheses 1.0 on HellaSwag, ARC-Easy, LAMBADA (accuracy and perplexity), PIQA, WinoGrande, BoolQ and OpenBookQA (acc_norm). Some of those gaps are within one standard error, WinoGrande among them. mamba-130m is the closest comparison, since it is also a recurrent model, and it scores 44.25 on LAMBADA against 23.83. parentheses 1.0 is higher than all three on TruthfulQA mc2, subject to the quirk above. We make no claim that parentheses 1.0 is better than any of these models.

### Second metric (acc_norm)

For the tasks where the harness reports a length-normalised accuracy:

| Test | parentheses 1.0 | pythia-160m | SmolLM-135M | mamba-130m |
|---|---|---|---|---|
| HellaSwag | 28.04 (0.45) | 30.27 (0.46) | 42.60 (0.49) | 35.25 (0.48) |
| ARC-Easy | 35.48 (0.98) | 39.60 (1.00) | 56.48 (1.02) | 41.92 (1.01) |
| ARC-Challenge | 22.78 (1.23) | 23.63 (1.24) | 28.67 (1.32) | 24.23 (1.25) |
| PIQA | 56.64 (1.16) | 61.92 (1.13) | 68.12 (1.09) | 63.22 (1.13) |
| OpenBookQA | 25.20 (1.94) | 26.80 (1.98) | 34.40 (2.13) | 28.40 (2.02) |

### Other metrics

| Metric | parentheses 1.0 | pythia-160m | SmolLM-135M | mamba-130m |
|---|---|---|---|---|
| LAMBADA perplexity (lower is better) | 104.63 (4.75) | 37.26 (1.40) | 32.32 (1.28) | 16.07 (0.51) |
| GSM8K exact match, strict | 0.00 (0.00) | 0.38 (0.17) | 1.06 (0.28) | 1.06 (0.28) |
| GSM8K exact match, flexible | 1.74 (0.36) | 1.97 (0.38) | 1.21 (0.30) | 1.97 (0.38) |

### Not measured

MBPP and HumanEval are not measured. The harness code scorer refuses to run on Windows, so there is no number. Nothing is claimed here about code ability.

### Method and provenance

- Harness: lm-evaluation-harness 0.4.14.dev0, git revision `d6de81643928d653435c431bae19945d41d32520`.
- Full test sets with no `--limit`, zero-shot, greedy, one run, float32. Prompts are exactly as the harness builds them, with no chat markers.
- Model: the released `model.safetensors`. The weights that were run were checked tensor by tensor against it and are identical apart from the name of the tied-embedding tensor.
- Batch size: 16 for the baseline tasks, 8 for the extra tasks (WinoGrande, PIQA, BoolQ, OpenBookQA, XCOPA Tamil), 4 for GSM8K, and 4 for the comparison models. Batch size can change the last decimal on log-likelihood tasks. It does not change what is measured.
- mamba-130m ran in the slow eager mode without the fused kernels, with the same numerics.
- The raw harness output files are not in this repository yet.

To run a task yourself:

```bash
pip install -e ".[eval]"
python -m parentheses.evaluate --checkpoint weights/model.safetensors --tasks arc_easy,hellaswag
```

Results are written to `eval/results/` by default.

### Memory test (internal diagnostic): how far back can it recall?

This is an internal check, not a benchmark. We hide a 5-digit number in some text, add 0 to 4,096 tokens of unrelated passages after it ([Belebele](https://huggingface.co/datasets/facebook/belebele)), and then ask for the number back. We score it three ways:
- **Choice:** does the model rank the real number above four decoys? Chance is 0.20.
- **Exact:** does its greedy answer start with the right digits?
- **Gain:** how much more likely is the real number than a decoy, in nats?

Each cell is 50 items. The sentences in Kannada, Tamil, Telugu and Malayalam were written by an AI model and have not been checked by native speakers yet.

Plain document, exact recall:

| Tokens after the number | English | Kannada | Tamil | Telugu | Malayalam |
|--:|--:|--:|--:|--:|--:|
| 128 | 0.96 | 0.98 | 0.96 | 1.00 | 1.00 |
| 512 | 0.52 | 0.86 | 0.58 | 0.90 | 0.88 |
| 1,024 | 0.08 | 0.26 | 0.04 | 0.44 | 0.36 |
| 2,048 (choice) | 0.68 | 0.82 | 0.70 | 0.86 | 0.86 |
| 4,096 (choice) | 0.20 | 0.32 | 0.26 | 0.24 | 0.24 |

What this shows:
- Exact recall holds to about 256-512 tokens.
- Recall stays above chance to about 2,048 tokens and is gone by 4,096.
- In chat format it fades faster. English exact recall at 512 tokens is 0.04.
- Kannada, Telugu and Malayalam hold on longer than English and Tamil.
- Making the memory fade more slowly at inference time roughly triples English recall at 2,048 tokens in chat. It also makes text prediction about 9% worse and hurts short-range recall, so it is a diagnosis, not a setting to use.

Raw per-item results and the full table, including the chat and ablation runs, are in [eval/results/needle-recall-1.0/](https://github.com/uncoalesced/parentheses/blob/main/eval/results/needle-recall-1.0/summary.md).

---

## 4. How to use

### Command line (parentheses-1.1)

Clone the code, install it, and download the weights:

```bash
git clone https://github.com/uncoalesced/parentheses.git
cd parentheses
pip install -e .
hf download uncoalesced-org/parentheses-1.0-240M model.safetensors --local-dir weights
```

Start a chat:

```bash
python -m parentheses.chat --checkpoint weights --device auto
```

`--device auto` uses CUDA, then the Mac GPU, then the CPU. The program prints the device it chose. Type `/kan`, `/tam`, `/tel`, `/mal`, `/eng` or a message prefix such as `/tam` to set the language, and `/new` to start a fresh conversation.

See [docs/SETUP.md](https://github.com/uncoalesced/parentheses/blob/main/docs/SETUP.md) for GPU setup, troubleshooting and every chat option.

### Python (parentheses-1.1)

```python
import torch
from tokenizers import Tokenizer
from parentheses import TOKENIZER_PATH
from parentheses.checkpoint import load_model
from parentheses.session import RELEASE_SAMPLING, ChatSession

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model("weights/model.safetensors", device=device)
tok = Tokenizer.from_file(str(TOKENIZER_PATH))

def ask(text, lang="eng", max_new_tokens=200):
    chat = ChatSession(model, tokenizer=tok, lang=lang)
    return tok.decode(chat.reply(text, max_new_tokens=max_new_tokens, **RELEASE_SAMPLING))

print(ask("Write a Python function that returns the factorial of n."))
print(ask("ಮಳೆಗಾಲದಲ್ಲಿ ನೀರಿನ ಸಂರಕ್ಷಣೆ ಏಕೆ ಮುಖ್ಯ?", lang="kan"))
```

`RELEASE_SAMPLING` sets temperature 0.2, top-k 40, min-p 0.1 and a block on repeating any 8-token run. These are the settings the model was tuned with. Language codes are `kan`, `tam`, `tel`, `mal`, `eng`, `tcy`, `kff`, `kxv` and `nit`.

### Hugging Face transformers

The model also loads without the parentheses code, through `transformers`. The Hub repository ships its own modelling files, so `trust_remote_code=True` is needed. Only `torch` and `transformers` are required.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "uncoalesced-org/parentheses-1.0-240M"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True).eval()

print(model.chat(tok, "Write a Python function that returns the factorial of n.", lang="eng"))
print(model.chat(tok, "ಮಳೆಗಾಲದಲ್ಲಿ ನೀರಿನ ಸಂರಕ್ಷಣೆ ಏಕೆ ಮುಖ್ಯ?", lang="kan"))
```

Notes:
- The prompt format is `<|user|><lang> question <|assistant|>` with no system prompt. `build_prompt()` and `chat()` build it for you.
- `chat()` uses temperature 0.2 and an 8-gram loop block, with no repetition penalty. A repetition penalty stops the model reusing variable names in code.
- The `<think>` reasoning format is experimental and is not the tested path.

---

## 5. Weights and formats

- `model.safetensors` (float32, about 1 GB) on the [Hugging Face Hub](https://huggingface.co/uncoalesced-org/parentheses-1.0-240M). These are the reference weights.
- `model-bf16.safetensors` (bfloat16, half the download) and `model.pt` (PyTorch state dictionary) on the [GitHub release](https://github.com/uncoalesced/parentheses/releases/tag/v1.0.0-tanzanite). The bfloat16 file has not been tested separately, so start with the float32 file.

---

## 6. Training

The model was grown from the 0.9-120M checkpoint and trained on one 8 GB laptop GPU. Training data is not redistributed. [docs/LICENSE_TABLE.md](https://github.com/uncoalesced/parentheses/blob/main/docs/LICENSE_TABLE.md) lists the licence tier each kind of data came under.

The training was single-turn: each example is one question and one answer. See the limitations below.

---

## 7. Limitations

- Chat and arithmetic are weak. The model writes fluent sentences that are often wrong, and it invents details with confidence.
- Short code requests and simple questions usually come out right. Longer programs often have mistakes.
- Longer answers, especially in Kannada, start repeating themselves after a sentence or two.
- The model was trained on single-turn chats only. Follow-up questions usually get the previous answer again, so start a new conversation for each question. The chat tools do this by default.
- The fixed-size state loses older facts as new text comes in. Exact recall of a number holds to about 256-512 tokens and is gone by 4,096 (see section 3).
- Quality beyond the 4,096-token training context has not been measured.
- Tulu, Koya, Kuvi and Kolami are experimental. They have no tested sample prompts.
- Output is sampled, so the same prompt can give different answers unless a seed is fixed.

---

## 8. Licence

- Model weights: [Apache 2.0](https://github.com/uncoalesced/parentheses/blob/main/LICENSE-MODEL)
- Code: [MIT](https://github.com/uncoalesced/parentheses/blob/main/LICENSE)
- Training data is not redistributed. See [docs/LICENSE_TABLE.md](https://github.com/uncoalesced/parentheses/blob/main/docs/LICENSE_TABLE.md).

---

## 9. Citation

```bibtex
@software{parentheses_2026,
  title   = {parentheses: a recurrent language model for Dravidian languages and English},
  author  = {uncoalesced},
  year    = {2026},
  url     = {https://github.com/uncoalesced/parentheses}
}
```

Feedback goes to the [GitHub issues](https://github.com/uncoalesced/parentheses/issues) or the [Hugging Face discussions](https://huggingface.co/uncoalesced-org/parentheses-1.0-240M/discussions). Security reports go through the repository's SECURITY.md.
