# Jordanian PC Builder (JPCB)

**DS493 | Special Topics in Data Science**

An end-to-end project building a domain-specific AI assistant for the Jordanian PC hardware market across multiple phases: Continued Pretraining (CPT) & SFT on GPT-2 (Phase 2), followed by LoRA, QLoRA, Unsloth fine-tuning, and local GGUF/Ollama deployment using **SmolLM2-1.7B-Instruct** (Phase 3).

---

## Phase 3 — LoRA, QLoRA, Unsloth & Local Deployment

**Base Model:** `HuggingFaceTB/SmolLM2-1.7B-Instruct` (\~1.71B parameters, native ChatML template)\
**Dataset:** 500 Q&A pairs from Phase 2 (450 train / 50 validation), formatted with system/user/assistant roles and `-100` label masking on non-assistant tokens (avg length: 93 tokens, max: 194 tokens).\
**Adapter Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules="all-linear"`, `task_type="CAUSAL_LM"` (\~18.09M trainable parameters, \~1.05% of total).

### Training Cost & Loss Comparison (Single T4 GPU)

| Metric | LoRA (FP16) | QLoRA (4-bit NF4) | Unsloth QLoRA |
| --- | ---: | ---: | ---: |
| Trainable parameters (M) | 18.09 | 18.09 | 18.09 |
| Estimated peak memory (GiB) | 7.39 | 5.24 | — |
| Measured peak GPU memory (GiB) | 4.75 | 2.60 | 5.08 |
| Training time (s) | 176.7 | 214.7 | 141.8 |
| Adapter size (MB) | 75.9 | 75.9 | 75.9 |
| Best validation loss | 0.7618 | 0.7905 | 0.7916 |

* **QLoRA vs. LoRA:** Reduced peak GPU memory by **45.3%**, but increased training time by **21.5%** due to dequantization overhead.
* **Unsloth vs. QLoRA:** Reduced training time by **34.0%**, while peak GPU memory increased by **95.4%** in our setup.

### Local Deployment (Ollama + GGUF)

The LoRA adapter was merged into the FP16 base model via PEFT, converted to FP16 GGUF using `llama.cpp`, and quantized to `Q4_K_M` (reducing size from **3.19 GiB → 0.98 GiB**, a 69.3% reduction).

| Processor | RAM | GPU | VRAM | Quantization | Context | GGUF Size | Speed |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| Intel Core i7-11370H | 16 GB | RTX 3060 | 6 GB | `Q4_K_M` | 4096 | 0.98 GiB | 78.12 tok/sec |

* **Hugging Face (private repo):** https://huggingface.co/ds493-pc-builder/jpcb-lora-q4-k-m
* **Ollama model name:** `jpcb-local` (`temperature=0`, `max_new_tokens=75`, ChatML template)

### Evaluation Scoreboard (30 Test Questions)

All models were evaluated on the same 30 test questions from Phase 2 with greedy decoding (`max_new_tokens=75`). Answers were graded independently by two team members (`1`, `0.5`, or `0`).

| Model | Accuracy | Refusal Accuracy | Peak GPU (GiB) | Training Time (s) |
| --- | ---: | ---: | ---: | ---: |
| GPT-2 Base (Phase 2) | 1.67% | 0% | — | — |
| GPT-2 + CPT (Phase 2) | 1.67% | 0% | Not recorded | 1418.3 |
| GPT-2 + SFT (Phase 2) | 0% | 0% | Not recorded | 529.1 |
| **SmolLM2 Zero-shot** | **15.00%** | **85.71%** | — | — |
| SmolLM2 Three-shot | 13.33% | 33.33% | — | — |
| LoRA | 3.33% | 4.76% | 4.75 | 176.7 |
| QLoRA | 6.67% | 9.52% | 2.60 | 214.7 |
| Unsloth QLoRA | 6.67% | 9.52% | 5.08 | 141.8 |
| Local `Q4_K_M` (Ollama) | 6.67% | 14.29% | — | — |

**Key Takeaway:** Zero-shot **SmolLM2-1.7B-Instruct** is the safest model to ship today (highest accuracy at 15.00%, 85.7% refusal accuracy, far fewer hallucinations). Fine-tuning on 450 QA pairs caused refusal accuracy to collapse and increased hallucinations (20–26/30). Adding RAG over the real PC catalog is the recommended next step.

### Phase 3 Team Contributions

| Contributor | Student ID | Contribution |
| --- | --- | --- |
| Shihab Battah | 168257 | Coding lead 1: Part A of the coding |
| Yahya Mohammed | 172206 | Coding lead 2: Parts B and C of the coding & second grader |
| Saif Husban | 168372 | Report lead 1: Report building |
| Sulieman Wardat | 170096 | Report lead 2: Report building & first grader |

---

## Repository Structure

* `PC-Builder.ipynb` — Main notebook (Phase 2 & Phase 3 Part A: LoRA/QLoRA)
* `JPCB_Phase3_Parts_B_C_GitHub.ipynb` — Phase 3 Parts B & C (Unsloth, merging, GGUF conversion, local deployment)
* `config.yaml` — Training, LoRA, quantization, and evaluation settings
* `requirements.txt` — Core Python dependencies
* `SCOREBOARD.md` — Benchmark metrics and model evaluation summary
* `data/` — Local parts catalog (`components.csv`), technical PDFs, and `sft_pairs.jsonl`
* `tests/` — Official benchmark `test_questions.csv`
* `results/` — Phase 2 and `results/phase3/` loss curves, training stats, and evaluation CSVs

---

## Setup & How to Run

1. **Install dependencies** (recommended: Google Colab with a T4 GPU):

   ```bash
   pip install -r requirements.txt
   ```

   *(If running Part B Unsloth, install `unsloth` in the notebook cell so it matches your Colab PyTorch/CUDA build.)*

2. **Run notebooks:**

   * Open `PC-Builder.ipynb` and run top-to-bottom for Phase 3 Part A (LoRA & QLoRA).
   * Open `JPCB_Phase3_Parts_B_C_GitHub.ipynb` for Part B (Unsloth) and Part C (PEFT merge, `llama.cpp` GGUF `Q4_K_M`, and Ollama testing).

---

## Phase 2 Summary (Archive)

Phase 2 used `gpt2` for Continued Pretraining (CPT) and Supervised Fine-Tuning (SFT) on the scraped local PC catalog and technical articles.

* **Saif:** Data preprocessing/cleaning, CPT code, initial SFT demo, 1st grader.
* **Sulieman:** SFT training, GitHub/Hugging Face upload automation, repo setup.
* **Shihab:** Technical articles, 500 SFT Q&A pairs, EN translations of the 30 test questions, 2nd grader.
* **Yahya:** Original 30 Arabic test questions, final grading tie-breaker, Phase 2 report.

Large `.safetensors` checkpoints are stored in a **private Hugging Face repository**.