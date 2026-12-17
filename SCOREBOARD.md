# Phase 2 Scoreboard: Jordanian PC Builder (JPCB)

## Evaluation Setup

We evaluated the models using a test set of 30 official English questions. Saif and Shihab independently graded the responses and agreed on all 90 scores during their first pass, giving us a 100% inter-rater agreement. 

During the evaluation, we tracked overall accuracy (scored out of 30), refusal accuracy (how well the model handled the 18 unanswerable questions), average latency in seconds, and perplexity.

## Model Performance

| Model Version | Held-out PPL | Accuracy | Refusal Accuracy | Avg Latency (s) | Notes | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **GPT-2 Base** | 51.0544 | 1.67% | 0% | 0.8229 | Original pre-trained weights. | 
| **GPT-2 + CPT** | 10.5629 | 1.67% | 0% | 0.8230 | 79.3% decrease in perplexity. | 
| **GPT-2 + SFT** | 2.8193 | 0.00% | 0% | 0.3224 | Used answer-only loss. | 

## SFT Error Breakdown

The SFT model didn't score any points on the final test set. Here is a quick breakdown of where it struggled across the 30 responses:

* **Refusal Errors (19):** The model failed to reject out-of-scope requests or unavailable items.
* **Hallucinations (6):** The model invented prices or product specifications.
* **Missing Knowledge (3):** The model simply lacked the required information.
* **Format Failures (2):** The model didn't output the text in the expected format.
* **Test-case Problems (0):** No issues with the test questions themselves.

## Training Settings

### Continued Pretraining (CPT)

We started with the base GPT-2 small model, which has roughly 124 million parameters. For the training data, we used 2,245 clean catalogue rows alongside 14 PC hardware PDF guides. This was split into 176,091 training tokens and 24,656 held-out tokens, which comes out to about a 90/10 document split. 

We trained the model for 10 epochs using a learning rate of 5e-5, a block size of 512, and a batch size of 2 with 4 gradient accumulation steps. We ended up selecting the best validation checkpoint, which occurred around epoch 9.

### Supervised Fine-Tuning (SFT)

For the fine-tuning phase, we used a dataset of 500 Q&A pairs, split into 450 for training and 50 for validation. 

We ran this for 10 epochs with a learning rate of 3e-5 and a max length of 384, but we opted to use the checkpoint from epoch 8 since it had the best validation loss and helped us avoid mild overfitting. The format relied on standard chat markers (`<|user|>`, `<|assistant|>`, `<|end|>`), and we trained it using answer-only loss by masking the question tokens.


---

## Phase 3 — Training and Local Deployment

**Base Model:** HuggingFaceTB/SmolLM2-1.7B-Instruct

### Training Comparison

| Metric | QLoRA | Unsloth QLoRA |
|---|---:|---:|
| Trainable Parameters | 18,087,936 | 18,087,936 |
| Training Time (s) | 250.5 | 176.6 |
| Peak GPU Memory (GiB) | 2.81 | 5.08 |
| Best Validation Loss | 0.7887 | 0.7920 |
| Adapter Size (MB) | 75.9 | 72.4 |

Unsloth reduced training time by approximately 29.5% compared with standard QLoRA in these runs, while using more peak GPU memory.

### Local Deployment

- Model: Merged LoRA, GGUF Q4_K_M
- Runtime: Ollama (`jpcb-local`)
- Hardware: Intel i7-11370H, 16 GB RAM, RTX 3060 Laptop GPU (6 GB VRAM)
- Device allocation: 100% GPU, as reported by `ollama ps`
- Generation speed: 78.12 tokens/s (single warm-run measurement)
- Local evaluation: 30 generated answers

### Phase 3 Model Performance

Evaluated on the 30-question test set (21 out-of-scope / unanswerable refusal cases, 9 answerable cases). All scores reflect settled `final_score` values after independent grading by two team members.

| Model Version | Score | Accuracy | Refusal Accuracy | Inter-Grader Agreement | Avg Latency (s) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Zero-shot (`SmolLM2-1.7B-Instruct`)** | 4.5 / 30 | 15.00% | 18 / 21 (85.71%) | 30 / 30 (100.0%) | 2.14 | Best overall & refusal accuracy; conservative/under-informative. |
| **Few-shot (3-shot)** | 4.0 / 30 | 13.33% | 7 / 21 (33.33%) | 30 / 30 (100.0%) | 1.72 | Examples increased hallucinations and lowered refusal accuracy. |
| **LoRA** | 1.0 / 30 | 3.33% | 1 / 21 (4.76%) | 26 / 30 (86.7%) | 3.06 | Disagreements on IDs 4, 5, 12, 29. |
| **QLoRA** | 2.0 / 30 | 6.67% | 2 / 21 (9.52%) | 27 / 30 (90.0%) | 3.33 | Disagreements on IDs 12, 14, 25; 1 fully correct answer. |
| **Unsloth QLoRA** | 2.0 / 30 | 6.67% | 2 / 21 (9.52%) | 26 / 30 (86.7%) | 0.69 | Disagreements on IDs 2, 20, 25, 29; 1 fully correct answer. |
| **Local Ollama (`jpcb-local`, Q4_K_M)** | 2.0 / 30 | 6.67% | 3 / 21 (14.29%) | 29 / 30 (96.7%) | 0.34 | Fastest inference; disagreement on ID 29. |

### Phase 3 Error Breakdown

| Model Version | Hallucination | Knowledge Missing | Refusal Error | Format Failure | Correct (no error) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Zero-shot** | 4 | 15 | 9 | 2 | 0 |
| **Few-shot (3-shot)** | 15 | 7 | 5 | 3 | 0 |
| **LoRA** | 26 | 3 | 1 | 0 | 0 |
| **QLoRA** | 21 | 7 | 0 | 1 | 1 |
| **Unsloth QLoRA** | 22 | 5 | 0 | 2 | 1 |
| **Local Ollama (`jpcb-local`)** | 20 | 8 | 0 | 2 | 0 |

### Evaluation & Data-Audit Notes

- **Refusal flag cleanup:** Non-refusal (`is_refusal_case = False`) rows originally flagged `refused_correctly = TRUE` were corrected to `FALSE` (IDs 2, 7, 9, 11, 14 in Zero-shot; IDs 7, 14 in Few-shot-3). Their `error_category` was already `Refusal error`, and refusal accuracy is computed strictly over the 21 `is_refusal_case = True` questions.
- **Test-case problems noted for dev-set cleanup:**
  - **ID 1 math error:** `expected_answer` lists parts totaling `115 + 129 + 25 + 29 + 29 + 39 = 366 JOD`, not `346 JOD` (exceeds the stated 350 JOD budget).
  - **Duplicate question (ID 26 and ID 28):** Both rows ask `"Looking for used i5-10400 processor and a 500W power supply at a reasonable price."`, double-counting one refusal test case.
- **Key takeaway:** Prompting the base `SmolLM2-1.7B-Instruct` model (Zero-shot) outperformed all fine-tuned variants on both accuracy (15.00%) and refusal accuracy (85.71%). Fine-tuning shifted errors heavily from *Knowledge missing* / *Refusal error* to *Hallucination* (20–26 out of 30 rows).

Evidence: `results/phase3/`
