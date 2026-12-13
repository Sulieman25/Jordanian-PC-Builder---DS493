"""JPCB Phase 3, Part B: reproducible Unsloth QLoRA training.

Extracted from JPCB_Phase3_Parts_B_C_Cleaned_Final.ipynb.
This script does NOT run training unless --run is provided.

Expected repo layout:
    results/sft_train.jsonl
    results/sft_val.jsonl
    results/phase3/stats_qlora.json
    data/Phase3/  (created automatically)

GPU runtime and compatible versions of torch, transformers, peft, datasets,
unsloth, matplotlib and accelerate are required for training.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
import traceback
from pathlib import Path

MODEL_NAME = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
SYSTEM_PROMPT = (
    "You are a PC-building assistant for the Jordanian market. "
    "Answer concisely and accurately."
)
MAX_LENGTH = 512
MICRO_BATCH = 2
GRAD_ACCUM = 8
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.10
EPOCHS = 3
EVAL_EVERY = 10
SEED = 42


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def size_mb(path: Path) -> float:
    # Decimal MB, matching Part A and the original run_unsloth function.
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


def prepare_data(repo: Path, tokenizer):
    from datasets import Dataset

    outputs = []
    data_dir = repo / "data" / "Phase3"
    data_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        source = repo / "results" / f"sft_{split}.jsonl"
        if not source.is_file():
            raise FileNotFoundError(f"Missing Phase 2 dataset: {source}")
        data = read_jsonl(source)
        examples = []
        output_messages = data_dir / f"sft_messages_{split}.jsonl"
        with output_messages.open("w", encoding="utf-8") as file:
            for pair in data:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": pair["question"].strip()},
                    {"role": "assistant", "content": pair["answer"].strip()},
                ]
                file.write(json.dumps({"messages": messages, "type": pair.get("type", "")}, ensure_ascii=False) + "\n")
                prompt = tokenizer.apply_chat_template(
                    messages[:2], tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
                full = tokenizer.apply_chat_template(
                    messages, tokenize=False, enable_thinking=False,
                ).rstrip("\n")
                if not full.startswith(prompt):
                    raise ValueError("Model's chat template has incompatible prompt/answer formatting")
                prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                full_ids = tokenizer(full, add_special_tokens=False)["input_ids"][:MAX_LENGTH]
                labels = ([-100] * len(prompt_ids) + full_ids[len(prompt_ids):])[:len(full_ids)]
                examples.append({
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                })
        if not examples:
            raise ValueError(f"No {split} examples")
        outputs.append(Dataset.from_list(examples))
    return outputs


def run(repo: Path, smoke: bool = False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from transformers import (
        AutoTokenizer, TrainingArguments, Trainer, DataCollatorForSeq2Seq, set_seed,
    )
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available():
        raise RuntimeError("This training script requires a CUDA GPU; do not run on CPU-only Colab")

    results = repo / "results" / "phase3"
    results.mkdir(parents=True, exist_ok=True)
    qlora_path = results / "stats_qlora.json"
    if not qlora_path.is_file():
        raise FileNotFoundError(f"QLoRA reference missing: {qlora_path}")
    qlora = json.loads(qlora_path.read_text(encoding="utf-8"))
    output_name = "unsloth_smoke" if smoke else "unsloth"
    run_dir = results / "_private_runs" / output_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir.parent / ".gitignore").write_text("*\n!.gitignore\n", encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_ds, val_ds = prepare_data(repo, tokenizer)
    steps_per_epoch = -(-len(train_ds) // (MICRO_BATCH * GRAD_ACCUM))
    set_seed(SEED)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = trainer = None
    try:
        model, u_tok = FastLanguageModel.from_pretrained(
            model_name=MODEL_NAME, max_seq_length=MAX_LENGTH,
            dtype=torch.float16, load_in_4bit=True,
        )
        set_seed(SEED)
        model = FastLanguageModel.get_peft_model(
            model, r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none", use_gradient_checkpointing=False, random_state=SEED,
        )
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if trainable != int(qlora["trainable_params"]):
            raise ValueError(f"QLoRA / Unsloth trainable parameter mismatch: {qlora['trainable_params']} vs {trainable}")
        total_steps = 60 if smoke else steps_per_epoch * EPOCHS
        args = TrainingArguments(
            output_dir=str(run_dir), per_device_train_batch_size=MICRO_BATCH,
            per_device_eval_batch_size=MICRO_BATCH, gradient_accumulation_steps=GRAD_ACCUM,
            learning_rate=LEARNING_RATE, lr_scheduler_type="cosine",
            warmup_steps=max(1, int(WARMUP_RATIO * total_steps)),
            num_train_epochs=EPOCHS, max_steps=60 if smoke else -1,
            fp16=True, optim="adamw_torch",
            eval_strategy="steps", eval_steps=EVAL_EVERY,
            save_strategy="steps", save_steps=EVAL_EVERY, save_total_limit=2,
            load_best_model_at_end=True, metric_for_best_model="eval_loss",
            greater_is_better=False, logging_steps=5, seed=SEED, data_seed=SEED,
            report_to="none", remove_unused_columns=False,
        )
        trainer = Trainer(
            model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
            data_collator=DataCollatorForSeq2Seq(
                u_tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8,
            ),
        )
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        trainer.train()
        duration = time.perf_counter() - begin
        memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
        adapter = run_dir / "adapter"
        trainer.model.save_pretrained(adapter)
        u_tok.save_pretrained(adapter)
        history = trainer.state.log_history
        stats = {
            "run": output_name, "backend": "unsloth", "load_4bit": True,
            "max_steps": 60 if smoke else -1,
            "trainable_params": trainable,
            "peak_memory_GiB": round(memory, 2),
            "train_time_s": round(duration, 1),
            "best_val_loss": round(float(trainer.state.best_metric), 4),
            "best_checkpoint": str(trainer.state.best_model_checkpoint),
            "adapter_size_MB": round(size_mb(adapter), 1),
            "finished_steps": int(trainer.state.global_step),
        }
        (results / f"stats_{output_name}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        (results / f"loss_log_{output_name}.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        train_points = [(h["step"], h["loss"]) for h in history if "loss" in h]
        val_points = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
        plt.figure(figsize=(7, 4))
        if train_points:
            plt.plot(*zip(*train_points), label="train loss")
        if val_points:
            plt.plot(*zip(*val_points), marker="o", label="validation loss")
        plt.xlabel("step")
        plt.ylabel("loss")
        plt.title(output_name)
        plt.legend()
        plt.tight_layout()
        plt.savefig(results / f"loss_curve_{output_name}.png", dpi=160)
        plt.close()
        print(json.dumps(stats, indent=2))
    except Exception as exc:
        (results / f"unsloth_error_{output_name}.json").write_text(
            json.dumps({"run": output_name, "status": "failed", "error": repr(exc), "traceback": traceback.format_exc()}, indent=2),
            encoding="utf-8",
        )
        raise
    finally:
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Part B training implementation; training is opt-in")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--run", action="store_true", help="EXPLICITLY start GPU training")
    parser.add_argument("--smoke", action="store_true", help="60-step smoke run instead of three epochs")
    args = parser.parse_args()
    if not args.run:
        print("VALID: Unsloth training script loaded. Training NOT started.")
        print("To deliberately train with a CUDA GPU: python src/train_unsloth.py --run")
        return
    run(args.repo.resolve(), smoke=args.smoke)


if __name__ == "__main__":
    main()
