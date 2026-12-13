#!/usr/bin/env python3
"""JPCB Phase 3 / Part C: reproduce the recorded LoRA -> FP16 -> GGUF Q4_K_M workflow.

Based on the CPU recovery and llama.cpp commands in
JPCB_Phase3_Parts_B_C_Cleaned_Final.ipynb (C2.2 and C3).

This file never runs a merge or conversion just by being imported or launched:
pass --run and choose one --stage explicitly. It does NOT select the best
adapter; that decision requires human-graded evaluation results.

Examples (Colab/Linux; adapt local paths before running):
  python src/merge_and_convert.py --stage merge --run \
      --adapter /content/drive/MyDrive/JPCB_Phase3_Backup/lora/adapter \
      --merged /content/phase3_recovery/merged_lora

  python src/merge_and_convert.py --stage convert --run \
      --merged /content/phase3_recovery/merged_lora \
      --gguf-dir /content/phase3_recovery/gguf \
      --llama-cpp /content/llama.cpp

  python src/merge_and_convert.py --stage quantize --run \
      --gguf-dir /content/phase3_recovery/gguf \
      --llama-cpp /content/llama.cpp

Requires: torch, transformers, peft, accelerate, safetensors for merge;
llama.cpp's convert_hf_to_gguf.py and built llama-quantize for GGUF stages.
GGUF weights and merged model are large: do NOT commit them to GitHub.
"""

import argparse
import gc
import subprocess
import sys
from pathlib import Path

BASE_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
GGUF_F16_NAME = "jpcb-lora-F16.gguf"
GGUF_Q4_NAME = "jpcb-lora-Q4_K_M.gguf"


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def merge(adapter: Path, merged: Path) -> None:
    require_file(adapter / "adapter_config.json", "LoRA adapter configuration")
    if not ((adapter / "adapter_model.safetensors").is_file() or
            (adapter / "adapter_model.bin").is_file()):
        raise FileNotFoundError(f"No adapter weights found in {adapter}")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading FP16 base model: {BASE_MODEL}")
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16, device_map="cpu",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, str(adapter))
    merged_model = model.merge_and_unload(safe_merge=True)
    merged.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(merged, safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(merged)
    print(f"Merged 16-bit model saved: {merged}")
    del merged_model, model, base
    gc.collect()


def convert(merged: Path, gguf_dir: Path, llama_cpp: Path) -> None:
    require_file(merged / "config.json", "Merged model config")
    if not list(merged.glob("*.safetensors")):
        raise FileNotFoundError(f"No merged safetensors files in {merged}")
    converter = llama_cpp / "convert_hf_to_gguf.py"
    require_file(converter, "llama.cpp HF-to-GGUF converter")
    gguf_dir.mkdir(parents=True, exist_ok=True)
    f16 = gguf_dir / GGUF_F16_NAME
    subprocess.run([
        sys.executable, str(converter), str(merged),
        "--outfile", str(f16), "--outtype", "f16",
    ], check=True)
    require_file(f16, "F16 GGUF")
    print(f"F16 GGUF: {f16} ({f16.stat().st_size / 1024**3:.2f} GiB)")


def quantize(gguf_dir: Path, llama_cpp: Path) -> None:
    f16 = gguf_dir / GGUF_F16_NAME
    require_file(f16, "F16 GGUF")
    quantizer = llama_cpp / "build" / "bin" / "llama-quantize"
    if sys.platform == "win32" and not quantizer.exists():
        quantizer = quantizer.with_suffix(".exe")
    require_file(quantizer, "llama.cpp quantizer (build llama-quantize first)")
    q4 = gguf_dir / GGUF_Q4_NAME
    subprocess.run([str(quantizer), str(f16), str(q4), "Q4_K_M"], check=True)
    require_file(q4, "Q4_K_M GGUF")
    if q4.stat().st_size <= 100_000_000:
        raise RuntimeError(f"Quantized model unexpectedly small: {q4}")
    print(f"Q4_K_M GGUF: {q4} ({q4.stat().st_size / 1024**3:.2f} GiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["merge", "convert", "quantize", "all"],
                        help="Which operation to perform")
    parser.add_argument("--run", action="store_true",
                        help="Required confirmation before any model processing")
    parser.add_argument("--adapter", type=Path, help="Directory of the trained LoRA adapter")
    parser.add_argument("--merged", type=Path,
                        default=Path("/content/phase3_recovery/merged_lora"))
    parser.add_argument("--gguf-dir", type=Path,
                        default=Path("/content/phase3_recovery/gguf"))
    parser.add_argument("--llama-cpp", type=Path, default=Path("/content/llama.cpp"))
    args = parser.parse_args()
    if not args.run or not args.stage:
        parser.print_help()
        print("\nNothing was executed. Supply --stage and --run explicitly.")
        return
    if args.stage in ("merge", "all"):
        if args.adapter is None:
            parser.error("--adapter is required for merge/all")
        merge(args.adapter, args.merged)
    if args.stage in ("convert", "all"):
        convert(args.merged, args.gguf_dir, args.llama_cpp)
    if args.stage in ("quantize", "all"):
        quantize(args.gguf_dir, args.llama_cpp)


if __name__ == "__main__":
    main()
