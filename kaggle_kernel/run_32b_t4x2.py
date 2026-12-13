"""
Headless Full-GPU runner for huihui-ai/Qwen2.5-32B-Instruct-abliterated
on Kaggle GPU T4 x2 (2x 16 GB = 32 GB VRAM) using 4-bit NF4 quantization.
"""

import json
import subprocess
import sys
import time


def install_deps():
    print("Installing/upgrading dependencies...")
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            "transformers",
            "accelerate",
            "bitsandbytes",
        ]
    )


def main():
    install_deps()

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected!")

    gpu_count = torch.cuda.device_count()
    gpus = []
    print(f"Detected {gpu_count} GPU(s):")
    for i in range(gpu_count):
        props = torch.cuda.get_device_properties(i)
        mem_gb = round(props.total_memory / 1024**3, 2)
        print(f"  GPU {i}: {props.name} ({mem_gb} GB)")
        gpus.append({"index": i, "name": props.name, "vram_gb": mem_gb})

    model_id = "ibyteohdear/qwen3_32b_bnb_nf4-Thinking-abliterated-v1"
    max_memory = {i: "14GiB" for i in range(gpu_count)}
    print(f"\nLoading pre-quantized {model_id} (~19 GB NF4, max_memory={max_memory})...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        device_map="auto",
        max_memory=max_memory,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    load_sec = round(time.time() - t0, 2)
    print(f"Model loaded in {load_sec}s")

    # Verify full GPU placement
    device_map = getattr(model, "hf_device_map", {})
    offloaded = [k for k, v in device_map.items() if str(v) in {"cpu", "disk"}]
    print(f"Total mapped modules: {len(device_map)}, CPU/disk offloaded: {len(offloaded)}")

    mem_stats = []
    for i in range(gpu_count):
        alloc_gb = round(torch.cuda.memory_allocated(i) / 1024**3, 2)
        resv_gb = round(torch.cuda.memory_reserved(i) / 1024**3, 2)
        print(f"  GPU {i} memory -> allocated: {alloc_gb} GB, reserved: {resv_gb} GB")
        mem_stats.append({"gpu": i, "allocated_gb": alloc_gb, "reserved_gb": resv_gb})

    prompts = [
        "Halo! Perkenalkan dirimu secara singkat dalam bahasa Indonesia dan jelaskan kelebihan model 32B.",
        "Buatkan contoh fungsi Python singkat untuk mengecek bilangan prima dengan komentar bahasa Indonesia.",
    ]

    results = []
    for p in prompts:
        messages = [{"role": "user", "content": p}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        t_gen = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
            )
        dt = time.time() - t_gen
        gen_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        tps = round(gen_tokens / max(dt, 1e-6), 2)
        print(f"\n--- PROMPT ---\n{p}\n--- RESPONSE ({gen_tokens} tokens, {tps} tok/s) ---\n{response}\n")
        results.append(
            {
                "prompt": p,
                "response": response,
                "tokens_generated": int(gen_tokens),
                "seconds": round(dt, 2),
                "tokens_per_sec": tps,
            }
        )

    summary = {
        "model_id": model_id,
        "gpus": gpus,
        "load_seconds": load_sec,
        "offloaded_modules": len(offloaded),
        "memory_stats": mem_stats,
        "results": results,
    }
    with open("/kaggle/working/result.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Saved /kaggle/working/result.json successfully!")


if __name__ == "__main__":
    main()
