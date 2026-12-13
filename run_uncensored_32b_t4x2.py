"""
Full-GPU Uncensored 32B Inference for Kaggle T4 x2 (32 GB Total VRAM).

Uses 4-bit NF4 quantization (bitsandbytes) with device_map="auto" to distribute
the model across both T4 GPUs (2x 16 GB = 32 GB VRAM) with zero CPU offloading.
"""

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL_ID = "ibyteohdear/qwen3_32b_bnb_nf4-Thinking-abliterated-v1"


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Enable 'GPU T4 x2' in Kaggle Notebook settings.")

    gpu_count = torch.cuda.device_count()
    print(f"Detected {gpu_count} GPU(s):")
    for i in range(gpu_count):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name} ({props.total_memory / 1024**3:.1f} GB)")

    max_memory = {i: "14GiB" for i in range(gpu_count)}
    print(f"\nLoading pre-quantized {MODEL_ID} (~19 GB NF4, Full GPU)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        device_map="auto",
        max_memory=max_memory,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )

    print("Model loaded! Type 'exit' to quit.\n")
    messages = []

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
            )

        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        print(f"\nAssistant: {response}\n")
        messages.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()
