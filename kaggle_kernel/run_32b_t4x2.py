"""
Full-GPU Uncensored Qwen3-32B Coding Chatbot (Gradio share link)
for Kaggle GPU T4 x2 (2x 16 GB = 32 GB VRAM).
"""

import subprocess
import sys
import time
from threading import Thread


def install_deps():
    print("Installing/upgrading dependencies...", flush=True)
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
            "gradio>=5,<6",
        ]
    )


def main():
    install_deps()

    import gradio as gr
    import torch
    from transformers import (
        AutoModelForImageTextToText,
        AutoTokenizer,
        TextIteratorStreamer,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected! Enable 'GPU T4 x2' in Kaggle.")

    gpu_count = torch.cuda.device_count()
    print(f"Detected {gpu_count} GPU(s):", flush=True)
    for i in range(gpu_count):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name} ({props.total_memory / 1024**3:.2f} GB)", flush=True)

    model_id = "ibyteohdear/qwen3_32b_bnb_nf4-Thinking-abliterated-v1"
    max_memory = {i: "14GiB" for i in range(gpu_count)}
    print(f"\nLoading pre-quantized {model_id} (~19 GB NF4, max_memory={max_memory})...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        device_map="auto",
        max_memory=max_memory,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    print(f"Model loaded in {time.time() - t0:.2f}s", flush=True)

    device_map = getattr(model, "hf_device_map", {})
    offloaded = [k for k, v in device_map.items() if str(v) in {"cpu", "disk"}]
    print(f"Total mapped modules: {len(device_map)}, CPU/disk offloaded: {len(offloaded)}", flush=True)
    for i in range(gpu_count):
        alloc_gb = torch.cuda.memory_allocated(i) / 1024**3
        resv_gb = torch.cuda.memory_reserved(i) / 1024**3
        print(f"  GPU {i} memory -> allocated: {alloc_gb:.2f} GB, reserved: {resv_gb:.2f} GB", flush=True)

    system_prompt = (
        "Kamu adalah asisten AI coding ahli (software engineer senior). "
        "Berikan solusi kode yang bersih, lengkap, siap dijalankan, dan gunakan "
        "blok kode markdown (misalnya ```python ... ```). Jelaskan singkat cara pakainya "
        "dalam bahasa Indonesia."
    )

    def respond(message, history, max_tokens, temperature, thinking):
        messages = [{"role": "system", "content": system_prompt}]
        for m in history:
            if isinstance(m, dict) and "role" in m and "content" in m:
                messages.append({"role": m["role"], "content": m["content"]})
        messages.append({"role": "user", "content": message})

        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        gen_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=int(max_tokens),
            temperature=max(float(temperature), 1e-4) if float(temperature) > 0 else 1.0,
            top_p=0.9,
            do_sample=float(temperature) > 0,
        )

        thread = Thread(target=model.generate, kwargs=gen_kwargs)
        thread.start()

        partial = ""
        for token_text in streamer:
            partial += token_text
            yield partial

    demo = gr.ChatInterface(
        fn=respond,
        type="messages",
        title="Uncensored Qwen3-32B Coding Chatbot",
        description="Berjalan 100% Full GPU di Kaggle T4 x2. Mendukung streaming & blok kode.",
        additional_inputs=[
            gr.Slider(256, 4096, value=1536, step=128, label="Max Tokens"),
            gr.Slider(0.0, 1.2, value=0.4, step=0.05, label="Temperature (lebih rendah = lebih presisi untuk coding)"),
            gr.Checkbox(value=False, label="Thinking Mode (centang untuk soal logika/bug rumit)"),
        ],
        examples=[
            ["Buatkan REST API CRUD sederhana menggunakan Python FastAPI + SQLite."],
            ["Buatkan script Python web scraper lengkap dengan error handling."],
            ["Debug dan optimalkan fungsi sorting ini agar lebih cepat."],
        ],
    )

    print("\nLaunching Gradio public share server...", flush=True)
    app, local_url, share_url = demo.launch(
        share=True,
        debug=False,
        prevent_thread_lock=True,
        server_name="0.0.0.0",
        server_port=7860,
    )
    print(f"GRADIO_PUBLIC_URL={share_url}", flush=True)
    print(f"GRADIO_LOCAL_URL={local_url}", flush=True)
    with open("/kaggle/working/gradio_url.txt", "w", encoding="utf-8") as f:
        f.write(f"{share_url}\n")

    # Keep kernel alive while serving Gradio (up to ~5h to leave buffer before quota limit)
    end_time = time.time() + 5 * 3600
    while time.time() < end_time:
        time.sleep(30)


if __name__ == "__main__":
    main()
