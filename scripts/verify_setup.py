import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "./models/base/tinyllama-1.1b-chat"
print("=" * 50)
print("LLM Local Setup Verification")
print("=" * 50)

# Check device
if torch.cuda.is_available():
    device_name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_mem / 1e9
    print(f"GPU: {device_name} ({vram:.1f} GB VRAM)")
elif torch.backends.mps.is_available():
    print("Device: Apple Silicon (MPS)")
else:
    print("Device: CPU only")

# Load model
print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_path)
print(f"Vocabulary size: {tokenizer.vocab_size}")

print("Loading model...")
start = time.time()
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)
load_time = time.time() - start
print(f"Model loaded in {load_time:.1f} seconds")

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")

# Run inference
print("\nRunning test inference...")
messages = [
    {"role": "user", "content": "What is Python used for? Answer in one sentence."}
]
input_text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)

inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

start = time.time()
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=50, do_sample=False)
gen_time = time.time() - start
response = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
)
tokens_generated = outputs.shape[1] - inputs["input_ids"].shape[1]
print(f"Response: {response}")
print(f"Tokens generated: {tokens_generated}")
print(f"Generation time: {gen_time:.2f}s")
print(f"Speed: {tokens_generated / gen_time:.1f} tokens/sec")
print("\n" + "=" * 50)
print("All checks passed. Your setup is ready.")
print("=" * 50)