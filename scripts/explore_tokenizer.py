from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("./models/base/tinyllama-1.1b-chat")

# Encode some text
text = "Fine-tuning a large language model on your local machine is easier than you think."
tokens = tokenizer.encode(text)
print(f"Original text: {text}")
print(f"Token IDs: {tokens}")
print(f"Number of tokens: {len(tokens)}")

# Decode back to text
decoded = tokenizer.decode(tokens)
print(f"Decoded text: {decoded}")

# See individual tokens
for token_id in tokens:
    print(f"  {token_id} -> '{tokenizer.decode([token_id])}'")