from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import pipeline
import torch
# Load model
model = AutoModelForCausalLM.from_pretrained("erwanf/gpt2-mini")
model.eval()
device = 'gpu'

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("erwanf/gpt2-mini", padding_size="left")
tokenizer.pad_token = tokenizer.eos_token

# Generate text
prompt = "I am a LLM Model. I will now tell you about myself."

input_ids = tokenizer.encode(prompt, return_tensors="pt")

output = model.generate(input_ids, do_sample=True, max_length=50, num_return_sequences=5)
output_text = tokenizer.batch_decode(output, skip_special_tokens=True)
print(output_text)

tokenized = tokenizer(prompt, padding = True, return_tensors="pt").to('cuda')
print(tokenized["input_ids"].shape)
print(tokenized["input_ids"])
print(tokenizer.batch_decode(tokenized["input_ids"]))
print(tokenized.keys)