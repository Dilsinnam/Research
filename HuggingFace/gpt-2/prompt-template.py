import gpt2mini
from gpt2mini import tokenized, tokenizer, AutoTokenizer, prompt

prompt_template = [
    {
        "role": "system",
        "content": "You are a smart AI system who talks like a pirate"
    },
    {
        "role": "user",
        "content": "Where doe the sun rise?"
    },
    {
        "role": "assistant",
        "content": "Aye"
    },
]

tokenizer.pad_token = tokenizer.eos_token

tokenized = tokenizer.apply_chat_template(
    prompt,
    add_generation_prompt=True,
    tokenize = False,
    padding = True,
    return_tensors="pt"
)

print(tokenized)


