from transformers import pipeline
from transformers import AutoTokenizer, AutoModelForSequenceClassification # tensorflow has tf
import torch
import torch.nn.functional as F

# apply pipeline
model_name = "distilbert-base-uncased-finetuned-sst-2-english"
model = AutoModelForSequenceClassification.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# choose GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

classifier = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

# multiple sentences
X_train = ["I've been waiting for HuggingFace course my whole life.",
           "Python is great!"]

res = classifier(X_train)
print(res)

# call tokenizer with x_train data with discount arguments in pytorch format
batch = tokenizer(X_train, padding=True, truncation=True, max_length=512, return_tensors="pt")

# move inputs to same device as model
batch = {k: v.to(device) for k, v in batch.items()}

print(batch)

with torch.no_grad(): # inference in pytorch
    outputs = model (**batch) # calling and unpacking batch
    # applying function
    print(outputs)
    predictions = F.softmax(outputs.logits, dim=1)
    print(predictions)
    labels = torch.argmax(predictions, dim=1)
    print(labels)



'''
from transformers import pipeline
#tokenizer is generic, sequence classification more specified
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# creating a pipeline with a task (sentiment-analysis), sentiment shows label
classifier = pipeline("sentiment-analysis") 

res = classifier("I've been waiting for this HuggingFace course my whole life.")

print(res)  

model_name = "distilbert-base-uncased-finetuned-sst-2-english" # specify a model name (default model)
model = AutoModelForSequenceClassification.from_pretrained(model_name) # calling model class
tokenizer = AutoTokenizer.from_pretrained(model_name) # from_pretrained 

sequence = "Using a Transformer network is simple"
res = tokenizer(sequence)
print(res)
tokens = tokenizer.tokenize(sequence) 
ids = tokenizer.convert_tokens_to_ids(tokens)
print(ids)
decoded_string = tokenizer.decode(ids)
print(decoded_string)

classifier = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer) 

res = classifier("I've been waiting for this HuggingFace course my whole life.")

print(res)  '''

