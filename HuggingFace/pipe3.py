from transformers import pipeline

classifier = pipeline("zero-shot-classification")

# give text without knowing next label
res = classifier(
    "This is a course about Python list comprehension",
    candidate_labels = ["education", "politics", "business"] # putting different labels for text
)

print(res)