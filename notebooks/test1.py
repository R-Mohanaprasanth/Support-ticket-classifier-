from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import json

MODEL_PATH = "models/distilbert_model"

# Load tokenizer + model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

# Load label mappings safely
with open("models/label_mappings.json", "r") as f:
    data = json.load(f)

# Handle both possible formats
if "label2id" in data:
    label2id = data["label2id"]
    id2label = {int(v): k for k, v in label2id.items()}
elif isinstance(list(data.values())[0], dict):
    # if nested under something like {"something": {...}}
    nested = list(data.values())[0]
    id2label = {int(v): k for k, v in nested.items()}
else:
    label2id = data
    id2label = {v: k for k, v in label2id.items()}

# Example input
texts = [
    "My payment went through twice and I need a refund.",
    "The product page isn’t loading on my mobile device.",
    "When I press the start button, the coffee maker doesn’t respond.",
    "Can you tell me if this sofa comes in blue color?",
    "My package still hasn’t arrived even though it shows delivered.",
    "I want to return the headphones I purchased last week.",
    "I can’t sign in to my account after resetting my password.",
    "The delivery fee charged seems higher than what was shown.",
    "Please provide the warranty details for this laptop model.",
    "The website keeps showing an error when I try to check out."
]

for text in texts:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    predicted_class = torch.argmax(outputs.logits, dim=1).item()
    print(f"\nInput: {text}")
    print(f"→ Predicted category: {id2label[predicted_class]}")


with torch.no_grad():
    outputs = model(**inputs)
    predicted_index = torch.argmax(outputs.logits, dim=1).item()

predicted_label = id2label.get(predicted_index, "Unknown")

# import json
# with open("models/label_mappings.json", "r") as f:
#     data = json.load(f)

# print(data)


# print(f"Predicted class index: {predicted_index}")
# print(f"Predicted category: {predicted_label}")
