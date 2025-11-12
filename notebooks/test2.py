import joblib

# Load required modules
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

# 1️⃣ Load the saved model and vectorizer
model = joblib.load("models/naive_bayes_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")

# 2️⃣ Define your test inputs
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

# 3️⃣ Transform the texts using TF-IDF
X_test_tfidf = tfidf.transform(texts)

# 4️⃣ Predict categories
preds = model.predict(X_test_tfidf)

# 5️⃣ Display results
for text, pred in zip(texts, preds):
    print(f"\nInput: {text}")
    print(f"→ Predicted category: {pred}")
