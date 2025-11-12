import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

# 1️⃣ Load the cleaned dataset
df = pd.read_csv('data/support_tickets.csv')

# 2️⃣ Set columns
text_col = 'notes'
label_col = 'issue_category'

# Drop rows with missing labels or text
df = df.dropna(subset=[text_col, label_col])

# 3️⃣ Split into features (X) and labels (y)
X = df[text_col]
y = df[label_col]

# 4️⃣ Train/test split (80 % train, 20 % test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5️⃣ TF-IDF vectorization
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 6️⃣ Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)


import joblib, os
os.makedirs("models", exist_ok=True)

# Save model and vectorizer
joblib.dump(model, "models/naive_bayes_model.pkl")
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")


# 7️⃣ Evaluate
y_pred = model.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

