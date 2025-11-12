import pandas as pd
import re
import string
import nltk

# Download required resources (only first time)
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Load dataset again
df = pd.read_csv('data/support_tickets.csv')

# Set your columns
text_col = 'notes'
label_col = 'issue_category'

# --- Initialize tools ---
stop = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# --- Cleaning function ---
def clean_text(text):
    text = text.lower()  # 1. make lowercase
    text = re.sub(r'http\S+', ' ', text)   # 2. remove URLs
    text = re.sub(r'\@\w+', ' ', text)     # 3. remove mentions
    text = re.sub(r'[^a-z0-9\s]', ' ', text)  # 4. remove punctuation/special chars
    text = re.sub(r'\s+', ' ', text).strip()  # 5. remove extra spaces
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop and len(t) > 1]  # 6. remove stopwords
    tokens = [lemmatizer.lemmatize(t) for t in tokens]  # 7. lemmatize
    return " ".join(tokens)

# --- Apply cleaning ---
df['clean_text'] = df[text_col].astype(str).apply(clean_text)

# Show result
print(df[['notes', 'clean_text']].head())
