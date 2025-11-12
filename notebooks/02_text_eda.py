import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

# Load the dataset again (use same file path as before)
df = pd.read_csv('data/support_tickets.csv')

# Set the correct columns (same as Step 1)
text_col = 'notes'
label_col = 'issue_category'

# Convert to string to avoid errors
df[text_col] = df[text_col].astype(str)

# ----- Basic text statistics -----
df['char_count'] = df[text_col].apply(len)
df['word_count'] = df[text_col].apply(lambda x: len(x.split()))

print("Text length stats (chars):")
print(df['char_count'].describe())
print("\nText length stats (words):")
print(df['word_count'].describe())

# ----- Plot label distribution -----
if label_col:
    plt.figure(figsize=(8,4))
    sns.countplot(y=label_col, data=df, order=df[label_col].value_counts().index)
    plt.title("Label distribution")
    plt.tight_layout()
    plt.show()

# ----- Top common words -----
all_text = " ".join(df[text_col].tolist()).lower()
tokens = re.findall(r'\b\w+\b', all_text)
common = Counter(tokens).most_common(30)

print("\nTop 30 raw tokens:")
for word, count in common:
    print(f"{word}: {count}")
