import pandas as pd
import numpy as np

# change path if needed
df = pd.read_csv('data/support_tickets.csv')

print("Rows, Columns:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nSample rows:")
print(df.head(5))

# Basic checks
print("\nMissing values per column:")
print(df.isna().sum())

# # If text column is not named 'text' or 'message', adjust
# text_col = 'text' if 'text' in df.columns else ('message' if 'message' in df.columns else df.columns[0])
# label_col = 'category' if 'category' in df.columns else (df.columns[1] if len(df.columns)>1 else None)

# manually set correct columns
text_col = 'notes'
label_col = 'issue_category'

print(f"\nUsing text column: {text_col}, label column: {label_col}")

# Quick distribution of labels if present
if label_col:
    print("\nLabel distribution:")
    print(df[label_col].value_counts())
