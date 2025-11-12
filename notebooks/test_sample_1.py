import pandas as pd

# Load your dataset again (adjust path if needed)
df = pd.read_csv('data/support_tickets.csv')

# Show available columns
print("Available columns:", df.columns.tolist())

# Peek at the first few rows of possible label column
if 'issue_category' in df.columns:
    print("\nSample values from issue_category:")
    print(df['issue_category'].head(10))
else:
    print("\nColumn 'issue_category' not found — please check correct name from list above.")
