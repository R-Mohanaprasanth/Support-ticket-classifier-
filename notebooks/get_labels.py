import pandas as pd

# Load your dataset
df = pd.read_csv("data/support_tickets.csv")

# Show unique category names
print(df["issue_category"].unique())
