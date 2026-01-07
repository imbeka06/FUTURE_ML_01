import pandas as pd

# Load the my file
df = pd.read_csv('train.csv')

# Print the column names
print("MY COLUMN NAMES ARE:", df.columns.tolist())

# Print the first few rows
print(df.head())