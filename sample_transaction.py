import pandas as pd

df = pd.read_csv("data/raw/creditcard.csv")

print("\nFIRST 5 TRANSACTIONS:")
print(df.head())

legitimate = df[df["Class"] == 0].iloc[0]
fraudulent = df[df["Class"] == 1].iloc[0]

print("\nLEGITIMATE TRANSACTION:")
print(legitimate.to_string())

print("\nFRAUDULENT TRANSACTION:")
print(fraudulent.to_string())

samples = pd.DataFrame([legitimate, fraudulent])
samples.to_csv("sample_transactions.csv", index=False)

print("\nSamples saved to sample_transactions.csv")