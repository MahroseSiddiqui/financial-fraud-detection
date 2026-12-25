"""Exploratory analysis and figures for the fraud dataset."""
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from src.data_loader import load_data, PROJECT_ROOT

FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

def run_eda(data_path=None):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data(data_path) if data_path else load_data()

    print("\nDataset shape:", df.shape)
    print("\nData types:\n", df.dtypes)
    print("\nMissing values:\n", df.isna().sum().sort_values(ascending=False).head(10))
    print("\nClass counts:\n", df["Class"].value_counts())
    print("\nClass percentages:\n", (df["Class"].value_counts(normalize=True) * 100).round(4))

    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="Class")
    plt.title("Legitimate vs fraudulent transactions")
    plt.xlabel("Class (0 = legitimate, 1 = fraud)")
    plt.ylabel("Number of transactions")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "class_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="Amount", hue="Class", bins=50, element="step",
                 stat="density", common_norm=False)
    plt.title("Transaction amount distribution by class")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "amount_distribution.png", dpi=160)
    plt.close()

    print(f"Figures saved in: {FIGURE_DIR}")

if __name__ == "__main__":
    run_eda()
