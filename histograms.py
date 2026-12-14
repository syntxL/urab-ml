import pandas as pd
import matplotlib.pyplot as plt

before = pd.read_csv("urbandata.csv")
after = pd.read_csv("urbandata_cleaned.csv")

for data, title, filename in [
    (before, "Before Cleaning", "histogram_before.png"),
    (after, "After Cleaning", "histogram_after.png")
]:
    plt.figure(figsize=(2.72, 1.92))

    plt.hist(
        data["material_flexibility"],
        bins=range(20, 101, 5),
        color="#397BB2",
        edgecolor="white"
    )

    plt.title(title, fontsize=11, fontweight="bold")
    plt.xlabel("Material Flexibility", fontsize=9)
    plt.ylabel("Frequency", fontsize=9)
    plt.xticks([20, 40, 60, 80, 100], fontsize=8)
    plt.yticks(fontsize=8)
    plt.xlim(20, 100)
    plt.tight_layout()

    plt.savefig(filename, dpi=600)
    plt.close()