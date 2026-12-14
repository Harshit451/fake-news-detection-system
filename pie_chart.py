import matplotlib.pyplot as plt
import pandas as pd

# Load datasets
fake = pd.read_csv("dataset/Fake.csv")
true = pd.read_csv("dataset/True.csv")

# Count records
fake_count = len(fake)
true_count = len(true)

# Data
labels = ["Fake News", "Real News"]
sizes = [fake_count, true_count]

# Pie chart
fig, ax = plt.subplots(figsize=(7, 7))

ax.pie(
    sizes,
    labels=labels,
    autopct="%1.1f%%",
    startangle=90,
    textprops={"color": "white", "fontsize": 13},
)

# Dark background, so the white labels and the white text stay visible
fig.patch.set_facecolor("black")
ax.set_facecolor("black")

ax.set_title(
    "Fake vs Real News Distribution",
    color="white",
    fontsize=16,
)

plt.tight_layout()

# Save with the same dark background as the figure
plt.savefig(
    "fake_real_pie_chart.png",
    dpi=300,
    facecolor="black",
)

plt.show()
