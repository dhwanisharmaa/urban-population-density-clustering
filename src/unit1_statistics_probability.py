import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import skew, kurtosis


# ============================================================
# 1. FILE PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "delhi_mumbai_2011.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "statistics"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("Dataset loaded successfully.")
print("Shape:", df.shape)


# ============================================================
# 3. SELECT DENSITY
# ============================================================

density = df["Density"]


# ============================================================
# 4. DESCRIPTIVE STATISTICS
# ============================================================

mean_value = density.mean()
median_value = density.median()
min_value = density.min()
max_value = density.max()
range_value = max_value - min_value

std_value = density.std()
variance_value = density.var()

q1 = density.quantile(0.25)
q3 = density.quantile(0.75)
iqr = q3 - q1

skewness_value = skew(
    density,
    bias=False
)

kurtosis_value = kurtosis(
    density,
    bias=False
)

cv = (
    std_value / mean_value
) * 100


# ============================================================
# 5. MODE
# ============================================================

mode_values = density.mode()

if len(mode_values) == 0:
    mode_result = "No mode"
elif len(mode_values) == len(density):
    mode_result = "No unique mode"
else:
    mode_result = ", ".join(
        f"{value:.2f}"
        for value in mode_values
    )


# ============================================================
# 6. PRINT STATISTICS
# ============================================================

print("\n==========================================")
print("DESCRIPTIVE STATISTICS")
print("==========================================")

print(f"Mean              : {mean_value:.2f}")
print(f"Median            : {median_value:.2f}")
print(f"Minimum           : {min_value:.2f}")
print(f"Maximum           : {max_value:.2f}")
print(f"Range             : {range_value:.2f}")
print(f"Standard Deviation: {std_value:.2f}")
print(f"Variance          : {variance_value:.2f}")
print(f"Q1                : {q1:.2f}")
print(f"Q3                : {q3:.2f}")
print(f"IQR               : {iqr:.2f}")
print(f"Skewness          : {skewness_value:.2f}")
print(f"Kurtosis          : {kurtosis_value:.2f}")
print(f"Coefficient Var.  : {cv:.2f}%")
print(f"Mode              : {mode_result}")


# ============================================================
# 7. PROBABILITY OF DENSITY CLASSES
# ============================================================

class_counts = (
    df["Density_Class"]
    .value_counts()
)

class_probabilities = (
    class_counts / len(df)
) * 100


print("\n==========================================")
print("DENSITY CLASS PROBABILITIES")
print("==========================================")

for density_class in ["Low", "Medium", "High"]:

    count = class_counts.get(
        density_class,
        0
    )

    probability = class_probabilities.get(
        density_class,
        0
    )

    print(
        f"P({density_class}) = "
        f"{count}/{len(df)} = "
        f"{probability:.2f}%"
    )


# ============================================================
# 8. CONDITIONAL PROBABILITY
# ============================================================

# P(High | Delhi)
delhi_data = df[
    df["City"] == "Delhi"
]

mumbai_data = df[
    df["City"] == "Mumbai"
]

p_high_given_delhi = (
    (delhi_data["Density_Class"] == "High").sum()
    / len(delhi_data)
)

p_high_given_mumbai = (
    (mumbai_data["Density_Class"] == "High").sum()
    / len(mumbai_data)
)


# P(Delhi | High)
high_data = df[
    df["Density_Class"] == "High"
]

p_delhi_given_high = (
    (high_data["City"] == "Delhi").sum()
    / len(high_data)
)

# P(Mumbai | High)
p_mumbai_given_high = (
    (high_data["City"] == "Mumbai").sum()
    / len(high_data)
)


print("\n==========================================")
print("CONDITIONAL PROBABILITIES")
print("==========================================")

print(
    f"P(High | Delhi)  = "
    f"{p_high_given_delhi:.4f} "
    f"= {p_high_given_delhi * 100:.2f}%"
)

print(
    f"P(High | Mumbai) = "
    f"{p_high_given_mumbai:.4f} "
    f"= {p_high_given_mumbai * 100:.2f}%"
)

print(
    f"P(Delhi | High)  = "
    f"{p_delhi_given_high:.4f} "
    f"= {p_delhi_given_high * 100:.2f}%"
)

print(
    f"P(Mumbai | High) = "
    f"{p_mumbai_given_high:.4f} "
    f"= {p_mumbai_given_high * 100:.2f}%"
)


# ============================================================
# 9. SAVE STATISTICS TO CSV
# ============================================================

statistics = pd.DataFrame({
    "Statistic": [
        "Mean",
        "Median",
        "Minimum",
        "Maximum",
        "Range",
        "Standard Deviation",
        "Variance",
        "Q1",
        "Q3",
        "IQR",
        "Skewness",
        "Kurtosis",
        "Coefficient of Variation (%)"
    ],
    "Value": [
        mean_value,
        median_value,
        min_value,
        max_value,
        range_value,
        std_value,
        variance_value,
        q1,
        q3,
        iqr,
        skewness_value,
        kurtosis_value,
        cv
    ]
})

statistics.to_csv(
    OUTPUT_DIR / "descriptive_statistics.csv",
    index=False
)


# ============================================================
# 10. SAVE PROBABILITIES
# ============================================================

probability_df = pd.DataFrame({
    "Density_Class": [
        "Low",
        "Medium",
        "High"
    ],
    "Count": [
        class_counts.get("Low", 0),
        class_counts.get("Medium", 0),
        class_counts.get("High", 0)
    ],
    "Probability_Percent": [
        class_probabilities.get("Low", 0),
        class_probabilities.get("Medium", 0),
        class_probabilities.get("High", 0)
    ]
})

probability_df.to_csv(
    OUTPUT_DIR / "density_class_probabilities.csv",
    index=False
)


# ============================================================
# 11. SAVE CONDITIONAL PROBABILITIES
# ============================================================

conditional_df = pd.DataFrame({
    "Probability": [
        "P(High | Delhi)",
        "P(High | Mumbai)",
        "P(Delhi | High)",
        "P(Mumbai | High)"
    ],
    "Value": [
        p_high_given_delhi,
        p_high_given_mumbai,
        p_delhi_given_high,
        p_mumbai_given_high
    ],
    "Percentage": [
        p_high_given_delhi * 100,
        p_high_given_mumbai * 100,
        p_delhi_given_high * 100,
        p_mumbai_given_high * 100
    ]
})

conditional_df.to_csv(
    OUTPUT_DIR / "conditional_probabilities.csv",
    index=False
)


# ============================================================
# 12. GRAPH 1 — DENSITY DISTRIBUTION
# ============================================================

plt.figure(figsize=(10, 6))

plt.hist(
    density,
    bins=6,
    edgecolor="black"
)

plt.axvline(
    mean_value,
    linestyle="--",
    linewidth=2,
    label=f"Mean = {mean_value:.0f}"
)

plt.axvline(
    median_value,
    linestyle=":",
    linewidth=2,
    label=f"Median = {median_value:.0f}"
)

plt.xlabel("Population Density (people/km²)")
plt.ylabel("Frequency")
plt.title("Population Density Distribution — Delhi & Mumbai, 2011")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "density_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# 13. GRAPH 2 — DENSITY BY REGION
# ============================================================

plot_df = df.sort_values(
    "Density",
    ascending=False
)

plt.figure(figsize=(12, 7))

plt.bar(
    plot_df["Region"],
    plot_df["Density"]
)

plt.xlabel("Region")
plt.ylabel("Population Density (people/km²)")
plt.title("Population Density by Region — Delhi & Mumbai, 2011")

plt.xticks(
    rotation=45,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "density_by_region.png",
    dpi=300
)

plt.close()


# ============================================================
# 14. GRAPH 3 — DENSITY CLASS DISTRIBUTION
# ============================================================

class_order = [
    "Low",
    "Medium",
    "High"
]

class_values = [
    class_counts.get(
        category,
        0
    )
    for category in class_order
]

plt.figure(figsize=(8, 6))

plt.bar(
    class_order,
    class_values
)

plt.xlabel("Density Class")
plt.ylabel("Number of Regions")
plt.title("Density Class Distribution — 2011")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "density_class_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# 15. FINAL MESSAGE
# ============================================================

print("\n==========================================")
print("STATISTICS ANALYSIS COMPLETE")
print("==========================================")

print("\nFiles created:")

print(
    "✓ outputs/statistics/"
    "descriptive_statistics.csv"
)

print(
    "✓ outputs/statistics/"
    "density_class_probabilities.csv"
)

print(
    "✓ outputs/statistics/"
    "conditional_probabilities.csv"
)

print(
    "✓ outputs/statistics/"
    "density_distribution.png"
)

print(
    "✓ outputs/statistics/"
    "density_by_region.png"
)

print(
    "✓ outputs/statistics/"
    "density_class_distribution.png"
)