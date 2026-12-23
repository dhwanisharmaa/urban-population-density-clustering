import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "delhi_mumbai_2011.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "graphs"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_FILE)

print("Dataset loaded successfully.")
print("Shape:", df.shape)

density = df["Density"]


# ============================================================
# HELPER FUNCTION
# ============================================================

def find_column(df, possible_names):

    normalized = {
        str(column)
        .strip()
        .lower()
        .replace("_", "")
        .replace(" ", ""):
        column
        for column in df.columns
    }

    for name in possible_names:

        key = (
            name.lower()
            .replace("_", "")
            .replace(" ", "")
        )

        if key in normalized:
            return normalized[key]

    return None


# ============================================================
# ============================================================
#                    STATISTICS GRAPHS
# ============================================================
# ============================================================


# ============================================================
# 01 — DENSITY DISTRIBUTION
# ============================================================

mean_value = density.mean()
median_value = density.median()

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
    label=f"Mean = {mean_value:,.0f}"
)

plt.axvline(
    median_value,
    linestyle=":",
    linewidth=2,
    label=f"Median = {median_value:,.0f}"
)

plt.xlabel(
    "Population Density (people/km²)"
)

plt.ylabel(
    "Frequency"
)

plt.title(
    "Population Density Distribution — Delhi & Mumbai, 2011"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_density_distribution.png",
    dpi=300
)

plt.close()

print("✓ 01_density_distribution.png")


# ============================================================
# 02 — DENSITY BY REGION
# ============================================================

plot_df = df.sort_values(
    "Density",
    ascending=False
)

plt.figure(figsize=(13, 7))

plt.bar(
    plot_df["Region"],
    plot_df["Density"]
)

plt.xlabel(
    "Region"
)

plt.ylabel(
    "Population Density (people/km²)"
)

plt.title(
    "Population Density by Region — Delhi & Mumbai, 2011"
)

plt.xticks(
    rotation=45,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_density_by_region.png",
    dpi=300
)

plt.close()

print("✓ 02_density_by_region.png")


# ============================================================
# 03 — DENSITY CLASS DISTRIBUTION
# ============================================================

class_order = [
    "Low",
    "Medium",
    "High"
]

class_counts = (
    df["Density_Class"]
    .value_counts()
    .reindex(
        class_order,
        fill_value=0
    )
)

plt.figure(figsize=(8, 6))

plt.bar(
    class_order,
    class_counts.values
)

plt.xlabel(
    "Density Class"
)

plt.ylabel(
    "Number of Regions"
)

plt.title(
    "Density Class Distribution — 2011"
)

for i, value in enumerate(
    class_counts.values
):

    plt.text(
        i,
        value + 0.1,
        str(value),
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_density_class_distribution.png",
    dpi=300
)

plt.close()

print("✓ 03_density_class_distribution.png")


# ============================================================
# 04 — DENSITY CLASS PROBABILITY
# ============================================================

probabilities = (
    class_counts
    / len(df)
    * 100
)

plt.figure(figsize=(8, 6))

plt.bar(
    class_order,
    probabilities.values
)

plt.xlabel(
    "Density Class"
)

plt.ylabel(
    "Probability (%)"
)

plt.title(
    "Probability of Density Classes — 2011"
)

for i, value in enumerate(
    probabilities.values
):

    plt.text(
        i,
        value + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.ylim(
    0,
    max(probabilities.values) + 10
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "04_density_class_probability.png",
    dpi=300
)

plt.close()

print("✓ 04_density_class_probability.png")


# ============================================================
# 05 — CITY-WISE AVERAGE DENSITY
# ============================================================

city_density = (
    df.groupby("City")["Density"]
    .mean()
    .sort_values(
        ascending=False
    )
)

plt.figure(figsize=(8, 6))

plt.bar(
    city_density.index,
    city_density.values
)

plt.xlabel(
    "City"
)

plt.ylabel(
    "Average Population Density (people/km²)"
)

plt.title(
    "Average Population Density — Delhi vs Mumbai, 2011"
)

for i, value in enumerate(
    city_density.values
):

    plt.text(
        i,
        value + 500,
        f"{value:,.0f}",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "05_city_average_density.png",
    dpi=300
)

plt.close()

print("✓ 05_city_average_density.png")


# ============================================================
# ============================================================
#                    REGRESSION GRAPHS
# ============================================================
# ============================================================

REGRESSION_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "regression"
)


# ============================================================
# 06 — ACTUAL VS PREDICTED
# ============================================================

actual_predicted_file = (
    REGRESSION_DIR
    / "actual_vs_predicted.csv"
)

if actual_predicted_file.exists():

    regression_df = pd.read_csv(
        actual_predicted_file
    )

    print(
        "\nRegression actual/predicted columns:",
        list(regression_df.columns)
    )

    actual_col = find_column(
        regression_df,
        [
            "Actual",
            "Actual_Density",
            "ActualDensity",
            "y_actual"
        ]
    )

    predicted_col = find_column(
        regression_df,
        [
            "Predicted",
            "Predicted_Density",
            "PredictedDensity",
            "y_predicted"
        ]
    )

    if (
        actual_col is not None
        and predicted_col is not None
    ):

        actual = regression_df[
            actual_col
        ]

        predicted = regression_df[
            predicted_col
        ]

        plt.figure(figsize=(8, 7))

        plt.scatter(
            actual,
            predicted
        )

        minimum = min(
            actual.min(),
            predicted.min()
        )

        maximum = max(
            actual.max(),
            predicted.max()
        )

        plt.plot(
            [minimum, maximum],
            [minimum, maximum],
            linestyle="--",
            linewidth=2,
            label="Perfect Prediction"
        )

        plt.xlabel(
            "Actual Density"
        )

        plt.ylabel(
            "Predicted Density"
        )

        plt.title(
            "Actual vs Predicted Density — OLS"
        )

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "06_actual_vs_predicted.png",
            dpi=300
        )

        plt.close()

        print(
            "✓ 06_actual_vs_predicted.png"
        )

    else:

        print(
            "⚠ Could not identify Actual/Predicted columns."
        )


# ============================================================
# 07 — REGRESSION MODEL COMPARISON
# ============================================================

results_file = (
    REGRESSION_DIR
    / "regression_results.csv"
)

if results_file.exists():

    results = pd.read_csv(
        results_file
    )

    print(
        "\nRegression result columns:",
        list(results.columns)
    )

    model_col = find_column(
        results,
        [
            "Model",
            "Method",
            "Regression_Model"
        ]
    )

    rmse_col = find_column(
        results,
        [
            "RMSE",
            "Root_Mean_Squared_Error"
        ]
    )

    if (
        model_col is not None
        and rmse_col is not None
    ):

        plt.figure(figsize=(9, 6))

        plt.bar(
            results[model_col],
            results[rmse_col]
        )

        plt.xlabel(
            "Regression Model"
        )

        plt.ylabel(
            "RMSE"
        )

        plt.title(
            "Regression Model Comparison — RMSE"
        )

        plt.xticks(
            rotation=20
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "07_regression_model_comparison.png",
            dpi=300
        )

        plt.close()

        print(
            "✓ 07_regression_model_comparison.png"
        )

    else:

        print(
            "⚠ Could not identify model/RMSE columns."
        )


# ============================================================
# 08 — OLS RESIDUAL PLOT
# ============================================================

residual_file = (
    REGRESSION_DIR
    / "ols_residuals.csv"
)

if residual_file.exists():

    residual_df = pd.read_csv(
        residual_file
    )

    print(
        "\nResidual columns:",
        list(residual_df.columns)
    )

    residual_col = find_column(
        residual_df,
        [
            "Residual",
            "OLS_Residual",
            "Error"
        ]
    )

    fitted_col = find_column(
        residual_df,
        [
            "Predicted",
            "Predicted_Density",
            "Fitted",
            "Fitted_Values"
        ]
    )

    if (
        residual_col is not None
        and fitted_col is not None
    ):

        plt.figure(figsize=(9, 6))

        plt.scatter(
            residual_df[fitted_col],
            residual_df[residual_col]
        )

        plt.axhline(
            0,
            linestyle="--",
            linewidth=2
        )

        plt.xlabel(
            "Predicted Density"
        )

        plt.ylabel(
            "Residual"
        )

        plt.title(
            "OLS Residual Plot"
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "08_ols_residual_plot.png",
            dpi=300
        )

        plt.close()

        print(
            "✓ 08_ols_residual_plot.png"
        )

    else:

        print(
            "⚠ Could not identify residual/fitted columns."
        )


# ============================================================
# 09 — POPULATION VS DENSITY — LINEAR REGRESSION
# ============================================================
#
# THIS IS THE NEW NORMAL 2D REGRESSION GRAPH.
#
# X = Population
# Y = Density
# Dots = Actual observations
# Line = Linear regression line
#
# ============================================================

X = df[
    ["Population"]
]

y = df[
    "Density"
]

regression_model = LinearRegression()

regression_model.fit(
    X,
    y
)

predicted_density = (
    regression_model.predict(X)
)

slope = regression_model.coef_[0]

intercept = regression_model.intercept_

r_squared = regression_model.score(
    X,
    y
)

plt.figure(figsize=(11, 7))

plt.scatter(
    df["Population"],
    df["Density"],
    s=70,
    label="Observed Regions"
)

# Regression line
sort_index = np.argsort(
    df["Population"].values
)

sorted_population = (
    df["Population"].values[
        sort_index
    ]
)

sorted_predictions = (
    predicted_density[
        sort_index
    ]
)

plt.plot(
    sorted_population,
    sorted_predictions,
    linewidth=2.5,
    label="Linear Regression Line"
)

# Add region labels
for _, row in df.iterrows():

    plt.annotate(
        row["Region"],
        (
            row["Population"],
            row["Density"]
        ),
        fontsize=8,
        xytext=(5, 5),
        textcoords="offset points"
    )

plt.xlabel(
    "Population"
)

plt.ylabel(
    "Population Density (people/km²)"
)

plt.title(
    "Population vs Population Density — Linear Regression"
)

equation = (
    f"Density = {intercept:,.2f} "
    f"+ {slope:.6f} × Population"
)

plt.text(
    0.03,
    0.95,
    equation,
    transform=plt.gca().transAxes,
    fontsize=10,
    verticalalignment="top"
)

plt.text(
    0.03,
    0.90,
    f"R² = {r_squared:.4f}",
    transform=plt.gca().transAxes,
    fontsize=10,
    verticalalignment="top"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "09_population_density_regression.png",
    dpi=300
)

plt.close()

print(
    "✓ 09_population_density_regression.png"
)


# ============================================================
# ============================================================
#                    CLUSTERING GRAPHS
# ============================================================
# ============================================================

CLUSTERING_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "clustering"
)


# ============================================================
# LOAD CLUSTER EVALUATION
# ============================================================

evaluation_file = (
    CLUSTERING_DIR
    / "kmeans_evaluation.csv"
)

if evaluation_file.exists():

    evaluation = pd.read_csv(
        evaluation_file
    )

    print(
        "\nClustering evaluation columns:",
        list(evaluation.columns)
    )

    k_col = find_column(
        evaluation,
        [
            "K",
            "Clusters",
            "Number_of_Clusters",
            "NumberClusters"
        ]
    )

    inertia_col = find_column(
        evaluation,
        [
            "Inertia",
            "Within_Cluster_Sum_of_Squares",
            "WCSS"
        ]
    )

    silhouette_col = find_column(
        evaluation,
        [
            "Silhouette",
            "Silhouette_Score",
            "SilhouetteScore"
        ]
    )

    # --------------------------------------------------------
    # FALLBACK: find columns by keywords
    # --------------------------------------------------------

    if inertia_col is None:

        for column in evaluation.columns:

            if "inertia" in column.lower():

                inertia_col = column

                break

    if silhouette_col is None:

        for column in evaluation.columns:

            lower = column.lower()

            if (
                "silhouette" in lower
                or "sil" in lower
            ):

                silhouette_col = column

                break

    if k_col is None:

        for column in evaluation.columns:

            if column.lower().strip() == "k":

                k_col = column

                break

    print(
        "\nDetected clustering columns:"
    )

    print(
        "K:",
        k_col
    )

    print(
        "Inertia:",
        inertia_col
    )

    print(
        "Silhouette:",
        silhouette_col
    )


    # ========================================================
    # 10 — ELBOW METHOD
    # ========================================================

    if (
        k_col is not None
        and inertia_col is not None
    ):

        plt.figure(figsize=(9, 6))

        plt.plot(
            evaluation[k_col],
            evaluation[inertia_col],
            marker="o"
        )

        plt.xlabel(
            "Number of Clusters (K)"
        )

        plt.ylabel(
            "Inertia"
        )

        plt.title(
            "Elbow Method for K-Means"
        )

        plt.xticks(
            evaluation[k_col]
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "10_elbow_method.png",
            dpi=300
        )

        plt.close()

        print(
            "✓ 10_elbow_method.png"
        )

    else:

        print(
            "⚠ Could not create elbow graph."
        )


    # ========================================================
    # 11 — SILHOUETTE SCORE
    # ========================================================

    if (
        k_col is not None
        and silhouette_col is not None
    ):

        plt.figure(figsize=(9, 6))

        plt.plot(
            evaluation[k_col],
            evaluation[silhouette_col],
            marker="o"
        )

        plt.xlabel(
            "Number of Clusters (K)"
        )

        plt.ylabel(
            "Silhouette Score"
        )

        plt.title(
            "Silhouette Score for K-Means"
        )

        plt.xticks(
            evaluation[k_col]
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "11_silhouette_scores.png",
            dpi=300
        )

        plt.close()

        print(
            "✓ 11_silhouette_scores.png"
        )

    else:

        print(
            "⚠ Could not create silhouette graph."
        )


# ============================================================
# 12 — K-MEANS CLUSTERS
# ============================================================

clustered_file = (
    CLUSTERING_DIR
    / "kmeans_clustered_data.csv"
)

if clustered_file.exists():

    cluster_df = pd.read_csv(
        clustered_file
    )

    features = [
        "Population",
        "Area_km2",
        "Density"
    ]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        cluster_df[features]
    )

    kmeans = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=20
    )

    clusters = kmeans.fit_predict(
        X_scaled
    )

    plt.figure(figsize=(11, 7))

    for cluster in sorted(
        np.unique(clusters)
    ):

        mask = clusters == cluster

        plt.scatter(
            cluster_df.loc[
                mask,
                "Area_km2"
            ],
            cluster_df.loc[
                mask,
                "Density"
            ],
            label=f"Cluster {cluster}"
        )

    for _, row in cluster_df.iterrows():

        plt.annotate(
            row["Region"],
            (
                row["Area_km2"],
                row["Density"]
            ),
            fontsize=8,
            xytext=(5, 5),
            textcoords="offset points"
        )

    plt.xlabel(
        "Area (km²)"
    )

    plt.ylabel(
        "Population Density (people/km²)"
    )

    plt.title(
        "K-Means Clustering — Area vs Density"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "12_kmeans_clusters.png",
        dpi=300
    )

    plt.close()

    print(
        "✓ 12_kmeans_clusters.png"
    )


# ============================================================
# 13 — POPULATION VS DENSITY
# ============================================================

plt.figure(figsize=(11, 7))

for city in df["City"].unique():

    city_data = df[
        df["City"] == city
    ]

    plt.scatter(
        city_data["Population"],
        city_data["Density"],
        label=city
    )

    for _, row in city_data.iterrows():

        plt.annotate(
            row["Region"],
            (
                row["Population"],
                row["Density"]
            ),
            fontsize=8,
            xytext=(5, 5),
            textcoords="offset points"
        )

plt.xlabel(
    "Population"
)

plt.ylabel(
    "Population Density (people/km²)"
)

plt.title(
    "Population vs Population Density"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "13_population_vs_density.png",
    dpi=300
)

plt.close()

print(
    "✓ 13_population_vs_density.png"
)


# ============================================================
# 14 — AREA VS POPULATION
# ============================================================

plt.figure(figsize=(11, 7))

for city in df["City"].unique():

    city_data = df[
        df["City"] == city
    ]

    plt.scatter(
        city_data["Area_km2"],
        city_data["Population"],
        label=city
    )

    for _, row in city_data.iterrows():

        plt.annotate(
            row["Region"],
            (
                row["Area_km2"],
                row["Population"]
            ),
            fontsize=8,
            xytext=(5, 5),
            textcoords="offset points"
        )

plt.xlabel(
    "Area (km²)"
)

plt.ylabel(
    "Population"
)

plt.title(
    "Area vs Population — Delhi & Mumbai"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "14_area_vs_population.png",
    dpi=300
)

plt.close()

print(
    "✓ 14_area_vs_population.png"
)


# ============================================================
# ============================================================
#                       CART GRAPHS
# ============================================================
# ============================================================

CLASSIFICATION_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "classification"
)


# ============================================================
# 15 — CART HOLDOUT CONFUSION MATRIX
# ============================================================

cm_file = (
    CLASSIFICATION_DIR
    / "confusion_matrix.csv"
)

if cm_file.exists():

    cm_df = pd.read_csv(
        cm_file,
        index_col=0
    )

    cm = cm_df.values

    labels = cm_df.index.tolist()

    plt.figure(figsize=(8, 7))

    plt.imshow(
        cm,
        interpolation="nearest"
    )

    plt.title(
        "CART Confusion Matrix — Holdout Test"
    )

    plt.colorbar()

    plt.xticks(
        range(len(labels)),
        labels
    )

    plt.yticks(
        range(len(labels)),
        labels
    )

    plt.xlabel(
        "Predicted Class"
    )

    plt.ylabel(
        "Actual Class"
    )

    for i in range(
        len(labels)
    ):

        for j in range(
            len(labels)
        ):

            plt.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "15_cart_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print(
        "✓ 15_cart_confusion_matrix.png"
    )


# ============================================================
# 16 — CART DECISION TREE
# ============================================================

tree_file = (
    CLASSIFICATION_DIR
    / "cart_decision_tree.png"
)

if tree_file.exists():

    import shutil

    shutil.copy(
        tree_file,
        OUTPUT_DIR
        / "16_cart_decision_tree.png"
    )

    print(
        "✓ 16_cart_decision_tree.png"
    )


# ============================================================
# 17 — CART FEATURE IMPORTANCE
# ============================================================

importance_file = (
    CLASSIFICATION_DIR
    / "feature_importance.csv"
)

if importance_file.exists():

    importance_df = pd.read_csv(
        importance_file
    )

    plt.figure(figsize=(8, 6))

    plt.bar(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    plt.xlabel(
        "Feature"
    )

    plt.ylabel(
        "Importance"
    )

    plt.title(
        "CART Feature Importance"
    )

    for i, value in enumerate(
        importance_df["Importance"]
    ):

        plt.text(
            i,
            value + 0.02,
            f"{value:.2f}",
            ha="center"
        )

    plt.ylim(
        0,
        max(
            importance_df["Importance"]
        ) + 0.15
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "17_cart_feature_importance.png",
        dpi=300
    )

    plt.close()

    print(
        "✓ 17_cart_feature_importance.png"
    )


# ============================================================
# 18 — CART LOOCV CONFUSION MATRIX
# ============================================================

loo_predictions_file = (
    CLASSIFICATION_DIR
    / "loocv_predictions.csv"
)

if loo_predictions_file.exists():

    loo_df = pd.read_csv(
        loo_predictions_file
    )

    labels = [
        "Low",
        "Medium",
        "High"
    ]

    loo_cm = confusion_matrix(
        loo_df["Density_Class"],
        loo_df["LOOCV_Predicted_Class"],
        labels=labels
    )

    plt.figure(figsize=(8, 7))

    plt.imshow(
        loo_cm,
        interpolation="nearest"
    )

    plt.title(
        "CART LOOCV Confusion Matrix"
    )

    plt.colorbar()

    plt.xticks(
        range(len(labels)),
        labels
    )

    plt.yticks(
        range(len(labels)),
        labels
    )

    plt.xlabel(
        "Predicted Class"
    )

    plt.ylabel(
        "Actual Class"
    )

    for i in range(
        len(labels)
    ):

        for j in range(
            len(labels)
        ):

            plt.text(
                j,
                i,
                loo_cm[i, j],
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "18_cart_loocv_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print(
        "✓ 18_cart_loocv_confusion_matrix.png"
    )


# ============================================================
# FINAL
# ============================================================

print(
    "\n=========================================="
)

print(
    "ALL PROJECT GRAPHS GENERATED"
)

print(
    "=========================================="
)

print(
    "\nSaved in:"
)

print(
    OUTPUT_DIR
)

print(
    "\nAvailable graph files:"
)

for file in sorted(
    OUTPUT_DIR.glob("*.png")
):

    print(
        "✓",
        file.name
    )

print(
    "\n=========================================="
)