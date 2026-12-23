import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, BayesianRidge
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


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
    / "regression"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("Dataset loaded successfully.")
print("Shape:", df.shape)


# ============================================================
# 3. FEATURES AND TARGET
# ============================================================

X = df[
    [
        "Population",
        "Area_km2"
    ]
]

y = df["Density"]


# ============================================================
# 4. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)


print("\n==========================================")
print("TRAIN / TEST SPLIT")
print("==========================================")

print("Training observations:", len(X_train))
print("Testing observations :", len(X_test))


# ============================================================
# 5. MODEL DEFINITIONS
# ============================================================

models = {

    "OLS": LinearRegression(),

    "Ridge": Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            Ridge(alpha=1.0)
        )
    ]),

    "Bayesian": Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            BayesianRidge()
        )
    ])
}


# ============================================================
# 6. TRAIN MODELS
# ============================================================

results = []

predictions = {}

for name, model in models.items():

    print(
        f"\nTraining {name} Regression..."
    )

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(
        X_test
    )

    predictions[name] = y_pred

    mse = mean_squared_error(
        y_test,
        y_pred
    )

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    r2 = r2_score(
        y_test,
        y_pred
    )

    results.append({
        "Model": name,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    })


# ============================================================
# 7. RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    results
)


print("\n==========================================")
print("REGRESSION RESULTS")
print("==========================================")

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# 8. SAVE RESULTS
# ============================================================

results_df.to_csv(
    OUTPUT_DIR
    / "regression_results.csv",
    index=False
)


# ============================================================
# 9. OLS COEFFICIENTS
# ============================================================

ols_model = models["OLS"]

print("\n==========================================")
print("OLS MODEL")
print("==========================================")

print(
    f"Intercept: "
    f"{ols_model.intercept_:.4f}"
)

print(
    f"Population coefficient: "
    f"{ols_model.coef_[0]:.8f}"
)

print(
    f"Area coefficient: "
    f"{ols_model.coef_[1]:.4f}"
)


# ============================================================
# 10. SAVE OLS COEFFICIENTS
# ============================================================

coefficients_df = pd.DataFrame({
    "Feature": [
        "Intercept",
        "Population",
        "Area_km2"
    ],
    "Coefficient": [
        ols_model.intercept_,
        ols_model.coef_[0],
        ols_model.coef_[1]
    ]
})

coefficients_df.to_csv(
    OUTPUT_DIR
    / "ols_coefficients.csv",
    index=False
)


# ============================================================
# 11. ACTUAL VS PREDICTED — OLS
# ============================================================

plt.figure(
    figsize=(8, 6)
)

plt.scatter(
    y_test,
    predictions["OLS"],
    s=80
)

# Perfect prediction line
min_value = min(
    y_test.min(),
    predictions["OLS"].min()
)

max_value = max(
    y_test.max(),
    predictions["OLS"].max()
)

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.xlabel(
    "Actual Density"
)

plt.ylabel(
    "Predicted Density"
)

plt.title(
    "OLS: Actual vs Predicted Density"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "ols_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# ============================================================
# 12. MODEL COMPARISON GRAPH
# ============================================================

plt.figure(
    figsize=(9, 6)
)

plt.bar(
    results_df["Model"],
    results_df["R2"]
)

plt.xlabel(
    "Regression Model"
)

plt.ylabel(
    "R² Score"
)

plt.title(
    "Regression Model Comparison"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "regression_model_comparison.png",
    dpi=300
)

plt.close()


# ============================================================
# 13. ACTUAL VS PREDICTED TABLE
# ============================================================

comparison_df = pd.DataFrame({
    "Actual": y_test.values,

    "OLS_Predicted":
        predictions["OLS"],

    "Ridge_Predicted":
        predictions["Ridge"],

    "Bayesian_Predicted":
        predictions["Bayesian"]
})

comparison_df.to_csv(
    OUTPUT_DIR
    / "actual_vs_predicted.csv",
    index=False
)


# ============================================================
# 14. RESIDUALS — OLS
# ============================================================

ols_residuals = (
    y_test.values
    - predictions["OLS"]
)

residual_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions["OLS"],
    "Residual": ols_residuals
})

residual_df.to_csv(
    OUTPUT_DIR
    / "ols_residuals.csv",
    index=False
)


# ============================================================
# 15. RESIDUAL PLOT
# ============================================================

plt.figure(
    figsize=(8, 6)
)

plt.scatter(
    predictions["OLS"],
    ols_residuals,
    s=80
)

plt.axhline(
    0,
    linestyle="--"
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
    OUTPUT_DIR
    / "ols_residual_plot.png",
    dpi=300
)

plt.close()


# ============================================================
# 16. FINAL MESSAGE
# ============================================================

print("\n==========================================")
print("REGRESSION ANALYSIS COMPLETE")
print("==========================================")

print("\nFiles created:")

print(
    "✓ outputs/regression/"
    "regression_results.csv"
)

print(
    "✓ outputs/regression/"
    "ols_coefficients.csv"
)

print(
    "✓ outputs/regression/"
    "actual_vs_predicted.csv"
)

print(
    "✓ outputs/regression/"
    "ols_residuals.csv"
)

print(
    "✓ outputs/regression/"
    "ols_actual_vs_predicted.png"
)

print(
    "✓ outputs/regression/"
    "regression_model_comparison.png"
)

print(
    "✓ outputs/regression/"
    "ols_residual_plot.png"
)