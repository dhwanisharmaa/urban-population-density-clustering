import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    LeaveOneOut
)

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree
)

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)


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
    / "classification"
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

# Features required by the project:
# Population and Area

X = df[
    [
        "Population",
        "Area_km2"
    ]
]

# Target:
# Density Class = Low / Medium / High

y = df["Density_Class"]

labels = [
    "Low",
    "Medium",
    "High"
]


# ============================================================
# 4. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\n==========================================")
print("TRAIN / TEST SPLIT")
print("==========================================")

print(
    "Training observations:",
    len(X_train)
)

print(
    "Testing observations :",
    len(X_test)
)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())


# ============================================================
# 5. CREATE CART MODEL
# ============================================================

cart = DecisionTreeClassifier(
    criterion="gini",
    random_state=42,
    max_depth=3
)


# ============================================================
# 6. TRAIN CART
# ============================================================

cart.fit(
    X_train,
    y_train
)


# ============================================================
# 7. PREDICTIONS
# ============================================================

y_pred = cart.predict(
    X_test
)


# ============================================================
# 8. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

print(
    pd.DataFrame(
        cm,
        index=[
            f"Actual {label}"
            for label in labels
        ],
        columns=[
            f"Predicted {label}"
            for label in labels
        ]
    )
)


# ============================================================
# 9. CART PERFORMANCE
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)


print("\n==========================================")
print("CART PERFORMANCE")
print("==========================================")

print(
    f"Accuracy : {accuracy:.4f}"
    f" ({accuracy * 100:.2f}%)"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall   : {recall:.4f}"
)

print(
    f"F1 Score : {f1:.4f}"
)


# ============================================================
# 10. CLASSIFICATION REPORT
# ============================================================

print("\n==========================================")
print("CLASSIFICATION REPORT")
print("==========================================")

report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    zero_division=0
)

print(report)


# ============================================================
# 11. SAVE CLASSIFICATION REPORT
# ============================================================

report_dict = classification_report(
    y_test,
    y_pred,
    labels=labels,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(
    report_dict
).transpose()

report_df.to_csv(
    OUTPUT_DIR
    / "classification_report.csv"
)


# ============================================================
# 12. SAVE CONFUSION MATRIX
# ============================================================

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.to_csv(
    OUTPUT_DIR
    / "confusion_matrix.csv"
)


# ============================================================
# 13. SAVE CART METRICS
# ============================================================

metrics_df = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Weighted Precision",
        "Weighted Recall",
        "Weighted F1"
    ],
    "Value": [
        accuracy,
        precision,
        recall,
        f1
    ]
})

metrics_df.to_csv(
    OUTPUT_DIR
    / "cart_metrics.csv",
    index=False
)


# ============================================================
# 14. SAVE HOLDOUT PREDICTIONS
# ============================================================

prediction_df = X_test.copy()

prediction_df["Actual_Class"] = y_test.values

prediction_df["Predicted_Class"] = y_pred

prediction_df.to_csv(
    OUTPUT_DIR
    / "cart_predictions.csv",
    index=False
)


# ============================================================
# 15. CONFUSION MATRIX GRAPH
# ============================================================

plt.figure(
    figsize=(8, 7)
)

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "CART Confusion Matrix"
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

# Add values inside cells

for i in range(len(labels)):

    for j in range(len(labels)):

        plt.text(
            j,
            i,
            cm[i, j],
            horizontalalignment="center",
            verticalalignment="center"
        )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "confusion_matrix.png",
    dpi=300
)

plt.close()


# ============================================================
# 16. DECISION TREE VISUALIZATION
# ============================================================

plt.figure(
    figsize=(16, 9)
)

plot_tree(
    cart,
    feature_names=[
        "Population",
        "Area_km2"
    ],
    class_names=labels,
    filled=True,
    rounded=True,
    fontsize=10
)

plt.title(
    "CART Decision Tree — Density Classification"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "cart_decision_tree.png",
    dpi=300
)

plt.close()


# ============================================================
# 17. FEATURE IMPORTANCE
# ============================================================

feature_importance_df = pd.DataFrame({
    "Feature": [
        "Population",
        "Area_km2"
    ],
    "Importance": cart.feature_importances_
})

print("\n==========================================")
print("FEATURE IMPORTANCE")
print("==========================================")

print(
    feature_importance_df.to_string(
        index=False
    )
)

feature_importance_df.to_csv(
    OUTPUT_DIR
    / "feature_importance.csv",
    index=False
)


# ============================================================
# 18. FEATURE IMPORTANCE GRAPH
# ============================================================

plt.figure(
    figsize=(8, 6)
)

plt.bar(
    feature_importance_df["Feature"],
    feature_importance_df["Importance"]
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

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "feature_importance.png",
    dpi=300
)

plt.close()


# ============================================================
# 19. LEAVE-ONE-OUT CROSS-VALIDATION
# ============================================================

print("\n==========================================")
print("LEAVE-ONE-OUT CROSS-VALIDATION")
print("==========================================")

loo = LeaveOneOut()

loo_actual = []

loo_predicted = []


for train_index, test_index in loo.split(X):

    # Split the dataset for this LOOCV iteration

    X_train_loo = X.iloc[train_index]

    X_test_loo = X.iloc[test_index]

    y_train_loo = y.iloc[train_index]

    y_test_loo = y.iloc[test_index]


    # Create a fresh CART model

    loo_cart = DecisionTreeClassifier(
        criterion="gini",
        random_state=42,
        max_depth=3
    )


    # Train

    loo_cart.fit(
        X_train_loo,
        y_train_loo
    )


    # Predict the one left-out observation

    prediction = loo_cart.predict(
        X_test_loo
    )[0]


    # Store actual and predicted values

    loo_actual.append(
        y_test_loo.iloc[0]
    )

    loo_predicted.append(
        prediction
    )


# ============================================================
# 20. LOOCV ACCURACY
# ============================================================

loo_accuracy = accuracy_score(
    loo_actual,
    loo_predicted
)

print(
    f"LOOCV Accuracy: "
    f"{loo_accuracy:.4f}"
    f" ({loo_accuracy * 100:.2f}%)"
)


# ============================================================
# 21. LOOCV CONFUSION MATRIX
# ============================================================

loo_cm = confusion_matrix(
    loo_actual,
    loo_predicted,
    labels=labels
)

print("\nLOOCV Confusion Matrix:")

print(
    pd.DataFrame(
        loo_cm,
        index=[
            f"Actual {label}"
            for label in labels
        ],
        columns=[
            f"Predicted {label}"
            for label in labels
        ]
    )
)


# ============================================================
# 22. LOOCV CLASSIFICATION REPORT
# ============================================================

loo_report = classification_report(
    loo_actual,
    loo_predicted,
    labels=labels,
    zero_division=0
)

print("\nLOOCV Classification Report:")

print(
    loo_report
)


# ============================================================
# 23. SAVE LOOCV PREDICTIONS
# ============================================================

loo_predictions_df = df[
    [
        "City",
        "Year",
        "Region",
        "Population",
        "Area_km2",
        "Density",
        "Density_Class"
    ]
].copy()


loo_predictions_df[
    "LOOCV_Predicted_Class"
] = loo_predicted


loo_predictions_df[
    "Correct"
] = (
    loo_predictions_df["Density_Class"]
    ==
    loo_predictions_df["LOOCV_Predicted_Class"]
)


loo_predictions_df.to_csv(
    OUTPUT_DIR
    / "loocv_predictions.csv",
    index=False
)


# ============================================================
# 24. SAVE LOOCV METRICS
# ============================================================

loo_metrics_df = pd.DataFrame({
    "Metric": [
        "LOOCV Accuracy"
    ],
    "Value": [
        loo_accuracy
    ]
})

loo_metrics_df.to_csv(
    OUTPUT_DIR
    / "loocv_metrics.csv",
    index=False
)


# ============================================================
# 25. LOOCV CONFUSION MATRIX GRAPH
# ============================================================

plt.figure(
    figsize=(8, 7)
)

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


for i in range(len(labels)):

    for j in range(len(labels)):

        plt.text(
            j,
            i,
            loo_cm[i, j],
            horizontalalignment="center",
            verticalalignment="center"
        )


plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "loocv_confusion_matrix.png",
    dpi=300
)

plt.close()


# ============================================================
# 26. FINAL OUTPUT MESSAGE
# ============================================================

print("\n==========================================")
print("CART CLASSIFICATION COMPLETE")
print("==========================================")

print("\nHoldout evaluation files:")

print(
    "✓ outputs/classification/"
    "classification_report.csv"
)

print(
    "✓ outputs/classification/"
    "confusion_matrix.csv"
)

print(
    "✓ outputs/classification/"
    "cart_metrics.csv"
)

print(
    "✓ outputs/classification/"
    "cart_predictions.csv"
)

print(
    "✓ outputs/classification/"
    "confusion_matrix.png"
)

print(
    "✓ outputs/classification/"
    "cart_decision_tree.png"
)

print(
    "✓ outputs/classification/"
    "feature_importance.csv"
)

print(
    "✓ outputs/classification/"
    "feature_importance.png"
)


print("\nLOOCV evaluation files:")

print(
    "✓ outputs/classification/"
    "loocv_predictions.csv"
)

print(
    "✓ outputs/classification/"
    "loocv_metrics.csv"
)

print(
    "✓ outputs/classification/"
    "loocv_confusion_matrix.png"
)

print("\n==========================================")
print("IMPORTANT:")
print("The dataset contains only 11 observations.")
print("Therefore, CART results are exploratory")
print("and should not be treated as generalizable.")
print("==========================================")