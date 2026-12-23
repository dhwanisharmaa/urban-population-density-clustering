# Urban Population Density Clustering
### A Comparative Machine Learning Study of Delhi and Mumbai (2001–2011)

![Python](https://img.shields.io/badge/Python-3.9-blue?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)
![Scikit Learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Overview

Urban population density plays a significant role in infrastructure planning, resource allocation, transportation, housing and sustainable urban development.

This project presents a comparative machine learning study of population density patterns across Delhi and Mumbai using census-based demographic data from 2001 and 2011.

The research integrates statistical analysis, supervised learning, unsupervised learning, dimensionality reduction, probabilistic modelling and ensemble learning to investigate spatial and temporal patterns of urban population distribution.

## Research Objectives

- Analyse population density patterns across Delhi and Mumbai.
- Investigate changes in urban density between 2001 and 2011.
- Identify distinct demographic clusters using unsupervised learning.
- Evaluate regression models for population density estimation.
- Classify regions into different population density categories.
- Investigate temporal transitions between density classes.
- Compare traditional machine learning and ensemble learning approaches.

## Dataset

The project uses census-based demographic datasets for Delhi and Mumbai.

| Feature | Description |
|---|---|
| City | Delhi or Mumbai |
| Year | 2001 or 2011 |
| Region | Administrative region |
| Population | Total regional population |
| Area_km2 | Geographical area in square kilometres |
| Density | Population per square kilometre |
| Density_Class | Low, Medium or High density |

Population density is calculated as:

$$
Population\ Density = \frac{Population}{Area\ (km^2)}
$$

Processed datasets are available in the `data/processed/` directory.

## Machine Learning Methodology

| Module | Techniques |
|---|---|
| Statistical Analysis | Descriptive statistics, probability, conditional probability |
| Regression | Ordinary Least Squares, Ridge Regression, Bayesian Regression |
| Clustering | K-Means, Hierarchical Clustering |
| Dimensionality Reduction | Principal Component Analysis, Factor Analysis |
| Probabilistic Clustering | Gaussian Mixture Models, Expectation-Maximisation |
| Temporal Modelling | Density-state transitions and Markov-based analysis |
| Classification | CART Decision Trees |
| Ensemble Learning | Random Forest, Gradient Boosting |
| Model Evaluation | Silhouette Score, RMSE, MAE, R², Confusion Matrix, ROC-AUC, Cross-Validation |

## Research Workflow

```mermaid
graph TD
    A[Census Data] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Statistical Analysis]
    C --> E[Regression]
    C --> F[Clustering and PCA]
    C --> G[Temporal Analysis]
    C --> H[Classification and Ensemble Learning]
    D --> I[Model Evaluation]
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J[Urban Density Analysis]
```

## Results and Visualisations

### 1. Exploratory Data Analysis

Statistical analysis examines population density distributions, regional variation and density-class probabilities.

<p align="center">
  <img src="outputs/statistics/density_distribution.png" width="48%" alt="Density distribution"/>
  <img src="outputs/statistics/density_by_region.png" width="48%" alt="Regional density"/>
</p>

### 2. Regression Analysis

Ordinary Least Squares, Ridge Regression and Bayesian Regression are evaluated to investigate the relationship between population, geographical area and population density.

<p align="center">
  <img src="outputs/regression/regression_model_comparison.png" width="48%" alt="Regression comparison"/>
  <img src="outputs/regression/ols_actual_vs_predicted.png" width="48%" alt="Actual versus predicted"/>
</p>

### 3. K-Means Clustering

The Elbow Method and Silhouette Analysis are used to evaluate suitable cluster configurations and identify demographic patterns.

<p align="center">
  <img src="outputs/clustering/elbow_method.png" width="48%" alt="Elbow method"/>
  <img src="outputs/clustering/silhouette_scores.png" width="48%" alt="Silhouette analysis"/>
</p>

<p align="center">
  <img src="outputs/clustering/kmeans_clusters.png" width="75%" alt="K-Means clusters"/>
</p>

### 4. Principal Component Analysis

PCA is used to explore lower-dimensional representations of demographic features and visualise clustering patterns.

<p align="center">
  <img src="outputs/clustering/comparison/2011/03_pca_scree.png" width="48%" alt="PCA scree plot"/>
  <img src="outputs/clustering/comparison/2011/04_pca_clusters.png" width="48%" alt="PCA clusters"/>
</p>

### 5. Gaussian Mixture Models

Probabilistic clustering is explored using Gaussian Mixture Models, with AIC and BIC supporting model selection.

<p align="center">
  <img src="outputs/clustering/comparison/2011/06_gmm_aic_bic.png" width="48%" alt="GMM model selection"/>
  <img src="outputs/clustering/comparison/2011/07_gmm_probabilities.png" width="48%" alt="GMM probabilities"/>
</p>

### 6. Hierarchical Clustering

Hierarchical clustering investigates relationships between administrative regions through dendrograms and linkage comparisons.

<p align="center">
  <img src="outputs/clustering/hierarchical_dendrogram.png" width="75%" alt="Hierarchical clustering"/>
</p>

### 7. Temporal Population Density Analysis

Density-state transitions between 2001 and 2011 are examined using transition matrices and regional density trajectories.

<p align="center">
  <img src="outputs/clustering/comparison/00_density_change.png" width="75%" alt="Density change"/>
</p>

<p align="center">
  <img src="outputs/hmm/delhi_transition_heatmap.png" width="48%" alt="Delhi transitions"/>
  <img src="outputs/hmm/mumbai_transition_heatmap.png" width="48%" alt="Mumbai transitions"/>
</p>

### 8. CART Classification

Classification and Regression Trees are used to investigate regional density categories and feature importance.

<p align="center">
  <img src="outputs/classification/cart_decision_tree.png" width="75%" alt="CART decision tree"/>
</p>

<p align="center">
  <img src="outputs/classification/confusion_matrix.png" width="48%" alt="Confusion matrix"/>
  <img src="outputs/classification/feature_importance.png" width="48%" alt="Feature importance"/>
</p>

### 9. Ensemble Learning

Random Forest and Gradient Boosting are evaluated alongside CART to investigate differences in classification performance.

<p align="center">
  <img src="outputs/unit5/model_accuracy_comparison.png" width="75%" alt="Model comparison"/>
</p>

<p align="center">
  <img src="outputs/unit5/additional_1_roc_auc.png" width="48%" alt="ROC-AUC"/>
  <img src="outputs/unit5/additional_2_learning_curves.png" width="48%" alt="Learning curves"/>
</p>

## Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- SciPy
- Statsmodels

## Repository Structure

```text
urban-population-density-clustering/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── outputs/
│   ├── statistics/
│   ├── regression/
│   ├── clustering/
│   │   └── comparison/
│   ├── classification/
│   ├── hmm/
│   ├── graphs/
│   └── unit5/
│
├── src/
│   ├── create_dataset.py
│   ├── generate_all_graphs.py
│   ├── unit1_statistics_probability.py
│   ├── unit2_linear_regression.py
│   ├── unit3_clustering.py
│   ├── unit4_hmm.py
│   ├── unit5_cart_classification.py
│   ├── unit5_ensemble_learning.py
│   └── unit5_additional_graphs.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Execution

### Clone the repository

```bash
git clone https://github.com/dhwanisharmaa/urban-population-density-clustering.git

cd urban-population-density-clustering
```

### Create a virtual environment

```bash
python3 -m venv .venv
```

Activate on macOS/Linux:

```bash
source .venv/bin/activate
```

Activate on Windows:

```bash
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Execute the analysis

Run individual modules from the project root:

```bash
python src/unit1_statistics_probability.py
python src/unit2_linear_regression.py
python src/unit3_clustering.py
python src/unit4_hmm.py
python src/unit5_cart_classification.py
python src/unit5_ensemble_learning.py
python src/unit5_additional_graphs.py
```

Generated visualisations, evaluation metrics and analytical results are organised in the `outputs/` directory.

## Research Limitations

- The relatively small regional dataset limits model generalisability.
- Census observations are restricted to selected historical periods.
- Changes in administrative boundaries may affect temporal comparisons.
- Population density is mathematically derived from population and area, limiting the interpretation of regression as independent prediction.
- Density-derived features must be carefully evaluated to prevent target leakage in classification.
- Model evaluation results should be interpreted as exploratory rather than production-grade predictions.

## Potential Applications

- Urban infrastructure planning
- Smart city development
- Demographic research
- Housing and transportation planning
- Regional resource allocation
- Data-driven urban policy analysis

## Future Scope

- Incorporate additional cities and newer demographic datasets.
- Integrate GIS-based spatial visualisation.
- Develop an interactive urban analytics dashboard.
- Explore spatial clustering and geospatial machine learning.
- Incorporate socioeconomic and infrastructure-related features.
- Investigate long-term urban population forecasting.

## Author

**Dhwani Sharma**

Academic Machine Learning Research Project

[GitHub Profile](https://github.com/dhwanisharmaa)

---

*Exploring urban demographic patterns through statistical
learning, machine learning and data-driven research.*
