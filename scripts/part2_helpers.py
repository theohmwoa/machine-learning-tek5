from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    normalized_mutual_info_score,
    r2_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


sns.set_theme(style="whitegrid")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "part2"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def _save_current_figure(path: Path) -> str:
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    return str(path)


def run_classification_analysis() -> dict[str, object]:
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.frame.drop(columns=["target"])
    y = dataset.frame["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    models = {
        "LogisticRegression": Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=4000))]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    roc_payload = {}

    for name, model in models.items():
        cv_scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1", "roc_auc"],
            n_jobs=None,
        )
        fitted = clone(model).fit(X_train, y_train)
        if hasattr(fitted, "predict_proba"):
            y_score = fitted.predict_proba(X_test)[:, 1]
        else:
            y_score = fitted.decision_function(X_test)
        y_pred = fitted.predict(X_test)
        roc_payload[name] = roc_curve(y_test, y_score)
        results.append(
            {
                "model": name,
                "cv_accuracy_mean": cv_scores["test_accuracy"].mean(),
                "cv_f1_mean": cv_scores["test_f1"].mean(),
                "cv_roc_auc_mean": cv_scores["test_roc_auc"].mean(),
                "test_accuracy": accuracy_score(y_test, y_pred),
                "test_f1": f1_score(y_test, y_pred),
                "test_roc_auc": roc_auc_score(y_test, y_score),
            }
        )

    results_df = pd.DataFrame(results).sort_values(
        by=["test_roc_auc", "test_f1", "test_accuracy"], ascending=False
    )
    best_name = results_df.iloc[0]["model"]
    best_model = clone(models[best_name]).fit(X_train, y_train)
    best_pred = best_model.predict(X_test)

    plt.figure(figsize=(6, 4))
    y.value_counts().sort_index().rename(index={0: "malignant", 1: "benign"}).plot(
        kind="bar", color=["#c44e52", "#55a868"]
    )
    plt.title("Class distribution")
    plt.ylabel("Number of samples")
    class_dist_path = Path(ARTIFACTS_DIR / "classification_class_distribution.png")
    _save_current_figure(class_dist_path)

    plt.figure(figsize=(7, 5))
    for name, (fpr, tpr, _) in roc_payload.items():
        auc_value = float(
            results_df.loc[results_df["model"] == name, "test_roc_auc"].iloc[0]
        )
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc_value:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves on the test set")
    plt.legend()
    roc_path = Path(ARTIFACTS_DIR / "classification_roc_curves.png")
    _save_current_figure(roc_path)

    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["malignant", "benign"],
        yticklabels=["malignant", "benign"],
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(f"Confusion matrix: {best_name}")
    cm_path = Path(ARTIFACTS_DIR / "classification_confusion_matrix.png")
    _save_current_figure(cm_path)

    correlations = (
        pd.concat([X, y.rename("target")], axis=1)
        .corr(numeric_only=True)["target"]
        .drop("target")
        .abs()
        .sort_values(ascending=False)
        .head(10)
        .rename("absolute_correlation")
        .reset_index()
        .rename(columns={"index": "feature"})
    )

    return {
        "dataset_name": dataset.DESCR.splitlines()[0],
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "target_name": "target (0 = malignant, 1 = benign)",
        "description": "Breast cancer diagnosis from digitized cell nucleus measurements. The goal is to predict whether a tumor is malignant or benign from 30 numeric features.",
        "results_df": results_df,
        "best_model": best_name,
        "top_correlations_df": correlations,
        "artifacts": {
            "class_distribution": str(class_dist_path),
            "roc_curves": str(roc_path),
            "confusion_matrix": str(cm_path),
        },
    }


def run_regression_analysis() -> dict[str, object]:
    dataset = load_diabetes(as_frame=True)
    X = dataset.data
    y = dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "RidgeCV": Pipeline(
            [("scaler", StandardScaler()), ("model", RidgeCV(alphas=np.logspace(-3, 3, 13)))]
        ),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=500, min_samples_leaf=3, random_state=42
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(random_state=42),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    predictions = {}
    for name, model in models.items():
        cv_scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"],
        )
        fitted = clone(model).fit(X_train, y_train)
        y_pred = fitted.predict(X_test)
        predictions[name] = y_pred
        results.append(
            {
                "model": name,
                "cv_rmse_mean": -cv_scores["test_neg_root_mean_squared_error"].mean(),
                "cv_mae_mean": -cv_scores["test_neg_mean_absolute_error"].mean(),
                "cv_r2_mean": cv_scores["test_r2"].mean(),
                "test_rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                "test_mae": mean_absolute_error(y_test, y_pred),
                "test_r2": r2_score(y_test, y_pred),
            }
        )

    results_df = pd.DataFrame(results).sort_values(by=["test_rmse", "test_mae"])
    best_name = results_df.iloc[0]["model"]

    plt.figure(figsize=(6, 4))
    sns.histplot(y, bins=30, kde=True, color="#4c72b0")
    plt.xlabel("Disease progression score")
    plt.title("Target distribution")
    target_dist_path = Path(ARTIFACTS_DIR / "regression_target_distribution.png")
    _save_current_figure(target_dist_path)

    best_pred = predictions[best_name]
    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, best_pred, alpha=0.75)
    min_val = float(min(y_test.min(), best_pred.min()))
    max_val = float(max(y_test.max(), best_pred.max()))
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="black")
    plt.xlabel("True target")
    plt.ylabel("Predicted target")
    plt.title(f"Predicted vs true values: {best_name}")
    pred_path = Path(ARTIFACTS_DIR / "regression_predicted_vs_true.png")
    _save_current_figure(pred_path)

    correlations = (
        pd.concat([X, y.rename("target")], axis=1)
        .corr(numeric_only=True)["target"]
        .drop("target")
        .sort_values(key=np.abs, ascending=False)
        .head(10)
        .rename("correlation_with_target")
        .reset_index()
        .rename(columns={"index": "feature"})
    )

    return {
        "dataset_name": dataset.DESCR.splitlines()[0],
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "target_name": "quantitative disease progression measure after one year",
        "description": "The diabetes dataset contains standardized baseline medical variables, and the regression target is a quantitative measure of disease progression one year later.",
        "results_df": results_df,
        "best_model": best_name,
        "top_correlations_df": correlations,
        "artifacts": {
            "target_distribution": str(target_dist_path),
            "predicted_vs_true": str(pred_path),
        },
    }


def run_clustering_analysis() -> dict[str, object]:
    dataset = load_digits(as_frame=True)
    X = dataset.data
    y = pd.Series(dataset.target, name="digit")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    models = {
        "KMeans": KMeans(n_clusters=10, n_init=30, random_state=42),
        "Agglomerative": AgglomerativeClustering(n_clusters=10, linkage="ward"),
        "GaussianMixture": GaussianMixture(n_components=10, random_state=42),
    }

    results = []
    labels_map = {}
    for name, model in models.items():
        if name == "GaussianMixture":
            labels = model.fit_predict(X_scaled)
        else:
            labels = model.fit_predict(X_scaled)
        labels_map[name] = labels
        results.append(
            {
                "model": name,
                "silhouette": silhouette_score(X_scaled, labels),
                "davies_bouldin": davies_bouldin_score(X_scaled, labels),
                "adjusted_rand_index": adjusted_rand_score(y, labels),
                "normalized_mutual_info": normalized_mutual_info_score(y, labels),
            }
        )

    results_df = pd.DataFrame(results).sort_values(
        by=["adjusted_rand_index", "normalized_mutual_info", "silhouette"],
        ascending=[False, False, False],
    )
    best_name = results_df.iloc[0]["model"]
    best_labels = labels_map[best_name]

    pca = PCA(n_components=2, random_state=42)
    embedding = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame(
        {
            "pc1": embedding[:, 0],
            "pc2": embedding[:, 1],
            "cluster": best_labels.astype(str),
            "digit": y.astype(str),
        }
    )

    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        data=pca_df,
        x="pc1",
        y="pc2",
        hue="cluster",
        palette="tab10",
        s=28,
        linewidth=0,
        legend=False,
    )
    plt.title(f"PCA projection colored by {best_name} clusters")
    pca_path = Path(ARTIFACTS_DIR / "clustering_pca_clusters.png")
    _save_current_figure(pca_path)

    contingency = (
        pd.DataFrame({"cluster": best_labels, "digit": y})
        .groupby(["cluster", "digit"])
        .size()
        .unstack(fill_value=0)
    )
    dominant = contingency.idxmax(axis=1).rename("dominant_digit")
    purity = (contingency.max(axis=1) / contingency.sum(axis=1)).rename("cluster_purity")
    cluster_profile_df = pd.concat([dominant, purity], axis=1).reset_index()

    mean_digit_by_cluster = (
        pd.DataFrame(X_scaled, columns=X.columns)
        .assign(cluster=best_labels)
        .groupby("cluster")
        .mean()
        .mean(axis=1)
        .rename("mean_standardized_intensity")
        .reset_index()
    )

    return {
        "dataset_name": dataset.DESCR.splitlines()[0],
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "target_name": "unsupervised clusters; external labels are handwritten digits 0-9",
        "description": "The digits dataset contains 8x8 grayscale handwritten digit images represented by 64 pixel-intensity features. Clustering is used to recover groups that resemble digit identities without using labels during training.",
        "results_df": results_df,
        "best_model": best_name,
        "cluster_profile_df": cluster_profile_df,
        "mean_digit_by_cluster_df": mean_digit_by_cluster,
        "artifacts": {
            "pca_clusters": str(pca_path),
        },
    }
