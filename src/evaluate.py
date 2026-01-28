import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_curve,
    auc
)

os.makedirs("results", exist_ok=True)


def evaluate_models(models, X_test, y_test, feature_names):

    # ===============================
    # A. Classification Report
    # ===============================
    for name, model in models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        print(f"\nModel: {name}")
        print(f"Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred))

    # ===============================
    # B. Confusion Matrix (Random Forest)
    # ===============================
    rf_model = models["Random Forest"]
    y_pred_rf = rf_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_rf)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix - Random Forest")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix_rf.png", dpi=300)
    plt.close()

    # ===============================
    # C. ROC Curve Comparison
    # ===============================
    plt.figure(figsize=(8, 6))

    POS_LABEL = "TERLAMBAT"

    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            y_score_all = model.predict_proba(X_test)
            class_index = list(model.classes_).index(POS_LABEL)
            y_score = y_score_all[:, class_index]
        else:
            y_score = model.decision_function(X_test)

        fpr, tpr, _ = roc_curve(
            y_test,
            y_score,
            pos_label=POS_LABEL
        )

        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("results/roc_curve_comparison.png", dpi=300)
    plt.close()

    # ===============================
    # D. Feature Importance (Random Forest)
    # ===============================
    rf = rf_model.named_steps["model"]
    importances = rf.feature_importances_

    fi_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)

    plt.figure(figsize=(8, 6))
    sns.barplot(
        x="Importance",
        y="Feature",
        data=fi_df
    )
    plt.title("Feature Importance - Random Forest")
    plt.tight_layout()
    plt.savefig("results/feature_importance_rf.png", dpi=300)
    plt.close()
