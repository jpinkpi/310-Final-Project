import matplotlib.pyplot as plt
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .eda import CUSTOMER_ID, DATA_DIR, load_tables
from .prepare_data import build_customer_table


RANDOM_STATE = 42
FINAL_MODEL_NAME = "Regresión logística"
THRESHOLD = 0.50


def main() -> None:
    customers = build_customer_table(load_tables(DATA_DIR))
    target = customers["churn"]
    features = customers.drop(
        columns=[CUSTOMER_ID, "churn", "EndDate", "BeginDate", "TotalCharges"]
    )

    numeric_columns = ["MonthlyCharges"]
    categorical_columns = features.columns.drop(numeric_columns).tolist()

    features[categorical_columns] = (
        features[categorical_columns]
        .astype("string")
        .fillna("Dato faltante")
        .astype(str)
    )

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    preprocessing = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            numeric_columns,
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns,
        ),
    ])

    models = {
        "Clase mayoritaria": DummyClassifier(strategy="most_frequent"),
        FINAL_MODEL_NAME: Pipeline([
            ("preprocessing", preprocessing),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        "CatBoost": CatBoostClassifier(
            iterations=400,
            depth=5,
            learning_rate=0.05,
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    folds = list(cv.split(x_train, y_train))
    results = []
    fold_metrics = []

    print(f"\nClientes para validación cruzada: {len(x_train):,}")
    print(f"Clientes reservados para prueba: {len(x_test):,}")

    for name, model in models.items():
        print(f"Evaluando {name}...", flush=True)
        fold_results = []

        for fold, (train_idx, valid_idx) in enumerate(folds, start=1):
            x_fold_train = x_train.iloc[train_idx]
            y_fold_train = y_train.iloc[train_idx]
            x_valid = x_train.iloc[valid_idx]
            y_valid = y_train.iloc[valid_idx]

            if isinstance(model, CatBoostClassifier):
                estimator = CatBoostClassifier(**model.get_params())
                estimator.fit(
                    x_fold_train,
                    y_fold_train,
                    cat_features=categorical_columns,
                )
            else:
                estimator = clone(model)
                estimator.fit(x_fold_train, y_fold_train)

            probabilities = estimator.predict_proba(x_valid)[:, 1]
            predictions = estimator.predict(x_valid).ravel()

            metrics = {
                "roc_auc": roc_auc_score(y_valid, probabilities),
                "exactitud": accuracy_score(y_valid, predictions),
                "recall_bajas": recall_score(
                    y_valid, predictions, zero_division=0
                ),
            }
            fold_results.append(metrics)
            fold_metrics.append({"modelo": name, "fold": fold, **metrics})

        scores = pd.DataFrame(fold_results)
        results.append({
            "modelo": name,
            "roc_auc": scores["roc_auc"].mean(),
            "roc_auc_std": scores["roc_auc"].std(ddof=0),
            "exactitud": scores["exactitud"].mean(),
            "recall_bajas": scores["recall_bajas"].mean(),
        })

    print("\n=== Validación cruzada estratificada (5 particiones) ===")
    print(pd.DataFrame(results).round(4).to_string(index=False))

    output_dir = DATA_DIR.parents[1] / "reports"
    output_dir.mkdir(exist_ok=True)
    pd.DataFrame(fold_metrics).to_csv(
        output_dir / "model_cv_scores.csv", index=False
    )

    final_model = clone(models[FINAL_MODEL_NAME])
    final_model.fit(x_train, y_train)

    test_probabilities = final_model.predict_proba(x_test)[:, 1]
    test_predictions = (test_probabilities >= THRESHOLD).astype(int)

    test_metrics = {
        "ROC-AUC": roc_auc_score(y_test, test_probabilities),
        "Exactitud": accuracy_score(y_test, test_predictions),
        "Precisión": precision_score(y_test, test_predictions, zero_division=0),
        "Recall": recall_score(y_test, test_predictions, zero_division=0),
        "F1": f1_score(y_test, test_predictions, zero_division=0),
    }

    print(f"\n=== Evaluación final en prueba · {FINAL_MODEL_NAME} ===")
    print(f"Umbral de clasificación: {THRESHOLD:.2f}")
    for metric, value in test_metrics.items():
        print(f"{metric:<10} {value:.4f}")

    fig, (roc_ax, matrix_ax) = plt.subplots(
        1, 2, figsize=(11, 4.5), layout="constrained"
    )

    RocCurveDisplay.from_predictions(
        y_test, test_probabilities, name=FINAL_MODEL_NAME, ax=roc_ax
    )
    roc_ax.plot([0, 1], [0, 1], "--", color="gray")
    roc_ax.set(
        title="Curva ROC en prueba",
        xlabel="Tasa de falsos positivos",
        ylabel="Tasa de verdaderos positivos",
    )

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        test_predictions,
        labels=[0, 1],
        display_labels=["Activo", "Baja"],
        cmap="Blues",
        colorbar=False,
        ax=matrix_ax,
    )
    matrix_ax.set(
        title=f"Matriz de confusión · umbral {THRESHOLD:.2f}",
        xlabel="Predicción",
        ylabel="Estado observado",
    )

    output_path = output_dir / "evaluacion_final.png"
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    print(f"\nFigura guardada en: {output_path}")


if __name__ == "__main__":
    main()