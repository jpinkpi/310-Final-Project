import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .eda import CUSTOMER_ID, DATA_DIR, load_tables
from .prepare_data import build_customer_table


RANDOM_STATE = 42


def main() -> None:
    customers = build_customer_table(load_tables(DATA_DIR))
    target = customers["churn"]

    features = customers.drop(
        columns=[CUSTOMER_ID, "churn", "EndDate", "BeginDate", "TotalCharges"]
    )

    x_train, x_test, y_train, _ = train_test_split(
        features,
        target,
        test_size=0.20,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    numeric_columns = ["MonthlyCharges"]
    categorical_columns = x_train.columns.drop(numeric_columns).tolist()

    preprocessing = ColumnTransformer(
        transformers=[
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
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical_columns,
            ),
        ]
    )

    models = {
        "Clase mayoritaria": DummyClassifier(strategy="most_frequent"),
        "Regresión logística": Pipeline([
            ("preprocessing", preprocessing),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    metrics = ("roc_auc", "accuracy", "recall")
    results = []

    for name, model in models.items():
        scores = cross_validate(
            model, x_train, y_train, cv=cv, scoring=metrics, error_score="raise"
        )
        results.append({
            "modelo": name,
            "roc_auc": scores["test_roc_auc"].mean(),
            "roc_auc_std": scores["test_roc_auc"].std(),
            "exactitud": scores["test_accuracy"].mean(),
            "recall_bajas": scores["test_recall"].mean(),
        })

    print(f"\nClientes para validación cruzada: {len(x_train):,}")
    print(f"Clientes reservados para prueba: {len(x_test):,}")
    print("\n=== Validación cruzada estratificada (5 particiones) ===")
    print(pd.DataFrame(results).round(4).to_string(index=False))


if __name__ == "__main__":
    main()