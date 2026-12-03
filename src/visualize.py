import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .eda import DATA_DIR, load_tables
from .prepare_data import build_customer_table


REPORTS_DIR = DATA_DIR.parents[1] / "reports"


def plot_csv_coverage(tables: dict[str, pd.DataFrame]) -> None:
    counts = pd.Series({name: len(table) for name, table in tables.items()})
    counts.index = counts.index + ".csv"

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    bars = ax.barh(counts.index, counts, color="#417B8D")
    ax.bar_label(bars, labels=[f"{count:,}" for count in counts], padding=5)
    ax.invert_yaxis()
    ax.set_xlim(0, counts.max() * 1.15)
    ax.set(title="Registros por archivo de origen", xlabel="Clientes registrados")

    fig.savefig(REPORTS_DIR / "cobertura_csv.png", dpi=180)
    plt.close(fig)


def plot_churn_by_contract(customers: pd.DataFrame) -> None:
    summary = (
        customers.groupby("Type")["churn"]
        .agg(clientes="size", bajas="sum", proporcion="mean")
        .sort_values("proporcion", ascending=False)
    )

    contract_labels = {
        "Month-to-month": "Mes a mes",
        "One year": "Un año",
        "Two year": "Dos años",
    }
    labels = [
        f"{row.proporcion:.2%} ({row.bajas:,}/{row.clientes:,})"
        for row in summary.itertuples()
    ]

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    bars = ax.barh(
        summary.index.map(contract_labels),
        summary["proporcion"],
        color="#417B8D",
    )
    ax.bar_label(bars, labels=labels, padding=6)
    ax.axvline(
        customers["churn"].mean(),
        color="#555555",
        linestyle="--",
        label="Proporción global",
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 0.65)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set(
        title="Bajas observadas por tipo de contrato",
        xlabel="Proporción de bajas (bajas/clientes)",
    )
    ax.legend(loc="lower right")

    fig.savefig(REPORTS_DIR / "churn_por_contrato.png", dpi=180)
    plt.close(fig)


def plot_model_comparison(scores_path) -> None:
    scores = pd.read_csv(scores_path)
    comparison = scores.pivot(index="fold", columns="modelo", values="roc_auc")

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")

    for name in ("Regresión logística", "CatBoost"):
        ax.plot(comparison.index, comparison[name], marker="o", label=name)

    ax.set_xticks(comparison.index)
    ax.set(
        title="ROC-AUC por partición de validación",
        xlabel="Fold",
        ylabel="ROC-AUC",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Clase mayoritaria: ROC-AUC de 0.50")

    fig.savefig(REPORTS_DIR / "comparacion_modelos.png", dpi=180)
    plt.close(fig)


def main() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    tables = load_tables(DATA_DIR)
    customers = build_customer_table(tables)

    plot_csv_coverage(tables)
    plot_churn_by_contract(customers)

    scores_path = REPORTS_DIR / "model_cv_scores.csv"
    if scores_path.exists():
        plot_model_comparison(scores_path)
    else:
        print("La comparación se generará cuando esté model_cv_scores.csv.")

    print(f"Figuras guardadas en: {REPORTS_DIR}")


if __name__ == "__main__":
    main()