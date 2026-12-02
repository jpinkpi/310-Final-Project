import pandas as pd

from .eda import CUSTOMER_ID, DATA_DIR, load_tables


def build_customer_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    customers = tables["contract"].merge(
        tables["personal"], on=CUSTOMER_ID, how="left", validate="one_to_one"
    )

    for name in ("internet", "phone"):
        service = tables[name]
        indicator = f"{name}_match"

        customers = customers.merge(
            service,
            on=CUSTOMER_ID,
            how="left",
            validate="one_to_one",
            indicator=indicator,
        )

        has_service = customers.pop(indicator).eq("both")
        customers[f"has_{name}"] = has_service

        service_columns = service.columns.drop(CUSTOMER_ID)
        customers.loc[~has_service, service_columns] = f"No {name} service"

    charges = customers["TotalCharges"].str.strip()
    customers["TotalCharges"] = pd.to_numeric(
        charges.replace("", pd.NA), errors="raise"
    )

    end_date = customers["EndDate"].str.strip()
    if end_date.isna().any():
        raise ValueError("Hay valores faltantes en EndDate.")

    ended = end_date.ne("No")
    pd.to_datetime(
        end_date[ended], format="%Y-%m-%d %H:%M:%S", errors="raise"
    )
    customers["churn"] = ended.astype("int8")

    return customers


def main() -> None:
    customers = build_customer_table(load_tables(DATA_DIR))

    print(f"\nClientes después de la unión: {len(customers):,}")
    print("\n=== Clientes por combinación de servicios ===")
    print(pd.crosstab(customers["has_internet"], customers["has_phone"]))

    print("\n=== Distribución de churn ===")
    churn_summary = pd.DataFrame({
        "clientes": customers["churn"].value_counts(),
        "porcentaje": customers["churn"].value_counts(normalize=True).mul(100),
    })
    print(churn_summary.sort_index().round(2).to_string())

    print("\n=== Contratos con TotalCharges faltante ===")
    missing = customers["TotalCharges"].isna()
    print(customers.loc[missing, ["BeginDate", "EndDate", "MonthlyCharges"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()