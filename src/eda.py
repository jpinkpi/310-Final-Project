from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "final_provider"
TABLE_NAMES = ("contract", "personal", "internet", "phone")
CUSTOMER_ID = "customerID"


def load_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_csv(data_dir / f"{name}.csv", dtype={CUSTOMER_ID: "string"})
        for name in TABLE_NAMES
    }


def main() -> None:
    tables = load_tables(DATA_DIR)
    summary = []

    for name, table in tables.items():
        customer_ids = table[CUSTOMER_ID]

        summary.append({
            "tabla": name,
            "filas": len(table),
            "columnas": len(table.columns),
            "clientes_únicos": customer_ids.nunique(),
            "filas_sin_id": customer_ids.isna().sum(),
            "filas_con_id_repetido": (
                customer_ids.notna() & customer_ids.duplicated(keep=False)
            ).sum(),
            "filas_duplicadas_exactas": table.duplicated().sum(),
        })

    print("\n=== Inventario de los cuatro CSV ===")
    print(pd.DataFrame(summary).to_string(index=False))

    for name, table in tables.items():
        column_profile = pd.DataFrame({
            "tipo": table.dtypes.astype(str),
            "nulos": table.isna().sum(),
            "valores_distintos": table.nunique(),
        })
        print(f"\n=== {name}.csv ===")
        print(column_profile.to_string())
        contract_ids = pd.Index(tables["contract"][CUSTOMER_ID])
    coverage = []

    for name in ("personal", "internet", "phone"):
        table_ids = pd.Index(tables[name][CUSTOMER_ID])
        coverage.append({
            "tabla": name,
            "contratos_con_coincidencia": contract_ids.isin(table_ids).sum(),
            "contratos_sin_coincidencia": len(contract_ids.difference(table_ids)),
            "ids_fuera_de_contract": len(table_ids.difference(contract_ids)),
        })

    print("\n=== Cobertura respecto a contract ===")
    print(pd.DataFrame(coverage).to_string(index=False))

    contract = tables["contract"]
    charges = contract["TotalCharges"].str.strip()
    parsed_charges = pd.to_numeric(charges, errors="coerce")
    invalid_charges = charges.notna() & parsed_charges.isna()
    unexpected_charges = invalid_charges & charges.ne("")

    print("\n=== Revisión de TotalCharges ===")
    print(f"En blanco o solo espacios: {charges.eq('').sum()}")
    print(f"Otros valores que no convierten: {unexpected_charges.sum()}")
    print(charges[unexpected_charges].value_counts().head(10).to_string())

    print("\n=== Frecuencias de EndDate ===")
    print(contract["EndDate"].value_counts(dropna=False).to_string())

if __name__ == "__main__":
    main()