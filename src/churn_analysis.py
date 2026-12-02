from .eda import DATA_DIR, load_tables
from .prepare_data import build_customer_table

def main() -> None:
    customers = build_customer_table(load_tables(DATA_DIR))

    summary = (
    customers.groupby(["Type", "PaymentMethod"], dropna=False)["churn"]
    .agg(clientes="size", bajas="sum", proporcion_bajas="mean")
    .sort_values(["Type", "proporcion_bajas"], ascending=[True, False])
    )
    print(summary.to_string(formatters={"proporcion_bajas": "{:.2%}".format}))

    monthly_customers = customers.loc[customers["Type"].eq("Month-to-month")]

    by_internet = (
        monthly_customers.groupby(
            ["InternetService", "PaymentMethod"], dropna=False
        )["churn"]
        .agg(clientes="size", bajas="sum", proporcion_bajas="mean")
        .sort_values(
            ["InternetService", "proporcion_bajas"], ascending=[True, False]
        )
    )

    print("\n=== Contratos mes a mes por servicio de internet y método de pago ===")
    print(by_internet.to_string(
        formatters={"proporcion_bajas": "{:.2%}".format}
    ))

    internet_customers = monthly_customers.loc[
    monthly_customers["InternetService"].isin(["DSL", "Fiber optic"])
    ]

    charges_summary = (
        internet_customers.groupby(["InternetService", "churn"])["MonthlyCharges"]
        .agg(
            clientes_con_cargo="count",
            mediana="median",
            q1=lambda charges: charges.quantile(0.25),
            q3=lambda charges: charges.quantile(0.75),
        )
        .rename(index={0: "Activo", 1: "Baja"}, level="churn")
    )
    charges_summary["rango_intercuartilico"] = (
        charges_summary["q3"] - charges_summary["q1"]
    )

    print("\n=== Cargos mensuales por servicio y estado del cliente ===")
    print(charges_summary.round(2).to_string())

    
if __name__ == "__main__":
    main()


'''
Los clientes con contrato mes a mes y pago por cheque electrónico representaron el 26.27 % de la base, 
pero concentraron el 53.18 % de las bajas observadas (994 de 1,869). 
Dentro de los contratos mes a mes, su proporción de bajas fue 19.60 
puntos porcentuales mayor que la del siguiente método de pago.

'''

'''
Entre los clientes con contrato mes a mes, el mayor porcentaje de bajas se observó en quienes contrataron fibra óptica y 
pagaron mediante cheque electrónico (60.37 %, 789 de 1,307 clientes). El cheque electrónico también registró la mayor proporción de bajas entre clientes con DSL, 
mientras que entre clientes sin internet el mayor porcentaje correspondió al cheque enviado por correo. 
Estas diferencias describen los segmentos observados y sirven para priorizar el análisis de retención.
'''
