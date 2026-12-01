# 310-Final-Project
# Predicción de cancelación de clientes | Interconnect

Proyecto final de Ciencia de Datos de TripleTen. El objetivo es
estimar el riesgo de cancelación de clientes de un operador de
telecomunicaciones para orientar campañas de retención.

## Datos

Los cuatro archivos están en `data/final_provider/` y comparten
la llave `customerID`.

| Archivo | Contenido |
|---|---|
| `contract.csv` | Contrato, facturación y fechas de inicio y fin. |
| `personal.csv` | Características demográficas del cliente. |
| `internet.csv` | Servicios de Internet contratados. |
| `phone.csv` | Servicios telefónicos contratados. |

La variable `churn` se deriva de `EndDate`. Una fecha de finalización
indica una baja observada (`1`) y el valor `No` indica un contrato
activo en el conjunto de datos (`0`).

## Estructura

- `data/final_provider/` — Archivos CSV del proyecto.
- `notebooks/` — Análisis exploratorio y validación de las uniones.
- `src/` — Código reutilizable de preparación y modelado.
- `requirements.txt` — Dependencias de Python.

## Instalación en Windows con Git Bash

Desde la raíz del repositorio:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

En VS Code, selecciona `.venv` como kernel del notebook.

## Estado del proyecto

Análisis exploratorio en desarrollo. La primera etapa revisa la
calidad de los cuatro CSV y valida su unión a nivel de cliente.