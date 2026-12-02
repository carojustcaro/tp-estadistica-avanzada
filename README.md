# tp-estadistica-avanzada

[![Quality Gate](https://github.com/carojustcaro/tp-estadistica-avanzada/actions/workflows/quality-gate.yml/badge.svg)](https://github.com/carojustcaro/tp-estadistica-avanzada/actions/workflows/quality-gate.yml)

Trabajo práctico integrador de la materia Estadística Avanzada. Fuente de datos: National Health and Nutrition Examination Survey (NHANES), ciclo 2017–marzo 2020 prepandemia.

## Cómo reproducir

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (en Linux/Mac: source .venv/bin/activate)
pip install -r requirements-dev.txt
python -m src.data_download       # descarga los .xpt del CDC a data/raw/
python -m src.build_dataset       # arma la cohorte en data/processed/
python -m src.viability           # chequeo de viabilidad (Sprint 0)
ruff check .                      # estilo
pytest                            # tests
```
