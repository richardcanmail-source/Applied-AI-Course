# Applied AI Course

Starter project for the Applied AI Course. It demonstrates a complete, small
applied-AI workflow: **train a model on a dataset, persist it, and serve
predictions over an HTTP API.**

The example uses the classic [Iris](https://scikit-learn.org/stable/auto_examples/datasets/plot_iris_dataset.html)
dataset with a scikit-learn pipeline (standardization + random forest), served
with [FastAPI](https://fastapi.tiangolo.com/).

## Project layout

```
applied_ai/
  __init__.py
  model.py     # train / load / persist the classifier
  train.py     # CLI: python -m applied_ai.train
  app.py       # FastAPI service exposing /predict
tests/         # pytest unit + API tests
notebooks/     # course notebooks (JupyterLab)
requirements.txt
.cursor/environment.json   # Cloud Agent dev environment
```

## Quick start (local)

```bash
# 1. Create an isolated environment and install dependencies
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# 2. Train the model (writes models/iris_model.joblib)
.venv/bin/python -m applied_ai.train

# 3. Run the API
.venv/bin/uvicorn applied_ai.app:app --host 0.0.0.0 --port 8000
```

Then open the interactive docs at http://localhost:8000/docs.

### Make a prediction

```bash
curl -s -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"sepal_length_cm": 5.1, "sepal_width_cm": 3.5, "petal_length_cm": 1.4, "petal_width_cm": 0.2}'
```

Example response:

```json
{
  "species": "setosa",
  "predicted_class": 0,
  "probabilities": {"setosa": 0.99, "versicolor": 0.01, "virginica": 0.0}
}
```

## Run the tests

```bash
.venv/bin/pytest
```

## Notebooks

```bash
.venv/bin/jupyter lab
```

`notebooks/01_getting_started.ipynb` walks through loading the data, training
the model, and calling the prediction function.

## Cloud Agent environment

`.cursor/environment.json` configures the Cloud Agent development environment:

- **install** — creates a virtual environment, installs `requirements.txt`, and
  trains the model artifact.
- **terminals** — starts the FastAPI server on port `8000`.
