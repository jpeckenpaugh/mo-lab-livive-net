[![Livive](docs/assets/livive-banner.png)](https://www.livive.net/)

# ModelOps Lab

ModelOps Lab is a lightweight, self-hosted reference implementation of a complete machine learning operations lifecycle: versioned datasets, deterministic training, MLflow tracking, policy-checked promotion, FastAPI serving, drift monitoring, retraining, and rollback.

## Quick start

```bash
# 1. Install dependencies (Python 3.12 via uv)
uv sync

# 2. Start PostgreSQL, MLflow, and the inference API
cp .env.example .env
docker compose up -d --wait

# 3. Prepare a dataset, train a model, and run tests
uv run modelops data prepare --config configs/training.yaml
uv run pytest
```

For full walkthroughs (evaluation, promotion, rollback, drift monitoring, and retraining), see the [documentation](#documentation).

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -m "not integration and not e2e"
```

## Documentation

- [Product specification](concept.md)
- [Execution plan & contracts](docs/plan.md)
- [Architecture decisions](docs/decisions.md)
- [Dataset schema & regimes](docs/dataset.md)
- [Training & evaluation](docs/training.md)
- [Promotion gate & active pointer](docs/promotion.md)
- [Serving, rollback & containers](docs/serving.md)
- [Drift monitoring & retention](docs/monitoring.md)
- [Retraining loop](docs/retraining.md)

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/mo-lab-livive-net)](https://getaiatlas.com/projects/jpeckenpaugh/mo-lab-livive-net)
