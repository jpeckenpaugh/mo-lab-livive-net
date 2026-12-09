<p align="center">
  <a href="https://www.livive.net/">
    <img src="docs/assets/livive-banner.png" alt="Livive — interactive portfolio of games, AI/ML, vision, language, and dev tools" width="100%">
  </a>
</p>

# mo-lab-livive-net

**ModelOps Lab** is a self-hosted reference implementation of a complete MLOps
lifecycle — from versioned datasets and deterministic training to policy-gated
promotion, FastAPI serving, drift monitoring, retraining, and rollback.

[![CI](https://github.com/jpeckenpaugh/mo-lab-livive-net/actions/workflows/ci.yaml/badge.svg)](https://github.com/jpeckenpaugh/mo-lab-livive-net/actions/workflows/ci.yaml)
[![Docs site](https://img.shields.io/badge/docs-mo--lab.livive.net-2ea043.svg)](https://mo-lab.livive.net/)

**▶ [Open the live project page](https://mo-lab.livive.net/)** — rendered
architecture and lifecycle docs; the full API and MLflow stack runs locally via
Docker Compose.

<p align="center">
  <a href="https://mo-lab.livive.net/">
    <img src="docs/assets/status-dashboard.png" alt="ModelOps Lab status dashboard showing the active model, promotion approval, event counts, and latest drift verdicts" width="100%">
  </a>
</p>
<p align="center"><sub>Generated lifecycle dashboard · <a href="https://mo-lab.livive.net/">Live project page</a> · <a href="https://www.livive.net/p/mo-lab-livive-net/">Livive project page</a></sub></p>

## What it is

- **One auditable lifecycle.** Dataset validation → reproducible training →
  MLflow tracking → candidate evaluation → policy-checked promotion → serving →
  monitoring → retraining → rollback, with a decision record at every gate.
- **Deterministic by construction.** Seeded synthetic data, fixed splits,
  dataset manifests and fingerprints, pinned dependencies, and recorded configs
  make every run reproducible.
- **Leakage-safe training.** Preprocessing is fitted only on training data;
  validation and held-out test partitions remain isolated from tuning.
- **Three independent drift verdicts.** Numeric and categorical drift statistics
  (KS, PSI), performance drift when labels arrive, and concept drift are reported
  separately instead of collapsed into one score.
- **Runs entirely locally.** PostgreSQL, MLflow, and the FastAPI inference
  service come up under Docker Compose — no paid cloud services or GPUs.

## Quick start

```sh
# 1. Install Python 3.12 dependencies with uv
uv sync

# 2. Start PostgreSQL, MLflow, and the inference API
cp .env.example .env
docker compose up -d --wait

# 3. Prepare a versioned dataset and run the test suite
uv run modelops data prepare --config configs/training.yaml
uv run pytest -m "not integration and not e2e"
```

The unit suite runs without infrastructure (228 tests). Integration and e2e
tiers require the Compose stack; see the [e2e guide](tests/e2e/README.md) and
[integration guide](tests/integration/README.md).

## Documentation

| Doc | Contents |
| --- | --- |
| [Product specification](concept.md) | goals, non-goals, lifecycle, reference workload |
| [Build plan & contracts](docs/plan.md) | stages, locked decisions, frozen interfaces |
| [Architecture decisions](docs/decisions.md) | ADR log for data, promotion, storage, observability |
| [Dataset](docs/dataset.md) | schema, synthetic generator, regimes, validation |
| [Training](docs/training.md) | pipeline, leakage guarantees, metrics, MLflow run schema |
| [Promotion](docs/promotion.md) | gate checks, human override, decision records, active pointer |
| [Serving](docs/serving.md) | endpoints, feature validation, reload, metrics, rollback |
| [Monitoring](docs/monitoring.md) | windows, KS/PSI statistics, drift verdicts, retention |
| [Retraining](docs/retraining.md) | retraining loop, registration serialization, rollback race |
| [Contract schemas](contracts/README.md) | manifest, drift, descriptor, event, and decision JSON schemas |

## Project layout

```
src/modelops_lab/  CLI, FastAPI serving, training, tracking, registry,
                   promotion, monitoring, retraining, and rollback
tests/             unit suites plus integration and e2e infrastructure tiers
configs/           training, promotion, and monitoring YAML
contracts/         frozen JSON schemas for lifecycle artifacts
migrations/        Alembic migrations for PostgreSQL
docker/            MLflow image and PostgreSQL initialization
scripts/           contract schema exporter
docs/              lifecycle documentation and banner
artifacts/         local datasets, decisions, retraining runs, status page
reports/           generated drift reports (HTML + JSON)
```

## License

No license file is currently included in this repository. The source is public
for demonstration; add a `LICENSE` before redistributing or reusing it.

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/mo-lab-livive-net)](https://getaiatlas.com/projects/jpeckenpaugh/mo-lab-livive-net)
