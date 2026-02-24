# CHF Multi-Agent Deep Ensemble Pipeline

Supervisor-centric multi-agent system built with the OpenAI Agents SDK.

This project orchestrates an end-to-end CHF (Critical Heat Flux) regression workflow that:

1. Validates CSV schemas.
2. Dynamically generates standalone scripts under `generated/<run_id>/`:
   - `model.py`
   - `train_ensemble.py`
   - `evaluate.py`
3. Executes generated scripts locally.
4. Verifies expected artifacts.
5. Repairs failures automatically via a tuning agent retry loop.

All model/training/evaluation logic is generated at runtime; it is not embedded in the orchestrator classes.
Although the default data paths target CHF datasets, the same framework can be steered via strict human task specs for other tabular regression tasks that use MLP + deep ensemble patterns.

## Repository Structure

- `src/`: Supervisor orchestration, agent definitions, schemas, deterministic execution agent, and local tools.
- `scripts/run_pipeline.py`: CLI launcher.
- `data/`: Input CSVs.
- `generated/`: Generated scripts per run.
- `runs/`: Runtime outputs per run (`state.json`, logs, artifacts, checkpoints, plots, metrics).
- `tests/`: Minimal unit tests.

## Data Paths

The pipeline uses fixed paths:

- `./data/train.csv`
- `./data/validation.csv`
- `./data/testing.csv`

For compatibility with existing files, if `validation.csv` or `testing.csv` is missing and `val.csv`/`test.csv` exists, the supervisor copies them into the required fixed names.

## Setup

From `examples/chf_multi_agents`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Required environment variable:

```bash
export OPENAI_API_KEY="<your_api_key>"
```

Optional model override:

```bash
export CHF_AGENT_MODEL="gpt-5-mini"
```

## Run

From `examples/chf_multi_agents`:

```bash
python scripts/run_pipeline.py
```

Equivalent module form:

```bash
python -m src.cli
```

Or from repository root:

```bash
uv run python examples/chf_multi_agents/scripts/run_pipeline.py --project-root examples/chf_multi_agents
```

Runtime progress is printed to stdout with lightweight stage updates and a heartbeat every 30 seconds while long train/eval scripts are executing. Training/evaluation script stdout is also streamed live, so you can see model progress logs (for example validation RMSE every 5 epochs when configured).

Human-in-the-loop input uses a strict JSON task specification so behavior stays deterministic and easy to validate.
`input` and `output` must match CSV header names exactly (case-sensitive).
Modeling assumptions are fixed by design: regression + MLP + deep ensemble.

Resume options:

```bash
python scripts/run_pipeline.py --resume-latest
python scripts/run_pipeline.py --resume-state runs/<timestamp>/state.json
```

HITL strict task-spec example:

```bash
python scripts/run_pipeline.py --task-spec-json '{
  "input": ["Tube Diameter", "Heated Length", "Pressure", "Mass Flux", "Outlet Quality"],
  "output": "CHF",
  "data_already_normalized": true
}'
```

Or provide strict task-spec from file:

```bash
python scripts/run_pipeline.py --task-spec-file ./task_spec.json
```

## What Gets Produced

For each run (`runs/<timestamp>/`):

- `state.json`: Persistent stage state and metadata.
- `report.json`: Final run summary.
- `logs/`: Agent prompts/responses and script stdout/stderr logs.
- `artifacts/`: Training artifacts and scaler/config outputs.
- `checkpoints/`: Per-ensemble-member model checkpoints.
- `predictions_test.csv`: Test predictions with aleatoric/epistemic/total uncertainty.
- `metrics.json`: Evaluation metrics (RMSE, MAE, MAPE, RMSPE, ±20%/±30% coverage).
- `plots/`: Parity plot, ratio plots, and error histograms.

## Notes

- The generated training script performs lightweight hyperparameter search (budgeted trials) before final deep ensemble training.
- Uncertainty decomposition follows:
  - Aleatoric: mean predicted variance across ensemble members.
  - Epistemic: variance of predicted means across ensemble members.
  - Total: aleatoric + epistemic.
- The execution stage retries with automated patching up to `--max-attempts`.

## License

MIT. See `LICENSE`.
