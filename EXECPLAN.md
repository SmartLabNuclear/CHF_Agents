# Build Supervisor-Centric CHF Multi-Agent Pipeline

This ExecPlan is a living document. The sections Progress, Surprises & Discoveries, Decision Log, and Outcomes & Retrospective must stay up to date as work proceeds.

If PLANS.md is present in the repo, maintain this document in accordance with it and link back to it by path.

## Purpose / Big Picture

Create an open-source-ready project under `examples/chf_multi_agents` that uses the OpenAI Agents SDK to orchestrate a supervisor-centric multi-agent workflow. The system must inspect local CHF datasets, generate stand-alone ML scripts under `generated/`, execute them end-to-end, persist run state and artifacts under `runs/<timestamp>/`, and automatically patch failed scripts via a repair loop.

## Progress

- [x] (2026-02-23 15:20Z) Gathered repository constraints, required skills, and existing `examples/chf_multi_agents` contents.
- [x] (2026-02-23 15:22Z) Reviewed local Agents SDK APIs for tools, structured outputs, and usage tracking.
- [x] (2026-02-23 15:33Z) Scaffolded project files and core package modules.
- [x] (2026-02-23 15:41Z) Implemented supervisor, coding, tuning, and execution agents with stage machine and repair loop.
- [x] (2026-02-23 15:44Z) Added README/LICENSE/.gitignore/requirements and minimal tests.
- [x] (2026-02-23 15:49Z) Ran `$code-change-verification`; blocked by missing `uv` executable in this environment.
- [x] (2026-02-23 15:50Z) Ran fallback syntax validation via `python3 -m compileall`.
- [x] (2026-02-23 15:56Z) Prepared final summary and `$pr-draft-summary` block for handoff.

## Surprises & Discoveries

- Observation: Existing CHF example directory only contains data files (`train.csv`, `val.csv`, `test.csv`) and no pipeline code.
  Evidence: `ls -la examples/chf_multi_agents` and `rg --files examples/chf_multi_agents`.
- Observation: The local `codex mcp list` command fails due user config parse error (`model_reasoning_effort=xhigh`), which blocks the docs MCP workflow.
  Evidence: Command output from `codex mcp list` with configuration error.
- Observation: Mandatory verification script cannot run in this shell because `uv` is not installed.
  Evidence: `bash .agents/skills/code-change-verification/scripts/run.sh` fails at `make format` with `make: uv: No such file or directory`.

## Decision Log

- Decision: Implement this as a self-contained package under `examples/chf_multi_agents/src/chf_multi_agents` with a script entrypoint in `scripts/`.
  Rationale: Keeps the project open-source ready and runnable independently while remaining compatible with repository lint/test tooling.
  Date/Author: 2026-02-23 / Codex.
- Decision: Keep all model/training/evaluation logic out of orchestrator code and require dynamic generation into `generated/<run_id>/` scripts.
  Rationale: Satisfies non-negotiable requirement A and enforces strict separation of concerns.
  Date/Author: 2026-02-23 / Codex.
- Decision: Backward compatibility risk is low because changes are additive under `examples/chf_multi_agents` and do not modify `src/agents` public runtime APIs.
  Rationale: No exported SDK constructor or field order changes are introduced.
  Date/Author: 2026-02-23 / Codex.

## Outcomes & Retrospective

Implemented a full supervisor-centric multi-agent CHF project under `examples/chf_multi_agents` with structured agent outputs, runtime script generation, deterministic execution checks, artifact verification, repair loops, run-state persistence, and project documentation. Added minimal unit tests for path guardrails and CSV summarization behavior. Full repository verification could not be completed in this environment because `uv` and required Python tooling modules are unavailable; syntax-level compilation checks succeeded.

## Context and Orientation

Relevant repository policy files:
- `AGENTS.md` defines mandatory verification and PR summary skills.
- `PLANS.md` defines ExecPlan authoring and maintenance requirements.

Implementation location:
- `examples/chf_multi_agents` will contain project docs, config, source package, and runnable script.

Runtime concept:
- Supervisor agent owns workflow state across ordered stages: `SCHEMA`, `GENERATE_MODEL`, `GENERATE_TRAIN`, `EXECUTE_TRAIN`, `GENERATE_EVAL`, `EXECUTE_EVAL`, `REPORT`.
- Coding and tuning agents return structured outputs containing full script text.
- Execution agent is deterministic local Python code that runs scripts and validates expected artifacts.

## Plan of Work

Create a small package with typed dataclasses/pydantic schemas, tool layer, agent factory layer, and supervisor orchestration. The supervisor will initialize run directories and state, summarize schema from required CSV paths, then ask coding/tuning agents to generate/patch scripts. Generated scripts are written to `generated/<run_id>/`, executed with explicit environment variables, and validated via artifact checks. Failures trigger retries with tuning-agent patches up to configured attempt limits.

## Concrete Steps

Run from repository root unless noted.

1. Create project files and source modules under `examples/chf_multi_agents`.
2. Implement tooling helpers and safe path guardrails.
3. Implement agent schemas and prompts for structured script generation/repair.
4. Implement supervisor orchestration, state persistence, logging, retries, and CLI.
5. Add README, MIT license copy, requirements, and optional tests.
6. Run verification stack:
   `bash .agents/skills/code-change-verification/scripts/run.sh`
7. Run git-inspection commands for PR draft summary.

## Validation and Acceptance

Acceptance will be demonstrated by:
- The project includes runnable command(s) in README.
- Source code defines all required local tools and agent roles.
- Supervisor stage machine and repair loop are implemented with persisted `runs/<timestamp>/state.json`.
- Generated-script workflow writes files under `generated/<run_id>/` and executes them via subprocess helper.
- Repository verification stack passes or failures are documented with remediation.

## Idempotence and Recovery

- The run command creates timestamped run directories; reruns do not overwrite prior runs.
- Resume mode can continue from an existing state file.
- Repair loop has bounded retries per stage to avoid infinite loops.

## Artifacts and Notes

- `examples/chf_multi_agents/EXECPLAN.md` tracks decisions and progress.
- Runtime logs will be written under `examples/chf_multi_agents/runs/<timestamp>/logs/`.

## Interfaces and Dependencies

Required Python modules at completion:
- `chf_multi_agents.cli` for command-line entrypoint.
- `chf_multi_agents.supervisor` for orchestration.
- `chf_multi_agents.agents` for supervisor/coding/tuning agent construction.
- `chf_multi_agents.tools` for local tool implementations.
- `chf_multi_agents.schemas` for structured outputs and state models.

Dependencies for standalone project (in `requirements.txt`):
- `openai-agents`
- `pydantic`
- `numpy`, `pandas`, `scikit-learn`, `matplotlib`
- `torch`
