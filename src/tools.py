"""Local tool implementations and guardrails for CHF multi-agent execution."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from agents import function_tool

from .schemas import (
    TARGET_COLUMN_CANDIDATES,
    CsvSummary,
    MetricsQuickSummary,
    TrainingArtifactsSummary,
)


class PathGuardError(ValueError):
    """Raised when a path violates project guardrails."""


class PathGuard:
    """Restrict file access to an approved set of directories."""

    def __init__(
        self,
        project_root: Path,
        read_roots: list[Path],
        write_roots: list[Path],
    ) -> None:
        self.project_root = project_root.resolve()
        self.read_roots = [root.resolve() for root in read_roots]
        self.write_roots = [root.resolve() for root in write_roots]

    def _resolve(self, path: str | Path) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = (self.project_root / candidate).resolve()
        else:
            candidate = candidate.resolve()
        return candidate

    @staticmethod
    def _is_within_any(path: Path, roots: list[Path]) -> bool:
        for root in roots:
            try:
                path.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def resolve_read_path(self, path: str | Path) -> Path:
        """Resolve and validate a read path."""
        resolved = self._resolve(path)
        if not self._is_within_any(resolved, self.read_roots):
            raise PathGuardError(f"Read path is outside allowed roots: {resolved}")
        return resolved

    def resolve_write_path(self, path: str | Path) -> Path:
        """Resolve and validate a write path."""
        resolved = self._resolve(path)
        if not self._is_within_any(resolved, self.write_roots):
            raise PathGuardError(f"Write path is outside allowed roots: {resolved}")
        return resolved


def list_project_tree(root: Path, max_depth: int = 3) -> dict[str, Any]:
    """Return a bounded recursive directory tree."""
    max_depth = max(0, max_depth)

    def walk(path: Path, depth: int) -> dict[str, Any]:
        node: dict[str, Any] = {
            "name": path.name or str(path),
            "path": str(path),
            "type": "dir" if path.is_dir() else "file",
        }
        if not path.is_dir() or depth >= max_depth:
            return node

        children: list[dict[str, Any]] = []
        try:
            for child in sorted(path.iterdir(), key=lambda entry: entry.name.lower()):
                children.append(walk(child, depth + 1))
        except OSError as exc:
            node["error"] = str(exc)
            return node

        node["children"] = children
        return node

    return walk(root, 0)


def read_text(path: Path) -> str:
    """Read a UTF-8 text file."""
    return path.read_text(encoding="utf-8")


def write_text(path: Path, content: str) -> dict[str, Any]:
    """Write UTF-8 text and return file metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return {"path": str(path), "bytes": len(content.encode("utf-8"))}


def _normalize_column_name(name: str) -> str:
    """Normalize column names for stable target matching."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


def summarize_csv(path: Path) -> CsvSummary:
    """Summarize CSV schema and infer a likely target column."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        if columns is None:
            raise ValueError(f"CSV has no header row: {path}")

        missing_counts = {column: 0 for column in columns}
        numeric_flags = {column: True for column in columns}
        head: list[dict[str, Any]] = []
        row_count = 0

        for row in reader:
            row_count += 1
            if len(head) < 5:
                head.append(dict(row))

            for column in columns:
                raw_value = row.get(column)
                value = "" if raw_value is None else str(raw_value).strip()
                if value == "":
                    missing_counts[column] += 1
                    continue
                if numeric_flags[column]:
                    try:
                        float(value)
                    except ValueError:
                        numeric_flags[column] = False

    numeric_columns = [column for column in columns if numeric_flags[column]]
    dtypes = {column: "float64" if numeric_flags[column] else "string" for column in columns}

    if row_count == 0:
        missingness = {column: 0.0 for column in columns}
    else:
        missingness = {column: missing_counts[column] / float(row_count) for column in columns}

    normalized_candidates = {_normalize_column_name(item) for item in TARGET_COLUMN_CANDIDATES}
    suggested_target_column: str | None = None
    for column in columns:
        if _normalize_column_name(column) in normalized_candidates:
            suggested_target_column = column
            break

    if suggested_target_column is None and numeric_columns:
        suggested_target_column = numeric_columns[-1]

    return CsvSummary(
        path=str(path),
        row_count=row_count,
        columns=list(columns),
        dtypes=dtypes,
        numeric_columns=numeric_columns,
        missingness=missingness,
        head=head,
        suggested_target_column=suggested_target_column,
    )


def run_python_script(
    path: Path,
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout_sec: int = 3600,
    progress_interval_sec: int | None = None,
    progress_label: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
    output_callback: Callable[[Literal["stdout", "stderr"], str], None] | None = None,
) -> dict[str, Any]:
    """Execute a Python script and return process details."""
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    merged_env.setdefault("PYTHONUNBUFFERED", "1")

    heartbeat_stop = threading.Event()
    heartbeat_thread: threading.Thread | None = None
    started = time.perf_counter()

    interval = progress_interval_sec if progress_interval_sec is not None else 0
    if progress_callback is not None and interval > 0:
        label = progress_label or path.name

        def _heartbeat_loop() -> None:
            while not heartbeat_stop.wait(interval):
                elapsed_sec = int(time.perf_counter() - started)
                progress_callback(f"[{label}] running... {elapsed_sec}s elapsed")

        heartbeat_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
        heartbeat_thread.start()

    try:
        process = subprocess.Popen(
            [sys.executable, "-u", str(path)],
            cwd=str(cwd),
            env=merged_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []

        def _consume_stream(
            stream_name: Literal["stdout", "stderr"],
            sink: list[str],
        ) -> None:
            stream = process.stdout if stream_name == "stdout" else process.stderr
            if stream is None:
                return
            for line in iter(stream.readline, ""):
                sink.append(line)
                if output_callback is not None:
                    output_callback(stream_name, line.rstrip("\n"))
            stream.close()

        stdout_thread = threading.Thread(
            target=_consume_stream,
            args=("stdout", stdout_chunks),
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=_consume_stream,
            args=("stderr", stderr_chunks),
            daemon=True,
        )
        stdout_thread.start()
        stderr_thread.start()

        timed_out = False
        exit_code: int
        try:
            process.wait(timeout=timeout_sec)
            exit_code = int(process.returncode or 0)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            exit_code = -9
            if output_callback is not None:
                output_callback(
                    "stderr",
                    f"Timed out after {timeout_sec} seconds.",
                )
        finally:
            stdout_thread.join(timeout=1.0)
            stderr_thread.join(timeout=1.0)

        stdout_text = "".join(stdout_chunks)
        stderr_text = "".join(stderr_chunks)
        if timed_out:
            stderr_text = f"{stderr_text}\nTimed out after {timeout_sec} seconds."

        return {
            "exit_code": exit_code,
            "stdout": stdout_text,
            "stderr": stderr_text,
            "timed_out": timed_out,
        }
    finally:
        heartbeat_stop.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=0.2)


def artifact_exists(paths: list[Path]) -> tuple[bool, list[str]]:
    """Check whether all expected artifact paths exist."""
    missing = [str(path) for path in paths if not path.exists()]
    return len(missing) == 0, missing


def parse_training_summary(path: Path) -> TrainingArtifactsSummary:
    """Parse training_summary.json into a compact success summary."""
    if not path.exists():
        return TrainingArtifactsSummary(
            ok=False,
            success=False,
            message=f"Training summary missing: {path}",
        )

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return TrainingArtifactsSummary(ok=False, success=False, message=f"Invalid JSON: {exc}")

    if not isinstance(payload, dict):
        return TrainingArtifactsSummary(
            ok=False,
            success=False,
            message="training_summary.json is not an object",
        )

    return TrainingArtifactsSummary.from_training_dict(payload)


def parse_metrics(path: Path) -> MetricsQuickSummary:
    """Parse metrics.json into a compact success summary."""
    if not path.exists():
        return MetricsQuickSummary(ok=False, success=False, message=f"Metrics file missing: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return MetricsQuickSummary(ok=False, success=False, message=f"Invalid JSON: {exc}")

    if not isinstance(payload, dict):
        return MetricsQuickSummary(ok=False, success=False, message="metrics.json is not an object")

    return MetricsQuickSummary.from_metrics_dict(payload)


@dataclass
class Toolset:
    """Container for direct-call tools and SDK function tools."""

    path_guard: PathGuard
    agent_tools: list[Any]


def build_toolset(
    project_root: Path,
    data_dir: Path,
    generated_dir: Path,
    run_dir: Path,
) -> Toolset:
    """Build guarded local tools for coding and tuning agents."""
    guard = PathGuard(
        project_root=project_root,
        read_roots=[project_root, data_dir, generated_dir, run_dir],
        write_roots=[generated_dir, run_dir],
    )

    @function_tool(name_override="safe_path_guardrails")
    def safe_path_guardrails(path: str, mode: Literal["read", "write"] = "read") -> dict[str, Any]:
        """Validate whether a path is allowed for read or write access."""
        try:
            if mode == "write":
                resolved = guard.resolve_write_path(path)
            else:
                resolved = guard.resolve_read_path(path)
            return {"allowed": True, "resolved_path": str(resolved)}
        except PathGuardError as exc:
            return {"allowed": False, "error": str(exc)}

    @function_tool(name_override="list_project_tree")
    def list_project_tree_tool(root: str, max_depth: int = 3) -> dict[str, Any]:
        """List project files with bounded recursion depth."""
        resolved_root = guard.resolve_read_path(root)
        return list_project_tree(resolved_root, max_depth=max_depth)

    @function_tool(name_override="read_text")
    def read_text_tool(path: str) -> str:
        """Read UTF-8 file content from an allowed path."""
        resolved_path = guard.resolve_read_path(path)
        return read_text(resolved_path)

    @function_tool(name_override="write_text")
    def write_text_tool(path: str, content: str) -> dict[str, Any]:
        """Write UTF-8 content to an allowed path."""
        resolved_path = guard.resolve_write_path(path)
        return write_text(resolved_path, content)

    @function_tool(name_override="summarize_csv")
    def summarize_csv_tool(path: str) -> dict[str, Any]:
        """Summarize CSV columns, dtypes, missingness, and target suggestion."""
        resolved_path = guard.resolve_read_path(path)
        summary = summarize_csv(resolved_path)
        return summary.model_dump()

    @function_tool(name_override="run_python_script")
    def run_python_script_tool(
        path: str,
        cwd: str,
        env_items: list[str] | None = None,
        timeout_sec: int = 3600,
    ) -> dict[str, Any]:
        """Run a local Python script from an allowed working directory."""
        resolved_path = guard.resolve_read_path(path)
        resolved_cwd = guard.resolve_read_path(cwd)
        env: dict[str, str] | None = None
        if env_items:
            env = {}
            for item in env_items:
                if "=" not in item:
                    raise ValueError("Each env_items entry must have KEY=VALUE format.")
                key, value = item.split("=", 1)
                env[key] = value
        return run_python_script(resolved_path, resolved_cwd, env=env, timeout_sec=timeout_sec)

    @function_tool(name_override="artifact_exists")
    def artifact_exists_tool(paths: list[str]) -> dict[str, Any]:
        """Return whether all file paths currently exist."""
        resolved_paths = [guard.resolve_read_path(path) for path in paths]
        exists, missing = artifact_exists(resolved_paths)
        return {"all_exist": exists, "missing": missing}

    return Toolset(
        path_guard=guard,
        agent_tools=[
            safe_path_guardrails,
            list_project_tree_tool,
            read_text_tool,
            write_text_tool,
            summarize_csv_tool,
            run_python_script_tool,
            artifact_exists_tool,
        ],
    )
