"""Load EvalKit settings from .env and a YAML config file.

This module uses only the standard library. It reads a small, common
subset of YAML: nested mappings, lists of scalars, comments, and scalar
values (strings, numbers, booleans, null). Key values are never printed.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, SecretStr

from evalkit.schemas import ExperimentConfig, ModelConfig

JUDGE_SAME_AS_SUBJECT_WARNING = (
    "Judge model %r is the same as the model under test %r. "
    "Use a different judge_model for reliable scores."
)


class Settings(BaseModel):
    """Resolved EvalKit settings."""

    models: dict[str, ModelConfig] = Field(default_factory=dict)
    judge_model: str | None = None
    judge_base_url: str | None = None
    judge_api_key: SecretStr | None = None
    allow_same_judge: bool = False
    daily_request_budget: int = 100
    cache_dir: Path = Path(".cache/evalkit")
    request_timeout: float = 60.0

    def model_config_for(self, name: str) -> ModelConfig:
        """Return the model config stored under a name."""
        if name not in self.models:
            raise KeyError(f"Unknown model name: {name}")
        return self.models[name]


def load_settings(
    config_path: str | Path = "evalkit.yaml",
    env_path: str | Path = ".env",
    *,
    budget_env: str = "DAILY_REQUEST_BUDGET",
) -> Settings:
    """Load settings from a YAML file and a .env file.

    Values in the process environment win over values in .env.
    Values in .env win over values in the YAML file.
    ``budget_env`` names the env variable that sets the daily request budget.
    """
    env = load_env_file(env_path)
    env.update(os.environ)

    path = Path(config_path)
    raw = parse_yaml(path.read_text(encoding="utf-8")) if path.exists() else {}

    timeout = _env_float(env, "REQUEST_TIMEOUT", raw.get("request_timeout", 60.0))
    budget = _env_int(env, budget_env, raw.get("daily_request_budget", 100))
    cache_dir = env.get("CACHE_DIR") or raw.get("cache_dir") or ".cache/evalkit"

    models: dict[str, ModelConfig] = {}
    for name, entry in (raw.get("models") or {}).items():
        data = dict(entry or {})
        data.setdefault("timeout", timeout)
        key_env = data.get("api_key_env")
        if key_env and not data.get("api_key") and env.get(key_env):
            data["api_key"] = env[key_env]
        models[name] = ModelConfig(**data)

    judge_base_url = env.get("JUDGE_BASE_URL") or raw.get("judge_base_url") or None
    judge_api_key_raw = env.get("JUDGE_API_KEY") or raw.get("judge_api_key")
    judge_api_key = SecretStr(str(judge_api_key_raw)) if judge_api_key_raw else None
    allow_same_judge = _env_bool(
        env, "ALLOW_SAME_JUDGE", raw.get("allow_same_judge", False)
    )

    return Settings(
        models=models,
        judge_model=raw.get("judge_model"),
        judge_base_url=judge_base_url,
        judge_api_key=judge_api_key,
        allow_same_judge=allow_same_judge,
        daily_request_budget=budget,
        cache_dir=Path(cache_dir),
        request_timeout=timeout,
    )


def resolve_judge_config(settings: Settings, subject_model: str) -> ModelConfig:
    """Return the judge model config for a subject model.

    Uses ``settings.judge_model`` when set. Falls back to the subject
    model provider when the judge model is not set or is given as a raw
    model id that matches the subject. JUDGE_BASE_URL and JUDGE_API_KEY
    override the judge base URL and key when set.
    """
    subject_config = settings.model_config_for(subject_model)
    if settings.judge_model is None:
        judge_config = subject_config
    elif settings.judge_model in settings.models:
        judge_config = settings.model_config_for(settings.judge_model)
    elif settings.judge_model == subject_config.model:
        judge_config = subject_config
    else:
        raise KeyError(f"Unknown judge model name: {settings.judge_model}")

    updates: dict[str, Any] = {}
    if settings.judge_base_url:
        updates["base_url"] = settings.judge_base_url
    if settings.judge_api_key is not None and settings.judge_api_key.get_secret_value():
        updates["api_key"] = settings.judge_api_key
    if updates:
        judge_config = judge_config.model_copy(update=updates)
    return judge_config


def judge_is_same_as_subject(settings: Settings, subject_model: str) -> bool:
    """Return True when the judge resolves to the same model id as the subject."""
    subject_config = settings.model_config_for(subject_model)
    judge_config = resolve_judge_config(settings, subject_model)
    return judge_config.model == subject_config.model


def check_judge_models(
    subject_model: str | None,
    judge_model: str | None,
    *,
    allow_same_judge: bool = False,
) -> bool:
    """Compare judge and subject model names.

    Raises a friendly ValueError when they match and allow_same_judge is
    false. Logs a warning and returns True when they match and it is true.
    """
    if not subject_model or not judge_model or subject_model != judge_model:
        return False
    if not allow_same_judge:
        raise ValueError(
            f"Judge model {judge_model!r} is the same as the model under test "
            f"{subject_model!r}. Pick a different judge_model or set allow_same_judge: true."
        )
    logging.getLogger("evalkit").warning(
        JUDGE_SAME_AS_SUBJECT_WARNING, judge_model, subject_model
    )
    return True


def enforce_judge_independence(
    settings: Settings,
    subject_model: str,
    *,
    warned: set[tuple[str, str]] | None = None,
) -> bool:
    """Check the configured judge against a subject model.

    Raises a friendly error when the judge model id equals the subject
    model id and allow_same_judge is false. When allow_same_judge is true,
    logs one warning per (subject, judge) pair in ``warned`` and returns True.
    """
    subject_config = settings.model_config_for(subject_model)
    judge_config = resolve_judge_config(settings, subject_model)
    if judge_config.model != subject_config.model:
        return False
    if not settings.allow_same_judge:
        raise ValueError(
            f"Judge model {judge_config.model!r} is the same as the model under test "
            f"{subject_config.model!r}. Pick a different judge_model or set "
            "allow_same_judge: true in evalkit.yaml to allow it."
        )
    key = (subject_config.model, judge_config.model)
    if warned is None or key not in warned:
        logging.getLogger("evalkit").warning(
            JUDGE_SAME_AS_SUBJECT_WARNING, judge_config.model, subject_config.model
        )
        if warned is not None:
            warned.add(key)
    return True


def build_judge_client(
    settings: Settings,
    subject_model: str,
    *,
    cache: Any | None = None,
    budget: Any | None = None,
    client_factory: Callable[..., Any] | None = None,
    warned: set[tuple[str, str]] | None = None,
) -> tuple[Any, bool]:
    """Build a separate judge client from settings.

    Returns the OpenAI-compatible client for the judge model and a flag
    that is True when the judge model equals the model under test.
    """
    from evalkit.clients import DiskCache, OpenAICompatibleClient

    judge_config = resolve_judge_config(settings, subject_model)
    same = enforce_judge_independence(settings, subject_model, warned=warned)
    if cache is None:
        cache = DiskCache(settings.cache_dir)
    client = OpenAICompatibleClient(
        judge_config, cache, budget, client_factory=client_factory
    )
    return client, same


def load_experiment(path: str | Path) -> ExperimentConfig:
    """Load an experiment YAML file.

    Relative paths inside the experiment are resolved from the
    current working directory.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Experiment file not found: {file_path}")
    raw = parse_yaml(file_path.read_text(encoding="utf-8"))
    return ExperimentConfig(**raw)


def apply_experiment_overrides(
    settings: Settings, experiment: ExperimentConfig
) -> Settings:
    """Return settings with model choices from the experiment applied."""
    if experiment.judge_model is None:
        return settings
    return settings.model_copy(update={"judge_model": experiment.judge_model})


def enforce_experiment_judge_independence(
    settings: Settings, experiment: ExperimentConfig
) -> list[str]:
    """Check that the judge differs from every model under test.

    Raises a ValueError when the judge and a model under test are the same
    and allow_same_judge is false. Returns the names of models under test
    that share their model id with the judge when allow_same_judge is true.
    """
    if settings.judge_model is None:
        raise ValueError(
            "No judge_model is set. Set judge_model in the experiment file or evalkit.yaml."
        )
    for model_name in experiment.models:
        if model_name not in settings.models:
            raise KeyError(f"Unknown model name: {model_name}")
    if settings.judge_model not in settings.models:
        subject_ids = {settings.models[name].model for name in experiment.models}
        if settings.judge_model not in subject_ids:
            raise KeyError(f"Unknown judge model name: {settings.judge_model}")

    warned: set[tuple[str, str]] = set()
    same_models: list[str] = []
    for model_name in experiment.models:
        if enforce_judge_independence(settings, model_name, warned=warned):
            same_models.append(model_name)
    return same_models


def load_env_file(path: str | Path) -> dict[str, str]:
    """Parse KEY=VALUE lines from a .env file. Return an empty dict if absent."""
    file_path = Path(path)
    if not file_path.exists():
        return {}

    values: dict[str, str] = {}
    for raw_line in file_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, sep, value = line.partition("=")
        if not sep or not key.strip():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def parse_yaml(text: str) -> dict[str, Any]:
    """Parse a small YAML subset into a dict.

    Supports nested mappings, lists of scalars, comments, and scalars.
    """
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        content = _strip_comment(raw_line)
        if not content.strip():
            continue
        indent = len(content) - len(content.lstrip(" "))
        lines.append((indent, content.strip()))
    if not lines:
        return {}

    value, index = _parse_block(lines, 0, lines[0][0])
    if index != len(lines):
        raise ValueError(f"Unexpected YAML content near line {index + 1}.")
    if not isinstance(value, dict):
        raise ValueError("Top-level YAML value must be a mapping.")
    return value


def _parse_block(
    lines: list[tuple[int, str]], index: int, indent: int
) -> tuple[Any, int]:
    content = lines[index][1]
    if content == "-" or content.startswith("- "):
        return _parse_list(lines, index, indent)
    return _parse_mapping(lines, index, indent)


def _parse_mapping(
    lines: list[tuple[int, str]], index: int, indent: int
) -> tuple[dict[str, Any], int]:
    result: dict[str, Any] = {}
    while index < len(lines):
        line_indent, content = lines[index]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise ValueError(f"Unexpected YAML indentation near line {index + 1}.")
        if content == "-" or content.startswith("- "):
            break
        key, sep, rest = content.partition(":")
        if not sep or not key.strip():
            raise ValueError(f"Expected 'key: value' near line {index + 1}.")
        key, rest = key.strip(), rest.strip()
        index += 1
        if rest:
            result[key] = _parse_scalar(rest)
        elif index < len(lines) and lines[index][0] > indent:
            value, index = _parse_block(lines, index, lines[index][0])
            result[key] = value
        else:
            result[key] = None
    return result, index


def _parse_list(
    lines: list[tuple[int, str]], index: int, indent: int
) -> tuple[list[Any], int]:
    result: list[Any] = []
    while index < len(lines):
        line_indent, content = lines[index]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise ValueError(f"Unexpected YAML indentation near line {index + 1}.")
        if not (content == "-" or content.startswith("- ")):
            break
        item = content[1:].strip()
        index += 1
        if not item:
            if index < len(lines) and lines[index][0] > indent:
                value, index = _parse_block(lines, index, lines[index][0])
                result.append(value)
            else:
                result.append(None)
        elif item[0] in "\"'":
            result.append(_parse_scalar(item))
        elif ":" in item:
            raise ValueError(
                f"List items that are mappings are not supported (line {index})."
            )
        else:
            result.append(_parse_scalar(item))
    return result, index


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    lower = value.lower()
    if lower in ("true", "false"):
        return lower == "true"
    if lower in ("null", "none", "~"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _strip_comment(line: str) -> str:
    quote: str | None = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i]
    return line


def _env_int(env: dict[str, str], name: str, default: Any) -> int:
    raw = env.get(name)
    return int(raw) if raw else int(default or 0)


def _env_float(env: dict[str, str], name: str, default: Any) -> float:
    raw = env.get(name)
    return float(raw) if raw else float(default)


def _env_bool(env: dict[str, str], name: str, default: Any) -> bool:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        if isinstance(default, bool):
            return default
        return str(default).strip().lower() in ("true", "1", "yes", "on")
    return str(raw).strip().lower() in ("true", "1", "yes", "on")
