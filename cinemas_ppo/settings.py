"""Read API credentials and manuscript-aligned runtime settings."""

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

from dotenv import dotenv_values


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = field(repr=False)
    openai_base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-2024-08-06"
    embedding_model: str = "text-embedding-3-small"
    creative_temperature: float = 0.7
    analytical_temperature: float = 0.2
    timeout_seconds: float = 120.0
    max_retries: int = 2
    max_output_tokens: int = 4096
    max_revision_rounds: int = 3
    max_schema_repairs: int = 1
    knowledge_top_k: int = 3
    kling_api_key: str = field(default="", repr=False)
    kling_access_key: str = field(default="", repr=False)
    kling_secret_key: str = field(default="", repr=False)
    kling_base_url: str = "https://api-singapore.klingai.com"
    kling_model: str = "kling-v1-6"
    kling_mode: str = "std"
    kling_duration_seconds: int = 5
    kling_aspect_ratio: str = "16:9"
    output_dir: Path = PACKAGE_ROOT.parent / "output" / "cinemas_api_runs"

    def public_config(self) -> dict:
        """Return an explicit allowlist; credentials and endpoint queries are excluded."""
        return {
            "model": self.model, "embedding_model": self.embedding_model,
            "creative_temperature": self.creative_temperature,
            "analytical_temperature": self.analytical_temperature,
            "timeout_seconds": self.timeout_seconds, "max_retries": self.max_retries,
            "max_output_tokens": self.max_output_tokens,
            "max_revision_rounds": self.max_revision_rounds,
            "max_schema_repairs": self.max_schema_repairs,
            "knowledge_top_k": self.knowledge_top_k,
            "kling_model": self.kling_model, "kling_mode": self.kling_mode,
            "kling_duration_seconds": self.kling_duration_seconds,
            "kling_aspect_ratio": self.kling_aspect_ratio,
        }

    def require_video_credentials(self) -> None:
        if not self.kling_api_key and not (self.kling_access_key and self.kling_secret_key):
            raise ValueError("Set KLING_API_KEY or both KLING_ACCESS_KEY and KLING_SECRET_KEY")


def load_settings(
    env_file: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    require_openai: bool = True,
) -> Settings:
    """Read .env, falling back to .example.env; process values override file values.

    An explicit --env-file can point directly to an edited .example.env.
    dotenv interpolation is disabled so literal characters in keys are preserved.
    """
    if env_file is not None:
        path = Path(env_file).expanduser().resolve()
    else:
        path = PACKAGE_ROOT / ".env"
        if not path.is_file():
            path = PACKAGE_ROOT / ".example.env"
    if not path.is_file():
        raise ValueError(f"Configuration file not found: {path}")
    values = {key: value for key, value in dotenv_values(path, interpolate=False).items() if value is not None}
    values.update(os.environ if environ is None else environ)

    def string(name: str, default: str = "") -> str:
        return str(values.get(name, default)).strip()

    def number(name: str, default: float, low: float, high: float) -> float:
        try:
            value = float(string(name, str(default)))
        except ValueError:
            raise ValueError(f"{name} must be numeric") from None
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must lie in [{low}, {high}]")
        return value

    def integer(name: str, default: int, low: int, high: int) -> int:
        value = number(name, default, low, high)
        if not value.is_integer():
            raise ValueError(f"{name} must be an integer")
        return int(value)

    def endpoint(name: str, default: str) -> str:
        value = string(name, default).rstrip("/")
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError(f"{name} must be an HTTPS endpoint without embedded credentials or query parameters")
        return value

    key = string("OPENAI_API_KEY")
    if require_openai and (not key or key.lower() in {"your_api_key", "replace_me", "sk-..."}):
        raise ValueError("Set OPENAI_API_KEY in .env, .example.env, or the process environment")
    output_dir = Path(string("OUTPUT_DIR", "../output/cinemas_api_runs")).expanduser()
    if not output_dir.is_absolute():
        output_dir = PACKAGE_ROOT / output_dir
    output_dir = output_dir.resolve()
    if output_dir == PACKAGE_ROOT or PACKAGE_ROOT in output_dir.parents:
        raise ValueError("OUTPUT_DIR must be outside the supplementary-code directory")
    mode = string("KLING_MODE", "std")
    duration = integer("KLING_DURATION_SECONDS", 5, 5, 10)
    ratio = string("KLING_ASPECT_RATIO", "16:9")
    if mode not in {"std", "pro"} or duration not in {5, 10} or ratio not in {"16:9", "9:16", "1:1"}:
        raise ValueError("Invalid KLING_MODE, KLING_DURATION_SECONDS, or KLING_ASPECT_RATIO")
    if string("KLING_MODEL", "kling-v1-6") == "kling-v1-6" and mode != "std":
        raise ValueError("Use KLING_MODE=std for kling-v1-6 text-to-video")
    return Settings(
        openai_api_key=key,
        openai_base_url=endpoint("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        model=string("OPENAI_MODEL", "gpt-4o-2024-08-06"),
        embedding_model=string("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        creative_temperature=number("CREATIVE_TEMPERATURE", .7, 0., 2.),
        analytical_temperature=number("ANALYTICAL_TEMPERATURE", .2, 0., 2.),
        timeout_seconds=number("API_TIMEOUT_SECONDS", 120., 1., 600.),
        max_retries=integer("API_MAX_RETRIES", 2, 0, 5),
        max_output_tokens=integer("MAX_OUTPUT_TOKENS", 4096, 256, 16384),
        max_revision_rounds=integer("MAX_REVISION_ROUNDS", 3, 1, 3),
        max_schema_repairs=integer("MAX_SCHEMA_REPAIRS", 1, 0, 3),
        knowledge_top_k=integer("KNOWLEDGE_TOP_K", 3, 1, 20),
        kling_api_key=string("KLING_API_KEY"),
        kling_access_key=string("KLING_ACCESS_KEY"),
        kling_secret_key=string("KLING_SECRET_KEY"),
        kling_base_url=endpoint("KLING_BASE_URL", "https://api-singapore.klingai.com"),
        kling_model=string("KLING_MODEL", "kling-v1-6"), kling_mode=mode,
        kling_duration_seconds=duration, kling_aspect_ratio=ratio,
        output_dir=output_dir,
    )
