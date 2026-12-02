from __future__ import annotations

from pathlib import Path
import sys

import pytest


SOURCE_ROOT = Path(__file__).parents[1] / "src"
sys.path.insert(0, str(SOURCE_ROOT))

from cinemas_ppo.config import load_config
from cinemas_ppo.environment import PromptCase


@pytest.fixture
def default_config() -> dict:
    config_path = Path(__file__).parents[1] / "configs" / "default.json"
    return load_config(config_path)


@pytest.fixture
def prompt_case() -> PromptCase:
    return PromptCase(
        prompt_id="synthetic-test-001",
        text="A synthetic revision prompt used only for deterministic testing.",
        genre="science_fiction",
        difficulty="moderate",
        split="train",
    )
