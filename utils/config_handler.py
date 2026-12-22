"""Load YAML configuration and environment variables once per process."""

from pathlib import Path

import yaml
from dotenv import load_dotenv

from utils.path_tool import get_abs_path

load_dotenv(get_abs_path(".env"))


def _load_yaml(relative_path: str) -> dict:
    path = Path(get_abs_path(relative_path))
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


llm_conf = _load_yaml("config/llm.yml")
rag_conf = _load_yaml("config/rag.yml")
prompts_conf = _load_yaml("config/prompts.yml")
profile_conf = _load_yaml("config/profile.yml")
