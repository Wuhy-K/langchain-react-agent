"""Prompt template loader keyed by routed intent."""

from utils.config_handler import prompts_conf, profile_conf
from utils.path_tool import get_abs_path

PROMPT_KEYS = {
    "qa": "qa_prompt_path",
    "match": "analyze_prompt_path",
    "compare": "analyze_prompt_path",
    "report": "report_prompt_path",
}


def load_prompt(intent: str = "qa") -> str:
    key = PROMPT_KEYS.get(intent, "qa_prompt_path")
    path = get_abs_path(prompts_conf[key])
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_profile() -> list[str]:
    return list(profile_conf.get("skills", []))
