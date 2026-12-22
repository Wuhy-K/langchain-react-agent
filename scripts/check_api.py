"""CLI entry point to verify the configured LLM API connection."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.api_client import check_api_connection  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Check DeepSeek/OpenAI-compatible API connectivity.")
    parser.add_argument("--prompt", default="请只回复：API连接成功", help="test prompt")
    parser.add_argument("--system", default=None, help="optional system prompt")
    parser.add_argument("--tool-check", action="store_true", help="also verify model tool-calling support")
    args = parser.parse_args()

    result = check_api_connection(prompt=args.prompt, system_prompt=args.system, check_tools=args.tool_check)
    if result["status"] == "not_configured":
        print(result["message"])
        return 1
    if not result["ok"]:
        print(f"API 调用失败：{result.get('error_type', 'Error')}: {result['message']}")
        print("请检查 .env 中的 API Key、base_url、model 与网络/余额状态。")
        return 1

    print(f"API 配置：{result['provider']} / {result['model']} / {result['base_url']}")
    print(f"连接成功（{result['latency_ms']} ms）：{result['content']}")
    if args.tool_check:
        if result.get("tool_calling_ok"):
            print(f"工具调用检查通过（{result.get('latency_ms', 0)} ms）：{result.get('tool_calls')}")
        else:
            print(f"工具调用检查未通过：{result.get('error') or result.get('tool_calls')}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
