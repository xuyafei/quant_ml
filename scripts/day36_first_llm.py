
from __future__ import annotations

import argparse
import sys

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from src.llm.client import (
    LLMClient,
    load_llm_config,
)


DEFAULT_QUESTION = (
    "请解释股票市盈率 PE 的定义、"
    "计算公式，以及为什么不能仅凭"
    "低 PE 就认定股票被低估。"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Day36：第一个金融 LLM API 程序"
        )
    )

    parser.add_argument(
        "--provider",
        choices=["openai", "deepseek"],
        default=None,
        help="模型服务商",
    )

    parser.add_argument(
        "--question",
        type=str,
        default=DEFAULT_QUESTION,
        help="向模型提出的问题",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=500,
        help="最大生成 Token 数",
    )

    args = parser.parse_args()

    client = None

    try:
        config = load_llm_config(
            provider=args.provider
        )

        client = LLMClient(config)

        print("=" * 60)
        print("Day36：第一个金融 LLM API 程序")
        print("=" * 60)

        print("Provider：", config.provider)
        print("Model：", config.model)
        print("Question：", args.question)

        print("\n正在请求模型...\n")

        result = client.ask(
            question=args.question,
            max_tokens=args.max_tokens,
        )

        print("模型回答：")
        print("-" * 60)
        print(result.content)
        print("-" * 60)

        print("\nAPI 使用情况：")
        print(
            "实际模型：",
            result.model,
        )
        print(
            "结束原因：",
            result.finish_reason,
        )
        print(
            "输入 Token：",
            result.prompt_tokens,
        )
        print(
            "输出 Token：",
            result.completion_tokens,
        )
        print(
            "总 Token：",
            result.total_tokens,
        )

        if result.finish_reason == "length":
            print(
                "\n警告：输出达到长度限制，"
                "回答可能不完整。"
            )

        return 0

    except AuthenticationError:
        print(
            "认证失败：请检查 API Key",
            file=sys.stderr,
        )

    except RateLimitError:
        print(
            "请求受到速率限制，"
            "请检查额度和频率限制",
            file=sys.stderr,
        )

    except APITimeoutError:
        print(
            "API 请求超时",
            file=sys.stderr,
        )

    except APIConnectionError:
        print(
            "无法连接模型服务，"
            "请检查网络和 Base URL",
            file=sys.stderr,
        )

    except APIStatusError as exc:
        print(
            f"API 返回错误：HTTP {exc.status_code}",
            file=sys.stderr,
        )

    except (
        ValueError,
        TypeError,
        RuntimeError,
    ) as exc:
        print(
            f"运行失败：{exc}",
            file=sys.stderr,
        )

    finally:
        if client is not None:
            client.close()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
