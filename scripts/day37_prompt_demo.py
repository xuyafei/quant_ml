
from __future__ import annotations

import argparse
import sys
import time

from datetime import date
from pathlib import Path

from src.llm.client import (
    LLMClient,
    load_llm_config,
)

from src.llm.prompts import (
    PromptLibrary,
    ShotMode,
)


# 以下均为虚构教学数据，
# 不对应真实上市公司。
DEMO_TEXTS = {
    "financial_report": (
        "某虚构上市公司2025年第三季度报告：\n"
        "营业收入120亿元，同比增长20%。\n"
        "净利润9亿元，同比下降10%。\n"
        "经营活动现金流净额6亿元。\n"
        "披露日期：2025-10-28。"
    ),

    "announcement": (
        "某虚构上市公司公告：\n"
        "公司与主要客户签订一项采购合同，"
        "合同金额5亿元。\n"
        "合同预计在未来两年内分期执行。\n"
        "实际履行仍存在不确定性。\n"
        "披露日期：2025-11-10。"
    ),

    "news_sentiment": (
        "某虚构上市公司新闻：\n"
        "公司核心产品销量同比增长25%，"
        "但受到原材料价格上涨影响，"
        "产品毛利率有所下降。\n"
        "报道日期：2025-11-15。"
    ),
}


def load_input_text(
    task: str,
    text: str | None,
    input_file: Path | None,
) -> str:

    if text is not None:
        return text

    if input_file is not None:
        return input_file.read_text(
            encoding="utf-8"
        )

    return DEMO_TEXTS[task]


def build_experiment_prompts(
    library: PromptLibrary,
    task: str,
    text: str,
    as_of_date: str,
    mode: ShotMode,
    compare: bool,
) -> dict[str, str]:

    if compare:
        return {
            "baseline": (
                "请分析以下金融材料：\n"
                f"{text}"
            ),

            "zero_shot": library.build(
                name=task,
                text=text,
                as_of_date=as_of_date,
                mode=ShotMode.ZERO,
            ),

            "few_shot": library.build(
                name=task,
                text=text,
                as_of_date=as_of_date,
                mode=ShotMode.FEW,
            ),
        }

    return {
        mode.value: library.build(
            name=task,
            text=text,
            as_of_date=as_of_date,
            mode=mode,
        )
    }


def main() -> int:

    library = PromptLibrary()

    parser = argparse.ArgumentParser(
        description="Day37 金融 Prompt 实验"
    )

    parser.add_argument(
        "--task",
        choices=library.list_templates(),
        default="financial_report",
    )

    parser.add_argument(
        "--mode",
        choices=[
            mode.value
            for mode in ShotMode
        ],
        default="zero",
    )

    parser.add_argument(
        "--provider",
        choices=["deepseek", "openai"],
        default=None,
    )

    parser.add_argument(
        "--as-of",
        default=date.today().isoformat(),
        help="研究时点，例如2025-12-31",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=800,
    )

    input_group = (
        parser.add_mutually_exclusive_group()
    )

    input_group.add_argument(
        "--text",
        type=str,
        default=None,
    )

    input_group.add_argument(
        "--input-file",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--compare",
        action="store_true",
        help="比较普通、Zero-shot和Few-shot",
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="实际调用LLM API，可能产生费用",
    )

    args = parser.parse_args()

    if args.max_tokens <= 0:
        parser.error(
            "--max-tokens 必须大于0"
        )

    client = None

    try:
        text = load_input_text(
            task=args.task,
            text=args.text,
            input_file=args.input_file,
        )

        template = library.get(
            args.task
        )

        prompts = build_experiment_prompts(
            library=library,
            task=args.task,
            text=text,
            as_of_date=args.as_of,
            mode=ShotMode(args.mode),
            compare=args.compare,
        )

        print("=" * 60)
        print("Day37：金融 Prompt 实验")
        print("=" * 60)

        print("任务：", args.task)
        print("模板版本：", template.version)
        print("研究时点：", args.as_of)
        print("实验数量：", len(prompts))

        if (
            args.text is None
            and args.input_file is None
        ):
            print("数据来源：虚构教学数据")

        if args.execute:
            config = load_llm_config(
                provider=args.provider
            )

            client = LLMClient(config)

            print("Provider：", config.provider)
            print("Model：", config.model)

        else:
            print(
                "运行模式：仅生成Prompt，"
                "不调用API"
            )

        results = []

        for name, prompt in prompts.items():

            print("\n" + "=" * 60)
            print("实验：", name)
            print("=" * 60)

            print("\n完整 Prompt：\n")
            print(prompt)

            print(
                "\nPrompt 字符数：",
                len(prompt),
            )

            if client is None:
                continue

            started = time.perf_counter()

            response = client.ask(
                question=prompt,
                max_tokens=args.max_tokens,
            )

            elapsed = (
                time.perf_counter() - started
            )

            print("\n模型回答：\n")
            print(response.content)

            print(
                "\n结束原因：",
                response.finish_reason,
            )

            if response.finish_reason == "length":
                print(
                    "警告：回答可能被截断"
                )

            results.append({
                "experiment": name,
                "prompt_tokens": (
                    response.prompt_tokens
                ),
                "completion_tokens": (
                    response.completion_tokens
                ),
                "total_tokens": (
                    response.total_tokens
                ),
                "elapsed": elapsed,
                "finish_reason": (
                    response.finish_reason
                ),
            })

        if results:
            print("\n" + "=" * 60)
            print("实验统计")
            print("=" * 60)

            for result in results:
                print(
                    f"{result['experiment']:12s} "
                    f"输入={result['prompt_tokens']} "
                    f"输出={result['completion_tokens']} "
                    f"总计={result['total_tokens']} "
                    f"耗时={result['elapsed']:.2f}s "
                    f"结束={result['finish_reason']}"
                )

        return 0

    except Exception as exc:
        print(
            f"运行失败：{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        return 1

    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
