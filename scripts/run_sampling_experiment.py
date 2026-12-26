
from __future__ import annotations

import argparse
import json

from pathlib import Path

from src.llm.sampling_experiment import (
    LLMExperimentClient,
    SamplingConfig,
    run_experiments,
    save_results,
)


SYSTEM_PROMPT = """
你是一名严谨的金融研究助手。

请遵循以下要求：

1. 只根据用户提供的数据进行分析。
2. 不得编造公司经营数据。
3. 明确区分已知事实和推测。
4. 不得把收入增长直接等同于利润增长。
5. 不得直接给出没有证据支持的买卖建议。
6. 如果数据不足，明确说明信息不足。
7. 使用中文回答。
"""


USER_PROMPT = """
请分析下面这组模拟财务数据。

公司：示例上市公司
报告期：2025年第三季度

营业收入：
本期 120 亿元
上年同期 100 亿元

归母净利润：
本期 8 亿元
上年同期 9 亿元

经营活动现金流净额：
本期 5 亿元
上年同期 12 亿元

请回答：

1. 营业收入同比增长多少？
2. 归母净利润同比变化多少？
3. 经营活动现金流净额同比变化多少？
4. 收入增长是否代表盈利能力改善？
5. 现有数据还不能支持哪些结论？

请给出计算过程。
"""


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="LLM 生成参数对比实验"
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
        help="每组参数重复调用次数",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/llm/sampling_experiments.jsonl"
        ),
    )

    return parser.parse_args()


def main() -> None:

    args = parse_args()

    if args.repetitions <= 0:
        raise ValueError(
            "repetitions 必须大于 0"
        )

    client = LLMExperimentClient()

    configs = [
        SamplingConfig(
            temperature=0.0,
            top_p=1.0,
            max_tokens=500,
        ),
        SamplingConfig(
            temperature=0.2,
            top_p=0.9,
            max_tokens=500,
        ),
        SamplingConfig(
            temperature=0.7,
            top_p=0.9,
            max_tokens=500,
        ),
        SamplingConfig(
            temperature=1.0,
            top_p=0.95,
            max_tokens=500,
        ),
    ]

    results = run_experiments(
        client=client,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        configs=configs,
        repetitions=args.repetitions,
    )

    save_results(
        results,
        args.output,
    )

    success_count = sum(
        result["status"] == "success"
        for result in results
    )

    failed_count = len(results) - success_count

    print("\n实验完成")
    print("总调用次数：", len(results))
    print("成功次数：", success_count)
    print("失败次数：", failed_count)
    print("结果文件：", args.output)

    for result in results:

        print("\n" + "=" * 60)

        print(
            "Temperature:",
            result["temperature"],
        )

        print(
            "Top-P:",
            result["top_p"],
        )

        print(
            "状态:",
            result["status"],
        )

        if result["status"] == "success":
            print(result["content"])
        else:
            print(result["error"])


if __name__ == "__main__":
    main()
