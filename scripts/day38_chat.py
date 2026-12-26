from __future__ import annotations

import argparse
import sys

from datetime import date

from src.llm.client import load_llm_config

from src.llm.prompts import (
    PromptLibrary,
    ShotMode,
)

from src.llm.conversation import (
    Conversation,
    ContextPolicy,
    ContextOverflowError,
    IncompleteResponseError,
)

from src.llm.chat_transport import (
    OpenAIChatTransport,
)


TASK_COMMANDS = {
    "/report": "financial_report",
    "/announcement": "announcement",
    "/news": "news_sentiment",
}


HELP_TEXT = """
可用命令：

/report 文本
    使用财报分析模板。

/announcement 文本
    使用公告分析模板。

/news 文本
    使用金融新闻情绪模板。

/history
    查看完整对话历史。

/stats
    查看上下文预算和 Token 统计。

/reset
    清除当前对话历史。

/help
    查看帮助。

/exit
    退出金融研究助手。

其他文本将作为普通金融问题发送。
""".strip()


def print_history(
    conversation: Conversation,
) -> None:

    if not conversation.history:

        print("当前没有历史对话。")

        return

    for index, turn in enumerate(
        conversation.history,
        start=1,
    ):

        print(f"\n--- 第 {index} 轮 ---")

        print(
            "User:",
            turn.user.content,
        )

        print(
            "Assistant:",
            turn.assistant.content,
        )


def print_stats(
    conversation: Conversation,
) -> None:

    policy = conversation.policy

    context = conversation.last_context

    result = conversation.last_result

    print("\n========== 会话统计 ==========")

    print(
        "完整历史轮数：",
        conversation.turn_count,
    )

    print(
        "配置上下文容量：",
        policy.context_window,
    )

    print(
        "最大输出预算：",
        policy.max_output_tokens,
    )

    print(
        "输入预算：",
        policy.input_budget,
    )

    if context is not None:

        print(
            "上次请求保留历史轮数：",
            context.retained_turns,
        )

        print(
            "上次请求截断历史轮数：",
            context.dropped_turns,
        )

        print(
            "上次请求消息数量：",
            len(context.messages),
        )

        print(
            "上次估算输入 Token：",
            context.estimated_input_tokens,
        )

    if result is not None:

        print(
            "API 实际输入 Token：",
            result.prompt_tokens,
        )

        print(
            "API 实际输出 Token：",
            result.completion_tokens,
        )

        print(
            "API 实际总 Token：",
            result.total_tokens,
        )

    print("==============================\n")


def build_question(
    text: str,
    library: PromptLibrary,
    as_of_date: str,
) -> str:

    command, _, payload = text.partition(" ")

    if command not in TASK_COMMANDS:

        return text

    if not payload.strip():

        raise ValueError(
            f"{command} 后面需要提供分析文本"
        )

    task = TASK_COMMANDS[command]

    return library.build(
        name=task,
        text=payload,
        as_of_date=as_of_date,
        mode=ShotMode.FEW,
    )


def main() -> int:

    parser = argparse.ArgumentParser(
        description="Day38 多轮金融研究助手"
    )

    parser.add_argument(
        "--provider",
        choices=["deepseek", "openai"],
        default=None,
    )

    parser.add_argument(
        "--context-window",
        type=int,
        default=8192,
    )

    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--max-history-turns",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--safety-margin",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--as-of",
        default=date.today().isoformat(),
    )

    args = parser.parse_args()

    transport = None

    try:

        research_date = date.fromisoformat(
            args.as_of
        ).isoformat()

        config = load_llm_config(
            provider=args.provider
        )

        policy = ContextPolicy(
            context_window=(
                args.context_window
            ),
            max_output_tokens=(
                args.max_output_tokens
            ),
            safety_margin=(
                args.safety_margin
            ),
            max_history_turns=(
                args.max_history_turns
            ),
        )

        transport = OpenAIChatTransport(
            api_key=config.api_key,
            base_url=config.base_url,
            model=config.model,
        )

        library = PromptLibrary()

        conversation = Conversation(
            transport=transport,
            policy=policy,
        )

        print("=" * 60)
        print("Quant ML 金融研究助手")
        print("AI Quant Engineer · Day38")
        print("=" * 60)

        print("Provider:", config.provider)

        print("Model:", config.model)

        print("研究日期:", research_date)

        print(
            "最大历史轮数:",
            policy.max_history_turns,
        )

        print(
            "输入预算:",
            policy.input_budget,
        )

        print("\n输入 /help 查看帮助。")

        while True:

            try:

                text = input(
                    "\nYou > "
                ).strip()

            except (EOFError, KeyboardInterrupt):

                print("\n退出金融研究助手。")

                break

            if not text:

                continue

            if text == "/exit":

                print("退出金融研究助手。")

                break

            if text == "/help":

                print(HELP_TEXT)

                continue

            if text == "/reset":

                conversation.reset()

                print("当前会话已重置。")

                continue

            if text == "/history":

                print_history(
                    conversation
                )

                continue

            if text == "/stats":

                print_stats(
                    conversation
                )

                continue

            command = text.split(
                maxsplit=1
            )[0]

            if (
                command.startswith("/")
                and command not in TASK_COMMANDS
            ):

                print(
                    "未知命令，"
                    "输入 /help 查看帮助。"
                )

                continue

            try:

                question = build_question(
                    text=text,
                    library=library,
                    as_of_date=research_date,
                )

                result = conversation.ask(
                    question
                )

                print(
                    "\nAssistant >\n"
                )

                print(result.content)

                context = (
                    conversation.last_context
                )

                if (
                    context is not None
                    and context.dropped_turns > 0
                ):

                    print(
                        "\n[上下文提示] "
                        f"本次未发送 "
                        f"{context.dropped_turns} "
                        "轮较早历史。"
                    )

            except ContextOverflowError as exc:

                print(
                    f"上下文超限：{exc}"
                )

                print(
                    "请缩短当前输入，"
                    "或使用适合模型的"
                    "上下文预算。"
                )

            except IncompleteResponseError as exc:

                print(
                    f"回答不完整：{exc}"
                )

                print(
                    "本轮未写入历史，"
                    "可以重新提问。"
                )

            except Exception as exc:

                print(
                    "请求失败："
                    f"{type(exc).__name__}: "
                    f"{exc}"
                )

                print(
                    "当前历史保持不变。"
                )

        return 0

    except Exception as exc:

        print(
            f"启动失败："
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        return 1

    finally:

        if transport is not None:

            transport.close()


if __name__ == "__main__":

    raise SystemExit(main())