"""Цикл агента с инструментами, проверками и подтверждением заказа (FR-7—FR-10)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS, argument_error
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes
from assistant.infra.llm import LLMClient, ToolCall, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

SYSTEM = (
    "Ты диспетчер сервисной службы. Отвечай кратко по-русски на основании "
    "наблюдений инструментов.\n\n"
    "Правила:\n"
    "1. Для вопроса о модели, коде ошибки, детали или замене сначала вызови "
    "search_knowledge и передай ему исходные данные. Не угадывай деталь.\n"
    "2. Для статистики, сравнения или обзора линейки используй summarize_topic.\n"
    "3. Цена и остаток известны только ERP. Если нужен артикул, сначала установи "
    "его по документам.\n"
    "4. При замене используй последнюю деталь цепочки REPLACED_BY.\n"
    "5. Для остатка вызови check_stock, для цены — get_price. Если спросили и то, "
    "и другое, нужны оба вызова.\n"
    "6. Назови артикул, город и запрошенные числа.\n"
    "7. Вопрос «какую деталь заказать» просит совет. По явной просьбе оформить "
    "заказ вызови create_service_order.\n"
    "8. Город, модель и количество для заказа берутся у пользователя.\n"
    "9. За подтверждение отвечает программа.\n"
    "10. Отсутствие данных в ERP отличается от нулевого остатка.\n"
    "11. Если сведений нет, скажи «В базе знаний не найдено».\n"
    "12. После получения нужных данных ответь текстом, без перечисления шагов."
)

REFUSAL = "В базе знаний не найдено."
UNAVAILABLE = "Данные ERP получить не удалось."

_ORDER_REQUEST = re.compile(
    r"\b(?:закажи(?:те)?\b|"
    r"(?:оформи(?:те)?|создай(?:те)?|подготовь(?:те)?|"
    r"сделай(?:те)?|сформируй(?:те)?)\s+(?:сервисный\s+)?заказ\b|"
    r"(?:прошу|хочу)\s+(?:заказать\b|оформить\s+заказ\b))"
    r"|^\s*нужно\s+(?:заказать\b|оформить\s+заказ\b)",
    re.I,
)

_ORDER_INSTRUCTIONS = (
    "Пользователь просит оформить заказ. Если артикул неизвестен, установи его "
    "через search_knowledge. Как только известны актуальный part_id, модель, "
    "склад и количество из запроса, сразу вызови create_service_order. "
    "Подтверждение запросит программа после этого вызова. Проверяй остаток или "
    "цену только по просьбе пользователя. Если данных для заказа не хватает, "
    "задай уточняющий вопрос."
)

_QUANTITY_WORDS = {
    "один": 1,
    "одну": 1,
    "одна": 1,
    "два": 2,
    "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
}

_DIGIT = re.compile(r"\d[\d\s]*")


def _quantity_in_request(question: str, qty: int) -> bool:
    words = [word for word, number in _QUANTITY_WORDS.items() if number == qty]
    if not words:
        return False
    pattern = rf"(?<![\w-])(?:{'|'.join(words)}|\d+)(?![\w-])"
    return re.search(pattern, question, re.I) is not None


def _ungrounded(answer: str, question: str, steps: list[ToolStep]) -> bool:
    corpus = (
        question
        + "\n"
        + "\n".join(json.dumps(step.result, ensure_ascii=False) for step in steps if step.result is not None)
    )
    for code in find_codes(answer):
        if code not in corpus:
            return True
    for match in _DIGIT.findall(answer):
        value = match.replace(" ", "")
        if value and value not in corpus:
            return True
    return False


def _part_id_grounded(part_id: str, question: str, steps: list[ToolStep]) -> bool:
    if part_id in question:
        return True
    for step in steps:
        if step.result and part_id in json.dumps(step.result, ensure_ascii=False):
            return True
    return False


def _invoke_with_retry(name: str, args: dict, tools: dict[str, Callable]) -> tuple[dict | None, str | None]:
    for attempt in range(3):
        try:
            return tools[name](**args), None
        except ErpUnavailable as exc:
            if attempt == 2:
                return None, str(exc)
            continue
        except Exception as exc:  # noqa: BLE001
            return None, str(exc)
    return None, UNAVAILABLE


def _execute_call(
    call: ToolCall,
    question: str,
    tools: dict[str, Callable],
    steps: list[ToolStep],
    cache: dict[tuple[str, str], dict],
) -> dict:
    """Выполняет один вызов инструмента. Возвращает payload для модели."""
    name = call.name
    args = call.arguments

    # Парсим аргументы, если LLM вернул их в виде JSON-строки
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            steps.append(ToolStep(tool=name, args=call.arguments, error="Неверный формат аргументов (ожидался JSON)."))
            return {"error": "Неверный формат аргументов (ожидался JSON)."}
    elif args is None:
        args = {}

    error = argument_error(name, args)
    if error:
        steps.append(ToolStep(tool=name, args=args, error=error))
        return {"error": error}

    if name in ("check_stock", "get_price", "create_service_order"):
        part_id = args.get("part_id", "")
        if not _part_id_grounded(part_id, question, steps):
            message = "Сначала установите артикул через search_knowledge."
            steps.append(ToolStep(tool=name, args=args, error=message))
            return {"error": message}

    if name == "create_service_order" and not _quantity_in_request(question, args.get("qty", 0)):
        message = "Уточните количество в заказе."
        steps.append(ToolStep(tool=name, args=args, error=message))
        return {"error": message}

    key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
    cached = cache.get(key)
    if cached is not None:
        steps.append(ToolStep(tool=name, args=args, result=cached))
        return cached

    invoke_result, invoke_error = _invoke_with_retry(name, args, tools)
    if invoke_error is not None or invoke_result is None:
        message = invoke_error or UNAVAILABLE
        steps.append(ToolStep(tool=name, args=args, error=message))
        return {"error": message}

    cache[key] = invoke_result
    steps.append(ToolStep(tool=name, args=args, result=invoke_result))
    return invoke_result


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable],
    *,
    confirm: bool = False,
    max_steps: int = 6,
) -> AgentResult:
    """Ведёт диалог с моделью, выполняет инструменты и проверяет ответ."""
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    if _ORDER_REQUEST.search(question):
        messages.append({"role": "system", "content": _ORDER_INSTRUCTIONS})

    steps: list[ToolStep] = []
    cache: dict[tuple[str, str], dict] = {}

    while len(steps) < max_steps:
        try:
            reply = llm.chat(messages, tools=TOOL_SCHEMAS)
        except Exception:  # noqa: BLE001
            break

        if not reply.tool_calls:
            content = (reply.content or "").strip()
            if not content:
                break
            if _ungrounded(content, question, steps):
                messages.append(
                    {
                        "role": "system",
                        "content": "Ответ содержит неподтверждённые факты. Сверься с наблюдениями и исправь ответ.",
                    }
                )
                try:
                    reply = llm.chat(messages, tools=TOOL_SCHEMAS)
                except Exception:  # noqa: BLE001
                    break
                content = (reply.content or "").strip()
                if _ungrounded(content, question, steps):
                    return AgentResult(
                        answer=REFUSAL,
                        steps=steps,
                        sources=[],
                        refused=True,
                    )
            return AgentResult(
                answer=content,
                steps=steps,
                sources=sorted({src for step in steps if step.result for src in step.result.get("sources", [])}),
                refused=False,
            )

        messages.append(reply.as_message())

        for call in reply.tool_calls:
            if len(steps) >= max_steps:
                break

            if call.name == "create_service_order" and not confirm:
                error = argument_error(call.name, call.arguments)
                grounded = error is None and _part_id_grounded(call.arguments.get("part_id", ""), question, steps)
                if grounded and _quantity_in_request(question, call.arguments.get("qty", 0)):
                    steps.append(
                        ToolStep(
                            tool=call.name,
                            args=call.arguments,
                            result={"status": "ожидает подтверждения"},
                        )
                    )
                    return AgentResult(
                        answer="Подтвердите создание заказа.",
                        steps=steps,
                        sources=[],
                        needs_confirmation=True,
                        pending_action={
                            "tool": call.name,
                            "args": call.arguments,
                        },
                    )

            payload = _execute_call(call, question, tools, steps, cache)
            messages.append(tool_message(call, payload))

            # Короткое замыкание: search_knowledge отказал — отдаём отказ как есть.
            if call.name == "search_knowledge" and isinstance(payload, dict) and payload.get("refused"):
                return AgentResult(
                    answer=payload.get("answer", REFUSAL),
                    steps=steps,
                    sources=[],
                    refused=True,
                )

    return AgentResult(
        answer="Работа прервана: исчерпан лимит шагов. " + REFUSAL,
        steps=steps,
        sources=[],
        refused=True,
    )
