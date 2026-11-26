"""Диалог с инструментами базы знаний и ERP (FR-7—FR-10)."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS, argument_error
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

SYSTEM = r"""Ты диспетчер сервисной службы. Отвечай кратко по-русски на основании наблюдений инструментов.

Примеры вызовов:
- «Сколько P-1042B на складе в Казани?» → check_stock(part_id="P-1042B", warehouse="Казань")
- «Сколько стоит P-1042B?» → get_price(part_id="P-1042B")
- «Закажи 2 P-1042B для AR-210 в Казань» → create_service_order(part_id="P-1042B", warehouse="Казань", qty=2, model="AR-210")
- «Какая деталь нужна при E-17 на AR-210?» → search_knowledge(question="...")
- «Какая линейка ломается чаще?» → summarize_topic(question="...")

Правила:
1. Если в вопросе назван код детали (P-\d{4}[A-Z]?) и спрашивают остаток или цену, СРАЗУ вызови check_stock или get_price. Не вызывай search_knowledge.
2. Если артикул не назван, сначала search_knowledge, потом check_stock/get_price по найденной детали.
3. Если ERP вернула discontinued=true, вызови search_knowledge с исходной деталью, чтобы найти замену, и проверь замену в ERP.
4. Модель, склад и количество для заказа берутся из вопроса. Если чего-то нет — задай уточняющий вопрос.
5. Не называй цену или остаток, если их не было в результатах инструментов.
6. Если сведений нет, скажи «В базе знаний не найдено».
7. После получения нужных данных ответь текстом, без перечисления шагов.
"""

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
    "один": 1, "одну": 1, "одна": 1,
    "два": 2, "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
}

_NUMBER = r"(?:\d[\d\s\u202f]*|[а-яё]+)"
_DIGIT = re.compile(r"\d[\d\s\u202f]*")
_ORDER_ID = re.compile(r"\b(?:SO|ORD|ЗК)-?\d+\b", re.I)

_CITY_STEMS = {
    "Москва": "москв",
    "Санкт-Петербург": "петербург",
    "Казань": "казан",
    "Новосибирск": "новосибирск",
}


def _numbers(text: str) -> set[int]:
    return {
        int("".join(match.split())) for match in _DIGIT.findall(text)
    }


def _quantity_in_request(question: str, qty: int) -> bool:
    words = [
        word for word, number in _QUANTITY_WORDS.items() if number == qty
    ]
    amount = rf"(?<![\w-])(?:{'|'.join(words)}|\d+)(?![\w-])"
    return bool(words) and re.search(amount, question, re.I) is not None


def _payload_text(result: dict) -> str:
    return json.dumps(
        {key: value for key, value in result.items() if key != "sources"},
        ensure_ascii=False,
    )


def _ungrounded(
    answer: str, question: str, observations: list[dict]
) -> bool:
    """Проверяет коды и числа отдельно от имён файлов, отдельно — цену и остаток."""
    answer = answer.replace("**", "").replace("\u202f", " ")
    evidence = "\n".join(
        [question, *(_payload_text(result) for result in observations)]
    )

    if set(find_codes(answer)) - set(find_codes(evidence)) or _numbers(
        answer
    ) - _numbers(evidence):
        return True

    if set(_ORDER_ID.findall(answer.upper())) - {
        result.get("order_id") for result in observations
    }:
        return True

    digits_only = r"\d[\d\s\u202f]*"
    for field, units, label in (
        ("price_rub", r"руб|₽", r"(?:цена|стоит|стоимость)"),
        ("qty", r"шт|единиц", r"(?:остаток|в наличии|осталось|доступно)"),
    ):
        values = {
            result[field]
            for result in observations
            if field in result
        }
        if not values:
            continue
        with_unit = re.findall(rf"({digits_only})\s*(?:{units})", answer, re.I)
        after_label = re.findall(
            rf"{label}\s*[:=–—-]?\s*({digits_only})", answer, re.I
        )
        for raw in [*with_unit, *after_label]:
            cleaned = "".join(raw.split())
            if not cleaned.isdigit():
                continue
            if int(cleaned) not in values:
                return True

    return False


def _partial(observations: list[dict]) -> str:
    lines: list[str] = []
    for item in observations:
        if "answer" in item:
            lines.append(item["answer"])
        elif "price_rub" in item:
            lines.append(f"{item['part_id']} стоит {item['price_rub']} руб.")
        elif "qty" in item and "warehouse" in item:
            lines.append(
                f"{item['part_id']}, склад {item['warehouse']}: {item['qty']} шт."
            )
    return " ".join(dict.fromkeys(lines))


def _execute(tool: Callable, args: dict) -> dict:
    for _ in range(3):
        try:
            return tool(**args)
        except ErpUnavailable:
            continue
    return {"error": UNAVAILABLE}


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    order = _ORDER_REQUEST.search(question)
    wants_order = bool(
        order and not re.search(r"\bне\s+$", question[: order.start()], re.I)
    )
    instruction = SYSTEM + "\n" + _ORDER_INSTRUCTIONS if wants_order else SYSTEM

    messages: list[dict] = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": question},
    ]
    result = AgentResult("")
    observations: list[dict] = []
    known_codes = set(find_codes(question))
    cache: dict[tuple[str, str], dict] = {}
    corrected = False

    def finish(answer: str, *, refused: bool = False) -> AgentResult:
        result.answer = answer
        result.refused = refused
        return result

    while len(result.steps) < max_steps:
        response = llm.chat(messages, tools=TOOL_SCHEMAS, max_tokens=384)
        messages.append(response.as_message())

        if not response.tool_calls:
            answer = response.content.strip()

            if observations and not answer:
                return finish(REFUSAL, refused=True)

            if _ungrounded(answer, question, observations) or not result.steps:
                if corrected:
                    return finish(REFUSAL, refused=True)
                messages.append(
                    {
                        "role": "user",
                        "content": "Проверь ответ по инструментам. Используй "
                        "подтверждённые коды, цены и остатки. "
                        "Если наблюдений ещё нет, вызови нужный инструмент.",
                    }
                )
                corrected = True
                continue

            if not answer or "в базе знаний не найдено" in answer.casefold():
                return finish(REFUSAL, refused=True)
            return finish(answer)

        call = response.tool_calls[0]
        name, args = call.name, call.arguments
        step = ToolStep(tool=name, args=args)
        result.steps.append(step)

        error = (
            argument_error(name, args)
            if name in tools
            else "Неизвестный инструмент."
        )

        if name == "create_service_order" and "qty" not in args:
            step.error = "Количество не указано."
            return finish("Сколько штук нужно заказать?")

        if not error and "part_id" in args and args["part_id"] not in known_codes:
            error = (
                "Номер детали не подтверждён. Вызови search_knowledge "
                "с исходной моделью и ошибкой."
            )

        if not error and "question" in args and set(
            find_codes(args["question"])
        ) - known_codes:
            error = (
                "В запросе новые коды. Передай в поиск только коды из вопроса "
                "или наблюдений."
            )

        if not error and name == "create_service_order":
            if not _quantity_in_request(question, args["qty"]):
                step.error = "Количество не подтверждено вопросом."
                return finish("Сколько штук нужно заказать?")
            if (
                args["model"] not in find_codes(question)
                or _CITY_STEMS[args["warehouse"]] not in question.lower()
            ):
                step.error = "Модель или склад заказа не подтверждены вопросом."
                return finish("Уточните модель оборудования и склад для заказа.")
            if not confirm:
                step.error = "Ожидает подтверждения."
                result.needs_confirmation = True
                result.pending_action = {"tool": name, "args": dict(args)}
                return finish(
                    f"Подтвердите заказ {args['part_id']} для {args['model']}, "
                    f"склад {args['warehouse']}, количество {args['qty']}."
                )

        if error:
            payload = {"error": error}
        else:
            key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if key not in cache:
                cache[key] = _execute(tools[name], args)
            payload = cache[key]

        messages.append(
            tool_message(
                call,
                {key: value for key, value in payload.items() if key != "sources"},
            )
        )
        step.result = payload
        step.error = payload.get("error")

        if step.error == UNAVAILABLE:
            return finish(
                " ".join(filter(None, [_partial(observations), UNAVAILABLE])),
                refused=not observations,
            )

        if payload.get("not_found") and not observations:
            return finish(f"{REFUSAL} {payload['error']}.", refused=True)

        if step.error:
            continue

        result.sources = sorted(
            set(result.sources).union(payload.get("sources", []))
        )

        if payload.get("refused"):
            if not observations:
                return finish(REFUSAL, refused=True)
            continue

        observations.append(payload)
        known_codes.update(find_codes(_payload_text(payload)))

        if name == "create_service_order" and payload.get("order_id"):
            return finish(f"Заказ {payload['order_id']} создан.")

    text = _partial(observations)
    return finish(
        " ".join(filter(None, [text, "Работа прервана по лимиту шагов."])),
        refused=not observations,
    )
