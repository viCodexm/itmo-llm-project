"""Инструменты диспетчера и общий контракт проверки аргументов (FR-6)."""

import re
from collections.abc import Callable
from functools import wraps

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]

_PARAMETERS = {
    "question": {
        "type": "string",
        "minLength": 1,
        "description": "Вопрос с исходными кодами и названиями.",
    },
    "part_id": {
        "type": "string",
        "pattern": "^P-[0-9]{4}[A-Z]?$",
        "description": "Код детали из вопроса или базы.",
    },
    "warehouse": {"type": "string", "enum": WAREHOUSES},
    "qty": {
        "type": "integer",
        "minimum": 1,
        "description": "Количество, указанное пользователем.",
    },
    "model": {
        "type": "string",
        "pattern": "^(AR|BZ|GS)-[0-9]{3}$",
        "description": "Код модели оборудования.",
    },
}

_DEFINITIONS = {
    "search_knowledge": (
        "Найти в документах узел, регламент, деталь, замену или поставщика.",
        ("question",),
    ),
    "summarize_topic": (
        "Ответить на обзорный вопрос по линейке, сравнить частоту отказов.",
        ("question",),
    ),
    "check_stock": (
        "Проверить текущий остаток детали в указанном городе через ERP.",
        ("part_id", "warehouse"),
    ),
    "get_price": ("Узнать цену одной детали в рублях через ERP.", ("part_id",)),
    "create_service_order": (
        "Подготовить заказ по явной просьбе оформить его. "
        "Система запросит подтверждение.",
        ("part_id", "warehouse", "qty", "model"),
    ),
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {field: _PARAMETERS[field] for field in fields},
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }
    for name, (description, fields) in _DEFINITIONS.items()
]


def argument_error(name: str, args: dict) -> str | None:
    """Один и тот же контракт для прямого вызова и для подготовки заказа."""
    if name not in _DEFINITIONS:
        return "Неизвестный инструмент."

    fields = _DEFINITIONS[name][1]
    if not isinstance(args, dict) or set(args) != set(fields):
        return "Ожидаются аргументы: " + ", ".join(fields)

    for field in fields:
        value = args[field]
        rule = _PARAMETERS[field]

        if field == "qty":
            if type(value) is not int or value < 1:
                return "Количество должно быть целым положительным числом."
        elif not isinstance(value, str) or not value.strip():
            return f"Требуется непустая строка в поле {field}."
        elif "enum" in rule and value not in rule["enum"]:
            return "Неизвестный склад. Допустимы: " + ", ".join(WAREHOUSES)
        elif "pattern" in rule and not re.fullmatch(rule["pattern"], value):
            return f"Неверный формат поля {field}."

    return None


def _checked(name: str, function: Callable) -> Callable:
    @wraps(function)
    def invoke(**args) -> dict:
        error = argument_error(name, args)
        if error:
            return {"error": error}
        try:
            return function(**args)
        except ErpNotFound as exc:
            return {"error": f"В ERP нет данных: {exc}", "not_found": True}
        except ErpRejected as exc:
            return {"error": f"ERP отклонила запрос: {exc}"}

    return invoke


def build_tools(
    kb: KnowledgeBase, llm: LLMClient, erp: ErpClient
) -> dict[str, Callable[..., dict]]:
    def search_knowledge(question: str) -> dict:
        answer = local_search(question, kb, llm)
        return {
            "answer": answer.text,
            "sources": answer.sources,
            "facts": answer.facts,
            "refused": answer.refused,
        }

    def summarize_topic(question: str) -> dict:
        answer = global_search(question, kb, llm)
        return {
            "answer": answer.text,
            "sources": answer.sources,
            "refused": answer.refused,
        }

    actions = {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": erp.get_stock,
        "get_price": erp.get_price,
        "create_service_order": erp.create_order,
    }

    return {name: _checked(name, action) for name, action in actions.items()}
