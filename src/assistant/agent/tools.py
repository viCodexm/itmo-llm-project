"""Инструменты агента и единый контракт проверки аргументов (FR-6)."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict
from functools import wraps

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Answer, KnowledgeBase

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
        "Подготовить заказ по явной просьбе оформить его. Система запросит подтверждение.",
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


def _checked(name: str) -> Callable[[Callable], Callable]:
    """Фабрика декоратора: проверка аргументов и обработка ошибок ERP."""

    def decorator(function: Callable) -> Callable:
        @wraps(function)
        def invoke(**args) -> dict:
            error = argument_error(name, args)
            if error:
                return {"error": error}
            try:
                return function(**args)
            except (ErpNotFound, ErpRejected) as exc:
                return {"error": str(exc)}

        return invoke

    return decorator


def _answer_to_dict(answer: Answer) -> dict:
    payload = asdict(answer)
    return {
        "answer": payload["text"],
        "sources": payload["sources"],
        "facts": payload["facts"],
        "refused": payload["refused"],
    }


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Создаёт словарь инструментов, связанных с базой знаний и ERP."""

    @_checked("search_knowledge")
    def search_knowledge(question: str) -> dict:
        return _answer_to_dict(local_search(question, kb, llm))

    @_checked("summarize_topic")
    def summarize_topic(question: str) -> dict:
        return _answer_to_dict(global_search(question, kb, llm))

    @_checked("check_stock")
    def check_stock(part_id: str, warehouse: str) -> dict:
        return erp.get_stock(part_id, warehouse)

    @_checked("get_price")
    def get_price(part_id: str) -> dict:
        return erp.get_price(part_id)

    @_checked("create_service_order")
    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        return erp.create_order(part_id, warehouse, qty, model)

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
