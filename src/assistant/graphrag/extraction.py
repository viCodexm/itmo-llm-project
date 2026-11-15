"""Извлечение сущностей и связей из чанка (FR-1)."""

from __future__ import annotations

import json
from pathlib import Path

from assistant.infra.grounding import (
    CODE_TYPES,
    canonical_name,
    find_codes,
    load_vocabulary,
)
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

_DEFAULT_VOCABULARY = Path("data/vocabulary.json")

_DIRECTIONS = "\n".join(f"{subject} -{relation}-> {obj}" for relation, (subject, obj) in RELATION_SIGNATURES.items())

_PROMPT = (
    "Извлеки факты только из этого фрагмента текста.\n"
    "Верни JSON с двумя массивами: entities и relations.\n"
    "Допустимые направления связей (subject -> object):\n"
    f"{_DIRECTIONS}\n"
    "Правила:\n"
    "1. Для каждой позиции в составе модели создай три факта: "
    "модель HAS_PART деталь, деталь IS_A вид узла, деталь SUPPLIED_BY поставщик.\n"
    "2. Свяжи модель с её линейкой через BELONGS_TO.\n"
    "3. Для каждого кода ошибки укажи узел после слов «отказ узла» (INDICATES).\n"
    "4. В регламенте свяжи ошибку с номером регламента (FIXED_BY).\n"
    "5. В отчёте о выезде запиши FAILED от модели к диагностированному узлу "
    "и INDICATES от ошибки к тому же узлу.\n"
    "6. В бюллетене о замене укажи REPLACED_BY от снятой детали к новой, "
    "а также IS_A и SUPPLIED_BY для деталей, если они названы. "
    "Замена партии без смены артикула не даёт REPLACED_BY.\n"
    "7. Концы связей уже считаются сущностями. В entities перечисли "
    "остальные упомянутые сущности.\n"
    "8. Имена узлов — в именительном падеже, коды — в канонической записи.\n"
    "Пример: «Деталь P-9001 заменена на P-9002» даёт "
    '{"subject_type":"Part","subject":"P-9001","type":"REPLACED_BY",'
    '"object_type":"Part","object":"P-9002"}. '
    "Не копируй факты из примера."
)


def _parse_payload(raw: str) -> tuple[list[dict], list[dict]]:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("ответ не является JSON") from exc

    if not isinstance(payload, dict):
        raise ValueError("ожидается объект")

    entities = payload.get("entities")
    relations = payload.get("relations")
    if not isinstance(entities, list) or not isinstance(relations, list):
        raise ValueError("entities и relations должны быть массивами")
    return entities, relations


def _keep_entity(entity: Entity, text: str, vocabulary: dict[str, list[str]]) -> bool:
    if entity.type in CODE_TYPES:
        return entity.name in find_codes(text)
    return entity.name in vocabulary.get(entity.type, [])


def _keep_relation(relation: Relation, kept: set[Entity]) -> bool:
    return relation.matches_schema() and relation.subject in kept and relation.object in kept


def _coerce_entity(
    entity_type: str,
    raw_name: str,
    vocabulary: dict[str, list[str]],
) -> Entity | None:
    canonical = canonical_name(entity_type, raw_name, vocabulary)
    if canonical is None:
        return None
    return Entity(type=entity_type, name=canonical)


def extract_chunk(
    chunk: Chunk,
    llm: LLMClient,
    vocabulary: dict[str, list[str]] | None = None,
) -> ExtractionResult:
    """Извлекает сущности и связи. ``vocabulary`` по умолчанию — из data/vocabulary.json."""
    if vocabulary is None:
        vocabulary = load_vocabulary(_DEFAULT_VOCABULARY)

    messages = [
        {"role": "system", "content": _PROMPT},
        {"role": "user", "content": chunk.text},
    ]

    raw_entities: list[dict] = []
    raw_relations: list[dict] = []
    parsed = False

    for _attempt in range(2):
        try:
            response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA)
            raw_entities, raw_relations = _parse_payload(response.content)
            parsed = True
            break
        except ValueError:
            continue

    if not parsed:
        return ExtractionResult(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            entities=[],
            relations=[],
            dropped=0,
        )

    entities: list[Entity] = []
    seen_entities: set[Entity] = set()
    dropped = 0

    for row in raw_entities:
        if not isinstance(row, dict):
            dropped += 1
            continue
        entity_type = row.get("type")
        raw_name = row.get("name")
        if not isinstance(entity_type, str) or not isinstance(raw_name, str):
            dropped += 1
            continue
        entity = _coerce_entity(entity_type, raw_name, vocabulary)
        if entity is None:
            dropped += 1
            continue
        if entity in seen_entities:
            continue
        if _keep_entity(entity, chunk.text, vocabulary):
            entities.append(entity)
            seen_entities.add(entity)
        else:
            dropped += 1

    relations: list[Relation] = []
    seen_relations: set[Relation] = set()

    for row in raw_relations:
        if not isinstance(row, dict):
            dropped += 1
            continue
        subject_type = row.get("subject_type")
        subject_name = row.get("subject")
        relation_type = row.get("type")
        object_type = row.get("object_type")
        object_name = row.get("object")
        if (
            not isinstance(subject_type, str)
            or not isinstance(subject_name, str)
            or not isinstance(relation_type, str)
            or not isinstance(object_type, str)
            or not isinstance(object_name, str)
        ):
            dropped += 1
            continue

        subject = _coerce_entity(subject_type, subject_name, vocabulary)
        obj = _coerce_entity(object_type, object_name, vocabulary)
        if subject is None or obj is None:
            dropped += 1
            continue

        # Концы связей считаются сущностями — добавляем, если прошли фильтр.
        for endpoint in (subject, obj):
            if endpoint in seen_entities:
                continue
            if _keep_entity(endpoint, chunk.text, vocabulary):
                entities.append(endpoint)
                seen_entities.add(endpoint)

        relation = Relation(subject=subject, type=relation_type, object=obj)
        if relation in seen_relations:
            continue
        if _keep_relation(relation, seen_entities):
            relations.append(relation)
            seen_relations.add(relation)
        else:
            dropped += 1

    return ExtractionResult(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        entities=entities,
        relations=relations,
        dropped=dropped,
    )
