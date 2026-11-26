"""Извлечение подтверждённых текстом сущностей и отношений (FR-1)."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterator
from pathlib import Path

from assistant.infra.grounding import (
    CODE_TYPES,
    canonical_name,
    code_type,
    find_codes,
    find_names,
    load_vocabulary,
    normalize_code,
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

_DIRECTIONS = "\n".join(
    f"{subject} -{relation}-> {obj}"
    for relation, (subject, obj) in RELATION_SIGNATURES.items()
)

_INSTRUCTIONS = f"""Извлеки факты только из данного отрывка.
Верни JSON с массивами entities и relations.
Допустимые направления связей (subject -> object):
{_DIRECTIONS}

Пройди текст построчно.
Для каждой позиции в составе модели запиши три факта:
модель HAS_PART деталь, деталь IS_A вид узла, деталь SUPPLIED_BY поставщик.
Свяжи модель с указанной линейкой.
Для каждого кода ошибки укажи узел после слов «отказ узла» (INDICATES).
В регламенте свяжи ошибку с номером регламента (FIXED_BY).
В отчёте о выезде запиши FAILED от модели к диагностированному узлу
и INDICATES от ошибки к узлу. FAILED означает фактическую поломку при выезде.
В бюллетене о замене укажи REPLACED_BY от снятой детали к новой,
IS_A для деталей и SUPPLIED_BY для той детали, чей поставщик назван.
Замена партии без смены артикула не даёт REPLACED_BY.

Пример: «Деталь P-9001 заменена на P-9002» даёт запись в relations
{{"subject_type":"Part","subject":"P-9001","type":"REPLACED_BY",
"object_type":"Part","object":"P-9002"}}.

Концы связей уже считаются сущностями. В entities достаточно назвать
остальные упомянутые сущности.
Сохраняй имена узлов в именительном падеже, коды в канонической записи.
Не копируй факты из примера."""


def _parse_payload(raw: str) -> tuple[list[dict], list[dict]]:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("ответ не является JSON") from exc

    if not isinstance(payload, dict):
        raise ValueError("ожидается объект")

    for key, array in EXTRACTION_SCHEMA["properties"].items():
        rows = payload.get(key)
        if not isinstance(rows, list):
            raise ValueError(f"ожидается массив {key}")
        item = array["items"]
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"элемент {key} должен быть объектом")
            for field in item["required"]:
                value = row.get(field)
                choices = item["properties"][field].get("enum")
                if not isinstance(value, str) or (choices and value not in choices):
                    raise ValueError(f"неверное поле {key}.{field}")
    return payload["entities"], payload["relations"]


_INSTALLED = re.compile(
    r"^(?:в|на)\s+(?:модели\s+)?(.+?)\s+установлены\s+"
    r"(?:следующие\s+)?(?:узлы|детали|комплектующие)[.:]?$",
    re.IGNORECASE,
)
_PART_ROW = re.compile(
    r"^(?:[-*+]|\d+[.)])\s+.+?\s+[-–—]\s+деталь\s+([^,;]+)(?:[,;]|$)",
    re.IGNORECASE,
)
_ERROR_CATALOG = re.compile(
    r"^#{1,6}\s+(?:таблица\s+)?код(?:ы|ов)\s+(?:ошибок|неисправностей)\b",
    re.IGNORECASE,
)
_INCIDENT = re.compile(
    r"\b(?:диагностика показала|подтвержд[её]н\w*|зафиксирован\w*|"
    r"отказал[аио]?|выш\w* из строя)\b",
    re.IGNORECASE,
)

# Старые детали (снятые с производства). Оба направления вокруг "снята с производства".
_OLD_PART = re.compile(
    r"\b(P-\d{4}[A-Z]?)\b[^\n]{0,150}?снят\w*\s+с\s+производства"
    r"|снят\w*\s+с\s+производства[^\n]{0,150}?\b(P-\d{4}[A-Z]?)\b",
    re.IGNORECASE,
)
# Новые детали (замена). Разные формулировки из бюллетеней.
_NEW_PART = re.compile(
    r"(?:вместо\s+(?:не[её]|него)|взамен|замена[:\s]|устанавливается|"
    r"поставляется|используется|применяется|"
    r"новые\s+заказы\s+(?:оформляются\s+)?(?:только\s+)?на)"
    r"[^\n]{0,80}?\b(P-\d{4}[A-Z]?)\b",
    re.IGNORECASE,
)
# Явные пары "X заменена на Y".
_EXPLICIT_PAIR = re.compile(
    r"\b(P-\d{4}[A-Z]?)\b[^\n]{0,100}?"
    r"(?:заменена|заменён|заменен|заменяется)\s+на\s+(P-\d{4}[A-Z]?)\b",
    re.IGNORECASE,
)


def _installed_parts(
    text: str, recognized: Collection[Entity]
) -> Iterator[Relation]:
    model = None
    in_list = False
    for raw in text.splitlines():
        line = raw.strip()
        header = _INSTALLED.fullmatch(line)
        if header:
            code = normalize_code(header[1])
            model = (
                Entity("Model", code)
                if code and code_type(code) == "Model"
                else None
            )
            in_list = False
            continue
        if model is None or (not line and not in_list):
            continue
        row = _PART_ROW.match(line)
        if not row:
            model = None
            continue
        in_list = True
        code = normalize_code(row[1].rstrip("."))
        if code and (part := Entity("Part", code)) in recognized:
            yield Relation(model, "HAS_PART", part)


_PROCEDURE_LINK = re.compile(
    r"регламент\s+\b(SP-\d{3})\b[^\n.]{0,60}?"
    r"(?:применяется|используется)\s+при\s+ошибк\w*\s+\b(E-\d{2})\b"
    r"|\b(E-\d{2})\b[^\n.]{0,80}?(?:устраня\w*|ремонт\w*)[^\n.]{0,40}?"
    r"(?:по\s+регламенту\s+)?\b(SP-\d{3})\b",
    re.IGNORECASE,
)


def _procedure_notices(
    text: str, recognized: Collection[Entity]
) -> Iterator[Relation]:
    """Детерминированно связывает E-код с регламентом (FIXED_BY).

    Работает поверх кеша LLM: если модель пропустила FIXED_BY,
    регулярное выражение его восстановит.
    """
    for match in _PROCEDURE_LINK.finditer(text):
        raw_proc = match.group(1) or match.group(3) or ""
        raw_err = match.group(2) or match.group(4) or ""
        proc_code = normalize_code(raw_proc)
        err_code = normalize_code(raw_err)
        if not proc_code or not err_code:
            continue
        proc = Entity("Procedure", proc_code)
        err = Entity("ErrorCode", err_code)
        if proc in recognized and err in recognized:
            yield Relation(err, "FIXED_BY", proc)

def _replacement_notices(
    text: str, recognized: Collection[Entity]
) -> Iterator[Relation]:
    """Восстанавливает направление REPLACED_BY по маркерам «снята/замена».

    Работает только регулярными выражениями, без вызова модели.
    Если LLM ошиблась направлением, здесь мы её исправим.
    """
    old_parts: set[str] = set()
    new_parts: set[str] = set()

    for match in _OLD_PART.finditer(text):
        code = normalize_code(match.group(1) or match.group(2) or "")
        if code:
            old_parts.add(code)

    for match in _NEW_PART.finditer(text):
        code = normalize_code(match.group(1))
        if code:
            new_parts.add(code)

    for match in _EXPLICIT_PAIR.finditer(text):
        old_code = normalize_code(match.group(1))
        new_code = normalize_code(match.group(2))
        if old_code and new_code and old_code != new_code:
            old_parts.add(old_code)
            new_parts.add(new_code)

    old_parts -= new_parts

    if len(old_parts) == 1 and len(new_parts) == 1:
        old = next(iter(old_parts))
        new = next(iter(new_parts))
        if old != new:
            old_entity = Entity("Part", old)
            new_entity = Entity("Part", new)
            if old_entity in recognized and new_entity in recognized:
                yield Relation(old_entity, "REPLACED_BY", new_entity)


def _catalog_failures(text: str, vocab: dict[str, list[str]]) -> set[str]:
    listed: set[str] = set()
    observed: set[str] = set()
    catalog = False
    components = {"Component": vocab.get("Component", [])}

    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            catalog = bool(_ERROR_CATALOG.match(line))
        elif catalog and any(
            code_type(code) == "ErrorCode" for code in find_codes(line)
        ):
            listed.update(name for _, name in find_names(line, components))
        elif not catalog and _INCIDENT.search(line):
            observed.update(name for _, name in find_names(line, components))

    return listed - observed


def _diagnosed_failure(
    text: str, recognized: Collection[Entity]
) -> Relation | None:
    if not re.match(r"^#\s+отч[её]т о выезде\b", text, re.IGNORECASE):
        return None

    equipment = re.findall(
        r"^Оборудование:[ \t]*([^\n.]+)", text, re.MULTILINE | re.IGNORECASE
    )
    diagnoses = re.findall(
        r"^Диагностика показала отказ узла:[ \t]*([^\n.]+)",
        text,
        re.MULTILINE | re.IGNORECASE,
    )
    if len(equipment) != 1 or len(diagnoses) != 1:
        return None

    label = re.sub(
        r"^(?:модель|витрина|моноблок|чиллер|установка|агрегат)\s+",
        "",
        equipment[0],
        flags=re.IGNORECASE,
    )
    code = normalize_code(label)
    if not code or (model := Entity("Model", code)) not in recognized:
        return None

    name = diagnoses[0].strip().strip("«»").casefold()
    component = Entity("Component", name)
    return (
        Relation(model, "FAILED", component)
        if component in recognized
        else None
    )


def extract_chunk(
    chunk: Chunk,
    llm: LLMClient,
    vocabulary: dict[str, list[str]] | None = None,
) -> ExtractionResult:
    if vocabulary is None:
        vocabulary = load_vocabulary(_DEFAULT_VOCABULARY)

    codes = find_codes(chunk.text)
    mentions = [(code_type(code), code) for code in codes] + find_names(
        chunk.text, vocabulary
    )
    hints = ", ".join(f"{kind}={name}" for kind, name in mentions)

    messages = [
        {"role": "system", "content": _INSTRUCTIONS},
        {
            "role": "user",
            "content": f"Распознанные имена и коды: {hints}.\n\nОтрывок:\n{chunk.text}",
        },
    ]

    result = ExtractionResult(chunk.chunk_id, chunk.doc_id)
    entities: list[dict] = []
    relations: list[dict] = []

    for _ in range(2):
        reply = llm.chat(
            messages, json_schema=EXTRACTION_SCHEMA, max_tokens=4096
        )
        try:
            entities, relations = _parse_payload(reply.content)
            break
        except (ValueError, TypeError, RecursionError):
            messages.append(
                {
                    "role": "user",
                    "content": "Повтори полный ответ с двумя массивами по схеме JSON.",
                }
            )
    else:
        return result

    def ground(kind: str, raw: str) -> Entity | None:
        name = canonical_name(kind, raw, vocabulary)
        if name is None or (kind in CODE_TYPES and name not in codes):
            return None
        return Entity(kind, name)

    nodes: dict[Entity, None] = {}
    edges: dict[Relation, None] = {}
    catalog_failures = _catalog_failures(chunk.text, vocabulary)

    for item in entities:
        entity = ground(item["type"], item["name"])
        if entity is None:
            result.dropped += 1
        else:
            nodes[entity] = None

    for item in relations:
        subject = ground(item["subject_type"], item["subject"])
        obj = ground(item["object_type"], item["object"])
        if (
            subject is None
            or obj is None
            or RELATION_SIGNATURES[item["type"]] != (subject.type, obj.type)
        ):
            result.dropped += 1
            continue
        if item["type"] == "REPLACED_BY" and subject == obj:
            result.dropped += 1
            continue
        if item["type"] == "FAILED" and obj.name in catalog_failures:
            result.dropped += 1
            continue
        edges[Relation(subject, item["type"], obj)] = None
        nodes[subject] = nodes[obj] = None

    for relation in _installed_parts(chunk.text, nodes):
        edges[relation] = None
        nodes[relation.subject] = None

    # --- Детерминированная коррекция направления REPLACED_BY ---
    deterministic = list(_replacement_notices(chunk.text, nodes))
    deterministic_set = set(deterministic)

    for relation in list(edges):
        if relation.type != "REPLACED_BY":
            continue
        opposite = Relation(relation.object, "REPLACED_BY", relation.subject)
        if opposite in deterministic_set:
            # LLM дала обратное направление — выбрасываем и подставим верное.
            result.dropped += 1
            del edges[relation]

    for relation in deterministic:
        edges[relation] = None
        nodes[relation.subject] = None
        nodes[relation.object] = None

    # Детерминированные регламенты — FIXED_BY на случай пропуска LLM.
    for relation in _procedure_notices(chunk.text, nodes):
        edges[relation] = None
        nodes[relation.subject] = None
        nodes[relation.object] = None

    if diagnosed := _diagnosed_failure(chunk.text, nodes):
        edges[diagnosed] = None

    result.entities = list(nodes)
    result.relations = list(edges)
    return result
