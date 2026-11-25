"""Два режима поиска по графу (FR-4, FR-5, FR-10)."""

from __future__ import annotations

import json
import re
from itertools import combinations, pairwise

import networkx as nx

from assistant.graphrag.communities import community_evidence
from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

REFUSAL = "В базе знаний не найдено."
Edge = tuple[str, str]


def _replacements(
    graph: nx.DiGraph, parts: set[str], supplier: bool
) -> list[Edge]:
    edges: list[Edge] = []
    seen: set[str] = set()
    queue = sorted(parts)

    while queue:
        part = queue.pop()
        if part in seen:
            continue
        seen.add(part)

        for _, target, kind in sorted(graph.out_edges(part, data="type")):
            if kind == "REPLACED_BY":
                edges.append((part, target))
                queue.append(target)
            elif kind == "SUPPLIED_BY" and supplier:
                edges.append((part, target))

    return edges


def _path_edges(
    graph: nx.DiGraph, anchors: list[str], supplier: bool
) -> list[Edge]:
    undirected = graph.to_undirected(as_view=True)

    if len(anchors) == 1:
        depth = nx.single_source_shortest_path_length(
            undirected, anchors[0], cutoff=2
        )
        return sorted(
            (
                (left, right)
                for left, right in graph.subgraph(depth).edges
                if min(depth[left], depth[right]) < 2
            ),
            key=lambda edge: (min(depth[node] for node in edge), edge),
        )

    ordered: dict[Edge, None] = {}
    parts: set[str] = set()

    for first, second in combinations(anchors, 2):
        for path in sorted(
            nx.all_simple_paths(undirected, first, second, cutoff=3),
            key=lambda item: (len(item), item),
        ):
            for left, right in pairwise(path):
                if graph.has_edge(left, right):
                    ordered[left, right] = None
                if graph.has_edge(right, left):
                    ordered[right, left] = None
            parts.update(
                node for node in path if graph.nodes[node]["type"] == "Part"
            )

    return list(
        dict.fromkeys(_replacements(graph, parts, supplier) + list(ordered))
    )


def _terminal_part(
    graph: nx.DiGraph, anchors: list[str], edges: list[Edge]
) -> str | None:
    parts = {node for node in anchors if graph.nodes[node]["type"] == "Part"}
    models = {node for node in anchors if graph.nodes[node]["type"] == "Model"}
    components = {
        node for node in anchors if graph.nodes[node]["type"] == "Component"
    }
    components.update(
        right
        for left, right in edges
        if left in anchors and graph[left][right]["type"] == "INDICATES"
    )

    matching = {
        left
        for left, right in edges
        if right in components and graph[left][right]["type"] == "IS_A"
    }
    parts.update(
        right
        for left, right in edges
        if left in models
        and right in matching
        and graph[left][right]["type"] == "HAS_PART"
    )

    if len(parts) != 1:
        return None

    root = next(iter(parts))
    # Полный граф, а не только локальные рёбра.
    replacements = nx.DiGraph(
        (left, right)
        for left, right, attrs in graph.edges(data=True)
        if attrs["type"] == "REPLACED_BY"
    )
    if root not in replacements:
        return None

    terminal = [
        node
        for node in nx.descendants(replacements, root)
        if not replacements.out_degree(node)
    ]
    return graph.nodes[terminal[0]]["name"] if len(terminal) == 1 else None


def local_search(
    question: str, kb: KnowledgeBase, llm: LLMClient
) -> Answer:
    """Отвечает по коротким путям между опорными сущностями или по окрестности одной."""
    graph = kb.graph

    anchors = [f"{code_type(code)}:{code}" for code in find_codes(question)]
    if any(node not in graph for node in anchors):
        return Answer(text=REFUSAL, refused=True)

    anchors += [
        f"{entity_type}:{name}"
        for entity_type, name in find_names(question, kb.vocabulary)
        if f"{entity_type}:{name}" in graph
    ]
    if not anchors:
        return Answer(text=REFUSAL, refused=True)

    facts: list[str] = []
    numbered: list[str] = []
    included: list[Edge] = []
    sources: set[str] = set()
    budget = 8000

    for left, right in _path_edges(graph, anchors, "постав" in question.lower()):
        attrs = graph[left][right]
        fact = (
            f"{graph.nodes[left]['name']} -{attrs['type']}-> "
            f"{graph.nodes[right]['name']}"
        )
        line = f"{len(facts) + 1}. {fact}"
        cost = len(line) + bool(numbered)
        if cost > budget:
            continue
        budget -= cost
        facts.append(fact)
        numbered.append(line)
        included.append((left, right))
        sources.update(chunk.partition("#")[0] for chunk in attrs["sources"])

    if not facts:
        return Answer(text=REFUSAL, refused=True)

    terminal = _terminal_part(graph, anchors, included)
    context = "\n".join(numbered)
    guidance = (
        f" Конечная замена по выбранной цепочке: {terminal}."
        if terminal
        else ""
    )

    reply = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Ты диспетчер. Кратко ответь по-русски, используя только "
                    "перечисленные факты. "
                    "INDICATES связывает ошибку с узлом, HAS_PART — модель с "
                    "заводской деталью, IS_A — деталь с видом узла. "
                    "REPLACED_BY направлена от снятой детали к новой. "
                    "Для заказа пройди до конца цепочки замены. "
                    "SUPPLIED_BY указывает поставщика, FIXED_BY — регламент. "
                    "Для вопроса о поставщике используй поставщика актуальной детали. "
                    "Приведи точные коды. Цены и остатки узнают в ERP. "
                    "Если удалось определить деталь, назови её даже при отсутствии "
                    "цены или остатка. Если ответа совсем нет, напиши "
                    "«В базе знаний не найдено»."
                    + guidance
                ),
            },
            {"role": "user", "content": f"Факты:\n{context}\n\nВопрос: {question}"},
        ],
        max_tokens=200,
    )

    result = reply.content.strip()
    allowed_codes = set(find_codes(context)) | set(find_codes(question))

    if (
        not result
        or result.casefold().rstrip(".! ") == REFUSAL.casefold().rstrip(".")
        or set(find_codes(result)) - allowed_codes
    ):
        return Answer(
            text=REFUSAL, sources=sorted(sources), facts=facts, refused=True
        )

    if terminal and terminal not in find_codes(result):
        result += f" Актуальная замена — {terminal}."

    return Answer(text=result, sources=sorted(sources), facts=facts)


def _confirmed_entity(
    question: str, partials: list[tuple[int, str, str]], kb: KnowledgeBase
) -> str | None:
    """После отказа reduce принимаем только единогласно названную конкретную сущность."""
    def normalized(value: str) -> str:
        return " ".join(value.casefold().split()).strip(" .«»\"*")

    label = normalized(partials[0][1])
    if (
        not label
        or len(label.split()) > 8
        or any(
            score < 9 or normalized(answer) != label
            for score, answer, _ in partials
        )
    ):
        return None

    if not any(
        normalized(attrs["name"]) == label
        for _, attrs in kb.graph.nodes(data=True)
    ):
        return None

    return partials[0][1]


def global_search(
    question: str, kb: KnowledgeBase, llm: LLMClient
) -> Answer:
    """Получает частичный ответ каждой сводки и объединяет подтверждённые сведения."""
    partials: list[tuple[int, str, str]] = []
    sources: set[str] = set()

    for community in kb.communities:
        reply = llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Дай короткий частичный ответ на вопрос, используя только "
                        "эту сводку. Для сравнения укажи название линейки, узел или "
                        "модель и имеющиеся числа. Оцени полезность от 0 до 10. "
                        "Если сводка описывает другую линейку, не подтверждает "
                        "спрашиваемый код или не содержит ответа, поставь 0."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Сводка:\n{community.summary}\n\nВопрос: {question}",
                },
            ],
            json_schema=MAP_SCHEMA,
            max_tokens=140,
        )

        try:
            item = json.loads(reply.content)
        except (TypeError, ValueError):
            continue

        if (
            not isinstance(item, dict)
            or type(item.get("score")) is not int
            or not 0 < item["score"] <= 10
        ):
            continue

        answer = item.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            continue
        if set(find_codes(answer)) - set(find_codes(community.summary)):
            continue

        partials.append((item["score"], answer.strip(), community.summary))
        _, docs = community_evidence(community, kb.graph)
        sources.update(docs)

    if not partials:
        return Answer(text=REFUSAL, refused=True)

    statements = [
        answer for _, answer, _ in sorted(partials, key=lambda item: -item[0])
    ]
    reply = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Дай короткий итог по частичным ответам. Сравнивай числа для "
                    "нужной линейки и используй итоги по всей линейке, если они "
                    "приведены. Не складывай повторяющиеся данные. Перечисли все "
                    "запрошенные позиции. При нехватке сведений ответь "
                    "«В базе знаний не найдено»."
                ),
            },
            {
                "role": "user",
                "content": "Частичные ответы:\n"
                + "\n".join(statements)
                + f"\n\nВопрос: {question}",
            },
        ],
        max_tokens=200,
    )

    result = reply.content.strip()
    known_codes = set(find_codes(" ".join(statements)))

    if "в базе знаний не найдено" in result.casefold():
        grounded = _confirmed_entity(question, partials, kb)
        if grounded:
            return Answer(text=grounded, sources=sorted(sources), facts=statements)
        return Answer(text=REFUSAL, sources=sorted(sources), refused=True)

    if not result or set(find_codes(result)) - known_codes:
        return Answer(text=REFUSAL, sources=sorted(sources), refused=True)

    return Answer(text=result, sources=sorted(sources), facts=statements)
