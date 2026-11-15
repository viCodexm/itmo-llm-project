"""Локальный и глобальный поиск по графу (FR-4, FR-5, FR-10)."""

from __future__ import annotations

import json
from itertools import combinations, pairwise

import networkx as nx

from assistant.graphrag.communities import community_evidence
from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

REFUSAL = "В базе знаний не найдено."
Edge = tuple[str, str]


def _anchors(question: str, kb: KnowledgeBase) -> list[str]:
    collected: list[str] = []
    seen: set[str] = set()

    for code in find_codes(question):
        node_id = f"{code_type(code)}:{code}"
        if node_id in kb.graph and node_id not in seen:
            collected.append(node_id)
            seen.add(node_id)

    for entity_type, name in find_names(question, kb.vocabulary):
        node_id = f"{entity_type}:{name}"
        if node_id in kb.graph and node_id not in seen:
            collected.append(node_id)
            seen.add(node_id)

    return collected


def _replacement_edges(graph: nx.DiGraph, parts: set[str], include_suppliers: bool) -> list[Edge]:
    collected: list[Edge] = []
    visited: set[str] = set()
    queue = sorted(parts)

    while queue:
        part = queue.pop()
        if part in visited:
            continue
        visited.add(part)

        for _, target, kind in sorted(graph.out_edges(part, data="type")):
            if kind == "REPLACED_BY":
                collected.append((part, target))
                queue.append(target)
            elif kind == "SUPPLIED_BY" and include_suppliers:
                collected.append((part, target))

    return collected


def _local_edges(graph: nx.DiGraph, anchors: list[str], include_suppliers: bool) -> list[Edge]:
    if len(anchors) == 1:
        undirected = graph.to_undirected(as_view=True)
        depths = nx.single_source_shortest_path_length(undirected, anchors[0], cutoff=2)
        edge_pairs = sorted(
            graph.subgraph(depths).edges,
            key=lambda edge: (min(depths[node] for node in edge), edge),
        )
        return list(edge_pairs)

    undirected = graph.to_undirected(as_view=True)
    ordered: dict[Edge, None] = {}
    parts: set[str] = set()

    for first, second in combinations(anchors, 2):
        try:
            paths = list(nx.all_simple_paths(undirected, first, second, cutoff=3))
        except nx.NetworkXNoPath:
            continue

        for path in sorted(paths, key=lambda item: (len(item), item)):
            for left, right in pairwise(path):
                if graph.has_edge(left, right):
                    ordered[left, right] = None
                if graph.has_edge(right, left):
                    ordered[right, left] = None
            parts.update(node for node in path if graph.nodes[node]["type"] == "Part")

    replacements = _replacement_edges(graph, parts, include_suppliers)
    return list(dict.fromkeys(replacements + list(ordered)))


def _terminal_replacement(graph: nx.DiGraph, anchors: list[str], edges: list[Edge]) -> str | None:
    parts = {node for node in anchors if graph.nodes[node]["type"] == "Part"}
    models = {node for node in anchors if graph.nodes[node]["type"] == "Model"}
    components = {node for node in anchors if graph.nodes[node]["type"] == "Component"}
    components.update(right for left, right in edges if left in anchors and graph[left][right]["type"] == "INDICATES")

    matching_parts = {left for left, right in edges if right in components and graph[left][right]["type"] == "IS_A"}
    parts.update(
        right
        for left, right in edges
        if left in models and right in matching_parts and graph[left][right]["type"] == "HAS_PART"
    )

    if len(parts) != 1:
        return None

    root = next(iter(parts))
    replacement_graph = nx.DiGraph(
        (left, right) for left, right in edges if graph[left][right]["type"] == "REPLACED_BY"
    )
    if root not in replacement_graph:
        return None

    terminals = [node for node in nx.descendants(replacement_graph, root) if replacement_graph.out_degree(node) == 0]
    if len(terminals) != 1:
        return None
    return graph.nodes[terminals[0]]["name"]


def _format_facts(graph: nx.DiGraph, edges: list[Edge]) -> tuple[str, list[str]]:
    rows: list[str] = []
    facts: list[str] = []
    total = 0
    for index, (left, right) in enumerate(edges, start=1):
        kind = graph[left][right]["type"]
        row = f"{index}. {graph.nodes[left]['name']} -{kind}-> {graph.nodes[right]['name']}"
        rows.append(row)
        facts.append(f"{graph.nodes[left]['name']} -{kind}-> {graph.nodes[right]['name']}")
        total += len(row)
        if total > 8000:
            break
    return "\n".join(rows), facts


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает по фактам графа. Если код из вопроса неизвестен — отказ без LLM."""
    for code in find_codes(question):
        node_id = f"{code_type(code)}:{code}"
        if node_id not in kb.graph:
            return Answer(text=REFUSAL, sources=[], facts=[], refused=True)

    anchors = _anchors(question, kb)
    if not anchors:
        return Answer(text=REFUSAL, sources=[], facts=[], refused=True)

    edges = _local_edges(kb.graph, anchors, include_suppliers=False)
    if not edges:
        return Answer(text=REFUSAL, sources=[], facts=[], refused=True)

    facts_block, facts_list = _format_facts(kb.graph, edges)
    terminal = _terminal_replacement(kb.graph, anchors, edges)

    prompt = (
        "Ответь на вопрос диспетчера, используя только перечисленные факты. "
        "Если в фактах есть цепочка REPLACED_BY, назови последнюю деталь цепочки. "
        "Кратко объясни вывод.\n\n"
        f"Вопрос: {question}\n\nФакты:\n{facts_block}"
    )
    response = llm.chat([{"role": "user", "content": prompt}])
    text = response.content.strip()

    if terminal and terminal not in text:
        text = f"{text} Заказывайте {terminal}."

    sources = sorted(
        {chunk.partition("#")[0] for left, right in edges for chunk in kb.graph[left][right].get("sources", [])}
    )
    return Answer(text=text, sources=sources, facts=facts_list, refused=False)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает по сводкам сообществ в два шага: map и reduce."""
    partials: list[tuple[int, str, list[str]]] = []

    for community in kb.communities:
        summary = community.summary
        if not summary:
            continue

        prompt = (
            "Оцени, насколько эта сводка отвечает на вопрос. "
            'Верни JSON: {"answer": "...", "score": 0-10}.\n\n'
            f"Вопрос: {question}\n\nСводка:\n{summary}"
        )
        response = llm.chat([{"role": "user", "content": prompt}], json_schema=MAP_SCHEMA)

        try:
            payload = json.loads(response.content)
            score = int(payload["score"])
            partial = str(payload["answer"]).strip()
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue

        if score > 0 and partial:
            _, community_docs = community_evidence(community, kb.graph)
            partials.append((score, partial, community_docs))

    if not partials:
        return Answer(text=REFUSAL, sources=[], facts=[], refused=True)

    partials.sort(key=lambda item: item[0], reverse=True)
    combined = "\n\n".join(f"[{score}] {text}" for score, text, _ in partials[:8])
    prompt = (
        "Объедини частичные ответы в один связный ответ на русском. "
        "Не добавляй фактов, которых нет в частичных ответах.\n\n"
        f"Вопрос: {question}\n\nЧастичные ответы:\n{combined}"
    )
    response = llm.chat([{"role": "user", "content": prompt}])
    text = response.content.strip()

    collected: set[str] = set()
    for _, _, docs in partials:
        collected.update(docs)

    return Answer(
        text=text,
        sources=sorted(collected),
        facts=[partial for _, partial, _ in partials],
        refused=False,
    )
