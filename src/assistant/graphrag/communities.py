"""Сообщества графа и их сводки (FR-3)."""

from __future__ import annotations

from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    if graph.number_of_nodes() == 0:
        return []

    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph))

    for left, right, attrs in sorted(graph.edges(data=True)):
        previous = undirected.get_edge_data(left, right, {}).get("weight", 0)
        undirected.add_edge(left, right, weight=previous + attrs["weight"])

    groups = nx.community.louvain_communities(undirected, weight="weight", seed=7)
    return [
        Community(community_id=index, nodes=sorted(group))
        for index, group in enumerate(sorted(sorted(group) for group in groups))
    ]


def community_evidence(community: Community, graph: nx.DiGraph) -> tuple[str, list[str]]:
    members = set(community.nodes)
    node_attrs = graph.nodes
    documents: set[str] = set()

    for node in members:
        documents.update(node_attrs[node].get("sources", []))

    lines = ["Участники сообщества: " + ", ".join(node_attrs[node]["name"] for node in sorted(members))]

    for line_node in sorted(node for node in members if node_attrs[node]["type"] == "ProductLine"):
        models = sorted(model for model, _, kind in graph.in_edges(line_node, data="type") if kind == "BELONGS_TO")

        component_counter: Counter[str] = Counter()
        model_counter: Counter[str] = Counter()
        discontinued: set[str] = set()

        for model in models:
            documents.update(graph[model][line_node]["sources"])
            model_counter[node_attrs[model]["name"]] = 0

            for _, target, edge_attrs in graph.out_edges(model, data=True):
                if edge_attrs["type"] == "FAILED":
                    component_counter[node_attrs[target]["name"]] += edge_attrs["weight"]
                    model_counter[node_attrs[model]["name"]] += edge_attrs["weight"]
                    documents.update(edge_attrs["sources"])

                elif edge_attrs["type"] == "HAS_PART":
                    documents.update(edge_attrs["sources"])
                    for _, _, link in graph.out_edges(target, data=True):
                        if link["type"] == "REPLACED_BY":
                            discontinued.add(node_attrs[target]["name"])
                            documents.update(link["sources"])

        lines.append(f"Итоги всей линейки «{node_attrs[line_node]['name']}» по моделям из руководств:")
        for label, counter in (
            ("Отказы по узлам", component_counter),
            ("Отказы по моделям", model_counter),
        ):
            if counter:
                entries = ", ".join(f"{key} ({count})" for key, count in counter.most_common())
                lines.append(f"{label}, по убыванию: {entries}")

        if discontinued:
            lines.append("Снятые с производства заводские детали этих моделей: " + ", ".join(sorted(discontinued)))

    for left, right, attrs in sorted(graph.subgraph(members).edges(data=True)):
        lines.append(
            f"{node_attrs[left]['name']} -{attrs['type']}-> {node_attrs[right]['name']} (вес {attrs['weight']})"
        )
        documents.update(attrs["sources"])

    return "\n".join(lines), sorted({doc.partition("#")[0] for doc in documents})


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Пишет сводку сообщества до 150 слов и возвращает её строкой."""
    evidence, _ = community_evidence(community, graph)
    prompt = (
        "Напиши краткую сводку этого сообщества графа знаний на русском языке. "
        "Используй только приведённые факты. "
        "СТРОГОЕ ОГРАНИЧЕНИЕ: ответ должен содержать не более 150 слов. "
        "Будь максимально лаконичен, избегай подробных перечислений.\n\n" + evidence
    )
    response = llm.chat([{"role": "user", "content": prompt}])
    summary = response.content.strip()

    words = summary.split()
    if len(words) > 150:
        summary = " ".join(words[:150]) + "."

    return summary
