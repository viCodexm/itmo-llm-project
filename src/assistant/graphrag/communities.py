"""Сообщества графа и их сводки (FR-3)."""

from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества Лувена с воспроизводимым порядком."""
    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph))

    for left, right, attrs in sorted(graph.edges(data=True)):
        weight = undirected.get_edge_data(left, right, {}).get("weight", 0)
        undirected.add_edge(left, right, weight=weight + attrs["weight"])

    groups = nx.community.louvain_communities(
        undirected, weight="weight", seed=7
    )
    return [
        Community(community_id=index, nodes=nodes)
        for index, nodes in enumerate(
            sorted(sorted(group) for group in groups)
        )
    ]


def community_evidence(
    community: Community, graph: nx.DiGraph
) -> tuple[str, list[str]]:
    """Факты и документы для сводки. Статистика линейки привязана к её узлу."""
    members = set(community.nodes)
    names = graph.nodes
    documents: set[str] = set()

    for node in members:
        documents.update(names[node].get("sources", []))

    data = [
        "Участники сообщества: "
        + ", ".join(names[node]["name"] for node in sorted(members))
    ]

    for line in sorted(
        node for node in members if names[node]["type"] == "ProductLine"
    ):
        models = sorted(
            model
            for model, _, kind in graph.in_edges(line, data="type")
            if kind == "BELONGS_TO"
        )

        by_model: Counter[str] = Counter()
        by_component: Counter[str] = Counter()
        discontinued: set[str] = set()

        for model in models:
            documents.update(graph[model][line]["sources"])
            by_model[names[model]["name"]] = 0

            for _, target, attrs in graph.out_edges(model, data=True):
                if attrs["type"] == "FAILED":
                    by_component[names[target]["name"]] += attrs["weight"]
                    by_model[names[model]["name"]] += attrs["weight"]
                    documents.update(attrs["sources"])

                elif attrs["type"] == "HAS_PART":
                    for _, _, link in graph.out_edges(target, data=True):
                        if link["type"] == "REPLACED_BY":
                            discontinued.add(names[target]["name"])
                    documents.update(attrs["sources"])
                    documents.update(link["sources"])

        data.append(
            f"Итоги всей линейки «{names[line]['name']}» по моделям из руководств:"
        )
        for label, counts in (
            ("Отказы по узлам", by_component),
            ("Отказы по моделям", by_model),
        ):
            if counts:
                entries = ", ".join(
                    f"{key} ({count})" for key, count in counts.most_common()
                )
                data.append(f"{label}, по убыванию: {entries}")

        if discontinued:
            data.append(
                "Снятые с производства заводские детали этих моделей: "
                + ", ".join(sorted(discontinued))
            )

    for left, right, attrs in sorted(graph.subgraph(members).edges(data=True)):
        data.append(
            f"{names[left]['name']} -{attrs['type']}-> "
            f"{names[right]['name']} (вес {attrs['weight']})"
        )
        documents.update(attrs["sources"])

    return "\n".join(data), sorted(
        {chunk.partition("#")[0] for chunk in documents}
    )


def summarize_community(
    community: Community, graph: nx.DiGraph, llm: LLMClient
) -> str:
    """Сводка до 150 слов с готовыми счётчиками отказов и связями."""
    evidence, _ = community_evidence(community, graph)
    prompt = (
        "Напиши краткую сводку этого сообщества графа знаний на русском. "
        "Используй только приведённые факты. Объём — до 150 слов.\n\n"
        + evidence
    )
    response = llm.chat([{"role": "user", "content": prompt}])
    return response.content.strip()
