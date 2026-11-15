"""Сборка ориентированного графа знаний (FR-2).

Идентификатор узла — ``Type:Name``. Вес ребра — число разных чанков,
в которых встретилась связь. Встречные ``REPLACED_BY`` разрешаются
в пользу большего веса; при равенстве обе удаляются.
"""

from __future__ import annotations

from collections import defaultdict

import networkx as nx

from assistant.infra.schemas import Entity, ExtractionResult, Relation


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты извлечения в один граф."""
    node_sources: dict[Entity, set[str]] = defaultdict(set)
    edge_sources: dict[Relation, set[str]] = defaultdict(set)

    for result in results:
        for entity in result.entities:
            node_sources[entity].add(result.chunk_id)

        for relation in result.relations:
            if not relation.matches_schema():
                continue
            if relation.subject == relation.object:
                continue
            edge_sources[relation].add(result.chunk_id)
            node_sources[relation.subject].add(result.chunk_id)
            node_sources[relation.object].add(result.chunk_id)

    graph = nx.DiGraph(conflicts=0)

    for entity in sorted(node_sources, key=lambda item: item.node_id):
        graph.add_node(
            entity.node_id,
            type=entity.type,
            name=entity.name,
            sources=sorted(node_sources[entity]),
        )

    for relation, sources in edge_sources.items():
        start = relation.subject
        end = relation.object

        if relation.type == "REPLACED_BY":
            reverse = Relation(subject=end, type=relation.type, object=start)
            if reverse in edge_sources:
                if start.node_id < end.node_id:
                    graph.graph["conflicts"] += 1
                if len(sources) <= len(edge_sources[reverse]):
                    continue

        graph.add_edge(
            start.node_id,
            end.node_id,
            type=relation.type,
            weight=len(sources),
            sources=sorted(sources),
        )

    return graph
