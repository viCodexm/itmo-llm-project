"""Сборка графа знаний с происхождением и весом каждого факта (FR-2)."""

from collections import defaultdict

import networkx as nx

from assistant.infra.schemas import Entity, ExtractionResult, Relation


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Собирает подтверждения из разных чанков и разрешает встречные замены."""
    node_sources: dict[Entity, set[str]] = defaultdict(set)
    edge_sources: dict[Relation, set[str]] = defaultdict(set)

    for result in results:
        for entity in result.entities:
            node_sources[entity].add(result.chunk_id)

        for relation in result.relations:
            if not relation.matches_schema() or relation.subject == relation.object:
                continue
            edge_sources[relation].add(result.chunk_id)
            node_sources[relation.subject].add(result.chunk_id)
            node_sources[relation.object].add(result.chunk_id)

    graph = nx.DiGraph(conflicts=0)

    for entity, sources in sorted(
        node_sources.items(), key=lambda item: item[0].node_id
    ):
        graph.add_node(
            entity.node_id,
            type=entity.type,
            name=entity.name,
            sources=sorted(sources),
        )

    for relation, sources in edge_sources.items():
        start, end = relation.subject, relation.object
        if relation.type == "REPLACED_BY":
            opposite = edge_sources.get(Relation(end, relation.type, start))
            if opposite:
                if start.node_id < end.node_id:
                    graph.graph["conflicts"] += 1
                if len(sources) <= len(opposite):
                    continue

        graph.add_edge(
            start.node_id,
            end.node_id,
            type=relation.type,
            weight=len(sources),
            sources=sorted(sources),
        )

    return graph
