from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BuildOption:
    name: str
    kind: str = "string"
    default: str = ""
    description: str = ""
    choices: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    negative_depends_on: list[str] = field(default_factory=list)
    conflicts_with: list[str] = field(default_factory=list)
    defined_in: str = ""
    source: str = "static"
    confidence: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BuildGraphNode:
    id: str
    type: str
    name: str
    defined_in: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BuildGraphEdge:
    source: str
    target: str
    type: str
    condition: str = ""
    defined_in: str = ""
    confidence: float = 0.7
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BuildOptionGraph:
    build_system: str
    entry_file: str | None
    options: dict[str, BuildOption] = field(default_factory=dict)
    nodes: dict[str, BuildGraphNode] = field(default_factory=dict)
    edges: list[BuildGraphEdge] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        nodes = dict(self.nodes)
        for name, option in self.options.items():
            node_id = f"option:{name}"
            nodes.setdefault(
                node_id,
                BuildGraphNode(
                    id=node_id,
                    type="option",
                    name=name,
                    defined_in=option.defined_in,
                    metadata={
                        "kind": option.kind,
                        "default": option.default,
                        "description": option.description,
                        "source": option.source,
                        "confidence": option.confidence,
                    },
                ),
            )
        return {
            "build_system": self.build_system,
            "entry_file": self.entry_file,
            "warnings": self.warnings,
            "options": {name: option.to_dict() for name, option in self.options.items()},
            "nodes": {node_id: node.to_dict() for node_id, node in sorted(nodes.items())},
            "edges": [edge.to_dict() for edge in self.edges],
        }

    def add_node(
        self,
        node_id: str,
        node_type: str,
        name: str,
        *,
        defined_in: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if node_id in self.nodes:
            return
        self.nodes[node_id] = BuildGraphNode(
            id=node_id,
            type=node_type,
            name=name,
            defined_in=defined_in,
            metadata=metadata or {},
        )

    def add_edge(
        self,
        source: str,
        target: str,
        edge_type: str,
        *,
        condition: str = "",
        defined_in: str = "",
        confidence: float = 0.7,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        edge = BuildGraphEdge(
            source=source,
            target=target,
            type=edge_type,
            condition=condition,
            defined_in=defined_in,
            confidence=confidence,
            metadata=metadata or {},
        )
        identity = (edge.source, edge.target, edge.type, edge.condition, edge.defined_in)
        for existing in self.edges:
            if (existing.source, existing.target, existing.type, existing.condition, existing.defined_in) == identity:
                return
        self.edges.append(edge)
