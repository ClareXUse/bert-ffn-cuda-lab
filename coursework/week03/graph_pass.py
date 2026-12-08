"""Conservative BiasRelu fusion for the coursework's ordered graph format."""
from collections import Counter

ARITIES = {"Add": 2, "Relu": 1, "BiasRelu": 2}


def index_graph(graph):
    if not isinstance(graph, dict) or not isinstance(graph.get("id"), str) or not graph["id"]:
        raise ValueError("each graph needs a nonempty id")
    nodes, outputs = graph.get("nodes"), graph.get("outputs")
    if not isinstance(nodes, list) or not isinstance(outputs, list):
        raise ValueError("nodes and outputs must be lists")
    available = {"x", "b"}
    producers = {}
    uses = Counter()
    for row in nodes:
        if not isinstance(row, list) or len(row) < 2 or any(not isinstance(item, str) or not item for item in row):
            raise ValueError(f"{graph['id']}: invalid node {row!r}")
        name, op, *args = row
        if ARITIES.get(op) != len(args) or name in available or any(arg not in available for arg in args):
            raise ValueError(f"{graph['id']}: invalid operator, duplicate name or out-of-order input in {row!r}")
        available.add(name)
        producers[name] = (op, args)
        uses.update(args)
    if any(not isinstance(name, str) or name not in available for name in outputs):
        raise ValueError(f"{graph['id']}: unknown visible output")
    return producers, uses


def fuse_graph(graph):
    producers, uses = index_graph(graph)
    visible = set(graph["outputs"])
    removed, replacements, decisions = set(), {}, []
    for name, op, *args in graph["nodes"]:
        if op != "Relu":
            continue
        source = args[0]
        producer, operands = producers.get(source, (None, []))
        if producer != "Add":
            reason = "producer_not_add"
        elif source in visible:
            reason = "visible_intermediate"
        elif uses[source] != 1:
            reason = "shared_intermediate"
        else:
            reason = "fused"
            removed.add(source)
            replacements[name] = [name, "BiasRelu", *operands]
        decisions.append({"relu": name, "input": source, "reason": reason})

    nodes = [replacements.get(row[0], row.copy()) for row in graph["nodes"] if row[0] not in removed]
    result = {**graph, "nodes": nodes, "outputs": graph["outputs"].copy()}
    index_graph(result)
    return result, {"id": graph["id"], "fusions": len(replacements), "decisions": decisions}
