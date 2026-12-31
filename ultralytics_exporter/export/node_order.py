"""The order of the nodes of an fp16 file (decision EFW3)."""

from pathlib import Path


def sort_nodes(path: Path) -> None:
    """Put each node of the graph after the nodes that make its inputs. Change nothing else in the file.

    The fp16 converter of ONNX Runtime adds its Cast nodes at the end of the list. ONNX does not allow this order.
    """
    import onnx

    model = onnx.load(path)
    graph = model.graph
    if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for n in graph.node for a in n.attribute):
        raise ValueError(f"{path.name}: a node holds a subgraph. The sort does not read the inputs of a subgraph.")
    known = {"", *(v.name for v in graph.input), *(t.name for t in graph.initializer)}
    waiting = list(graph.node)
    ordered = []
    while waiting:
        later = []
        for node in waiting:
            if known.issuperset(node.input):
                ordered.append(node)
                known.update(node.output)
            else:
                later.append(node)
        if len(later) == len(waiting):
            raise ValueError(f"{path.name}: no order exists, the node {later[0].name!r} waits for an input")
        waiting = later
    ordered = [onnx.NodeProto.FromString(node.SerializeToString()) for node in ordered]
    del graph.node[:]
    graph.node.extend(ordered)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)
