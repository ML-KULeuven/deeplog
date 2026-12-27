#  Copyright (c) 2024-2026. KU Leuven
"""Backend selection and dispatch for lowering a circuit."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import TYPE_CHECKING

from ...algebraic import DeMorganAlgebra
from ...module.reshape import construct_transformation
from ...module.wrappers import WrappedModule
from ...shape import SymTensor
from ..backends import select_backend
from ..circuit import labelled_by
from ..split import find_cuts
from ..split import lower_across_cuts
from .generic import lower_generic


if TYPE_CHECKING:
    from ...module.deeplog_module import DeepLogModule
    from ...symbol import Symbol
    from ..circuit import Circuit


def to_module(
    circuit: Circuit,
    roots: dict[int, Symbol],
    frontier: Mapping[int, Symbol] | None = None,
) -> DeepLogModule:
    """Lower a Circuit to a DeepLogModule, evaluating it as written.

    Args:
        circuit: The circuit to lower.
        roots: A dictionary mapping node IDs to output names.
        frontier: Nodes to lower as input slots under the given symbols
                 rather than descending into, so nothing beneath them is
                 walked (:mod:`deeplog.circuit.split`).

    Returns:
        A DeepLogModule wrapping the circuit as a torch module. Without
        ``roots`` it is an empty module, as ``Compiler().compile({})`` returns.
    """
    # Klay aborts the process when its circuit has no root, and no backend has
    # anything to evaluate, so an empty output set lowers without reaching it.
    if not roots:
        empty = SymTensor([])
        return WrappedModule(
            construct_transformation(empty, empty),
            empty,
            empty,
            name=circuit.name,
        )

    # Every root output is a value of the circuit's algebra: a name without a
    # label is labelled here, once, for both backends, which each read their
    # output names only from ``roots.values()``.
    roots = {
        node_id: labelled_by(name, circuit.structure) for node_id, name in roots.items()
    }
    backend = select_backend(circuit)

    # Klay negates only literals. In a De Morgan algebra, De Morgan's laws take
    # a negation there, so nothing has to be cut for it.
    structure = circuit.structure
    if backend == "klay" and isinstance(structure, DeMorganAlgebra):
        circuit, roots = _negation_normal_form(
            circuit, structure, roots, frontier or {}
        )
    # An operator node this backend does not route does not change the backend:
    # the graph is cut there, the operator is applied to the lowered operands,
    # and the circuit above the cut is lowered here like any other.
    cuts = find_cuts(circuit, list(roots), backend, frontier)
    if cuts:
        return lower_across_cuts(circuit, roots, cuts, frontier=frontier)

    if backend == "klay":
        from .klay import lower_klay

        return lower_klay(circuit, roots, frontier)
    return lower_generic(circuit, roots, frontier)


def _negation_normal_form(
    circuit: Circuit,
    structure: DeMorganAlgebra,
    roots: dict[int, Symbol],
    frontier: Mapping[int, Symbol],
) -> tuple[Circuit, dict[int, Symbol]]:
    """``roots`` rewritten so that a negation applies only to an atom, and their circuit.

    An atom is anything but a product, a sum or a negation: a leaf, a constant,
    a ``frontier`` node, or an operator De Morgan's laws do not cross, such as an
    implication, which a negation stays above. A negated identity is the other
    identity. ``structure`` is the circuit's, a De Morgan algebra, so De
    Morgan's laws move a negation below a product or a sum. A subgraph
    already in this form is its own rewrite. Where a node must be built, the
    rewrite is built in a copy of ``circuit`` with the same node ids, and
    ``circuit`` is left as it was.
    """
    product, sum_, negation = structure.product, structure.sum, structure.negation
    dual = {product: sum_, sum_: product}
    connectives = {product, sum_, negation}
    identities = {circuit.one_node: structure.zero, circuit.zero_node: structure.one}
    target = circuit

    def writable() -> Circuit:
        nonlocal target
        if target is circuit:
            target = copy.deepcopy(circuit, {id(structure): structure})
        return target

    def atom(node: int) -> bool:
        return node in frontier or circuit.operation(node)[0] not in connectives

    built: dict[tuple[int, bool], int] = {}
    stack = [(root, True, False) for root in roots]
    while stack:
        node, positive, ready = stack.pop()
        if (node, positive) in built:
            continue
        operation, below = circuit.operation(node)
        if atom(node):
            if positive:
                built[(node, positive)] = node
            elif node in identities:
                built[(node, positive)] = writable().get_leaf_node(identities[node])
            else:
                built[(node, positive)] = writable().get_operator(negation)(node)
            continue
        if (
            operation == negation
            and positive
            and atom(below[0])
            and below[0] not in identities
        ):
            built[(node, positive)] = node
            continue
        polarity = not positive if operation == negation else positive
        if not ready:
            stack.append((node, positive, True))
            stack.extend((operand, polarity, False) for operand in below)
            continue
        rewritten = [built[(operand, polarity)] for operand in below]
        if operation == negation:
            built[(node, positive)] = rewritten[0]
        elif positive and rewritten == list(below):
            built[(node, positive)] = node
        else:
            connective = operation if positive else dual[operation]
            built[(node, positive)] = writable().get_operator(connective)(*rewritten)
    normal: dict[int, Symbol] = {}
    for root, name in roots.items():
        node = built[(root, True)]
        if node in normal:
            node = writable().get_operator(product)(node)
        normal[node] = name
    return target, normal
