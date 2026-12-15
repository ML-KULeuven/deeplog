#  Copyright (c) 2024-2026. KU Leuven
"""Knowledge compilation via PySDD.

Builds an SDD over the circuit's leaves and reads the canonical result back out
as a circuit, which is therefore deterministic and decomposable.

Every leaf is a two-valued variable of its own, so this is the compiler for a
formula whose leaves are independent. Leaves that indicate the values of one
declared variable need :mod:`~deeplog.circuit.knowledge_compilation.mvsdd` instead,
which makes them mutually exclusive as well.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...symbol import unwrap_structure
from ...variable import indicated_values
from ..circuit import Circuit
from ..fold import fold_circuit
from .diagram import DiagramAlgebra
from .diagram import DiagramEmitter
from .diagram import seed_constants
from .diagram import variable_ranks


if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Sequence

    from ...algebraic import AlgebraicStructure
    from ...symbol import Symbol
    from ...variable import VariableAtoms


def compile_sdd(
    circuit: Circuit,
    roots: list[int],
    *,
    variables: VariableAtoms | None = None,
    variable_order: Callable[[Sequence[Symbol]], Iterable[Symbol]] | None = None,
    target: Circuit | None = None,
    leaf_mapping: Callable[[Symbol], Symbol] | None = None,
) -> tuple[Circuit, dict[int, int]]:
    """Compile ``roots`` into a d-DNNF circuit.

    Returns ``(new_circuit, node_map)``, the same contract as
    :func:`~deeplog.circuit.transform.transform_circuit`. All roots are compiled
    against one SDD manager, so they share what they have in common.
    ``variables`` and ``variable_order`` are
    :func:`~deeplog.circuit.knowledge_compile`'s: a leaf asserting a value of
    one of ``variables`` goes by that variable's name in the order. ``target``
    and ``leaf_mapping`` are the emitter's (see
    :class:`~deeplog.circuit.knowledge_compilation.diagram.DiagramEmitter`).
    """
    from pysdd.sdd import SddManager

    leaf_nodes = circuit._reachable_leaves(roots)
    asserted = indicated_values(variables or {})
    name_of: dict[Symbol, Symbol] = {}
    for leaf_symbol in leaf_nodes:
        atom = unwrap_structure(leaf_symbol)
        entry = asserted.get(atom, ())
        name_of[leaf_symbol] = entry[0][0].name if len(entry) == 1 else atom
    ranks = variable_ranks(name_of.values(), variable_order)
    leaves = sorted(leaf_nodes, key=lambda leaf: ranks[name_of[leaf]])
    manager = SddManager(var_count=max(1, len(leaves)), auto_gc_and_minimize=False)

    # SDD variables are 1-based, in that order.
    symbol_of_variable: dict[int, Symbol] = dict(enumerate(leaves, start=1))
    atoms: dict[Symbol, object] = {
        symbol: manager.literal(variable)
        for variable, symbol in enumerate(leaves, start=1)
    }
    seed_constants(circuit, atoms, manager.false(), manager.true())

    node_to_sdd = fold_circuit(circuit, roots, DiagramAlgebra(circuit.structure, atoms))

    emitter = _SddEmitter(
        target if target is not None else Circuit(circuit.structure),
        circuit.structure,
        symbol_of_variable,
        leaf_mapping,
    )
    return emitter.target, {
        root: emitter.emit(node_to_sdd[root])  # pyright: ignore[reportArgumentType]
        for root in roots
    }


class _SddEmitter(DiagramEmitter):
    """Read an SDD back out as a circuit."""

    def __init__(
        self,
        target: Circuit,
        source_structure: AlgebraicStructure,
        symbol_of_variable: dict[int, Symbol],
        leaf_mapping: Callable[[Symbol], Symbol] | None = None,
    ) -> None:
        """Record which circuit leaf each SDD variable stands for."""
        super().__init__(target, source_structure, leaf_mapping)
        self._symbol_of_variable = symbol_of_variable

    def emit(self, node) -> int:
        """The circuit node for this SDD node, built once per canonical node.

        A decision node is a disjunction of its ``prime ∧ sub`` elements, less
        those whose sub is false.
        """
        return self.memoised(node.id, lambda: self._build(node))

    def _build(self, node) -> int:
        if node.is_false():
            return self.zero()
        if node.is_true():
            return self.one()
        if node.is_literal():
            literal = node.literal
            leaf = self.leaf(self._symbol_of_variable[abs(literal)])
            return leaf if literal > 0 else self.negate(leaf)
        return self.disjoin(
            *(
                self.conjoin(self.emit(prime), self.emit(sub))
                for prime, sub in node.elements()
                if not sub.is_false()
            )
        )
