#  Copyright (c) 2024-2026. KU Leuven
"""The circuit-building formula factory.

Folding an AST through a :class:`CircuitFactory` performs *construction*: it
rewrites every maximal circuit-representable region into a
:class:`~deeplog.formula.ast.CircuitNode` lump, whose fine
``and``/``or``/``not``/``times`` structure lives in a circuit rather than in
nested AST objects.

A circuit holds only leaves and operator applications, so an atom becomes a leaf
and a unary or binary node an operator node. Anything else either becomes a
*boundary* leaf — one standing for a value the circuit can hold but not compute,
its sub-formula carried in :attr:`~deeplog.formula.ast.CircuitNode.feeders` and
built when the lump is lowered — or stays symbolic. Each eliminator below says
which it does, and every one is *total*: a child that did not collapse leaves
its symbolic node rebuilt over the folded children.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence

from ..algebraic import AlgebraicStructure
from ..circuit.circuit import Circuit
from ..symbol import Symbol
from ..symbol import free_variables
from ..symbol import strip_literal_structure
from ..symbol import unwrap_structure
from ..symbol import with_structure
from .ast import Aggregation
from .ast import AggregationOp
from .ast import BinaryOp
from .ast import CircuitNode
from .ast import FormulaNode
from .ast import Transformation
from .ast import UnaryOp
from .circuit_node import cast_name
from .deeplogformulafactory import DeepLogFormulaFactory


class CircuitFactory(DeepLogFormulaFactory[FormulaNode]):
    """Fold a formula AST into circuit lumps, passing non-circuit nodes through."""

    def __init__(
        self,
        structures: Mapping[str, AlgebraicStructure] | None = None,
    ) -> None:
        """Build circuits in ``structures``, and in the registered ones by name."""
        self._structures = dict(structures or {})
        #: One circuit per structure, the canonical home for every node built
        #: in it; the circuit's own leaf table is the dedup.
        self._circuits: dict[str, Circuit] = {}
        #: The number of every circuit a cast here reads a lump of, by its id.
        #: The circuit is kept beside it, so its id is not reused.
        self._numbers: dict[int, tuple[Circuit, int]] = {}

    # -- Eliminators (fold calls these bottom-up) ---------------------------

    def create_atom(self, atom: Symbol, structure: str | None = None) -> CircuitNode:
        """Place a leaf for ``atom`` in its structure's circuit.

        ``structure`` is sugar for the tagged-leaf encoding:
        ``create_atom(goal, "boolean")`` is equivalent to
        ``create_atom(("_", goal, ("boolean",)))``.
        """
        if structure is not None:
            atom = ("_", atom, (structure,))
        if len(atom) != 3 or atom[0] != "_":
            raise ValueError(f"Invalid atom: {atom}")
        predicate, arguments = self._decode_leaf(atom)
        circuit = self.get_circuit(predicate[2])
        name: Symbol = ("_", (predicate[0], *arguments), (predicate[2],))
        return self._node(circuit, circuit.get_leaf_node(name), predicate[2])

    def create_unary_node(self, operator: str, operand: FormulaNode) -> FormulaNode:
        """Apply a unary circuit operator, or rebuild the symbolic node."""
        if not isinstance(operand, CircuitNode):
            return UnaryOp(operator, operand)
        circuit = operand.circuit
        return self._node(
            circuit,
            circuit.get_operator(operator)(operand.node),
            operand.structure,
            operand.feeders,
        )

    def create_binary_node(
        self, operator: str, lhs: FormulaNode, rhs: FormulaNode
    ) -> FormulaNode:
        """Apply a binary circuit operator, or rebuild the symbolic node.

        Every operator the algebra defines is a circuit node here, a semifield's
        ``divide`` included; whether the compiling backend has a node for it is
        that backend's business (:mod:`deeplog.circuit.split`).
        """
        if not (isinstance(lhs, CircuitNode) and isinstance(rhs, CircuitNode)):
            return BinaryOp(operator, lhs, rhs)
        circuit = lhs.circuit
        if rhs.circuit is not circuit:
            raise ValueError(
                "CircuitFactory cannot combine nodes from different circuits; "
                "a cross-structure boundary must go through create_transformation."
            )
        return self._node(
            circuit,
            circuit.get_operator(operator)(lhs.node, rhs.node),
            lhs.structure,
            self._merge_feeders(lhs.feeders, rhs.feeders),
        )

    def create_transformation(self, structure: str, child: FormulaNode) -> FormulaNode:
        """Cast ``child`` into ``structure``, deferring the elementwise cast.

        A leaf for the cast is placed in the target circuit and the cast recorded
        as that leaf's symbolic boundary feeder
        (:attr:`~deeplog.formula.ast.CircuitNode.feeders`). The leaf is named
        for the cast (:func:`~deeplog.formula.circuit_node.cast_name`) of a name
        of ``child`` no other lump a cast of this factory reads has. The cast
        module is built only when the lump is lowered.
        """
        if not isinstance(child, CircuitNode):
            return Transformation(structure, child)
        target = self.get_circuit(structure)
        leaf_name = cast_name(structure, self._lump_name(child))
        leaf_id = target.get_leaf_node(leaf_name)
        feeder = Transformation(structure, child)
        return self._node(target, leaf_id, structure, ((leaf_name, feeder),))

    def create_aggregation_op(
        self, operation: str, operands: Sequence[FormulaNode]
    ) -> FormulaNode:
        """Rebuild the aggregation: no circuit has a node for an aggregator."""
        return AggregationOp(operation, tuple(operands))

    def create_aggregation(
        self,
        operation: str,
        binders: list[Symbol],
        params: Sequence[FormulaNode],
        child: FormulaNode,
    ) -> FormulaNode:
        """Rebuild the aggregation: it binds variables, which no circuit can."""
        return Aggregation(operation, tuple(binders), tuple(params), child)

    def embed_circuit(self, node: CircuitNode) -> CircuitNode:
        """A compiled lump embeds into the circuit world as itself."""
        return node

    def _lump_name(self, node: CircuitNode) -> Symbol:
        """A name of ``node`` that no other lump a cast here reads has.

        Its circuit's number among those this factory casts from, and its node id
        there, over the variables free in its leaves, which its value varies
        with; labelled with its algebra.
        """
        circuit = node.circuit
        _, number = self._numbers.setdefault(id(circuit), (circuit, len(self._numbers)))
        variables = dict.fromkeys(
            variable for leaf, _ in node.boundary for variable in free_variables(leaf)
        )
        return with_structure(
            (f"{circuit.name}_{number}_n{node.node}", *variables), node.structure
        )

    def get_circuit(self, structure: str) -> Circuit:
        """Get or create the shared source circuit for the algebra labelled ``structure``."""
        if structure not in self._circuits:
            self._circuits[structure] = Circuit(
                self._structures.get(structure, structure)
            )
        return self._circuits[structure]

    @staticmethod
    def _node(
        circuit: Circuit,
        node_id: int,
        structure: str,
        feeders: tuple[tuple[Symbol, FormulaNode], ...] = (),
    ) -> CircuitNode:
        """A raw AST :class:`~deeplog.formula.ast.CircuitNode` over ``circuit``, labelled ``structure``."""
        return CircuitNode(circuit, node_id, structure, feeders)

    @staticmethod
    def _merge_feeders(
        *feeder_tuples: tuple[tuple[Symbol, FormulaNode], ...],
    ) -> tuple[tuple[Symbol, FormulaNode], ...]:
        """Union symbolic boundary feeders, deduped by leaf symbol."""
        merged: dict[Symbol, FormulaNode] = {}
        for feeders in feeder_tuples:
            merged.update(feeders)
        return tuple(merged.items())

    @staticmethod
    def _decode_leaf(atom: Symbol) -> tuple[tuple[str, int, str], tuple[Symbol, ...]]:
        """Split a leaf atom into its ``(functor, arity, structure)`` key and args."""
        structure_tag = atom[2]
        structure = structure_tag[0]
        literal = strip_literal_structure(unwrap_structure(atom), structure)
        return (literal[0], len(literal) - 1, structure), literal[1:]
