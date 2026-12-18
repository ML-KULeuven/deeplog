#  Copyright (c) 2024-2026. KU Leuven
"""Rewrite a circuit: into another algebraic structure, or into a smooth circuit."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from functools import reduce
from typing import TYPE_CHECKING

from ..algebraic import Algebra
from ..algebraic import AlgebraicStructure
from ..algebraic import get_algebraic_structure
from ..formula.deeplogformulafactory import DeepLogFormulaFactory
from ..symbol import Symbol
from ..symbol import is_structure_wrapped
from ..symbol import unwrap_structure
from .circuit import Circuit
from .circuit import labelled_by
from .fold import fold_circuit


if TYPE_CHECKING:
    from ..formula.ast import CircuitNode


def _build_operator_mapping(
    source: AlgebraicStructure,
    target: AlgebraicStructure,
    explicit: dict[str, str] | None,
) -> dict[str, str]:
    """The target operator each of ``source``'s operators crosses as.

    An operator crosses by the role it plays
    (:attr:`~deeplog.algebraic.AlgebraicStructure.roles`), so the roles both
    structures declare map and nothing else does. A source operator the target
    has no counterpart for is simply absent here: whether that matters is a
    question about the graph, not about the pair of structures, and it is
    answered at the node that uses it.
    """
    if explicit is not None:
        for target_op in explicit.values():
            if target_op not in target.operators:
                raise ValueError(
                    f"Target operator '{target_op}' not in target structure "
                    f"'{target.name}'. Available: {target.operators}"
                )
        return explicit

    target_roles = target.roles
    return {
        name: target_roles[role]
        for role, name in source.roles.items()
        if role in target_roles
    }


def _build_constant_mapping(
    source: AlgebraicStructure, target: AlgebraicStructure
) -> dict[Symbol, Symbol]:
    """The target symbol each of ``source``'s named constants crosses as.

    A named constant crosses by the role it plays
    (:attr:`~deeplog.algebraic.AlgebraicStructure.identities`), not by its
    value: the additive identity is ``("0",)`` in probability and ``("-inf",)``
    in log space, so carrying it over as a number would change which element it
    is. An identity the target does not name is left out, and crosses as the
    value it is.
    """
    target_identities = target.identities
    return {
        symbol: target_identities[role]
        for role, symbol in source.identities.items()
        if role in target_identities
    }


def transform_circuit(
    source: Circuit,
    target_structure: str | AlgebraicStructure,
    roots: list[int],
    *,
    operator_mapping: dict[str, str] | None = None,
    leaf_mapping: Callable[[Symbol], Symbol] | None = None,
    into: tuple[Circuit, dict[int, int]] | None = None,
) -> tuple[Circuit, dict[int, int]]:
    """Transform a circuit to a different algebraic structure.

    Creates a new circuit with the target structure by traversing the source
    circuit and rebuilding each node with mapped operators, leaves, and constants.

    The map is exact only insofar as the source's operators mean in the target
    what they meant at home. Reading a *logical* circuit's ``or`` as a semiring
    sum requires the source to be deterministic and decomposable, which is what
    :func:`~deeplog.circuit.knowledge_compilation.dispatch.knowledge_compile` produces.

    Args:
        source: The circuit to transform.
        target_structure: The target algebraic structure (name or instance).
        roots: Root node IDs defining the subgraph to transform.
        operator_mapping: Explicit mapping from source operator names to target
            operator names, replacing the inferred one. If None, the mapping is
            inferred from the roles both structures declare (product→product,
            sum→sum, negation→negation, division→division); an operator the
            target has no role for raises when a node uses it.
        leaf_mapping: Optional callable to remap leaf symbols.
        into: An existing ``(target_circuit, node_map)`` to continue transforming
            into, instead of allocating a fresh target. Source nodes already in
            ``node_map`` are skipped, so repeated calls sharing one target
            accumulate and deduplicate exactly as a single multi-root call
            would. The ``node_map`` is mutated in place and returned. Its target
            structure must match ``target_structure``.

    Returns:
        A tuple of (new_circuit, node_map) where node_map maps source node IDs
        to their corresponding IDs in the new circuit.
    """
    if isinstance(target_structure, str):
        target_struct = get_algebraic_structure(target_structure)
    else:
        target_struct = target_structure

    source_struct = source.structure

    op_mapping = _build_operator_mapping(source_struct, target_struct, operator_mapping)

    if into is not None:
        target_circuit, node_map = into
        if target_circuit.structure.name != target_struct.name:
            raise ValueError(
                f"Cannot continue a transform into a circuit with structure "
                f"'{target_circuit.structure.name}' using target "
                f"structure '{target_struct.name}'."
            )
    else:
        target_circuit = Circuit(target_struct)
        node_map = {}

    algebra = CircuitAlgebra(
        target_circuit,
        source_struct,
        operator_mapping=op_mapping,
        leaf_mapping=leaf_mapping,
    )
    fold_circuit(source, roots, algebra, memo=node_map)
    return target_circuit, node_map


class CircuitAlgebra(DeepLogFormulaFactory[int]):
    """Build a formula's nodes in ``target``, mapping operators and atoms.

    A formula algebra whose carrier is a node id of one given circuit, so
    anything the algebra drives -- a circuit fold
    (:func:`~deeplog.circuit.fold.fold_circuit`), an AST fold
    (:func:`~deeplog.formula.ast.fold`), or a walk that calls the eliminators
    itself -- writes into that circuit. It names operators in the *source's*
    spelling and maps them to the target's, so a caller says ``and`` whether the
    target calls it ``and`` or ``times``.

    An atom is a leaf or a constant: a named constant crosses by *role*, so the
    target spells its own; a numeric constant crosses by value, unmapped, since
    it is not one of the source's names; anything else is a leaf and goes
    through ``leaf_mapping``, which sees the leaf's *bare* identity and may
    label what it returns.
    """

    def __init__(
        self,
        target: Circuit,
        source_structure: AlgebraicStructure,
        *,
        operator_mapping: dict[str, str] | None = None,
        leaf_mapping: Callable[[Symbol], Symbol] | None = None,
    ) -> None:
        """Build into ``target``, renaming from ``source_structure``'s spelling."""
        self._target = target
        self._source_structure = source_structure
        self._target_structure = target.structure
        self._operator_mapping = _build_operator_mapping(
            source_structure, target.structure, operator_mapping
        )
        self._constant_mapping = _build_constant_mapping(
            source_structure, target.structure
        )
        self._leaf_mapping = leaf_mapping

    def create_atom(self, atom: Symbol) -> int:
        """The target node for the source leaf or constant ``atom`` names."""
        name = unwrap_structure(atom) if is_structure_wrapped(atom) else atom
        target_symbol = self._constant_mapping.get(name)
        if target_symbol is not None:
            return self._target.get_leaf_node(target_symbol)
        if self._source_structure.get_constant_value(name) is not None:
            # A value, not a name: it crosses as itself, unmapped.
            return self._target.get_leaf_node(name)
        return self._target.get_leaf_node(
            self._leaf_mapping(name) if self._leaf_mapping else name
        )

    def create_unary_node(self, operator: str, operand: int) -> int:
        """Apply ``operator``'s target counterpart to ``operand``."""
        return self._target.get_operator(self._mapped(operator))(operand)

    def create_binary_node(self, operator: str, lhs: int, rhs: int) -> int:
        """Apply ``operator``'s target counterpart to ``lhs`` and ``rhs``."""
        return self._target.get_operator(self._mapped(operator))(lhs, rhs)

    def _mapped(self, operator: str) -> str:
        """The target's name for ``operator``, or raise saying what is missing."""
        target_op = self._operator_mapping.get(operator)
        if target_op is not None:
            return target_op
        role = next(
            (r for r, name in self._source_structure.roles.items() if name == operator),
            None,
        )
        missing = (
            f"'{self._target_structure.name}' declares no {role}"
            if role is not None
            else f"'{operator}' plays no role in '{self._source_structure.name}'"
        )
        raise ValueError(
            f"Cannot map node type '{operator}' from "
            f"'{self._source_structure.name}' to "
            f"'{self._target_structure.name}': {missing}. "
            f"Provide an explicit operator_mapping that includes '{operator}'."
        )

    # A circuit has no node for the four eliminators below.

    def create_transformation(self, structure: str, child: int) -> int:
        """Unreachable: a circuit holds no cross-structure boundary."""
        raise NotImplementedError(
            f"{type(self).__name__} folds circuit nodes; a circuit has no "
            f"transformation, only the structure it was built in."
        )

    def create_aggregation_op(self, operation: str, operands: Sequence[int]) -> int:
        """Unreachable: a circuit holds no aggregation."""
        raise NotImplementedError(
            f"{type(self).__name__} folds circuit nodes; a circuit has no "
            f"aggregation, only operators."
        )

    def create_aggregation(
        self,
        operation: str,
        binders: list[Symbol],
        params: Sequence[int],
        child: int,
    ) -> int:
        """Unreachable: a circuit holds no aggregation."""
        raise NotImplementedError(
            f"{type(self).__name__} folds circuit nodes; a circuit has no "
            f"aggregation, only the ground formula one was expanded into."
        )

    def embed_circuit(self, node: CircuitNode) -> int:
        """Unreachable: the fold is already inside a circuit."""
        raise NotImplementedError(
            f"{type(self).__name__} folds circuit nodes; it is already inside "
            f"the circuit a lump would embed."
        )


def smooth_circuit(
    source: Circuit, roots: list[int], variables: Sequence[Sequence[Symbol]]
) -> tuple[Circuit, dict[int, int]]:
    """Rewrite a deterministic, decomposable circuit into a smooth one.

    ``variables`` lists each variable's outcomes, every one of them, by the leaf
    standing for it. A leaf of none of them is a two-valued variable of its own,
    whose other outcome is its complement. In the rewrite, every child of a sum
    mentions the same variables: a child that leaves one out is multiplied by the
    sum of that variable's outcomes. The complement of an outcome becomes the sum
    of its variable's other outcomes.

    In a :class:`~deeplog.algebraic.NeutralAlgebra` a variable's outcomes total
    one and an outcome's complement is the others' total, so the rewrite changes
    no value. In another algebra, such as :data:`~deeplog.algebraic.MPE`, a
    deterministic, decomposable circuit sums over the assignments of the
    variables it mentions only once it is smooth (Kimmig, Van den Broeck and De
    Raedt, *Algebraic model counting*, 2017), and the rewrite is what makes it
    so. The circuit's structure must be a :class:`~deeplog.algebraic.Algebra`,
    and it must complement leaves only, as a knowledge-compiled circuit does.

    Returns:
        ``(new_circuit, node_map)``, as :func:`transform_circuit` returns.

    Raises:
        ValueError: If the structure has no complement, or the circuit
            complements anything but a leaf.
    """
    structure = source.structure
    if not isinstance(structure, Algebra):
        raise ValueError(
            f"Smoothing a circuit sums a variable's outcomes, one of which may be "
            f"a complement, which '{structure.name}' does not declare."
        )
    target = Circuit(structure)
    smoothing = _SmoothingAlgebra(target, structure, variables)
    return target, fold_circuit(source, roots, smoothing)


class _SmoothingAlgebra(CircuitAlgebra):
    """Builds a smooth copy of a circuit in ``target``, node by node.

    It records the variables each node it builds mentions, each variable named
    by the tuple of its outcomes' labelled leaves. The circuit's own structure is
    the target's, so operators and atoms cross unrenamed.
    """

    def __init__(
        self, target: Circuit, structure: Algebra, variables: Sequence[Sequence[Symbol]]
    ) -> None:
        """Build into ``target``, whose structure ``structure`` is."""
        super().__init__(target, structure)
        self._structure = structure
        self._order: dict[tuple[Symbol, ...], int] = {}
        self._variable: dict[Symbol, tuple[Symbol, ...]] = {}
        for outcomes in variables:
            named = tuple(labelled_by(outcome, structure) for outcome in outcomes)
            self._order[named] = len(self._order)
            for outcome in named:
                self._variable[outcome] = named
        self._mentions: dict[int, frozenset[tuple[Symbol, ...]]] = {}
        self._totals: dict[tuple[Symbol, ...], int] = {}

    def create_atom(self, atom: Symbol) -> int:
        """The leaf or constant ``atom`` names."""
        node = self._target.get_leaf_node(atom)
        leaf = self._leaf(node)
        self._mentions[node] = (
            frozenset() if leaf is None else frozenset((self._of(leaf),))
        )
        return node

    def create_unary_node(self, operator: str, operand: int) -> int:
        """The complement of a leaf, as the sum of its variable's other outcomes."""
        if operator != self._structure.negation:
            raise ValueError(f"A smoothed circuit has no unary '{operator}'.")
        leaf = self._leaf(operand)
        if leaf is None:
            raise ValueError("Smoothing needs a circuit that complements leaves only.")
        variable = self._of(leaf)
        if len(variable) == 1:
            node = self._operator(operator)(operand)
        else:
            node = reduce(
                self._operator(self._structure.sum),
                (self._target.get_leaf_node(o) for o in variable if o != leaf),
            )
        self._mentions[node] = frozenset((variable,))
        return node

    def create_binary_node(self, operator: str, lhs: int, rhs: int) -> int:
        """A product as it is; a sum whose children first cover each other's variables."""
        mentioned = self._mentions[lhs] | self._mentions[rhs]
        if operator == self._structure.sum:
            lhs, rhs = self._cover(lhs, mentioned), self._cover(rhs, mentioned)
        elif operator != self._structure.product:
            raise ValueError(f"A smoothed circuit has no binary '{operator}'.")
        node = self._operator(operator)(lhs, rhs)
        self._mentions[node] = mentioned
        return node

    def _cover(self, node: int, variables: frozenset[tuple[Symbol, ...]]) -> int:
        """``node`` times the total of each of ``variables`` it does not mention."""
        for variable in sorted(variables - self._mentions[node], key=self._rank):
            node = self._operator(self._structure.product)(node, self._total(variable))
        self._mentions[node] = variables
        return node

    def _total(self, variable: tuple[Symbol, ...]) -> int:
        """The sum of ``variable``'s outcomes, built once."""
        if variable not in self._totals:
            plus = self._operator(self._structure.sum)
            if len(variable) == 1:
                leaf = self._target.get_leaf_node(variable[0])
                total = plus(leaf, self._operator(self._structure.negation)(leaf))
            else:
                total = reduce(plus, (self._target.get_leaf_node(o) for o in variable))
            self._totals[variable] = total
            self._mentions[total] = frozenset((variable,))
        return self._totals[variable]

    def _leaf(self, node: int) -> Symbol | None:
        """The labelled name of ``node``, or ``None`` if it is no leaf."""
        if self._target.get_leaf_name(node) is None:
            return None
        return self._target.get_symbol_name(node)

    def _of(self, leaf: Symbol) -> tuple[Symbol, ...]:
        """The variable ``leaf`` is an outcome of: its own, if it is in none."""
        return self._variable.get(leaf, (leaf,))

    def _rank(self, variable: tuple[Symbol, ...]) -> tuple[int, str]:
        """Order variables as given, then lone leaves by name, so rewrites are stable."""
        return self._order.get(variable, len(self._order)), str(variable)

    def _operator(self, operator: str) -> Callable[..., int]:
        return self._target.get_operator(operator)
