#  Copyright (c) 2024-2026. KU Leuven
"""Backend selection and dispatch for knowledge compilation."""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING

from ...symbol import unwrap_structure
from ...variable import indicated_values
from ..circuit import Circuit


if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Sequence

    from ...algebraic import AlgebraicStructure
    from ...symbol import Symbol
    from ...variable import VariableAtoms


def knowledge_compile(
    circuit: Circuit,
    roots: list[int],
    *,
    variables: VariableAtoms | None = None,
    structure: str | AlgebraicStructure | None = None,
    leaf_mapping: Callable[[Symbol], Symbol] | None = None,
    variable_order: Callable[[Sequence[Symbol]], Iterable[Symbol]] | None = None,
) -> tuple[Circuit, dict[int, int]]:
    """Rewrite ``roots`` into a deterministic, decomposable circuit.

    Returns ``(new_circuit, node_map)`` — the same contract as
    :func:`~deeplog.circuit.transform.transform_circuit`, and composable with it.
    All roots are compiled together, so what they share stays shared.

    ``structure`` is the algebra to emit into, the source's own by default. The
    rewrite preserves roles, so emitting into another algebra applies that
    algebra's product, sum and complement to the same diagram — which is what
    transforming the compiled circuit afterwards would have done, without
    building it. ``leaf_mapping`` renames each atom on the way, as that transform
    would have.

    ``variables`` says where each variable occurs. The compiler follows from
    that rather than from a caller's choice: a plain SDD has only two-valued
    variables, so a variable two or more of whose values the formula *reaches*
    needs the multi-valued one, or two of those atoms could hold at once. A
    variable the formula reaches at most one value of *is* a plain SDD variable,
    its remaining values being the one residual an SDD already reads as the
    complement.

    ``variable_order`` chooses the order of the variables along the diagram's
    vtree, which decides the size of the circuit but not what it computes. It
    receives the names of the variables in the circuit's leaf order, each at
    its first leaf, and returns them in the order to compile them in, each
    once. A variable of ``variables`` goes by its name; an atom asserting no
    value of one is a two-valued variable of its own and goes by the atom,
    without its algebra. Both compilers name the variables alike, so one order
    reads the same whichever compiles ``roots``. Without ``variable_order``, the
    variables keep the circuit's leaf order.

    Raises:
        ValueError: If ``variable_order`` returns anything other than the names
            it was given, each once.
    """
    target = Circuit(structure if structure is not None else circuit.structure)
    # Imported at the call: each compiler is an optional dependency, so only the
    # one actually used has to be installed.
    if variables and _reaches_two_values(circuit, roots, variables):
        from .mvsdd import compile_mvsdd

        return compile_mvsdd(
            circuit,
            roots,
            variables,
            variable_order=variable_order,
            target=target,
            leaf_mapping=leaf_mapping,
        )
    from . import sdd

    return sdd.compile_sdd(
        circuit,
        roots,
        variables=variables,
        variable_order=variable_order,
        target=target,
        leaf_mapping=leaf_mapping,
    )


def compiler_installed(
    circuit: Circuit, roots: list[int], variables: VariableAtoms
) -> bool:
    """Whether the compiler :func:`knowledge_compile` picks for ``roots`` is installed.

    PySDD is a dependency; mv-sdd, which compiles ``roots`` that reach two
    values of one of ``variables``, is installed by ``pydeeplog[mvsdd]``.
    """
    if not _reaches_two_values(circuit, roots, variables):
        return True
    return find_spec("pymvsdd") is not None


def _reaches_two_values(
    circuit: Circuit, roots: list[int], variables: VariableAtoms
) -> bool:
    """Whether ``roots`` reach two values of one variable, which SDD cannot hold."""
    asserted = indicated_values(variables)
    reached: dict[Symbol, set[int]] = {}
    for leaf_symbol in circuit._reachable_leaves(roots):
        for variable, position in asserted.get(unwrap_structure(leaf_symbol), ()):
            reached.setdefault(variable.name, set()).add(position)
    return any(len(positions) > 1 for positions in reached.values())
