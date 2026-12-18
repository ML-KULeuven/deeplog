#  Copyright (c) 2024-2026. KU Leuven
"""Which backend compiles a circuit, and which of its nodes that backend can walk.

Backend selection follows the algebra alone: Klay when a Klay semiring implements
the structure, the generic evaluator otherwise. It never consults the graph.

:func:`routes` says whether the selected backend has a node for an operator node.
One it has none for is not a reason to pick another backend:
:mod:`deeplog.circuit.split` cuts the graph there, applies the algebra's own
``operator_fns`` entry to the compiled operands, and hands the value to the
circuit above as a leaf. That is how a semifield's ``divide`` compiles, and a
complement Klay cannot apply.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING

from ..algebraic import BOOLEAN
from ..algebraic import GODEL
from ..algebraic import LOGPROBABILITY
from ..algebraic import MPE
from ..algebraic import PROBABILITY
from ..algebraic import REAL
from ..algebraic import AlgebraicStructure
from ..algebraic import Semiring


if TYPE_CHECKING:
    from .circuit import Circuit


#: Structures Klay can evaluate, mapped to the Klay semiring implementing them.
#: Keyed by structure object rather than by name, so membership asserts that this
#: structure's product and sum *are* that semiring's. An unregistered structure
#: goes to the generic evaluator.
_KLAY_SEMIRINGS: dict[AlgebraicStructure, str] = {}


def register_klay_semiring(structure: AlgebraicStructure, semiring: str) -> None:
    """Declare that Klay's ``semiring`` implements ``structure``'s semantics.

    Makes it eligible for the Klay fast path. ``structure`` must be a
    :class:`~deeplog.algebraic.Semiring`, since the claim is about its product
    and sum, and, where it has one, its complement, which Klay applies to atoms.
    """
    if not isinstance(structure, Semiring):
        raise ValueError(
            f"Cannot register a Klay semiring for '{structure.name}': it declares "
            f"no product and sum, so there is nothing for '{semiring}' to "
            f"implement. Leave it to the generic evaluator, which honours its "
            f"'operator_fns' directly."
        )
    _KLAY_SEMIRINGS[structure] = semiring


register_klay_semiring(BOOLEAN, "godel")
register_klay_semiring(PROBABILITY, "real")
register_klay_semiring(LOGPROBABILITY, "log")
register_klay_semiring(MPE, "mpe")
register_klay_semiring(REAL, "real")
register_klay_semiring(GODEL, "godel")


def klay_semiring(structure: AlgebraicStructure) -> str:
    """Resolve the Klay semiring to evaluate ``structure`` in.

    Raises when none is registered rather than falling back to ``real``, which
    would silently discard the structure's own ``operator_fns``.
    """
    try:
        return _KLAY_SEMIRINGS[structure]
    except KeyError:
        raise ValueError(
            f"No Klay semiring is registered for structure '{structure.name}', so "
            f"Klay cannot evaluate it: Klay applies a fixed semiring and never "
            f"consults 'operator_fns'. Circuit.to_module routes it to the generic "
            f"evaluator, which honours 'operator_fns'."
        ) from None


def routes(
    backend: str, circuit: Circuit, node_id: int, frontier: Collection[int] = ()
) -> bool:
    """Whether ``backend`` has a node for the operator node ``node_id`` of ``circuit``.

    The generic evaluator dispatches out of ``operator_fns`` and routes every
    operator the structure defines. Klay builds one node per semiring role, by
    role rather than by name: ``and``/``or``/``not`` in
    :data:`~deeplog.algebraic.BOOLEAN` and ``times``/``plus``/``negate`` in
    :data:`~deeplog.algebraic.PROBABILITY` are the same three nodes. It routes
    the product and the sum, and the complement of a literal, which is all Klay
    negates: a leaf, a ``frontier`` node, a constant other than the identities,
    or a complement of one of those.

    An operator node it does not route is cut
    (:func:`~deeplog.circuit.split.find_cuts`).
    """
    operation, operands = circuit.operation(node_id)
    if backend == "generic":
        return operation in circuit.structure.operators
    roles = circuit_roles(circuit.structure)
    if operation in (roles.get("product"), roles.get("sum")):
        return True
    if operation != roles.get("negation"):
        return False
    (operand,) = operands
    while operand not in frontier and circuit.operation(operand)[0] == operation:
        (operand,) = circuit.operation(operand)[1]
    if operand in frontier:
        return True
    return circuit.operation(operand)[0] in ("leaf", "constant") and operand not in (
        circuit.zero_node,
        circuit.one_node,
    )


#: The roles a diagram walk has a node for. Any other operator a structure
#: declares -- a semifield's division -- is cut instead
#: (:mod:`deeplog.circuit.split`).
_NODE_ROLES = frozenset({"product", "sum", "negation"})


def circuit_roles(structure: AlgebraicStructure) -> dict[str, str]:
    """The operator names this structure spells its circuit roles with.

    ``{"product": ..., "sum": ..., "negation": ...}``, each present only when the
    structure declares that axiom. Empty for a bare
    :class:`~deeplog.algebraic.AlgebraicStructure`.
    """
    return {role: name for role, name in structure.roles.items() if role in _NODE_ROLES}


def select_backend(circuit: Circuit) -> str:
    """The backend that will evaluate ``circuit``: ``'klay'`` or ``'generic'``.

    A function of the algebra alone: Klay when a Klay semiring implements the
    structure, otherwise the generic evaluator, which honours the structure's own
    ``operator_fns``.
    """
    if circuit.structure in _KLAY_SEMIRINGS:
        return "klay"
    return "generic"
