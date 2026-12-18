#  Copyright (c) 2024-2026. KU Leuven
"""Elementwise structure casts, the default transformation builders.

A cast is a structure conversion that has no operator/leaf analogue and
therefore cannot be expressed as a circuit transform, such as
``probability → logprobability`` via ``torch.log``. The lowering reads a cast's
source column into the module :func:`build_transform` or :func:`build_iverson`
returns.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch

from ...algebraic import Semiring
from ...module.deeplog_module import DeepLogModule
from ...shape import Shape
from ...shape import map_shape
from ..circuit_node import cast_name


# Elementwise functions that cast a tensor from one algebraic structure to
# another, keyed (from, to) as the default transformation builders are.
_CAST_FUNCTIONS: dict[tuple[str, str], Callable[[torch.Tensor], torch.Tensor]] = {
    ("probability", "logprobability"): torch.log,
    ("logprobability", "probability"): torch.exp,
}


class _StructureCast(DeepLogModule):
    """Apply a prepared elementwise function to move values into a new algebra.

    The cast declares nothing about its own algebra: its *output symbols* are
    labelled with the target structure by :func:`build_transform`. A cast's
    inputs and outputs live in different algebras, so only per-symbol labels can
    record both.
    """

    def __init__(
        self,
        func: Callable[[torch.Tensor], torch.Tensor],
        input_shape: Shape,
        output_shape: Shape,
    ):
        """Bind the elementwise function to the declared shapes."""
        super().__init__(input_shape, output_shape)
        self._func = func

    def forward(self, *inputs):
        """Apply the elementwise function to one or more tensors."""
        if len(inputs) == 1:
            return self._func(inputs[0])
        return tuple(self._func(x) for x in inputs)


def build_transform(
    input_shape: Shape, from_structure: str, to_structure: str
) -> _StructureCast:
    """Build the registered elementwise cast from ``from_structure`` to ``to_structure``.

    Looks up the cast in :data:`_CAST_FUNCTIONS`, names each output for the
    cast of its input (:func:`~deeplog.formula.circuit_node.cast_name`), and
    wraps both in a :class:`_StructureCast` module.
    """
    func = _CAST_FUNCTIONS[(from_structure, to_structure)]
    output_shape = map_shape(partial(cast_name, to_structure), input_shape)
    return _StructureCast(func, input_shape, output_shape)


def build_iverson(input_shape: Shape, algebra: Semiring) -> _StructureCast:
    """Cast truth values into ``algebra`` by the Iverson bracket.

    True goes to ``algebra``'s one and false to its zero, in the input's dtype
    where that is a floating dtype and in the default one otherwise. Each output
    is named for the cast of its input
    (:func:`~deeplog.formula.circuit_node.cast_name`).
    """
    one = algebra.get_constant_value(algebra.one)
    zero = algebra.get_constant_value(algebra.zero)
    assert one is not None and zero is not None  # a Semiring resolves them
    bracket = partial(_iverson, one=one, zero=zero)
    output_shape = map_shape(partial(cast_name, algebra.name), input_shape)
    return _StructureCast(bracket, input_shape, output_shape)


def _iverson(x: torch.Tensor, one: float, zero: float) -> torch.Tensor:
    """``one`` where ``x`` is true, ``zero`` where it is false."""
    dtype = x.dtype if x.is_floating_point() else torch.get_default_dtype()
    return torch.where(
        x.bool(),
        torch.tensor(one, dtype=dtype, device=x.device),
        torch.tensor(zero, dtype=dtype, device=x.device),
    )
