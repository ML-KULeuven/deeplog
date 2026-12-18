#  Copyright (c) 2024-2026. KU Leuven
import math

import pytest
import torch

from deeplog import SymTensor
from deeplog import WrappedModule
from deeplog.algebraic import BOOLEAN
from deeplog.algebraic import GODEL
from deeplog.algebraic import LOGPROBABILITY
from deeplog.algebraic import MPE
from deeplog.algebraic import PROBABILITY
from deeplog.module.aggregation_modules import AggregationModule
from deeplog.module.aggregation_modules import AggregationOpModule
from deeplog.module.aggregation_modules import missing_weight
from deeplog.module.module_circuit import ModuleCircuit

from ._utils import Counted
from ._utils import values_along


@pytest.mark.parametrize(
    ("structure", "weights", "left"),
    [
        (PROBABILITY, [0.2, 0.3], 0.5),
        (LOGPROBABILITY, [math.log(0.2), math.log(0.3)], math.log(0.5)),
        (BOOLEAN, [0.0, 1.0], 0.0),
        (MPE, [0.2, 0.3], 0.5),
        (MPE, [0.1, 0.2, 0.3], 0.4),
        (MPE, [0.5, 0.5], 0.0),
        (GODEL, [0.2, 0.3], 0.7),
    ],
    ids=lambda value: getattr(value, "name", ""),
)
def test_a_missing_outcome_weighs_what_the_named_outcomes_leave(
    structure, weights, left
):
    """MPE leaves ``1 - (0.2 + 0.3)``, not ``1 - max(0.2, 0.3)``; Gödel logic ``¬(0.2 ∨ 0.3)``."""

    def apply(operator, *operands):
        return structure.get_operator_fn(operator)(*operands)

    named = [torch.tensor(w, dtype=torch.float64) for w in weights]

    weight = missing_weight(structure, named, apply)

    torch.testing.assert_close(weight, torch.tensor(left, dtype=torch.float64))


a, b, c, x = ((name,) for name in "abcx")
p, q, r = ((name,) for name in "pqr")
X, Y = ("X",), ("Y",)
p_x = ("p", X)


def _sum(*columns: torch.Tensor) -> torch.Tensor:
    return sum(columns).sum(dim=1)


def _scaled(column, variable, scale: float = 1.0) -> WrappedModule:
    """``column`` as ``a`` times ``scale`` times the value of ``variable``."""
    return WrappedModule(
        lambda v, a: scale * v * a,
        (SymTensor([variable]), SymTensor([a])),
        SymTensor([column]),
    )


def _reduced(*modules, aggregation: AggregationModule) -> ModuleCircuit:
    """``aggregation``, reading the columns ``modules`` give, in one composition."""
    return ModuleCircuit([*modules, aggregation], aggregation.get_output_shape())


def test_aggregation_module():
    """``p(X)`` arrives along ``X``, and the aggregator reduces it."""
    aggregation = AggregationModule([(X, 3)], [p_x], [(r, _sum, [p_x])])
    module = _reduced(
        values_along(X, torch.tensor([1.0, 2.0, 3.0])),
        _scaled(p_x, X),
        aggregation=aggregation,
    )

    assert aggregation.get_input_shape() == SymTensor([p_x])
    assert aggregation.get_output_shape() == SymTensor([r])
    assert module.get_input_shape() == (SymTensor([a]),)
    torch.testing.assert_close(
        module(torch.tensor([[2.0], [1.0]])), torch.tensor([[12.0], [6.0]])
    )


def test_a_reduction_receives_each_column_over_the_assignments():
    """Every column arrives as ``(batch, assignments, 1)``, in the order it reads them."""
    received = []

    def op(*columns):
        received.extend(column.clone() for column in columns)
        return columns[0].sum(dim=1)

    module = _reduced(
        values_along(X, torch.tensor([0.0, 1.0, 2.0])),
        _scaled(p_x, X),
        aggregation=AggregationModule([(X, 3)], [p_x, a], [(r, op, [p_x, a])]),
    )
    module(torch.tensor([[5.0]]))

    torch.testing.assert_close(received[0], torch.tensor([[[0.0], [5.0], [10.0]]]))
    torch.testing.assert_close(received[1], torch.tensor([[[5.0], [5.0], [5.0]]]))


def test_the_assignments_are_in_row_major_order_of_the_binders():
    """``r(Y, X)`` names ``Y`` first, yet ``X``, the first binder, changes slowest.

    Its values are ``X + Y``, with ``X`` in ``{0, 1}`` and ``Y`` in ``{0, 10, 20}``,
    and a binder no column holds keeps its place among the others.
    """
    received = []

    def op(column):
        received.append(column.clone())
        return column.sum(dim=1)

    Z = ("Z",)
    r_yx = ("r", Y, X)
    module = _reduced(
        values_along(X, torch.tensor([0.0, 1.0])),
        values_along(Y, torch.tensor([0.0, 10.0, 20.0])),
        WrappedModule(
            lambda y, x: y + x, (SymTensor([Y]), SymTensor([X])), SymTensor([r_yx])
        ),
        aggregation=AggregationModule(
            [(X, 2), (Z, 2), (Y, 3)], [r_yx], [(r, op, [r_yx])]
        ),
    )
    module()

    expected = torch.tensor([0.0, 10.0, 20.0] * 2 + [1.0, 11.0, 21.0] * 2)
    torch.testing.assert_close(received[0], expected.reshape(1, 12, 1))


def test_a_binder_no_column_holds_ranges_over_its_domain_all_the_same():
    """``sum(X, Y): p(X)`` adds ``p(X)`` once for each of the 2 values of ``Y``."""
    module = _reduced(
        values_along(X, torch.tensor([1.0, 2.0, 3.0])),
        _scaled(p_x, X),
        aggregation=AggregationModule([(X, 3), (Y, 2)], [p_x], [(r, _sum, [p_x])]),
    )

    torch.testing.assert_close(module(torch.tensor([[1.0]])), torch.tensor([[12.0]]))


def test_reductions_of_one_input_are_a_column_each():
    """Two reductions read the columns of one module, which runs once."""
    counted = Counted(lambda v: torch.cat([v, 2 * v], dim=1))
    q_x = ("q", X)
    aggregation = AggregationModule(
        [(X, 3)],
        [p_x, q_x],
        [(p, _sum, [p_x]), (q, _sum, [q_x]), (r, lambda v: v.amax(1), [q_x])],
    )
    module = _reduced(
        values_along(X, torch.tensor([1.0, 2.0, 3.0])),
        WrappedModule(counted, SymTensor([X]), SymTensor([p_x, q_x])),
        aggregation=aggregation,
    )

    assert aggregation.get_output_shape() == SymTensor([p, q, r])
    torch.testing.assert_close(module(), torch.tensor([[6.0, 12.0, 6.0]]))
    assert counted.rows == [3]


def test_an_aggregation_needs_a_variable():
    with pytest.raises(ValueError, match="at least one binder"):
        AggregationModule([], [p], [(r, _sum, [p])])


def test_an_aggregation_of_operands_aggregates_its_columns_in_order():
    """Each output aggregates the input columns it names, repeats included."""
    module = AggregationOpModule(
        [a, b, c],
        [(p, _sum, [0, 1, 0]), (q, lambda v: v.amax(dim=1), [2, 1]), (r, _sum, [2])],
    )
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    assert module.get_output_shape() == SymTensor([p, q, r])
    torch.testing.assert_close(
        module(x), torch.tensor([[4.0, 3.0, 3.0], [13.0, 6.0, 6.0]])
    )


def test_aggregations_of_operands_read_their_input_in_one_operation():
    """The input reaches the gradient through one node, however many outputs read it."""
    module = AggregationOpModule(
        [a, b, c], [(p, _sum, [0, 1]), (q, _sum, [1, 2]), (r, _sum, [2, 0, 1])]
    )
    x = torch.rand(2, 3, requires_grad=True)

    seen, stack, readers = set(), [module(x).grad_fn], 0
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        feeding = [fn for fn, _ in node.next_functions]
        readers += any(getattr(fn, "variable", None) is x for fn in feeding)
        stack.extend(feeding)

    assert readers == 1


def test_aggregations_of_one_aggregator_over_as_many_operands_are_one_call():
    """Four sums of two columns are one call, over four times the batch's rows."""
    counted = Counted(lambda v: v.sum(dim=1))
    module = AggregationOpModule(
        [a, b, c],
        [
            (p, counted, [0, 1]),
            (q, counted, [1, 2]),
            (r, counted, [2, 0]),
            (x, counted, [0, 0]),
        ],
    )

    out = module(torch.tensor([[1.0, 2.0, 4.0]]))

    assert counted.rows == [4]
    torch.testing.assert_close(out, torch.tensor([[3.0, 6.0, 5.0, 2.0]]))
