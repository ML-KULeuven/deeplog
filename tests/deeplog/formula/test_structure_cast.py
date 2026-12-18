#  Copyright (c) 2024-2026. KU Leuven
import math

import pytest
import torch

from deeplog import Compiler
from deeplog import SymTensor
from deeplog import parse_formula
from deeplog import with_structure
from deeplog.algebraic import GODEL
from deeplog.algebraic import LOGPROBABILITY
from deeplog.algebraic import MPE
from deeplog.algebraic import PROBABILITY
from deeplog.algebraic import REAL
from deeplog.algebraic import Semiring
from deeplog.formula.lowering.transform_cast import build_iverson
from deeplog.formula.lowering.transform_cast import build_transform
from deeplog.shape import sole_structure


a, b = ("a",), ("b",)


def test_boolean_to_real_cast():
    """A cast reports its algebra on its outputs, not on itself.

    Its inputs and outputs live in *different* algebras, which is exactly the
    thing a single per-module annotation could not express.
    """
    input_shape = SymTensor([with_structure(sym, "boolean") for sym in (a, b)])
    module = build_iverson(input_shape, REAL)

    assert sole_structure(module.get_input_shape()) == "boolean"

    expected_output_shape = SymTensor(
        [with_structure(("transform", ("real",), sym), "real") for sym in input_shape]
    )
    assert module.get_output_shape() == expected_output_shape
    assert sole_structure(module.get_output_shape()) == "real"

    input_tensor = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
    torch.testing.assert_close(module(input_tensor), input_tensor)


@pytest.mark.parametrize(
    "algebra,true,false",
    [
        (PROBABILITY, 1.0, 0.0),
        (LOGPROBABILITY, 0.0, -math.inf),
        (MPE, 1.0, 0.0),
        (REAL, 1.0, 0.0),
        (GODEL, 1.0, 0.0),
    ],
)
def test_the_cast_from_boolean_is_the_iverson_bracket(algebra, true, false):
    """True goes to the algebra's one and false to its zero (the paper, p. 15)."""
    input_shape = SymTensor([with_structure(a, "boolean")])
    module = build_iverson(input_shape, algebra)

    torch.testing.assert_close(
        module(torch.tensor([[1.0], [0.0]])), torch.tensor([[true], [false]])
    )


def test_a_compiler_casts_from_boolean_into_a_semiring_of_its_own():
    """No cast is registered for a caller's own semiring; the bracket is derived."""
    tropical = Semiring(
        name="tropical",
        product="times",
        product_fn=torch.add,
        sum="plus",
        sum_fn=torch.minimum,
        zero=("inf",),
        one=("0",),
    )
    compiler = Compiler(structures={"tropical": tropical})
    module = compiler.compile(parse_formula("(a_boolean)_tropical"))

    torch.testing.assert_close(
        module(torch.tensor([[1.0], [0.0]])), torch.tensor([[0.0], [math.inf]])
    )


def test_probability_and_log_probability_cast_into_each_other():
    """The two spellings of a probability convert both ways.

    A formula written in one space can be read in the other, which is what
    makes log space a target of the language rather than a place a circuit can
    only be built in by hand.
    """
    probabilities = torch.tensor([[0.8, 0.25]])
    input_shape = SymTensor([with_structure(sym, "probability") for sym in (a, b)])

    into_log = build_transform(input_shape, "probability", "logprobability")
    logs = into_log(probabilities)
    torch.testing.assert_close(logs, probabilities.log())
    assert sole_structure(into_log.get_output_shape()) == "logprobability"

    back = build_transform(into_log.get_output_shape(), "logprobability", "probability")
    torch.testing.assert_close(back(logs), probabilities)
    assert sole_structure(back.get_output_shape()) == "probability"
