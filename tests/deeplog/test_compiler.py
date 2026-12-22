#  Copyright (c) 2024-2026. KU Leuven
"""Tests for compiling a formula AST to a DeepLogModule.

Circuit *construction* (atoms, operators, casts) is the :class:`CircuitFactory`'s
job; :class:`Compiler` constructs formulas with it and *lowers* the resulting
lumps, and every aggregation, top-down into one runnable module. These tests
build formulas as a plain AST, or lumps with a ``CircuitFactory``, and compile
them.
"""

import math
from functools import partial

import pytest
import torch

from deeplog import PROBABILITY
from deeplog import PRODUCT
from deeplog import REAL
from deeplog import Aggregation
from deeplog import AggregationOp
from deeplog import Algebra
from deeplog import AlgebraicStructure
from deeplog import Atom
from deeplog import BinaryOp
from deeplog import Compiler
from deeplog import DeepLogModule
from deeplog import EqualityPredicate
from deeplog import NetworkPredicate
from deeplog import Predicate
from deeplog import SymTensor
from deeplog import Transformation
from deeplog import UnaryOp
from deeplog import WrappedModule
from deeplog import parse_formula
from deeplog import parse_formula_to_module
from deeplog import reduction
from deeplog import reshape
from deeplog import with_structure
from deeplog.circuit import Circuit
from deeplog.formula.ast import CircuitNode
from deeplog.formula.circuit_factory import CircuitFactory
from deeplog.formula.lowering.lowering import Lowering
from deeplog.shape import get_all_symbols
from deeplog.shape import sole_structure
from deeplog.symbol import without_structure
from deeplog.variable import Domain

from .testing_modules import TRUTH
from .testing_modules import VALUES
from .testing_modules import Forecast
from .testing_modules import IndexClassifier


FALSE = ("false",)
TRUE = ("true",)
BOOLEAN = [FALSE, TRUE]

BURGLARY = ("Burglary",)
EARTHQUAKE = ("Earthquake",)

BURGLARY_ATOM = ("=", BURGLARY, TRUE)
EARTHQUAKE_ATOM = ("=", EARTHQUAKE, TRUE)

BURGLARY_BOOL = ("_", BURGLARY_ATOM, ("boolean",))
EARTHQUAKE_BOOL = ("_", EARTHQUAKE_ATOM, ("boolean",))


def test_model_count():
    disjunction = BinaryOp("or", Atom(BURGLARY_BOOL), Atom(EARTHQUAKE_BOOL))
    summed = Aggregation(
        "sum", (BURGLARY, EARTHQUAKE), (), Transformation("real", disjunction)
    )
    module = Compiler().compile(summed)
    result = module()

    torch.testing.assert_close(result, torch.tensor([[3.0]], dtype=result.dtype))


def test_a_weighted_model_count_reads_back_in_log_space():
    """A probability-space result casts into log space, as the last step.

    The count itself stays where it is written — ``sum`` totals the weighted
    models arithmetically — and the cast reports that total as its logarithm.
    """
    module = parse_formula_to_module("""
        (
            sum(B): sum(E):
                (=(B,true)_boolean or =(E,true)_boolean)_probability
                times
                (p(B,0.8)_probability times p(E,0.3)_probability)
        )_logprobability
    """)

    assert float(module()) == pytest.approx(math.log(0.8 + 0.2 * 0.3))


def test_missing_predicate_exposed_as_input():
    atom1 = ("_", ("nn", ("0",)), ("probability",))
    atom2 = ("_", ("nn", ("1",)), ("probability",))

    module = Compiler().compile(BinaryOp("times", Atom(atom1), Atom(atom2)))

    assert module is not None
    assert set(get_all_symbols(module.get_input_shape())) == {atom1, atom2}

    input = torch.rand(5, 2)
    output = module(input)
    torch.testing.assert_close(output, (input[:, 0] * input[:, 1]).unsqueeze(1))


def test_an_atom_no_builder_computes_is_read_at_each_value_of_its_binder():
    """An aggregation substitutes each value, so the atom is its ground atoms."""
    module = Compiler().compile(parse_formula("sum(X): w(X)_real"))
    ground = SymTensor(["w(false) _ real", "w(true) _ real"])

    assert set(get_all_symbols(module.get_input_shape())) == set(
        get_all_symbols(ground)
    )
    torch.testing.assert_close(
        reshape(module, input=ground)(torch.tensor([[0.1, 0.5]])), torch.tensor([[0.6]])
    )


def test_an_atom_no_builder_computes_is_read_at_the_values_of_every_binder():
    """``w(X,Y)`` reads ``X`` from the outer sum and ``Y`` from the inner one."""
    compiler = Compiler(
        variables={("X",): Domain.of(["a", "b"]), ("Y",): Domain.of(["c", "d", "e"])}
    )
    module = compiler.compile(
        parse_formula("sum(X): sum(Y): w(X,Y)_real times v(Y)_real")
    )
    w = SymTensor([f"w({x},{y}) _ real" for x in "ab" for y in "cde"])
    v = SymTensor([f"v({y}) _ real" for y in "cde"])
    module = reshape(module, input=(w, v))

    # w(a,c)..w(b,e) are 0..5 and v(c), v(d), v(e) are 1, 10, 100.
    torch.testing.assert_close(
        module(torch.arange(6.0).reshape(1, 6), torch.tensor([[1.0, 10.0, 100.0]])),
        torch.tensor([[3.0 * 1 + 5.0 * 10 + 7.0 * 100]]),
    )


def test_an_atom_no_builder_computes_over_a_free_variable_is_one_input():
    """The caller gives a free variable its value, and the atom's label there."""
    module = Compiler().compile(parse_formula("w(Y)_real times (sum(X): w(X)_real)"))

    assert set(get_all_symbols(module.get_input_shape())) == set(
        get_all_symbols(SymTensor(["w(Y) _ real", "w(false) _ real", "w(true) _ real"]))
    )


def test_an_equality_reads_the_same_whichever_side_its_variable_is_on():
    """``=(a,X)`` is ``=(X,a)``: one atom, ground over ``X`` like any other."""
    compiler = Compiler(variables={("X",): Domain.of(["a", "b"])})
    written, swapped = (
        compiler.compile(parse_formula(f"sum(X): {test}_probability"))
        for test in ("=(X,a)", "=(a,X)")
    )

    assert swapped.get_input_shape() == written.get_input_shape()
    x = (torch.tensor([[0.25]]), torch.tensor([[0.5]]))
    torch.testing.assert_close(swapped(*x), written(*x))


def test_a_lump_leaf_reads_the_equality_feeding_it_whichever_its_spelling():
    """A circuit's leaf ``=(a,X)`` reads the atom ``=(X,a)`` its lump's child is."""
    circuit = Circuit("boolean")
    root = circuit.get_operator("and")(
        circuit.get_leaf_node(("=", ("a",), ("X",))), circuit.get_leaf_node(("q",))
    )
    compiler = Compiler(variables={("X",): Domain.of(["a", "b"])})

    module = reshape(
        compiler.compile(CircuitNode(circuit, root, "boolean")),
        input=(SymTensor([("X",)]), SymTensor(["q _ boolean"])),
    )

    torch.testing.assert_close(
        module(torch.tensor([[0], [1], [0]]), torch.tensor([[1.0], [1.0], [0.0]])),
        torch.tensor([[1.0], [0.0], [0.0]]),
    )


def test_an_atom_no_builder_computes_over_numbers_is_read_from_its_ground_atoms():
    """``w(X)`` over 0, 1 and 2 reads the inputs ``w(0)``, ``w(1)`` and ``w(2)``: 1 + 2 + 3."""
    compiler = Compiler(variables={("X",): Domain.of_tensor(torch.arange(3))})
    names = [with_structure(("w", (str(v),)), "real") for v in range(3)]

    module = compiler.compile(parse_formula("sum(X): w(X)_real"))

    assert set(get_all_symbols(module.get_input_shape())) == set(names)
    module = reshape(module, input=SymTensor(names))
    torch.testing.assert_close(
        module(torch.tensor([[1.0, 2.0, 3.0]])), torch.tensor([[6.0]])
    )


def test_an_atom_no_builder_computes_over_unnamed_values_is_refused():
    """Over images, its ground atoms would have no names to be inputs under."""
    compiler = Compiler(variables={("X",): Domain.of_tensor(torch.randn(3, 2))})

    with pytest.raises(ValueError, match="register a builder for w/1"):
        compiler.compile(parse_formula("sum(X): w(X)_real"))


#: ``forecast``, which reads the truth values.
_FORECAST = {("forecast", 1, "probability"): Forecast}


@pytest.mark.parametrize(
    "text",
    [
        "forecast(true)_probability",
        "expectation(Rain; forecast(Rain)_probability): =(Rain,true)_boolean",
    ],
    ids=["written", "substituted or fed"],
)
@pytest.mark.parametrize("builder", ["counted", "enumerated"])
def test_a_written_value_reads_as_a_variable_holding_it(text, builder):
    """Definition 13: a predicate at an assignment is the label of the substituted atom."""
    from deeplog import enumeration

    compiler = Compiler(
        atom_builders=_FORECAST,
        aggregation_builders={"enumerated": {"expectation": enumeration}}.get(
            builder, {}
        ),
    )
    module = compiler.compile(parse_formula(text))

    assert list(get_all_symbols(module.get_input_shape())) == []
    torch.testing.assert_close(module(), torch.tensor([[0.2]]))


def test_a_binder_where_a_predicate_declares_another_domain_is_refused():
    """``forecast`` reads truth values, so a variable over colours would be misread."""
    compiler = Compiler(
        variables={("C",): Domain.of(["red", "green", "blue"])},
        atom_builders=_FORECAST,
    )

    with pytest.raises(
        ValueError,
        match="C is declared over {red, green, blue}, but forecast/1 reads it",
    ):
        compiler.compile(parse_formula("sum(C): forecast(C)_probability"))


@pytest.mark.parametrize("builder", ["counted", "enumerated"])
def test_p_weighs_only_truth_values(builder):
    """``p(X, 0.8)`` over three colours read two of them as true."""
    from deeplog import enumeration

    compiler = Compiler(
        variables={("X",): Domain.of(["a", "b", "c"])},
        aggregation_builders={"enumerated": {"expectation": enumeration}}.get(
            builder, {}
        ),
    )

    with pytest.raises(
        ValueError, match="X is declared over {a, b, c}, but p/2 reads it"
    ):
        compiler.compile(
            parse_formula("expectation(X; p(X,0.8)_probability): =(X,b)_boolean")
        )


def test_a_test_outside_boolean_is_an_atom_ground_at_each_value():
    """``=(B, true)`` in probability is labelled at each value of ``B``, as any atom is."""
    module = Compiler().compile(
        parse_formula(
            "sum(B): (=(B,true)_boolean)_probability times =(B,true)_probability"
        )
    )

    assert list(get_all_symbols(module.get_input_shape())) == [
        with_structure(("=", (value,), ("true",)), "probability")
        for value in ("false", "true")
    ]


def test_weighted_model_count():
    burglary_prob = ("p", BURGLARY, ("_", ("0.8",), ("probability",)))
    earthquake_prob = ("p", EARTHQUAKE, ("_", ("0.3",), ("probability",)))

    disjunction = BinaryOp("or", Atom(BURGLARY_BOOL), Atom(EARTHQUAKE_BOOL))
    transformed = Transformation("probability", disjunction)
    joint = BinaryOp(
        "times",
        Atom(("_", burglary_prob, ("probability",))),
        Atom(("_", earthquake_prob, ("probability",))),
    )
    weighted = BinaryOp("times", transformed, joint)
    summed = Aggregation("sum", (BURGLARY, EARTHQUAKE), (), weighted)
    module = Compiler().compile(summed)

    assert module is not None

    result = module()
    torch.testing.assert_close(result, torch.tensor([[1 - 0.2 * 0.7]]))


class _Sums(Predicate[torch.Tensor, torch.Tensor, torch.Tensor]):
    """``sums(X, Y, Z)``: whether ``X + Y == Z``."""

    def __init__(self, atoms):
        super().__init__(atoms, (VALUES, VALUES, VALUES))

    def forward_predicate(self, x, y, z):
        return (x + y == z).to(torch.get_default_dtype())


def test_mnist_addition():
    I1, I2 = ("I1",), ("I2",)
    N1, N2 = ("N1",), ("N2",)
    Sum = ("Sum",)

    sums_atom = ("sums", N1, N2, Sum)
    digit1_atom = ("digit", I1, N1)
    digit2_atom = ("digit", I2, N2)

    digit_domain = Domain.of_tensor(torch.arange(10))
    sum_domain = Domain.of_tensor(torch.arange(19))

    variable_domains = {
        N1: digit_domain,
        N2: digit_domain,
        Sum: sum_domain,
    }

    atom_builders = {
        ("sums", 3, "boolean"): _Sums,
        ("digit", 2, "probability"): partial(
            NetworkPredicate,
            module=IndexClassifier(num_classes=10),
            domain=digit_domain,
        ),
    }

    digit_joint = BinaryOp(
        "times",
        Atom(("_", digit1_atom, ("probability",))),
        Atom(("_", digit2_atom, ("probability",))),
    )
    sums_probability = Transformation(
        "probability", Atom(("_", sums_atom, ("boolean",)))
    )
    root = BinaryOp("times", sums_probability, digit_joint)
    summed = Aggregation("sum", (N1, N2), (), root)

    compiler = Compiler(variable_domains, atom_builders=atom_builders)
    module = compiler.compile(summed)
    module = reshape(module, input=SymTensor([I1, I2, Sum]))

    for i1_gt in range(10):
        for i2_gt in range(10):
            expected_result = torch.zeros(19, 1)
            for i1 in range(10):
                p1 = 0.9 if i1 == i1_gt else 0.1 / 9
                for i2 in range(10):
                    p2 = 0.9 if i2 == i2_gt else 0.1 / 9
                    expected_result[i1 + i2] += p1 * p2

            result = module(torch.tensor([[i1_gt, i2_gt, s] for s in range(19)]))
            torch.testing.assert_close(result, expected_result)


class _Counted(torch.nn.Module):
    """``module``, counting how often it runs."""

    def __init__(self, module):
        super().__init__()
        self.module = module
        self.runs = 0

    def forward(self, x):
        self.runs += 1
        return self.module(x)


def _digit(image, value):
    """The probability-valued leaf ``digit(image, value)``."""
    return Atom(("_", ("digit", (image,), value), ("probability",)))


def test_a_lump_runs_a_network_once_for_all_its_leaves():
    """Six leaves of one network predicate, over two images, are one run of it.

    The rows of each image's distribution sum to one, so their sum over both
    images is two.
    """
    classifier = _Counted(IndexClassifier(num_classes=3))
    compiler = Compiler(
        atom_builders={
            ("digit", 2, "probability"): partial(
                NetworkPredicate, module=classifier, domain=Domain.of(range(3))
            )
        }
    )
    leaves = [_digit(image, (str(v),)) for image in ("i1", "i2") for v in range(3)]
    root = leaves[0]
    for leaf in leaves[1:]:
        root = BinaryOp("plus", root, leaf)

    module = reshape(compiler.compile(root), input=SymTensor([("i1",), ("i2",)]))
    result = module(torch.tensor([[0.0, 2.0]]))

    assert classifier.runs == 1
    torch.testing.assert_close(result, torch.tensor([[2.0]]))


def test_a_lump_under_an_aggregation_runs_its_network_once():
    """``sum(N): digit(i1, N) times digit(i2, N)`` runs the classifier once per call.

    Both images' leaves feed one lump, which the aggregation evaluates over every
    ``N`` at once. With images 0 and 2 of three classes, the two agree on no
    class they both favour: 0.9 * 0.05 + 0.05 * 0.05 + 0.05 * 0.9.
    """
    classifier = _Counted(IndexClassifier(num_classes=3))
    classes = Domain.of_tensor(torch.arange(3))
    compiler = Compiler(
        {("N",): classes},
        atom_builders={
            ("digit", 2, "probability"): partial(
                NetworkPredicate, module=classifier, domain=classes
            )
        },
    )
    body = BinaryOp("times", _digit("i1", ("N",)), _digit("i2", ("N",)))

    module = reshape(
        compiler.compile(Aggregation("sum", (("N",),), (), body)),
        input=SymTensor([("i1",), ("i2",)]),
    )
    result = module(torch.tensor([[0.0, 2.0]]))

    assert classifier.runs == 1
    expected = 0.9 * 0.05 + 0.05 * 0.05 + 0.05 * 0.9
    torch.testing.assert_close(result, torch.tensor([[expected]]))


def test_leaves_reach_their_atom_builder_in_one_call_across_lumps():
    """Every leaf of a predicate in a level is built by one builder call.

    ``digit(i1, 0)`` goes to log space and back, so its lump and the lump
    multiplying it by ``digit(i2, 0)`` are two lumps of the probability circuit,
    one reading the other. Their leaves still reach the builder together, while
    the two lumps compile into separate cores: one core cannot read its own
    output. With images 0 and 2 the product is 0.9 * 0.05. The module the
    type check built to read the sorts is that one call's.
    """
    calls = []
    network = partial(
        NetworkPredicate,
        module=IndexClassifier(num_classes=3),
        domain=Domain.of(range(3)),
    )

    def recording(atoms):
        calls.append(sorted(map(str, atoms)))
        return network(atoms)

    compiler = Compiler(atom_builders={("digit", 2, "probability"): recording})
    there_and_back = Transformation(
        "probability", Transformation("logprobability", _digit("i1", ("0",)))
    )
    formula = BinaryOp("times", there_and_back, _digit("i2", ("0",)))

    module = reshape(compiler.compile(formula), input=SymTensor([("i1",), ("i2",)]))

    leaves = [_digit(image, ("0",)).atom for image in ("i1", "i2")]
    assert calls == [sorted(map(str, leaves))]
    torch.testing.assert_close(
        module(torch.tensor([[0.0, 2.0]])), torch.tensor([[0.9 * 0.05]])
    )


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("p(a)_probability times p(b)_probability", 0.25),
        ("sum(X): p(X)_probability", 1.0),
    ],
)
def test_a_predicate_is_built_once_per_compile(text, value):
    """The module built to read a predicate's sorts is the one the formula runs (glab #168)."""
    built = []

    class Half(Predicate):
        def __init__(self, atoms):
            built.append(list(atoms))
            super().__init__(atoms, (Domain.of(["a", "b"]),))

        def forward_predicate(self, x):
            return torch.full(x.shape, 0.5)

    compiler = Compiler(atom_builders={("p", 1, "probability"): Half})

    module = compiler.compile(parse_formula(text))

    assert len(built) == 1
    torch.testing.assert_close(module(), torch.tensor([[value]]))


def test_an_operand_read_twice_runs_once():
    """A value two operators read is one module in the graph, run once.

    ``sum(N): digit(i1, N)`` totals a distribution, so it is one, and so is its
    square.
    """
    classifier = _Counted(IndexClassifier(num_classes=3))
    classes = Domain.of_tensor(torch.arange(3))
    compiler = Compiler(
        {("N",): classes},
        atom_builders={
            ("digit", 2, "probability"): partial(
                NetworkPredicate, module=classifier, domain=classes
            )
        },
    )
    total = Aggregation("sum", (("N",),), (), _digit("i1", ("N",)))

    module = compiler.compile(BinaryOp("times", total, total))
    result = module(torch.tensor([[1.0]]))

    assert classifier.runs == 1
    torch.testing.assert_close(result, torch.tensor([[1.0]]))


def test_an_atom_builder_passed_to_the_compiler_replaces_the_default():
    """The caller's builder for a predicate is used, not the default one."""

    class AlwaysTrue(EqualityPredicate):
        def forward_predicate(self, lhs, rhs):
            return torch.ones_like(lhs, dtype=torch.get_default_dtype())

    compiler = Compiler(
        {("Burglary",): Domain.of([("false",), ("true",)])},
        atom_builders={
            ("=", 2, "boolean"): partial(
                AlwaysTrue, domain_of=lambda _: Domain.of([("false",), ("true",)])
            )
        },
    )

    module = parse_formula_to_module(
        "sum(Burglary): (=(Burglary,true)_boolean)_real", compiler
    )

    torch.testing.assert_close(module(), torch.tensor([[2.0]]))


class _Over(WrappedModule):
    """A module whose atoms' arguments range over the values."""

    def domains_of(self, arguments):
        return (VALUES,) * len(arguments)


def test_a_builder_whose_module_holds_no_atom_it_is_given_is_refused():
    """Its module would be dropped, and the atom made an input in its place."""

    def build(atoms):
        name = with_structure(("oops",), "probability")
        return _Over(lambda: torch.full((1, 1), 0.5), (), SymTensor([name]))

    compiler = Compiler(atom_builders={("p", 1, "probability"): build})

    with pytest.raises(ValueError, match=r"holding no p\(x\) _ probability"):
        compiler.compile(parse_formula("p(x)_probability times q_probability"))


def test_one_predicate_serves_several_predicates_and_algebras():
    """A predicate names its columns by the atoms it is given, not by a key of its own."""

    class Half(Predicate):
        def __init__(self, atoms):
            super().__init__(atoms, (VALUES,))

        def forward_predicate(self, x):
            return x / 2

    compiler = Compiler(
        atom_builders={("p", 1, "probability"): Half, ("q", 1, "real"): Half}
    )

    module = compiler.compile(
        parse_formula("p(X)_probability"), parse_formula("q(X)_real")
    )

    torch.testing.assert_close(
        module(torch.tensor([[1.0]])), torch.tensor([[0.5, 0.5]])
    )


def test_a_builder_may_return_columns_it_was_not_asked_for():
    def build(atoms):
        names = list(atoms)
        extra = with_structure(("p", ("unused",)), "probability")
        return _Over(
            lambda: torch.tensor([[0.5] * len(names) + [0.9]]),
            (),
            SymTensor([*names, extra]),
        )

    module = Compiler(atom_builders={("p", 1, "probability"): build}).compile(
        parse_formula("p(x)_probability times p(y)_probability")
    )

    torch.testing.assert_close(module(), torch.tensor([[0.25]]))


def test_a_chain_of_casts_thousands_deep_compiles():
    node = Atom(with_structure(("a",), "probability"))
    for i in range(2_000):
        node = Transformation("logprobability" if i % 2 == 0 else "probability", node)

    module = Compiler().compile(node)

    torch.testing.assert_close(module(torch.tensor([[0.3]])), torch.tensor([[0.3]]))


def test_create_unary_node_negation_boolean():
    burglary = ("Burglary",)
    burglary_atom = ("=", burglary, TRUE)

    factory = CircuitFactory()

    # Create leaf node and negate it
    burglary_node = factory.create_atom(("_", burglary_atom, ("boolean",)))
    negated_burglary = factory.create_unary_node("not", burglary_node)

    # Verify node and structure
    assert isinstance(negated_burglary, CircuitNode)
    assert negated_burglary.circuit.structure.name == "boolean"

    # Aggregate and convert to module
    summed = Aggregation(
        "sum", (burglary,), (), Transformation("real", negated_burglary)
    )
    module = Compiler().compile(summed)
    assert module is not None
    result = module()

    # NOT(True) + NOT(False) = False + True = 1
    torch.testing.assert_close(result, torch.tensor([[1.0]], dtype=result.dtype))


def test_create_unary_node_negation_probability():
    burglary = ("Burglary",)
    burglary_prob = ("p", burglary, ("_", ("0.7",), ("probability",)))

    factory = CircuitFactory()

    # Create probability leaf and negate it
    prob_node = factory.create_atom(("_", burglary_prob, ("probability",)))
    negated_prob = factory.create_unary_node("negate", prob_node)

    # Verify structure
    assert isinstance(negated_prob, CircuitNode)
    assert negated_prob.circuit.structure.name == "probability"

    # Sum over all values: (1-0.3) + (1-0.7) = 0.7 + 0.3 = 1.0
    summed = Aggregation("sum", (burglary,), (), negated_prob)
    module = Compiler().compile(summed)
    assert module is not None
    result = module()

    torch.testing.assert_close(result, torch.tensor([[1.0]], dtype=result.dtype))


def test_create_unary_node_with_binary_operations():
    burglary = ("Burglary",)
    earthquake = ("Earthquake",)

    burglary_atom = ("=", burglary, TRUE)
    earthquake_atom = ("=", earthquake, TRUE)

    # Create: Burglary AND NOT(Earthquake)
    conjunction = BinaryOp(
        "and",
        Atom(("_", burglary_atom, ("boolean",))),
        UnaryOp("not", Atom(("_", earthquake_atom, ("boolean",)))),
    )

    # Sum over all combinations
    summed = Aggregation(
        "sum", (burglary, earthquake), (), Transformation("real", conjunction)
    )
    module = Compiler().compile(summed)
    assert module is not None
    result = module()

    # Count models where Burglary=True AND NOT(Earthquake)
    # B=0, E=0: False AND True = False
    # B=0, E=1: False AND False = False
    # B=1, E=0: True AND True = True ✓
    # B=1, E=1: True AND False = False
    # Result: 1 model
    torch.testing.assert_close(result, torch.tensor([[1.0]], dtype=result.dtype))


def test_create_unary_node_double_negation():
    burglary_atom = ("=", BURGLARY, TRUE)

    # Create NOT(NOT(Burglary))
    negated_twice = UnaryOp(
        "not", UnaryOp("not", Atom(("_", burglary_atom, ("boolean",))))
    )

    # Sum over all values - should be same as original
    summed = Aggregation("sum", (BURGLARY,), (), Transformation("real", negated_twice))
    module = Compiler().compile(summed)
    assert module is not None
    result = module()

    # NOT(NOT(True)) + NOT(NOT(False)) = True + False = 1
    torch.testing.assert_close(result, torch.tensor([[1.0]], dtype=result.dtype))


def test_custom_algebraic_structure():
    """Test that the lowering pipeline works with a custom AlgebraicStructure."""
    # Define a custom structure (same as probability but with a different name)
    custom_structure = Algebra(
        name="custom_prob",
        product="times",
        product_fn=lambda a, b: a * b,
        sum="plus",
        sum_fn=lambda a, b: a + b,
        negation="negate",
        negation_fn=lambda x: 1.0 - x,
    )

    atom1 = ("_", ("nn", ("0",)), ("custom_prob",))
    atom2 = ("_", ("nn", ("1",)), ("custom_prob",))

    compiler = Compiler(structures={"custom_prob": custom_structure})
    module = compiler.compile(BinaryOp("times", Atom(atom1), Atom(atom2)))

    assert module is not None

    input_data = torch.rand(5, 2)
    output = module(input_data)
    torch.testing.assert_close(
        output, (input_data[:, 0] * input_data[:, 1]).unsqueeze(1)
    )


def test_an_algebra_compiles_under_a_label_of_the_compiler_s_own():
    """``fuzzy`` labels product, whose own name is ``product`` (glab #175)."""
    module = Compiler(structures={"fuzzy": PRODUCT}).compile(
        parse_formula("a_fuzzy and b_fuzzy")
    )

    assert list(get_all_symbols(module.get_input_shape())) == [
        ("_", ("a",), ("fuzzy",)),
        ("_", ("b",), ("fuzzy",)),
    ]
    assert sole_structure(module.get_output_shape()) == "fuzzy"
    torch.testing.assert_close(
        module(torch.tensor([[0.5, 0.4]])), torch.tensor([[0.2]])
    )


@pytest.mark.parametrize(
    "text",
    [
        "(a_boolean and b_boolean)_L",
        "sum(X): (=(X,true)_boolean)_L",
        "sum(X): ((=(X,true)_boolean)_L times q_L)",
    ],
)
def test_a_formula_in_a_labelled_algebra_computes_what_it_does_under_its_name(text):
    """Casts into the label and aggregations in it, ``mine`` labelling probability."""
    named = Compiler().compile(parse_formula(text.replace("_L", "_probability")))
    labelled = Compiler(structures={"mine": PROBABILITY}).compile(
        parse_formula(text.replace("_L", "_mine"))
    )
    inputs = [torch.rand(3, len(list(shape))) for shape in named.get_input_shape()]

    assert sole_structure(labelled.get_output_shape()) == "mine"
    torch.testing.assert_close(labelled(*inputs), named(*inputs))


def test_aggregation_defaults_to_boolean_domain():
    summed = Aggregation(
        "sum", (BURGLARY,), (), Transformation("real", Atom(BURGLARY_BOOL))
    )
    module = Compiler().compile(summed)
    assert module is not None
    result = module()

    # Should enumerate both False/True assignments even without explicit domain mapping
    torch.testing.assert_close(result, torch.tensor([[1.0]], dtype=result.dtype))


def test_subroot_materialization_only_uses_reachable_leaves():
    """Materializing a sub-root ignores unrelated leaves of the shared circuit.

    Circuits are shared per structure, so a second formula's atom coexists in
    the graph; it must contribute neither a feeder nor an external input to a
    module that cannot use it.
    """
    factory = CircuitFactory()
    a = factory.create_atom(("_", ("=", ("A",), TRUE), ("boolean",)))
    factory.create_atom(
        ("_", ("=", ("B",), TRUE), ("boolean",))
    )  # unrelated, co-resident

    summed = Aggregation("sum", (("A",),), (), Transformation("real", a))
    module = Compiler().compile(summed)

    assert set(get_all_symbols(module.get_input_shape())) == set()
    result = module()
    torch.testing.assert_close(result, torch.tensor([[1.0]], dtype=result.dtype))


def test_cast_defers_to_a_symbolic_transform_leaf():
    """``create_transformation`` defers: a ``transform`` circuit leaf, no spine.

    The cast is a ``transform`` leaf in the target circuit whose single boundary
    child is the *symbolic* :class:`Transformation` of its source; the cast
    module is built only at a closing point (lowering).
    """
    factory = CircuitFactory()
    leaf_x = ("_", ("=", ("X",), TRUE), ("boolean",))
    source = factory.create_atom(leaf_x)
    cast_x = factory.create_transformation("probability", source)

    assert isinstance(cast_x, CircuitNode)
    assert cast_x.circuit.structure.name == "probability"
    # The boundary child is the source, cast — and its own boundary is the leaf.
    assert cast_x.children == (Transformation("probability", source),)
    (feeder,) = cast_x.children
    assert feeder.child.children == (Atom(leaf_x),)


def test_casts_of_lumps_of_two_circuits_are_two_leaves():
    """Lumps of two circuits of one algebra may share a node id; their casts don't.

    No name tells two circuits apart, so the factory numbers those it casts from.
    """
    a, b = (CircuitFactory().create_atom((name,), "boolean") for name in "ab")
    assert a.node == b.node
    factory = CircuitFactory()
    product = factory.create_binary_node(
        "times",
        factory.create_transformation("probability", a),
        factory.create_transformation("probability", b),
    )

    module = reshape(
        Compiler().compile(product),
        input=SymTensor([with_structure((name,), "boolean") for name in "ab"]),
    )

    torch.testing.assert_close(
        module(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])),
        torch.tensor([[0.0], [0.0], [1.0]]),
    )


def test_a_predicate_under_two_casts_is_built_once():
    """A predicate whose leaves sit in two lumps is one module for both.

    Each cast re-leafs its own boolean sub-circuit, so ``=(X, true)`` and
    ``=(X, false)`` are leaves of two lumps; both lumps are in the sum's body, so
    the ``=`` predicate is built once for the two of them. No value of ``X`` is
    both.
    """
    factory = CircuitFactory()
    leaf_true = ("_", ("=", ("X",), TRUE), ("boolean",))
    leaf_false = ("_", ("=", ("X",), FALSE), ("boolean",))
    cast_true = factory.create_transformation(
        "probability", factory.create_atom(leaf_true)
    )
    cast_false = factory.create_transformation(
        "probability", factory.create_atom(leaf_false)
    )
    product = factory.create_binary_node("times", cast_true, cast_false)

    summed = Aggregation("sum", (("X",),), (), product)
    module = Compiler().compile(summed)

    result = module()
    torch.testing.assert_close(result, torch.tensor([[0.0]], dtype=result.dtype))

    eq_instances = [
        m for m in module.modules() if type(m).__name__ == "EqualityPredicate"
    ]
    assert len(eq_instances) == 1


def test_unreachable_boundary_spine_not_dragged_in():
    """Lowering one cast's subtree excludes the other cast's spine and feeders.

    Both casts re-leaf into the shared probability circuit, but only the
    leaves reachable from the compiled root contribute modules or inputs.
    """
    factory = CircuitFactory()
    leaf_x = ("_", ("=", ("X",), TRUE), ("boolean",))
    leaf_y = ("_", ("=", ("Y",), TRUE), ("boolean",))
    cast_x = factory.create_transformation("probability", factory.create_atom(leaf_x))
    cast_y = factory.create_transformation("probability", factory.create_atom(leaf_y))
    negated_x = factory.create_unary_node("negate", cast_x)
    factory.create_unary_node("negate", cast_y)  # co-resident, unreachable

    summed = Aggregation("sum", (("X",),), (), negated_x)
    module = Compiler().compile(summed)

    assert set(get_all_symbols(module.get_input_shape())) == set()
    result = module()  # (1 - [true=true]) + (1 - [false=true]) = 0 + 1
    torch.testing.assert_close(result, torch.tensor([[1.0]], dtype=result.dtype))


def test_shared_circuit_node_handle_keeps_circuit_linear():
    """Reusing one boolean ``CircuitNode`` handle keeps the circuit linear.

    The circuit dedups leaves but not operator nodes, so what bounds size is
    *handle reuse*, not a fold-level memo: conjoining the same node object
    repeatedly references the existing node id each time, so a depth-``d``
    doubling chain yields ``d`` AND nodes with no per-path re-expansion. This is
    how the DeepProbLog engine — which reuses one sub-proof ``CircuitNode`` across
    a conjunction — stays linear on heavily-shared (SDD-shaped) proofs.
    """
    factory = CircuitFactory()
    node = factory.create_atom(("_", ("x",), ("boolean",)))
    depth = 40
    for _ in range(depth):
        node = factory.create_binary_node("and", node, node)  # same handle twice

    assert isinstance(node, CircuitNode)
    circuit = node.circuit
    and_nodes = sum(
        1
        for nid in circuit._iter_topological([node.node])
        if circuit._get_node(nid).node_type == "and"
    )
    assert and_nodes == depth


# --- Connectives over non-circuit children (LTN) ---------------------------


def _ltn_compiler(**aggregation_builders):
    """The LTN grounding setup: a fuzzy algebra with two p-mean quantifiers.

    Mirrors ``examples/ltn.md``, plus a ``below`` predicate reading a scalar
    radius beside ``eq``'s points, a ``weighted`` mean aggregator, and the
    ``aggregation_builders`` given. The structure is a plain
    ``AlgebraicStructure`` — its product t-norm does not distribute over its
    probabilistic sum, so it is deliberately not a ``Semiring``.
    """

    def generalized_mean(x, p):
        return torch.mean(x**p, dim=1) ** (1 / p)

    fuzzy = AlgebraicStructure(
        name="fuzzy",
        operator_fns={
            "and": lambda a, b: a * b,
            "or": lambda a, b: a + b - a * b,
            "implies": lambda a, b: 1 - a + a * b,
            "not": lambda x: 1.0 - x,
        },
        aggregation_fns={
            "forall": lambda x: 1 - generalized_mean(1 - x, 4),
            "exists": lambda x: generalized_mean(x, 6),
            "weighted": _weighted_mean,
        },
    )

    class EqualityPredicate(Predicate):
        def __init__(self, atoms):
            super().__init__(atoms, (VALUES, VALUES))

        def forward_predicate(self, x, y):
            return torch.exp(-torch.norm(x - y, dim=1))

    class BelowPredicate(EqualityPredicate):
        def forward_predicate(self, point, radius):
            return torch.sigmoid(radius - torch.norm(point, dim=1))

    torch.manual_seed(0)
    return fuzzy, Compiler(
        structures={"fuzzy": fuzzy},
        aggregation_builders=aggregation_builders,
        variables={
            ("X",): Domain.of_tensor(torch.randn(10, 2)),
            ("Y",): Domain.of_tensor(torch.randn(5, 2) * 2),
        },
        atom_builders={
            ("eq", 2, "fuzzy"): EqualityPredicate,
            ("below", 2, "fuzzy"): BelowPredicate,
        },
    )


def _eq(*variables):
    """The fuzzy ``eq`` atom over the given variables."""
    return Atom(with_structure(("eq", *variables), "fuzzy"))


def test_binary_connective_over_two_quantifiers():
    """``And(Forall x . φ, Forall y . φ)`` lowers over the symbol union.

    Neither operand is a circuit node — a quantifier binds nothing a circuit can
    express — so the ``and`` survives the construction fold and is applied to the
    two already-reduced outputs. The operands consume different free variables,
    so the module takes both, one tensor each.
    """
    _, compiler = _ltn_compiler()
    x, y = ("X",), ("Y",)

    module = compiler.compile(
        BinaryOp(
            "and",
            Aggregation("forall", (x,), (), _eq(x, y)),
            Aggregation("forall", (y,), (), _eq(x, y)),
        )
    )

    assert module.get_input_shape() == (SymTensor([y]), SymTensor([x]))
    point = torch.full((1, 1, 2), 0.25)
    assert torch.isfinite(module(point, point)).all()


@pytest.mark.parametrize("connective", ["and", "or", "implies"])
def test_connective_over_quantifiers_matches_the_algebra(connective):
    """The lowered connective equals its operator function on the two scalars."""
    fuzzy, compiler = _ltn_compiler()
    x, y = ("X",), ("Y",)
    universal = Aggregation("forall", (x, y), (), _eq(x, y))
    existential = Aggregation("exists", (x, y), (), _eq(x, y))

    combined = compiler.compile(BinaryOp(connective, universal, existential))
    expected = fuzzy.get_operator_fn(connective)(
        compiler.compile(universal)(), compiler.compile(existential)()
    )

    torch.testing.assert_close(combined(), expected)


def test_connective_over_quantifiers_reading_inputs_of_different_shapes():
    """Operands reading a point and a scalar take one tensor each.

    ``Forall x . eq(x, y)`` reads the point ``y`` and ``Exists x . below(x, r)``
    the radius ``r``, which no single tensor can hold together.
    """
    fuzzy, compiler = _ltn_compiler()
    x, y, r = ("X",), ("Y",), ("R",)
    universal = Aggregation("forall", (x,), (), _eq(x, y))
    existential = Aggregation(
        "exists", (x,), (), Atom(with_structure(("below", x, r), "fuzzy"))
    )

    module = compiler.compile(BinaryOp("and", universal, existential))

    assert module.get_input_shape() == (SymTensor([y]), SymTensor([r]))
    point, radius = torch.full((1, 1, 2), 0.25), torch.full((1, 1), 1.5)
    expected = fuzzy.get_operator_fn("and")(
        compiler.compile(universal)(point), compiler.compile(existential)(radius)
    )
    torch.testing.assert_close(module(point, radius), expected)


def test_unary_connective_over_a_quantifier_matches_the_algebra():
    """``Not(Forall …)`` applies the structure's negation to the reduced output."""
    fuzzy, compiler = _ltn_compiler()
    x, y = ("X",), ("Y",)
    universal = Aggregation("forall", (x, y), (), _eq(x, y))

    negated = compiler.compile(UnaryOp("not", universal))
    expected = fuzzy.get_operator_fn("not")(compiler.compile(universal)())

    torch.testing.assert_close(negated(), expected)


def test_connective_the_structure_does_not_define_is_rejected():
    """An operator missing from the algebra names itself and what is available."""
    _, compiler = _ltn_compiler()
    x, y = ("X",), ("Y",)
    universal = Aggregation("forall", (x, y), (), _eq(x, y))

    with pytest.raises(NotImplementedError, match="has no operator 'xor'"):
        compiler.compile(BinaryOp("xor", universal, universal))


# --- Aggregation builders -----------------------------------------------------


def _weighted_mean(truth, weight):
    """The mean of ``truth`` over the assignments, each weighted by ``weight``."""
    return (truth * weight).sum(dim=1) / weight.sum(dim=1)


def test_an_aggregator_receives_the_body_and_then_each_param():
    """It gets the body's values and the params', stacked over the domain."""
    _, compiler = _ltn_compiler()
    x, y, r = ("X",), ("Y",), ("R",)
    below = Atom(with_structure(("below", x, r), "fuzzy"))

    module = compiler.compile(Aggregation("weighted", (x,), (below,), _eq(x, y)))

    assert module.get_input_shape() == (SymTensor([y]), SymTensor([r]))
    point, radius = torch.full((1, 1, 2), 0.25), torch.full((1, 1), 1.5)
    points = compiler.variables[x].as_tensor()
    truth = torch.exp(-torch.norm(points - point[0], dim=1))
    weight = torch.sigmoid(1.5 - torch.norm(points, dim=1))
    expected = (truth * weight).sum() / weight.sum()
    torch.testing.assert_close(module(point, radius), expected.reshape(1, 1))


def test_a_reduction_reads_one_formula_in_several_places():
    """A param equal to the body is one column, which the aggregator receives twice."""
    _, compiler = _ltn_compiler()
    x, y = ("X",), ("Y",)

    module = compiler.compile(Aggregation("weighted", (x,), (_eq(x, y),), _eq(x, y)))

    point = torch.full((1, 1, 2), 0.25)
    truth = torch.exp(-torch.norm(compiler.variables[x].as_tensor() - point[0], dim=1))
    expected = (truth * truth).sum() / truth.sum()
    torch.testing.assert_close(module(point), expected.reshape(1, 1))


def _near_compiler():
    """The LTN compiler with ``near`` and ``within``, and the rows ``near`` evaluates.

    ``near(P, Q)`` is how close two points are, as ``eq``, and appends the number
    of rows of each evaluation to the rows returned. ``within(P, Q, R)`` is
    whether they are closer than the radius ``R``. ``Z`` ranges over three points.
    """
    rows: list[int] = []

    class Near(Predicate):
        def __init__(self, atoms):
            super().__init__(atoms, (VALUES, VALUES))

        def forward_predicate(self, p, q):
            rows.append(p.shape[0])
            return torch.exp(-torch.norm(p - q, dim=1))

    class Within(Predicate):
        def __init__(self, atoms):
            super().__init__(atoms, (VALUES, VALUES, VALUES))

        def forward_predicate(self, p, q, radius):
            return torch.sigmoid(radius - torch.norm(p - q, dim=1))

    _, compiler = _ltn_compiler()
    compiler = compiler.declaring(
        {("Z",): Domain.of_tensor(torch.randn(3, 2))},
        {("near", 2, "fuzzy"): Near, ("within", 3, "fuzzy"): Within},
    )
    return compiler, rows


def _fuzzy(functor, *arguments):
    """The fuzzy atom of ``functor`` over ``arguments``."""
    return Atom(with_structure((functor, *arguments), "fuzzy"))


def test_a_subformula_is_evaluated_once_per_assignment_of_the_binders_it_reads():
    """``near(X, A)`` runs at the 10 points of ``X`` and ``near(Y, B)`` at the 5 of ``Y``.

    Only their conjunction and the guard read both binders, so only those are
    evaluated at the 50 pairs.
    """
    compiler, rows = _near_compiler()
    x, y, a, b, r = (("X",), ("Y",), ("A",), ("B",), ("R",))
    body = BinaryOp("and", _fuzzy("near", x, a), _fuzzy("near", y, b))
    guarded = Aggregation("weighted", (x, y), (_fuzzy("within", x, y, r),), body)

    module = reshape(
        compiler.compile(guarded),
        input=(SymTensor([a]), SymTensor([b]), SymTensor([r])),
    )
    first, second = torch.full((1, 1, 2), 0.25), torch.full((1, 1, 2), -0.5)
    result = module(first, second, torch.full((1, 1), 1.5))

    assert sorted(rows) == [5, 10]
    xs, ys = (compiler.variables[v].as_tensor() for v in (x, y))
    truth = torch.exp(-torch.norm(xs - first[0], dim=1))[:, None] * torch.exp(
        -torch.norm(ys - second[0], dim=1)
    )
    weight = torch.sigmoid(1.5 - torch.norm(xs[:, None] - ys[None], dim=2))
    expected = (truth * weight).sum() / weight.sum()
    torch.testing.assert_close(result, expected.reshape(1, 1))


def test_aggregations_over_the_same_binders_evaluate_a_shared_body_once():
    """Three guards over one body: the body's atoms run as often as for one."""
    compiler, rows = _near_compiler()
    x, y, a, b = (("X",), ("Y",), ("A",), ("B",))
    radii = [(f"R{i}",) for i in range(3)]
    body = BinaryOp("and", _fuzzy("near", x, a), _fuzzy("near", y, b))

    module = reshape(
        compiler.compile(
            *(
                Aggregation("weighted", (x, y), (_fuzzy("within", x, y, r),), body)
                for r in radii
            )
        ),
        input=(SymTensor([a]), SymTensor([b]), *(SymTensor([r]) for r in radii)),
    )
    first, second = torch.full((1, 1, 2), 0.25), torch.full((1, 1, 2), -0.5)
    given = [0.5, 1.5, 2.5]
    result = module(first, second, *(torch.full((1, 1), radius) for radius in given))

    assert sorted(rows) == [5, 10]
    xs, ys = (compiler.variables[v].as_tensor() for v in (x, y))
    truth = torch.exp(-torch.norm(xs - first[0], dim=1))[:, None] * torch.exp(
        -torch.norm(ys - second[0], dim=1)
    )
    distance = torch.norm(xs[:, None] - ys[None], dim=2)
    expected = torch.stack(
        [
            (truth * weight).sum() / weight.sum()
            for weight in (torch.sigmoid(radius - distance) for radius in given)
        ]
    )
    torch.testing.assert_close(result, expected.reshape(1, 3))


def test_an_aggregation_inside_another_is_evaluated_at_the_binders_it_reads():
    """``exists Z: near(X, Z)`` reads ``X`` alone: 10 points times the 3 of ``Z``."""
    compiler, rows = _near_compiler()
    x, y, z, b = (("X",), ("Y",), ("Z",), ("B",))
    inner = Aggregation("exists", (z,), (), _fuzzy("near", x, z))
    outer = Aggregation(
        "forall", (x, y), (), BinaryOp("and", inner, _fuzzy("near", y, b))
    )

    module = compiler.compile(outer)
    point = torch.full((1, 1, 2), 0.25)
    result = module(point)

    assert sorted(rows) == [5, 30]
    xs, ys, zs = (compiler.variables[v].as_tensor() for v in (x, y, z))
    near = torch.exp(-torch.norm(xs[:, None] - zs[None], dim=2))
    exists = torch.mean(near**6, dim=1) ** (1 / 6)
    truth = exists[:, None] * torch.exp(-torch.norm(ys - point[0], dim=1))
    expected = 1 - torch.mean((1 - truth.reshape(-1)) ** 4) ** (1 / 4)
    torch.testing.assert_close(result, expected.reshape(1, 1))


def test_an_operand_reading_none_of_two_binders_is_evaluated_once():
    """``near(A, B)`` is the same at every pair, so it runs for the batch row alone."""
    compiler, rows = _near_compiler()
    x, y, a, b = (("X",), ("Y",), ("A",), ("B",))
    body = BinaryOp("and", _fuzzy("near", a, b), _fuzzy("near", x, y))

    module = reshape(
        compiler.compile(Aggregation("exists", (x, y), (), body)),
        input=(SymTensor([a]), SymTensor([b])),
    )
    first, second = torch.full((1, 1, 2), 0.25), torch.full((1, 1, 2), -0.5)
    result = module(first, second)

    assert sorted(rows) == [1, 50]
    xs, ys = (compiler.variables[v].as_tensor() for v in (x, y))
    truth = torch.exp(-torch.norm(first[0] - second[0])) * torch.exp(
        -torch.norm(xs[:, None] - ys[None], dim=2)
    )
    expected = torch.mean(truth.reshape(-1) ** 6) ** (1 / 6)
    torch.testing.assert_close(result, expected.reshape(1, 1))


class _Classifier(torch.nn.Module):
    """A classifier of three features into ten digits, keeping the rows of each call."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.linear = torch.nn.Linear(3, 10)
        self.rows: list[int] = []

    def forward(self, x):
        self.rows.append(x.shape[0])
        return torch.softmax(self.linear(x), dim=-1)


def _digit_compiler(structure, **variables):
    """The LTN compiler with ``digit``, a network over the ten digits, in ``structure``.

    Each of ``variables`` ranges over the digits given for it.
    """
    classifier = _Classifier()
    _, compiler = _ltn_compiler()
    compiler = compiler.declaring(
        {(name,): Domain.of(values) for name, values in variables.items()},
        {
            ("digit", 2, structure): partial(
                NetworkPredicate, module=classifier, domain=Domain.of(range(10))
            )
        },
    )
    return compiler, classifier


def _digit_of(image, value, structure):
    """The atom ``digit(image, value)`` in ``structure``."""
    return Atom(with_structure(("digit", image, value), structure))


def test_a_network_runs_once_per_image_under_an_enumeration():
    """``digit(x, D1)`` is ``digit(x, 0)`` to ``digit(x, 9)``, which one row of the network gives.

    The two images of each of the 4 pairs are the 8 rows of one call, where
    evaluating at every value of a digit variable took 10 rows per image.
    """
    compiler, classifier = _digit_compiler("fuzzy", D1=range(10), D2=range(10))
    x, y, d1, d2 = (("x",), ("y",), ("D1",), ("D2",))
    body = BinaryOp("and", _digit_of(x, d1, "fuzzy"), _digit_of(y, d2, "fuzzy"))

    module = reshape(
        compiler.compile(Aggregation("exists", (d1, d2), (), body)),
        input=(SymTensor([x]), SymTensor([y])),
    )
    first, second = torch.randn(4, 1, 3), torch.randn(4, 1, 3)
    classifier.rows.clear()
    result = module(first, second)

    assert classifier.rows == [8]
    px, py = (
        torch.softmax(classifier.linear(v[:, 0]), dim=-1) for v in (first, second)
    )
    truth = (px[:, :, None] * py[:, None, :]).reshape(4, 100)
    torch.testing.assert_close(
        result, torch.mean(truth**6, dim=1, keepdim=True) ** (1 / 6)
    )


def test_a_network_under_nested_aggregations_runs_once_per_image():
    """``sum(C): sum(D): w(C) times digit(x, D)`` weighs one distribution by each ``w(C)``: 0.6.

    The inner aggregation reads ``C``, so it is evaluated at each value of
    ``C``. The network reads ``x`` and no variable, so its rows are computed
    before either aggregation, and the inner one reads them at every value.
    """

    class Weight(Predicate):
        def __init__(self, atoms):
            super().__init__(atoms, (Domain.of(["a", "b", "c"]),))

        def forward_predicate(self, c):
            return 0.1 * (c + 1)

    compiler, classifier = _digit_compiler("probability", D=range(10), C="abc")
    compiler = compiler.declaring({}, {("w", 1, "probability"): Weight})
    x, c, d = (("x",), ("C",), ("D",))
    inner = Aggregation(
        "sum",
        (d,),
        (),
        BinaryOp(
            "times",
            Atom(with_structure(("w", c), "probability")),
            _digit_of(x, d, "probability"),
        ),
    )

    module = compiler.compile(Aggregation("sum", (c,), (), inner))
    classifier.rows.clear()
    result = module(torch.randn(4, 1, 3))

    assert classifier.rows == [4]
    torch.testing.assert_close(result, torch.full((4, 1), 0.6))


def test_aggregations_reading_one_network_run_it_once():
    """``(sum(D): digit(x, D)) times (sum(E): digit(x, E))`` is one distribution's total, squared."""
    compiler, classifier = _digit_compiler("probability", D=range(10), E=range(10))
    x = ("x",)
    totals = [
        Aggregation("sum", (v,), (), _digit_of(x, v, "probability"))
        for v in (("D",), ("E",))
    ]

    module = compiler.compile(BinaryOp("times", *totals))
    classifier.rows.clear()
    result = module(torch.randn(4, 1, 3))

    assert classifier.rows == [4]
    torch.testing.assert_close(result, torch.ones(4, 1))


def test_an_aggregation_over_an_empty_named_domain_is_its_aggregator_s_over_nothing():
    """A sum over no value is 0."""

    class Weight(Predicate):
        def __init__(self, atoms):
            super().__init__(atoms, (Domain.of([]),))

        def forward_predicate(self, d):
            return torch.ones(d.shape[0])

    compiler = Compiler(atom_builders={("t", 1, "real"): Weight})

    module = compiler.compile(parse_formula("sum(D): t(D)_real"))

    torch.testing.assert_close(module(), torch.zeros(1, 1))


def test_atoms_holding_one_binder_read_their_ground_atoms_at_its_values():
    """``sum(D): digit(x, D) times digit(y, D)`` is the two distributions' inner product."""
    compiler, classifier = _digit_compiler("probability", D=range(10))
    x, y, d = (("x",), ("y",), ("D",))
    body = BinaryOp(
        "times", _digit_of(x, d, "probability"), _digit_of(y, d, "probability")
    )

    module = reshape(
        compiler.compile(Aggregation("sum", (d,), (), body)),
        input=(SymTensor([x]), SymTensor([y])),
    )
    first, second = torch.randn(4, 1, 3), torch.randn(4, 1, 3)
    classifier.rows.clear()
    result = module(first, second)

    assert classifier.rows == [8]
    px, py = (
        torch.softmax(classifier.linear(v[:, 0]), dim=-1) for v in (first, second)
    )
    torch.testing.assert_close(result, (px * py).sum(dim=1, keepdim=True))


def test_an_atom_is_ground_at_the_values_its_binder_ranges_over():
    """``D`` ranges over two of the ten digits, so two ground atoms are read."""
    compiler, classifier = _digit_compiler("probability", D=[2, 5])
    x, d = (("x",), ("D",))

    module = compiler.compile(
        Aggregation("sum", (d,), (), _digit_of(x, d, "probability"))
    )
    image = torch.randn(4, 1, 3)
    classifier.rows.clear()
    result = module(image)

    assert classifier.rows == [4]
    p = torch.softmax(classifier.linear(image[:, 0]), dim=-1)
    torch.testing.assert_close(result, p[:, [2, 5]].sum(dim=1, keepdim=True))


def test_an_atom_is_ground_at_each_value_of_a_binder_it_reads_as_a_value():
    """``digit(X, D)`` holds ``D`` at a named sort and reads the points ``X`` as values.

    Its ground atoms ``digit(X, 2)`` and ``digit(X, 5)`` run the network once
    at the 10 points of ``X``, not at each of the 20 pairs.
    """
    classifier = _Classifier()
    torch.manual_seed(1)
    points = torch.randn(10, 3)
    compiler = Compiler(
        {("X",): Domain.of_tensor(points), ("D",): Domain.of([2, 5])},
        atom_builders={
            ("digit", 2, "probability"): partial(
                NetworkPredicate, module=classifier, domain=Domain.of(range(10))
            )
        },
    )
    x, d = (("X",), ("D",))

    module = compiler.compile(
        Aggregation("sum", (x, d), (), _digit_of(x, d, "probability"))
    )
    classifier.rows.clear()
    result = module()

    assert classifier.rows == [10]
    p = torch.softmax(classifier.linear(points), dim=-1)
    torch.testing.assert_close(result, p[:, [2, 5]].sum().reshape(1, 1))


def test_a_written_atom_among_another_s_ground_atoms_is_read_from_them():
    """``digit(x, 3)`` is one of ``digit(x, D)``'s ground atoms: the network runs once."""
    compiler, classifier = _digit_compiler("probability", D=range(10))
    x, d = (("x",), ("D",))
    body = BinaryOp(
        "times", _digit_of(x, d, "probability"), _digit_of(x, ("3",), "probability")
    )

    module = compiler.compile(Aggregation("sum", (d,), (), body))
    image = torch.randn(4, 1, 3)
    classifier.rows.clear()
    result = module(image)

    assert classifier.rows == [4]
    p = torch.softmax(classifier.linear(image[:, 0]), dim=-1)
    torch.testing.assert_close(result, p[:, 3:4] * p.sum(dim=1, keepdim=True))


def _enumerated_digit(domain, variable):
    """``sum(D): digit(x, D)`` with ``digit`` over ``domain`` and ``D`` over ``variable``.

    Returns the compiled module and the classifier, whose rows are cleared.
    """
    classifier = _Classifier()
    builder = partial(NetworkPredicate, module=classifier, domain=domain)
    x, d = (("x",), ("D",))
    compiler = Compiler(
        {d: variable}, atom_builders={("digit", 2, "probability"): builder}
    )
    module = compiler.compile(
        Aggregation("sum", (d,), (), _digit_of(x, d, "probability"))
    )
    classifier.rows.clear()
    return module, classifier


def test_an_atom_is_ground_over_a_tensor_domain_of_numbers():
    """A number written at an argument over a tensor domain is the value it holds."""
    module, classifier = _enumerated_digit(
        Domain.of_tensor(torch.arange(10)), Domain.of_tensor(torch.tensor([2, 5]))
    )
    image = torch.randn(4, 1, 3)

    result = module(image)

    assert classifier.rows == [4]
    p = torch.softmax(classifier.linear(image[:, 0]), dim=-1)
    torch.testing.assert_close(result, p[:, [2, 5]].sum(dim=1, keepdim=True))


def test_a_predicate_reading_its_binders_is_given_them_not_its_ground_atoms():
    """``rel(A, B)`` and ``rel(B, A)`` read the binders, so each is one atom read at every pair."""
    table = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    built = []

    class Related(Predicate):
        def __init__(self, atoms):
            atoms = list(atoms)
            built.append([str(without_structure(atom)) for atom in atoms])
            super().__init__(atoms, (TRUTH, TRUTH))

        def forward_predicate(self, first, second):
            return table[first.long(), second.long()]

    compiler = Compiler(atom_builders={("rel", 2, "probability"): Related})
    a, b = (("A",), ("B",))
    forth = Atom(with_structure(("rel", a, b), "probability"))
    back = Atom(with_structure(("rel", b, a), "probability"))

    module = compiler.compile(
        Aggregation("sum", (a, b), (), BinaryOp("times", forth, back))
    )

    torch.testing.assert_close(module(), (table * table.T).sum().reshape(1, 1))
    assert built[-1] == [str(without_structure(node.atom)) for node in (forth, back)]


def _recording_forall():
    """The LTN compiler, whose ``forall`` builder records the nodes of each call."""
    calls = []

    def recording(nodes, lowering):
        calls.append([node.binders for node in nodes])
        return reduction(nodes, lowering)

    _, compiler = _ltn_compiler(forall=recording)
    return compiler, calls


def test_a_builder_gets_every_aggregation_of_its_operation_in_one_call():
    """The aggregations of one operation in a level reach their builder together."""
    compiler, calls = _recording_forall()
    x, y, point = ("X",), ("Y",), ("P",)
    first = Aggregation("forall", (x,), (), _eq(x, point))
    second = Aggregation("forall", (y,), (), _eq(y, point))

    compiler.compile(BinaryOp("and", first, second))

    assert calls == [[(x,), (y,)]]


def test_aggregations_binding_what_another_reads_free_reach_their_builder_apart():
    """``Y`` is free in the first and bound by the second: two variables, two calls."""
    compiler, calls = _recording_forall()
    x, y = ("X",), ("Y",)
    first = Aggregation("forall", (x,), (), _eq(x, y))
    second = Aggregation("forall", (y,), (), _eq(x, y))

    compiler.compile(BinaryOp("and", first, second))

    assert calls == [[(x,)], [(y,)]]


def _probabilities(*atoms: str) -> set:
    """The symbols of ``atoms`` in probability."""
    return set(get_all_symbols(SymTensor([f"{atom} _ probability" for atom in atoms])))


def test_nested_sums_compile_to_one_module_that_does_not_recurse():
    """A thousand sums nested in each other, each over a variable of its own."""

    def true(variable):
        test = Atom(with_structure(("=", variable, ("true",)), "boolean"))
        return Transformation("probability", test)

    node = true(("X0",))
    for i in range(1000):
        variable = (f"X{i}",)
        node = Aggregation(
            "sum",
            (variable,),
            (),
            BinaryOp("times", node, true(variable)) if i else node,
        )

    assert Compiler().compile(node)().item() == 1.0


def test_a_subformula_reading_no_binder_of_a_sum_is_computed_outside_it():
    """``q(Y)`` runs once for each of the 20 values of ``Y``, not of ``X`` and ``Y``."""
    rows = {}
    values = Domain.of([f"v{i}" for i in range(20)])

    def counting(name):
        class Counted(Predicate):
            def __init__(self, atoms):
                super().__init__(atoms, (values,))

            def forward_predicate(self, x):
                rows[name] = rows.get(name, 0) + x.numel()
                return torch.full(x.shape, 0.05)

        return Counted

    compiler = Compiler(
        atom_builders={(name, 1, "real"): counting(name) for name in ("p", "q")}
    )
    module = compiler.compile(
        parse_formula("sum(X): sum(Y): (p(X)_real times q(Y)_real)")
    )

    torch.testing.assert_close(module(), torch.tensor([[1.0]]))
    assert rows == {"p": 20, "q": 20}


def test_an_atom_free_in_one_aggregation_is_not_read_at_another_s_binder():
    """``r(X)`` is free in the first sum and bound by the second."""
    free = parse_formula("sum(Y): (s(Y)_probability times r(X)_probability)")
    bound = parse_formula("sum(X): r(X)_probability")

    module = Compiler().compile(free, bound)

    assert set(get_all_symbols(module.get_input_shape())) == _probabilities(
        "s(false)", "s(true)", "r(X)", "r(false)", "r(true)"
    )


def test_an_aggregation_reached_where_its_variable_is_bound_and_free_is_built_for_each():
    """Inside ``sum(X)`` the inner sum reads ``r(X)`` at ``X``'s values; outside, as given."""
    inner = "(sum(Y): (s(Y)_probability times r(X)_probability))"
    module = Compiler().compile(parse_formula(f"{inner} plus (sum(X): {inner})"))
    names = ["s(false)", "s(true)", "r(X)", "r(false)", "r(true)"]
    module = reshape(
        module, input=SymTensor([f"{name} _ probability" for name in names])
    )

    s_false, s_true, r_x, r_false, r_true = 0.1, 0.2, 0.3, 0.4, 0.5
    expected = (s_false + s_true) * r_x + (s_false + s_true) * (r_false + r_true)
    torch.testing.assert_close(
        module(torch.tensor([[s_false, s_true, r_x, r_false, r_true]])),
        torch.tensor([[expected]]),
    )


def _identity(evaluations):
    """A builder whose aggregations are their bodies, all computed by one module.

    The module appends to ``evaluations`` each time it runs.
    """

    def build(nodes, lowering):
        bodies = lowering.lower(*(node.child for node in nodes))

        def forward(*inputs):
            evaluations.append(None)
            return bodies(*inputs)

        module = WrappedModule(
            forward, bodies.get_input_shape(), bodies.get_output_shape()
        )
        return [(module, i) for i in range(len(nodes))]

    return build


def test_aggregations_reported_on_one_module_evaluate_it_once():
    """Two aggregations whose builder computes both in one module run it once.

    The module names its columns for the bodies, which are also the compiled
    module's inputs; the walk names each aggregation's column itself, so the
    two never meet.
    """
    evaluations = []
    compiler = Compiler(aggregation_builders={"sum": _identity(evaluations)})
    a, b = (Atom(with_structure((name,), "probability")) for name in "ab")

    module = compiler.compile(
        BinaryOp("times", Aggregation("sum", (), (), a), Aggregation("sum", (), (), b))
    )
    assert module.get_input_shape() == (SymTensor([a.atom]), SymTensor([b.atom]))
    output = module(torch.tensor([[0.5]]), torch.tensor([[0.4]]))

    torch.testing.assert_close(output, torch.tensor([[0.2]]))
    assert len(evaluations) == 1


def test_aggregations_over_one_formula_in_two_algebras_name_two_columns():
    """An operand outside the aggregation's algebra keeps its label in the name.

    Both aggregations are ``real``, and their params are the atom ``a`` in two
    algebras, so a name holding the params bare would be one column for two
    values.
    """

    def body(nodes, lowering):
        return [(lowering.lower(node.child), 0) for node in nodes]

    compiler = Compiler(aggregation_builders={"sum": body})
    boolean, probability = (
        Aggregation(
            "sum",
            (),
            (Atom(with_structure(("a",), structure)),),
            Atom(with_structure(("v",), "real")),
        )
        for structure in ("boolean", "probability")
    )

    module = Lowering(compiler).lower(boolean, probability)

    columns = list(get_all_symbols(module.get_output_shape()))
    assert columns[0] != columns[1]
    assert sole_structure(module.get_output_shape()) == "real"


def test_an_aggregation_is_named_after_operands_its_builder_never_lowered():
    """Naming builds nothing: the ``exists`` no builder lowered is numbered first."""

    def one(nodes, lowering):
        module = WrappedModule(
            lambda x: torch.ones(x.shape[0], 1),
            SymTensor([]),
            SymTensor([with_structure(("one",), "boolean")]),
        )
        return [(module, 0) for _ in nodes]

    inner = Aggregation("exists", (BURGLARY,), (), Atom(BURGLARY_BOOL))
    compiler = Compiler(aggregation_builders={"forall": one})

    module = Lowering(compiler).lower(Aggregation("forall", (), (), inner))

    torch.testing.assert_close(module(), torch.tensor([[1.0]]))
    assert module.get_output_shape() == SymTensor([with_structure(("@c1",), "boolean")])


def _columns_inside(module: torch.nn.Module) -> set:
    """Every column a module inside ``module`` reads or computes."""
    return {
        symbol
        for inner in module.modules()
        if isinstance(inner, DeepLogModule)
        for shape in (inner.get_input_shape(), inner.get_output_shape())
        for symbol in get_all_symbols(shape)
    }


def _depth(symbol) -> int:
    """How deeply ``symbol``'s arguments nest."""
    return 1 + max((_depth(argument) for argument in symbol[1:]), default=0)


def test_a_formula_compiles_to_the_same_names_every_time():
    """Columns and circuits are numbered per compile, not per process (glab #158)."""
    compiler = Compiler(variables={("X",): Domain.of(["a", "b"])})
    text = "sum(X): ((p(X)_boolean or q(X)_boolean)_probability times r(X)_probability)"

    first, second = (
        _columns_inside(compiler.compile(parse_formula(text))) for _ in range(2)
    )

    assert first == second


def test_an_internal_name_nests_no_deeper_as_the_formula_grows():
    """A product of eight nested sums names its columns as a product of two does.

    A column is named by a number over its variables, not by what it computes
    (glab #158).
    """
    compiler = Compiler(
        variables={("X",): Domain.of(["a", "b"]), ("Y",): Domain.of(["a", "b"])}
    )

    def deepest(k: int) -> int:
        text = " times ".join(
            f"(sum(X): sum(Y): (p{i}(X)_real times q{i}(Y)_real))" for i in range(k)
        )
        return max(map(_depth, _columns_inside(compiler.compile(parse_formula(text)))))

    assert deepest(8) == deepest(2)


def test_naming_an_operand_its_builder_never_lowered_builds_nothing():
    """A column is named from its formula alone, so naming runs no builder."""
    calls = []

    def one(nodes, lowering):
        module = WrappedModule(
            lambda x: torch.ones(x.shape[0], 1),
            SymTensor([]),
            SymTensor([with_structure(("one",), "boolean")]),
        )
        return [(module, 0) for _ in nodes]

    def recorded(nodes, lowering):
        calls.append(nodes)
        return _identity([])(nodes, lowering)

    compiler = Compiler(aggregation_builders={"forall": one, "exists": recorded})
    inner = Aggregation("exists", (), (), Atom(BURGLARY_BOOL))

    compiler.compile(Aggregation("forall", (), (), UnaryOp("not", inner)))

    assert calls == []


def test_a_builder_reports_a_column_for_every_aggregation():
    compiler = Compiler(aggregation_builders={"exists": lambda nodes, lowering: []})

    with pytest.raises(ValueError, match="reported 0 columns for 1 aggregations"):
        compiler.compile(Aggregation("exists", (), (), Atom(BURGLARY_BOOL)))


def test_a_builder_reports_a_column_its_module_computes():
    def past_the_end(nodes, lowering):
        return [(lowering.lower(node.child), 1) for node in nodes]

    compiler = Compiler(aggregation_builders={"exists": past_the_end})

    with pytest.raises(ValueError, match="reported column 1 of a module computing 1"):
        compiler.compile(Aggregation("exists", (), (), Atom(BURGLARY_BOOL)))


# --- Inside a formula, every value names its algebra --------------------------


@pytest.mark.parametrize(
    "column",
    [("q",), with_structure(("q",), "real")],
    ids=["no algebra", "another algebra"],
)
def test_an_aggregation_builder_computing_outside_its_formulas_algebra_is_refused(
    column,
):
    """An aggregation's algebra is its formula's; a builder only computes it.

    An ``exists`` over a boolean body is boolean, so a builder reporting a value
    labelled otherwise, or labelled with nothing, has computed something else.
    """

    def outside(nodes, lowering):
        module = WrappedModule(lambda x: x, SymTensor([]), SymTensor([column]))
        return [(module, 0) for _ in nodes]

    compiler = Compiler(aggregation_builders={"exists": outside})
    exists = Aggregation("exists", (BURGLARY,), (), Atom(BURGLARY_BOOL))

    with pytest.raises(ValueError, match="makes it a value of 'boolean'"):
        compiler.compile(UnaryOp("not", exists))


def test_an_aggregation_its_formula_gives_no_algebra_is_refused():
    """A body of no algebra gives its aggregation none, and no column is guessed.

    Construction refuses such an atom, so it reaches the walk only from a
    builder lowering a formula of its own.
    """
    lowering = Lowering(Compiler())

    with pytest.raises(NotImplementedError, match="is a value of no algebra"):
        lowering.lower(Aggregation("sum", (), (), Atom(("bare",))))


def _probability_of_logit():
    """The ``real``-valued leaf ``logit``, cast into probability."""
    return Transformation("probability", Atom(with_structure(("logit",), "real")))


def _sigmoid(shape):
    """The ``real -> probability`` cast a caller registers: ``torch.sigmoid``."""
    (source,) = shape
    target = with_structure(without_structure(source), "probability")
    return WrappedModule(torch.sigmoid, shape, SymTensor([target]))


def test_cast_of_a_declared_real_child_applies_the_registered_builder():
    """Labelling a value ``real`` selects the ``(real, probability)`` builder."""
    compiler = Compiler(
        structures={"real": REAL},
        transformation_builders={("real", "probability"): _sigmoid},
    )

    cast = compiler.compile(_probability_of_logit())

    x = torch.tensor([[2.0]])
    torch.testing.assert_close(cast(x), torch.sigmoid(x))
    assert sole_structure(cast.get_output_shape()) == "probability"


def test_cast_without_a_registered_builder_names_what_is_available():
    """A labelled value with no ``(from, to)`` builder fails by name, not KeyError."""
    compiler = Compiler(structures={"real": REAL})

    with pytest.raises(
        NotImplementedError, match="no cast from 'real' to 'probability'"
    ):
        compiler.compile(_probability_of_logit())


# --- Compiling several formulas at once ---


def _probability_product(*names: str) -> BinaryOp:
    """``p(a) times p(b)`` over probability atoms."""
    first, second = (Atom(("_", ("p", (name,)), ("probability",))) for name in names)
    return BinaryOp("times", first, second)


def test_compile_gives_one_column_per_formula():
    """Each root is an output, in the order given, and means what it did alone."""
    shared, other = _probability_product("x", "y"), _probability_product("x", "z")

    together = Compiler().compile(shared, other)
    together = reshape(
        together,
        input=SymTensor(
            [("_", ("p", (name,)), ("probability",)) for name in "xyz"],
        ),
    )

    out = together(torch.tensor([[0.5, 0.4, 0.2]]))
    torch.testing.assert_close(out, torch.tensor([[0.2, 0.1]]))


def test_compile_shares_the_circuit_and_the_atoms_between_formulas():
    """Roots are co-resident: one compiled circuit, and a shared atom is one slot."""
    module = Compiler().compile(
        _probability_product("x", "y"), _probability_product("x", "z")
    )

    inside = list(module.modules())[1:]
    compiled = [m for m in inside if isinstance(m, WrappedModule)]
    assert len(compiled) == 1
    # p(x) feeds both roots, so it is asked for once.
    assert len(list(get_all_symbols(module.get_input_shape()))) == 3


def test_an_unnamed_formula_is_named_by_its_position():
    """The ``i``-th formula given without a name computes ``@i``, in its algebra."""
    module = Compiler().compile(
        _probability_product("x", "y"), _probability_product("x", "z")
    )

    assert module.get_output_shape() == SymTensor(
        ["@0 _ probability", "@1 _ probability"]
    )


def test_a_named_formula_computes_its_name_in_its_algebra():
    module = Compiler().compile({"both": _probability_product("x", "y")})

    assert module.get_output_shape() == SymTensor(["both _ probability"])
    torch.testing.assert_close(
        module(torch.tensor([[0.5, 0.4]])), torch.tensor([[0.2]])
    )


def test_a_name_labelled_with_another_algebra_is_refused():
    with pytest.raises(ValueError, match="labelled boolean"):
        Compiler().compile({"both _ boolean": _probability_product("x", "y")})


def test_compile_refuses_two_formulas_of_one_name():
    """``both`` and ``both _ probability`` name one column."""
    with pytest.raises(ValueError, match=r"named \(both _ probability\)"):
        Compiler().compile(
            {
                "both": _probability_product("x", "y"),
                "both _ probability": _probability_product("x", "z"),
            }
        )


def test_compile_refuses_a_mapping_beside_formulas():
    formula = _probability_product("x", "y")

    with pytest.raises(TypeError, match="not both"):
        Compiler().compile(formula, {"both": formula})


def test_compile_composes_roots_that_are_not_co_resident():
    """Roots in different algebras cannot share a circuit, and still compose."""
    probability = _probability_product("x", "y")
    boolean = BinaryOp(
        "and",
        Atom(("_", ("=", ("B",), ("true",)), ("boolean",))),
        Atom(("_", ("=", ("E",), ("true",)), ("boolean",))),
    )

    module = Compiler().compile(probability, boolean)

    assert len(list(get_all_symbols(module.get_output_shape()))) == 2


def test_one_formula_under_two_names_is_two_columns_computed_once():
    """Equal roots compile once, and each name reads the one column."""
    formula = _probability_product("x", "y")

    module = Compiler().compile({"first": formula, "second": formula})

    assert len(list(get_all_symbols(module.get_input_shape()))) == 2
    torch.testing.assert_close(
        module(torch.tensor([[0.5, 0.4]])), torch.tensor([[0.2, 0.2]])
    )


@pytest.mark.parametrize("formulas", [(), ({},)], ids=["formulas", "mapping"])
def test_no_formula_compiles_to_a_module_with_no_column(formulas):
    """A column per formula: none for none, on a row per row of whatever it is fed."""
    module = Compiler().compile(*formulas)

    assert list(get_all_symbols(module.get_input_shape())) == []
    assert list(get_all_symbols(module.get_output_shape())) == []
    assert module().shape == (1, 0)
    fed = reshape(module, input=SymTensor(["x _ probability"]))
    assert fed(torch.tensor([[0.1], [0.2], [0.3]])).shape == (3, 0)


# --- Atoms ------------------------------------------------------------------


def test_an_unlabelled_atom_is_refused():
    """An atom carries the structure it lives in; a bare symbol is not one.

    The same refusal :class:`~deeplog.formula.circuit_factory.CircuitFactory`
    makes during construction, so the two halves agree on what an atom is.
    """
    with pytest.raises(ValueError, match="Invalid atom"):
        Lowering(Compiler()).lower(Atom(("plain_atom",)))


_P = "p(B,0.8)_probability times p(E,0.3)_probability"
_SAVED = [
    "sum(C): (=(C,red)_boolean)_probability",
    f"expectation(B, E; {_P}): =(B,true)_boolean or =(E,true)_boolean",
    f"(expectation(B, E; {_P}): =(B,true)_boolean and =(E,true)_boolean) divide "
    f"(expectation(E; p(E,0.3)_probability): =(E,true)_boolean)",
]


@pytest.mark.parametrize("text", _SAVED)
@pytest.mark.parametrize("builder", ["counted", "enumerated", "sampled"])
def test_a_compiled_module_saves_and_loads(text, builder, tmp_path):
    """A compiled module keeps no compiler and no closure, so it pickles."""
    from deeplog import enumeration
    from deeplog import sampling

    builders = {
        "counted": {},
        "enumerated": {"expectation": enumeration},
        "sampled": {"expectation": sampling(10)},
    }[builder]
    compiler = Compiler(
        variables={("C",): Domain.of(["red", "blue"])}, aggregation_builders=builders
    )
    module = compiler.compile(parse_formula(text))

    torch.save(module, tmp_path / "module.pt")
    loaded = torch.load(tmp_path / "module.pt", weights_only=False)

    torch.manual_seed(0)
    expected = module()
    torch.manual_seed(0)
    torch.testing.assert_close(loaded(), expected)


def test_a_registered_algebra_loads_as_itself(tmp_path):
    torch.save(PROBABILITY, tmp_path / "algebra.pt")

    assert torch.load(tmp_path / "algebra.pt", weights_only=False) is PROBABILITY


def test_an_aggregation_inside_another_of_its_level_is_built_once():
    """``sum(Y)`` is an operand of the product and inside the outer sum's body."""
    built = []

    def counting(nodes, lowering):
        built.extend(str(node) for node in nodes)
        return reduction(nodes, lowering)

    inner = "sum(Y): p(Y,0.5)_probability"
    formula = parse_formula(
        f"(sum(X): ({inner}) times p(X,0.5)_probability) times ({inner})"
    )

    module = Compiler(aggregation_builders={"sum": counting}).compile(formula)

    assert [text.startswith("sum(Y)") for text in built].count(True) == 1
    torch.testing.assert_close(module(), torch.tensor([[1.0]]))


def test_an_aggregation_two_formulas_write_is_built_once():
    """Each parse is its own DAG; compiled together, their equal sums are one."""
    built = []

    def counting(nodes, lowering):
        built.extend(str(node) for node in nodes)
        return reduction(nodes, lowering)

    inner = "sum(Y): p(Y,0.5)_probability"
    module = Compiler(aggregation_builders={"sum": counting}).compile(
        parse_formula(inner), parse_formula(f"({inner}) times q_probability")
    )

    assert len(built) == 1
    torch.testing.assert_close(
        module(torch.tensor([[0.5]])), torch.tensor([[1.0, 0.5]])
    )


# --- An aggregation is its algebra's aggregator -------------------------------


def test_a_sum_over_a_boolean_body_is_refused():
    """``boolean`` has no ``sum``; a count casts the body into ``real`` first."""
    summed = Aggregation("sum", (BURGLARY,), (), Atom(BURGLARY_BOOL))

    with pytest.raises(NotImplementedError, match="'boolean' has no aggregator 'sum'"):
        Compiler().compile(summed)


def test_a_refused_aggregation_names_the_algebras_to_cast_its_body_into():
    """Those with the aggregator and a cast from the body's algebra."""
    formula = parse_formula("sum(B, E): =(B,true)_boolean or =(E,true)_boolean")

    with pytest.raises(NotImplementedError) as refused:
        Compiler().compile(formula)

    assert "sum(B, E): (φ)_probability or sum(B, E): (φ)_real" in str(refused.value)


def test_a_refused_aggregation_no_cast_can_reach_says_where_aggregators_live():
    formula = parse_formula("max(X): (=(X,true)_boolean)_probability")

    with pytest.raises(NotImplementedError, match="declares its aggregators"):
        Compiler().compile(formula)


def test_a_builder_cannot_give_an_operation_its_algebra_lacks_a_meaning():
    """A builder computes an aggregator, so it is not called for one that is missing."""
    calls = []

    def recorded(nodes, lowering):
        calls.append(nodes)
        return reduction(nodes, lowering)

    compiler = Compiler(aggregation_builders={"sum": recorded})
    summed = Aggregation("sum", (BURGLARY,), (), Atom(BURGLARY_BOOL))

    with pytest.raises(NotImplementedError, match="'boolean' has no aggregator 'sum'"):
        compiler.compile(summed)
    assert calls == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("exists(X1): =(X0,true)_boolean", [[0.0], [1.0]]),
        ("forall(X1): =(X0,true)_boolean", [[0.0], [1.0]]),
        ("sum(X1): (=(X0,true)_boolean)_real", [[0.0], [2.0]]),
    ],
)
def test_a_binder_its_body_does_not_read_repeats_the_body(text, expected):
    """The body has one value at both of ``X1``'s: ``sum`` counts it twice."""
    module = parse_formula_to_module(text)

    torch.testing.assert_close(
        module(torch.tensor([[0.0], [1.0]])), torch.tensor(expected)
    )


def test_an_aggregation_binding_a_read_and_an_unread_binder_compiles():
    module = parse_formula_to_module("sum(X, Y): (=(Y,true)_boolean)_real")

    torch.testing.assert_close(module(), torch.tensor([[2.0]]))


@pytest.mark.parametrize(("operation", "expected"), [("exists", 1.0), ("forall", 0.0)])
def test_boolean_quantifies_with_exists_and_forall(operation, expected):
    """``Burglary`` is true at one of its two values."""
    quantified = Aggregation(operation, (BURGLARY,), (), Atom(BURGLARY_BOOL))

    result = Compiler().compile(quantified)()

    torch.testing.assert_close(result, torch.tensor([[expected]]))


def test_a_sum_in_logprobability_is_a_sum_of_probabilities():
    """The two values of ``Burglary`` have probabilities 0.3 and 0.7, so log 1."""
    formula = parse_formula("sum(Burglary): logp(Burglary,0.3)_logprobability")

    result = Compiler().compile(formula)()

    torch.testing.assert_close(result, torch.tensor([[0.0]]))


def test_an_aggregation_of_operands_is_its_aggregator_over_their_values():
    """``sum[a, b, a]`` in probability is ``a + b + a``; ``exists[a, b]`` in Gödel logic their maximum."""
    x = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    summed = reshape(
        parse_formula_to_module("sum[a_probability, b_probability, a_probability]"),
        input=SymTensor(["a _ probability", "b _ probability"]),
    )
    largest = reshape(
        parse_formula_to_module("exists[a_godel, b_godel]"),
        input=SymTensor(["a _ godel", "b _ godel"]),
    )

    torch.testing.assert_close(summed(x), torch.tensor([[0.4], [1.0]]))
    torch.testing.assert_close(largest(x), torch.tensor([[0.2], [0.4]]))


def test_an_aggregation_of_operands_under_an_aggregation_is_read_at_each_assignment():
    """``sum(X): sum[w(X), v]`` over 0, 1 and 2 is ``w(0) + w(1) + w(2) + 3 v``."""
    compiler = Compiler(variables={("X",): Domain.of_tensor(torch.arange(3))})
    names = [with_structure(("w", (str(v),)), "real") for v in range(3)]

    module = compiler.compile(parse_formula("sum(X): sum[w(X)_real, v_real]"))

    module = reshape(module, input=SymTensor([*names, with_structure(("v",), "real")]))
    torch.testing.assert_close(
        module(torch.tensor([[1.0, 2.0, 3.0, 10.0]])), torch.tensor([[36.0]])
    )


def test_an_aggregation_of_operands_may_read_another():
    """``sum[sum[a, b], c]`` is ``a + b + c``."""
    module = reshape(
        parse_formula_to_module(
            "sum[sum[a_probability, b_probability], c_probability]"
        ),
        input=SymTensor(["a _ probability", "b _ probability", "c _ probability"]),
    )

    torch.testing.assert_close(
        module(torch.tensor([[0.1, 0.2, 0.3]])), torch.tensor([[0.6]])
    )


def test_an_aggregation_may_read_another_over_the_same_binder():
    """With ``s = sum(X): w(X)``, ``(sum(X): v(X) * s) + s`` is ``60 * 6 + 6``."""
    compiler = Compiler(variables={("X",): Domain.of_tensor(torch.arange(3))})
    names = [
        with_structure((name, (str(value),)), "real")
        for name in ("v", "w")
        for value in range(3)
    ]

    module = compiler.compile(
        parse_formula(
            "(sum(X): (v(X)_real times (sum(X): w(X)_real))) plus (sum(X): w(X)_real)"
        )
    )

    module = reshape(module, input=SymTensor(names))
    torch.testing.assert_close(
        module(torch.tensor([[10.0, 20.0, 30.0, 1.0, 2.0, 3.0]])),
        torch.tensor([[366.0]]),
    )


@pytest.mark.parametrize(
    ("formula", "inputs", "expected"),
    [
        (
            "sum(Y): ((a(Y)_probability divide b(Y)_probability) plus "
            "(c(Y)_probability divide d(Y)_probability))",
            {"a(v1)": 0.2, "a(v2)": 0.3, "b(v1)": 0.5, "b(v2)": 0.6}
            | {"c(v1)": 0.1, "c(v2)": 0.2, "d(v1)": 0.4, "d(v2)": 0.8},
            0.2 / 0.5 + 0.3 / 0.6 + 0.1 / 0.4 + 0.2 / 0.8,
        ),
        (
            "sum(X, Y): "
            "((a(Y)_probability divide b(Y)_probability) times c(X)_probability)",
            {"a(v1)": 0.2, "a(v2)": 0.3, "b(v1)": 0.5, "b(v2)": 0.6}
            | {"c(v1)": 0.5, "c(v2)": 0.25},
            (0.2 / 0.5 + 0.3 / 0.6) * (0.5 + 0.25),
        ),
        (
            "forall(Y): ((a(Y)_godel implies b(Y)_godel) and c_godel)",
            {"a(v1)": 0.2, "a(v2)": 0.7, "b(v1)": 0.5, "b(v2)": 0.6, "c": 0.9},
            0.6,
        ),
    ],
)
def test_a_cut_over_a_bound_variable_feeds_the_circuit_above_it(
    formula, inputs, expected
):
    """A quotient or an implication over ``Y`` under a circuit that reads more."""
    values = Domain.of(["v1", "v2"])
    compiler = Compiler(variables={("X",): values, ("Y",): values})
    structure = "godel" if "godel" in formula else "probability"

    module = reshape(
        compiler.compile(parse_formula(formula)),
        input=SymTensor([f"{atom} _ {structure}" for atom in inputs]),
    )

    torch.testing.assert_close(
        module(torch.tensor([list(inputs.values())])), torch.tensor([[expected]])
    )


def test_an_aggregation_of_operands_needs_its_algebra_s_aggregator():
    with pytest.raises(NotImplementedError, match="no aggregator 'sum'"):
        parse_formula_to_module("sum[a_godel, b_godel]")


def test_an_operator_and_an_aggregation_of_one_name_and_operands_are_two_columns():
    """``a plus b`` adds, and ``plus[a, b]`` takes the maximum, in an algebra defining both."""
    both = AlgebraicStructure(
        name="both",
        operator_fns={"plus": lambda a, b: a + b},
        aggregation_fns={"plus": lambda values: values.amax(dim=1)},
    )
    a, b = (Atom(("_", (name,), ("both",))) for name in "ab")

    module = Compiler(structures={"both": both}).compile(
        BinaryOp("plus", a, b), AggregationOp("plus", (a, b))
    )

    module = reshape(module, input=SymTensor(["a _ both", "b _ both"]))
    torch.testing.assert_close(
        module(torch.tensor([[1.0, 2.0]])), torch.tensor([[3.0, 2.0]])
    )
