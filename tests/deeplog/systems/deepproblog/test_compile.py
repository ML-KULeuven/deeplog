#  Copyright (c) 2024-2026. KU Leuven
"""Tests for compile_to_module."""

from functools import partial

import pytest
import torch

from deeplog import Compiler
from deeplog import Domain
from deeplog import NetworkPredicate
from deeplog import Predicate
from deeplog import SymTensor
from deeplog import enumeration
from deeplog import reshape
from deeplog import sampling
from deeplog.grounding.prolog import JanusGrounder
from deeplog.grounding.prolog import SimpleGrounder
from deeplog.grounding.prolog import str_to_rules
from deeplog.shape import get_all_symbols
from deeplog.systems.deepproblog import KBestJanusGrounder
from deeplog.systems.deepproblog import Solver
from deeplog.systems.deepproblog import compile_to_module
from deeplog.util import as_tuple


def test_compile_produces_module():
    """compile_to_module produces a runnable DeepLogModule."""
    engine = Solver(SimpleGrounder())

    program = tuple(
        str_to_rules(
            """
        0.6::burglary.
        0.1::earthquake.
        alarm :- burglary.
        alarm :- earthquake.
        ?- alarm.
        """
        )
    )

    # The engine grounds each query to a boolean formula; compile_to_module
    # lifts it to an expectation and the Compiler constructs and lowers it.
    result = engine.get_query_result(program)

    module = compile_to_module(result, Compiler())
    assert module is not None

    output_symbols = list(module.get_output_shape())
    assert len(output_symbols) == 1


def test_multiple_atoms_share_arguments():
    engine = Solver(SimpleGrounder())

    program = tuple(
        str_to_rules("""
        nn1(x1) :: a(x1).
        nn2(x1) :: b(x1).
        c(x1) :- a(x1), b(x1).
        ?- c(x1).
    """)
    )

    result = engine.get_query_result(program)

    module = reshape(
        compile_to_module(result, Compiler()),
        input=SymTensor(
            [("_", (name, ("x1",)), ("probability",)) for name in ("nn1", "nn2")]
        ),
    )

    # Each atom reads its own label: P(c) = P(a) * P(b).
    torch.testing.assert_close(
        module(torch.tensor([[0.8, 0.5]])), torch.tensor([[0.4]])
    )


def test_compile_transforms_a_boolean_formula_to_probability():
    """compile_to_module counts each boolean formula into probability.

    The result is a probability-backed module (the structural guarantee that
    replaces the old per-call ``create_aggregation`` routing and its runtime
    non-probability check).
    """
    from deeplog import Atom
    from deeplog.systems.deepproblog import EngineResult

    result = EngineResult(formulas={("a",): Atom(("_", ("a",), ("boolean",)))})

    module = compile_to_module(result, Compiler())
    assert len(list(module.get_output_shape())) == 1


def test_numeric_constants_are_baked_not_inputs():
    """Numeric-constant facts are pre-filled into the AC, not left as inputs.

    The knowledge-compilation backend recognises each leaf whose label is a
    numeric constant (``0.6::burglary``) and bakes it in, so a program of only
    numeric facts compiles to a module with *no* runtime inputs — ``P(q)``
    evaluates without anyone supplying the probabilities by hand.
    """
    engine = Solver(SimpleGrounder())
    program = tuple(
        str_to_rules(
            """
        0.6::burglary.
        0.3::earthquake.
        alarm :- burglary.
        alarm :- earthquake.
        ?- alarm.
        """
        )
    )
    result = engine.get_query_result(program)
    module = compile_to_module(result, Compiler())

    # Every leaf was a numeric constant, so nothing remains a runtime input --
    # not even the empty channel, since there is no tensor to declare.
    assert list(get_all_symbols(module.get_input_shape())) == []
    assert as_tuple(module.get_input_shape()) == ()
    # P(alarm) = 1 - (1 - 0.6)(1 - 0.3) = 0.72, from the baked constants alone.
    out = module()
    torch.testing.assert_close(float(out.flatten()[0]), 0.72)


def test_constants_bake_but_neural_labels_stay_inputs():
    """Constants bake; non-numeric (neural) labels stay runtime inputs.

    In a mixed program only the numeric fact is pre-filled — the neural-labelled
    leaf is still fed at forward time, so the user supplies just the network
    output, not the hand-written constant.
    """
    engine = Solver(SimpleGrounder())
    program = tuple(
        str_to_rules(
            """
        0.5::a.
        nn1(x1) :: b(x1).
        c(x1) :- a, b(x1).
        ?- c(x1).
        """
        )
    )
    result = engine.get_query_result(program)
    module = compile_to_module(result, Compiler())

    inputs = list(get_all_symbols(module.get_input_shape()))
    # The constant `a` is baked away; the neural leaf `nn1(x1)` stays an input.
    assert all(sym[1] != ("a",) for sym in inputs)
    assert any(sym[1] == ("nn1", ("x1",)) for sym in inputs)

    # P(c) = P(a) * P(b) = 0.5 * 0.8, with only the neural probability supplied.
    args = [
        torch.tensor([[0.8 for _ in get_all_symbols(symtensor)]])
        for symtensor in as_tuple(module.get_input_shape())
    ]
    out = module(*args)
    torch.testing.assert_close(float(as_tuple(out)[0].flatten()[0]), 0.4)


def test_baked_module_is_called_with_no_inputs():
    """An all-constant program bakes every leaf, so its module is callable bare.

    With no runtime inputs the module needs only the batch size, which it
    synthesises itself — ``module()`` evaluates a single constant row.
    """
    engine = Solver(SimpleGrounder())
    program = tuple(
        str_to_rules(
            """
        0.6::a.
        b :- a.
        c :- a.
        ?- b.
        ?- c.
        """
        )
    )
    result = engine.get_query_result(program)
    module = compile_to_module(result, Compiler())

    assert list(get_all_symbols(module.get_input_shape())) == []
    out = module()  # no inputs at all — not even the empty (batch, 0) channel
    values = torch.cat([tensor.flatten() for tensor in as_tuple(out)]).tolist()
    # P(b) = P(c) = P(a) = 0.6.
    assert len(values) == 2
    for value in values:
        torch.testing.assert_close(value, 0.6)


def test_compile_multiple_queries():
    """Multiple queries compile into a module with multiple outputs."""
    engine = Solver(SimpleGrounder())

    program = tuple(
        str_to_rules(
            """
        0.6::a.
        b :- a.
        c :- a.
        ?- b.
        ?- c.
        """
        )
    )

    # Both queries' (structurally identical) proofs stay two distinct outputs.
    result = engine.get_query_result(program)

    assert len(result.formulas) == 2
    module = compile_to_module(result, Compiler())
    assert module is not None

    output_symbols = list(module.get_output_shape())
    assert len(output_symbols) == 2


class _Constant(Predicate):
    """``nn1(X)`` in probability, 0.25 for every ``X``."""

    def __init__(self, atoms):
        super().__init__(atoms, (Domain.of_values(),))

    def resolve_argument(self, symbol, index):
        return 0.0

    def forward_predicate(self, x):
        return torch.full(x.shape[:1], 0.25)


def test_a_label_naming_an_atom_with_a_builder_is_its_value():
    """A label is an atom's value: computed by its builder when there is one."""
    program = tuple(str_to_rules("nn1(x1) :: a(x1).\n?- a(x1)."))
    result = Solver(SimpleGrounder()).get_query_result(program)

    module = compile_to_module(
        result, Compiler(atom_builders={("nn1", 1, "probability"): _Constant})
    )

    assert list(get_all_symbols(module.get_input_shape())) == []
    torch.testing.assert_close(module(), torch.tensor([[0.25]]))


def test_an_unlabelled_atom_weighs_by_its_own_value_in_probability():
    """An atom without a label is a fact whose probability is supplied, as itself."""
    from deeplog import Atom
    from deeplog.systems.deepproblog import EngineResult

    result = EngineResult(formulas={("a",): Atom(("_", ("a",), ("boolean",)))})

    module = compile_to_module(result, Compiler())

    assert list(get_all_symbols(module.get_input_shape())) == [
        ("_", ("a",), ("probability",))
    ]
    torch.testing.assert_close(module(torch.tensor([[0.3]])), torch.tensor([[0.3]]))


_SELF_LABELLED = "d(x,0)::d(x,0); d(x,1)::d(x,1); d(x,2)::d(x,2).\n"


@pytest.mark.parametrize(
    "queries, expected",
    [
        ("?- d(x,1).", 0.3),
        ("q :- not(d(x,1)).\n?- q.", 0.7),
        (":- d(x,2).\n?- d(x,1).", 0.6),
    ],
    ids=["a value", "a negated value", "given evidence"],
)
def test_a_disjunction_labelled_by_its_own_atoms_reads_them_as_inputs(
    queries, expected
):
    """``d(x,v)::d(x,v)`` says the program does not label ``d(x)``: its caller does."""
    program = tuple(str_to_rules(_SELF_LABELLED + queries))
    result = Solver(SimpleGrounder()).get_query_result(program)

    atoms = [("_", ("d", ("x",), (str(v),)), ("probability",)) for v in range(3)]
    module = reshape(compile_to_module(result, Compiler()), input=SymTensor(atoms))

    torch.testing.assert_close(
        module(torch.tensor([[0.2, 0.3, 0.5]])), torch.tensor([[expected]])
    )


class _Rows(Predicate):
    """``d(X, V)`` in probability: 0.2, 0.3 and 0.5 for the values of ``V``."""

    def __init__(self, atoms):
        super().__init__(atoms, (Domain.of_values(), Domain.of(range(3))))

    def resolve_argument(self, symbol, index):
        return 0.0

    def forward_predicate(self, x, value):
        return torch.tensor([0.2, 0.3, 0.5])[value.long()]


def test_a_disjunction_labelled_by_its_own_atoms_is_its_predicates_builder():
    """The caller's builder for ``d/2`` in probability is then ``d(x)``'s labelling."""
    program = tuple(str_to_rules(_SELF_LABELLED + ":- d(x,2).\n?- d(x,1)."))
    result = Solver(SimpleGrounder()).get_query_result(program)

    module = compile_to_module(
        result, Compiler(atom_builders={("d", 2, "probability"): _Rows})
    )

    assert list(get_all_symbols(module.get_input_shape())) == []
    torch.testing.assert_close(module(), torch.tensor([[0.6]]))


def test_a_network_may_have_the_name_of_the_predicate_it_labels():
    """``nn(digit, [X], D, [0..2]) :: digit(X, D).`` labels each atom by itself."""
    program = tuple(
        str_to_rules(
            "nn(digit, [X], D, [0..2]) :: digit(X, D).\n:- digit(x,2).\n?- digit(x,1)."
        )
    )
    result = Solver(SimpleGrounder()).get_query_result(program)
    compiler = Compiler(
        atom_builders={
            ("digit", 2, "probability"): partial(
                NetworkPredicate, module=torch.nn.Identity(), domain=Domain.of(range(3))
            )
        }
    )

    module = compile_to_module(result, compiler)

    torch.testing.assert_close(
        module(torch.tensor([[[0.2, 0.3, 0.5]]])), torch.tensor([[0.6]])
    )


@pytest.mark.parametrize(
    "aggregation_builders",
    [{}, {"expectation": enumeration}, {"expectation": sampling(100)}],
    ids=["counted", "enumerated", "sampled"],
)
def test_a_network_labelling_a_disjunction_is_built_once_and_run_once_per_image(
    aggregation_builders,
):
    """The labelling holds ``digit(a, N)`` by its ground atoms, so it reads no ``N``."""
    built, rows = [], []

    class Network(torch.nn.Module):
        def forward(self, x):
            rows.append(x.shape[0])
            return torch.softmax(x, -1)

    def builder(atoms):
        built.append(atoms)
        return NetworkPredicate(atoms, module=Network(), domain=Domain.of(range(10)))

    program = tuple(
        str_to_rules(
            "nn(mnist, [X], Y, [0..9]) :: digit(X, Y).\n"
            "addition(X, Y, Z) :- digit(X, N1), digit(Y, N2), Z is N1 + N2.\n"
            "?- addition(a, b, 8)."
        )
    )
    result = Solver(SimpleGrounder()).get_query_result(program)
    compiler = Compiler(
        atom_builders={("mnist", 2, "probability"): builder},
        aggregation_builders=aggregation_builders,
    )

    module = compile_to_module(result, compiler)
    module(*(torch.randn(1, 1, 10) for _ in module.get_input_shape()))

    assert (len(built), rows) == (1, [2])


def test_a_random_atom_whose_predicate_has_a_builder_is_refused():
    """The program's labels are its random atoms' labelling function; a caller's
    builder for the same predicate would be a second one."""
    program = tuple(str_to_rules("0.5::a(x1).\n?- a(x1)."))
    result = Solver(SimpleGrounder()).get_query_result(program)

    with pytest.raises(ValueError, match="already registered for a/2"):
        compile_to_module(
            result, Compiler(atom_builders={("a", 2, "probability"): _Constant})
        )


_ALARM = """
0.1::burglary. 0.2::earthquake.
0.3::c(1); 0.5::c(2); 0.2::c(3).
alarm :- burglary. alarm :- earthquake, c(2).
?- alarm.
"""


def test_every_value_of_a_disjunction_is_labelled():
    """The proofs reach ``c(2)`` alone, yet its variable ranges over all three."""
    result = Solver(SimpleGrounder()).get_query_result(tuple(str_to_rules(_ALARM)))

    assert {("c", ("1",)), ("c", ("3",))} <= result.labels.keys()


@pytest.mark.parametrize(
    "builder", [enumeration, sampling(20_000)], ids=["enumeration", "sampling"]
)
def test_a_disjunction_the_proofs_reach_in_part_is_weighed_whole(builder):
    """Enumerating or sampling reads every value's label, reached or not."""
    torch.manual_seed(0)
    result = Solver(SimpleGrounder()).get_query_result(tuple(str_to_rules(_ALARM)))

    module = compile_to_module(
        result, Compiler(aggregation_builders={"expectation": builder})
    )

    assert module.get_input_shape() == ()
    # 0.1 + 0.9 * 0.2 * 0.5
    torch.testing.assert_close(module(), torch.tensor([[0.19]]), atol=0.01, rtol=0)


@pytest.mark.parametrize(
    "program, names",
    [
        (
            "0.3::d(1); 0.7::d(2).\n0.5::d(3); 0.5::d(4).\n"
            "q :- d(1), d(3).\n?- q.\n?- d(1).\n?- d(3).",
            {("d",)},
        ),
        (
            "0.3::d(a,1); 0.7::d(a,2).\n0.5::d(b,3); 0.5::d(b,4).\n"
            "q :- d(a,1), d(b,3).\n?- q.\n?- d(a,1).\n?- d(b,3).",
            {("d", ("a",)), ("d", ("b",))},
        ),
    ],
    ids=["no fixed argument", "fixed argument"],
)
def test_two_disjunctions_over_one_predicate_choose_independently(program, names):
    """Disjunctions with disjoint values are two variables, even when both read as ``d``.

    ``d(1); d(2).`` beside ``d(3); d(4).`` names both ``d``; each keeps its own
    binder and domain, so a proof using a branch of each counts both choices
    instead of one variable failing to hold a value of the other's domain.
    """
    result = Solver(SimpleGrounder()).get_query_result(tuple(str_to_rules(program)))

    assert len(result.variables) == 2
    assert {variable.name for variable in result.variables} == names
    module = compile_to_module(result, Compiler())
    torch.testing.assert_close(module(), torch.tensor([[0.15, 0.3, 0.5]]))


@pytest.mark.parametrize(
    "builder",
    [None, enumeration, sampling(40_000)],
    ids=["counted", "enumeration", "sampling"],
)
def test_a_disjunction_whose_labels_sum_below_one_may_choose_no_branch(builder):
    """``0.2::c(r); 0.5::c(g).`` leaves 0.3 to neither, where ``c(r)`` is false."""
    torch.manual_seed(0)
    program = "0.2::c(r); 0.5::c(g). q :- not(c(r)). ?- q."
    result = Solver(SimpleGrounder()).get_query_result(tuple(str_to_rules(program)))
    builders = {} if builder is None else {"expectation": builder}

    module = compile_to_module(result, Compiler(aggregation_builders=builders))

    torch.testing.assert_close(module(), torch.tensor([[0.8]]), atol=0.01, rtol=0)


def test_a_program_predicate_shadows_a_default_builder():
    """``0.3::p(a).`` extends ``p/1`` to ``p/2``, the default ``p`` builder's key."""
    program = "0.3::p(a). q :- p(a). ?- q."
    result = Solver(SimpleGrounder()).get_query_result(tuple(str_to_rules(program)))

    torch.testing.assert_close(
        compile_to_module(result, Compiler())(), torch.tensor([[0.3]])
    )


def test_a_compiled_program_saves_and_loads(tmp_path):
    result = Solver(SimpleGrounder()).get_query_result(tuple(str_to_rules(_ALARM)))
    module = compile_to_module(result, Compiler())

    torch.save(module, tmp_path / "module.pt")

    torch.testing.assert_close(
        torch.load(tmp_path / "module.pt", weights_only=False)(), module()
    )


_CONSTRAINED = """
0.3::a. 0.6::b. 0.2::c(1); 0.5::c(2); 0.3::c(3).
x :- a, c(1). x :- b, c(2). y :- a; b.
:- a, b.
?- x. ?- y. ?- c(2).
"""


@pytest.mark.parametrize(
    "builder", [enumeration, sampling(40_000)], ids=["enumeration", "sampling"]
)
def test_a_constraint_over_several_atoms_is_enumerated_and_sampled(builder):
    """The evidence ``not(a and b)`` negates a conjunction, which Klay could not."""
    torch.manual_seed(0)
    result = Solver(SimpleGrounder()).get_query_result(
        tuple(str_to_rules(_CONSTRAINED))
    )

    counted = compile_to_module(result, Compiler())()
    other = compile_to_module(
        result, Compiler(aggregation_builders={"expectation": builder})
    )()

    torch.testing.assert_close(other, counted, atol=0.02, rtol=0)


def test_a_program_is_counted(monkeypatch):
    """The labelling declares each variable's domain, so counting reads its values."""
    pytest.importorskip("pymvsdd")
    import deeplog.circuit.knowledge_compilation.mvsdd as mvsdd
    import deeplog.circuit.knowledge_compilation.sdd as sdd

    calls = []
    for module, name in [(sdd, "compile_sdd"), (mvsdd, "compile_mvsdd")]:
        original = getattr(module, name)
        monkeypatch.setattr(
            module,
            name,
            lambda *args, original=original, **kwargs: (
                calls.append(1) or original(*args, **kwargs)
            ),
        )
    program = str_to_rules(
        "0.6::burglary.\n0.3::earthquake.\nalarm :- burglary.\n"
        "alarm :- earthquake.\n?- alarm."
    )
    result = Solver(SimpleGrounder()).get_query_result(program)

    module = compile_to_module(result, Compiler())

    assert calls == [1]
    torch.testing.assert_close(module(), torch.tensor([[1 - 0.4 * 0.7]]))


def test_a_programs_variables_are_compiled_in_the_compilers_order():
    """The order reaches counting through the compiler the program declares on.

    A probabilistic fact's variable and an annotated disjunction's go by the
    binders the program's atoms are reified with.
    """
    pytest.importorskip("pymvsdd")
    program = str_to_rules(
        "0.6::burglary.\n0.3::earthquake.\n0.2::c(r); 0.5::c(g).\n"
        "alarm :- burglary.\nalarm :- earthquake, c(r).\nalarm :- c(g).\n?- alarm."
    )
    result = Solver(SimpleGrounder()).get_query_result(program)
    given = []

    def backwards(names):
        given.append(names)
        return reversed(names)

    module = compile_to_module(result, Compiler(variable_order=backwards))

    assert given == [(("_burglary",), ("_earthquake",), ("_c(_)",))]
    torch.testing.assert_close(module(), compile_to_module(result, Compiler())())


def test_a_result_without_an_answer_compiles_to_a_module_with_no_column():
    program = tuple(str_to_rules("0.5::n(3).\nt(X) :- n(X), n(4).\n?- t(X)."))
    result = Solver(SimpleGrounder()).get_query_result(program)
    assert result.formulas == {}

    module = compile_to_module(result, Compiler())

    assert list(get_all_symbols(module.get_output_shape())) == []
    assert module().shape == (1, 0)


def test_a_ground_query_without_a_proof_has_probability_zero():
    program = tuple(str_to_rules("0.5::n(3).\nt :- n(4).\nu :- n(3).\n?- t.\n?- u."))
    result = Solver(SimpleGrounder()).get_query_result(program)

    module = compile_to_module(result, Compiler())

    torch.testing.assert_close(module(), torch.tensor([[0.0, 0.5]]))


_SOLVERS = [
    pytest.param(
        lambda program: Solver(SimpleGrounder()).get_query_result(program), id="simple"
    ),
    pytest.param(
        lambda program: Solver(JanusGrounder()).get_query_result(program),
        id="janus",
        marks=pytest.mark.skipif(not JanusGrounder.is_available(), reason="no janus"),
    ),
    pytest.param(
        lambda program: KBestJanusGrounder(5).get_query_result(
            program, evaluator=lambda label: 0.5
        ),
        id="kbest",
        marks=pytest.mark.skipif(not JanusGrounder.is_available(), reason="no janus"),
    ),
]


@pytest.mark.parametrize("solve", _SOLVERS)
@pytest.mark.parametrize(
    "program, expected",
    [
        ("0.5::a. 0.3::a. ?- a.", 0.65),
        ("0.5::a. 0.3::b. a :- b. ?- a.", 0.65),
        ("0.5::a. 0.3::a :- b. b. ?- a.", 0.65),
        ("0.5::a. a. ?- a.", 1.0),
        ("0.2::c(h); 0.8::c(t). 0.5::c(h). ?- c(h).", 0.6),
    ],
    ids=["two facts", "a fact and a rule", "a labeled rule", "a fact", "a disjunction"],
)
def test_each_probabilistic_clause_is_an_independent_cause(solve, program, expected):
    """An atom holds when any clause proves it: ``P(a) = 1 - (1 - 0.5)(1 - 0.3)``."""
    result = solve(tuple(str_to_rules(program)))

    module = compile_to_module(result, Compiler())

    torch.testing.assert_close(module(), torch.tensor([[expected]]))


@pytest.mark.parametrize("solve", _SOLVERS)
@pytest.mark.parametrize(
    "program, expected",
    [
        ("0.5::c. 0.3::a; 0.7::b :- c. ?- a.", 0.15),
        ("0.5::c. 0.3::a; 0.7::b :- c. 0.1::a. ?- a.", 0.235),
        ("c. 0.3::a; 0.7::b :- c. q :- a, b. ?- q.", 0.0),
        ("c(1). c(2). 0.3::a(X); 0.7::b(X) :- c(X). q :- a(1), b(2). ?- q.", 0.21),
    ],
    ids=["a branch", "a branch and a fact", "two branches", "two instances"],
)
def test_a_disjunction_with_a_body_chooses_a_branch_where_its_body_holds(
    solve, program, expected
):
    """``0.3::a; 0.7::b :- c.`` chooses ``a`` or ``b``, never both, once per instance of ``c``."""
    result = solve(tuple(str_to_rules(program)))

    module = compile_to_module(result, Compiler())

    torch.testing.assert_close(module(), torch.tensor([[expected]]))


@pytest.mark.parametrize("solve", _SOLVERS)
@pytest.mark.parametrize(
    "query, expected",
    [("a(1), b(1)", 0.0), ("a(1), b(2)", 0.21)],
    ids=["one instance", "two instances"],
)
def test_a_disjunction_with_variables_chooses_one_branch_per_instance(
    solve, query, expected
):
    """``0.3::a(X); 0.7::b(X).`` makes ``a(1)`` or ``b(1)`` hold, never both."""
    program = f"0.3::a(X); 0.7::b(X). q :- {query}. ?- q."
    result = solve(tuple(str_to_rules(program)))

    module = compile_to_module(result, Compiler())

    torch.testing.assert_close(module(), torch.tensor([[expected]]))


@pytest.mark.parametrize("solve", _SOLVERS)
@pytest.mark.parametrize(
    "program, expected",
    [
        ("b(1). b(2). 0.5::a :- b(X). ?- a.", 0.75),
        ("b(1,1). b(1,2). 0.5::a(X) :- b(X,Y). ?- a(1).", 0.75),
        ("c(1). c(2). 0.3::a; 0.7::b :- c(X). ?- a.", 0.51),
        ("0.4::b(1). 0.4::b(2). 0.5::a :- not(b(X)). ?- a.", 0.18),
    ],
    ids=["a rule", "a head with a variable", "a disjunction", "under a negation"],
)
def test_a_probabilistic_clause_chooses_once_for_each_grounding(
    solve, program, expected
):
    """``0.5::a :- b(X).`` is a choice for each ``b``, as in ProbLog, which gives these values."""
    result = solve(tuple(str_to_rules(program)))

    module = compile_to_module(result, Compiler())

    torch.testing.assert_close(module(), torch.tensor([[expected]]))


@pytest.mark.parametrize("solve", _SOLVERS)
def test_a_labeled_rule_is_proved_by_no_clause_of_the_program_but_its_own(solve):
    """A predicate of the program named ``aux0`` is not the rule's probabilistic fact."""
    program = "aux0(_). 0.5::x(1). 0.3::a(X) :- x(X). ?- a(1)."
    result = solve(tuple(str_to_rules(program)))

    module = compile_to_module(result, Compiler())

    torch.testing.assert_close(module(), torch.tensor([[0.15]]))


@pytest.mark.parametrize("solve", _SOLVERS)
def test_a_neural_fact_and_a_rule_are_independent_causes(solve):
    """``digit(x,0)`` holds when the network says 0 or ``blank(x)`` holds."""
    program = (
        "nn(m, [X], Y, [0..2]) :: digit(X, Y).\n0.5::blank(x).\n"
        "digit(X, 0) :- blank(X).\n?- digit(x, 0)."
    )
    result = solve(tuple(str_to_rules(program)))
    compiler = Compiler(
        atom_builders={
            ("m", 2, "probability"): partial(
                NetworkPredicate, module=torch.nn.Identity(), domain=Domain.of(range(3))
            )
        }
    )

    module = compile_to_module(result, compiler)

    # 1 - (1 - 0.2)(1 - 0.5)
    torch.testing.assert_close(
        module(torch.tensor([[[0.2, 0.3, 0.5]]])), torch.tensor([[0.6]])
    )


def test_a_probabilistic_clause_no_other_clause_proves_keeps_its_atoms():
    """Only a predicate that another clause also proves is given atoms per clause."""
    program = tuple(str_to_rules("0.5::a. 0.3::b. c :- a, b. ?- c."))

    result = Solver(SimpleGrounder()).get_query_result(program)

    assert result.labels == {("a",): ("0.5",), ("b",): ("0.3",)}
