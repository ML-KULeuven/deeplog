#  Copyright (c) 2024-2026. KU Leuven
"""Tests for the Circuit class."""

import math
import subprocess
import sys

import pytest
import torch

from deeplog.circuit import Circuit
from deeplog.circuit import knowledge_compile
from deeplog.circuit import transform_circuit
from deeplog.circuit.split import find_cuts


class TestCircuitConstruction:
    """Test circuit construction: leaves, operators, roots."""

    def test_create_circuit_with_structure(self):
        circuit = Circuit("boolean")
        assert circuit.structure.name == "boolean"
        assert len(circuit.leaf_nodes) == 0

    def test_leaf_nodes_are_deduplicated(self):
        circuit = Circuit("boolean")
        node1 = circuit.get_leaf_node(("x",))
        node2 = circuit.get_leaf_node(("x",))
        assert node1 == node2
        assert len(circuit.leaf_nodes) == 1

    def test_a_bare_leaf_is_labelled_with_its_structure_s_name(self):
        """``inner`` and ``("_", inner, (structure name,))`` are one leaf, whichever comes first."""
        circuit = Circuit("boolean")
        wrapped = circuit.get_leaf_node(("_", ("digit", ("i1",)), ("boolean",)))
        bare = circuit.get_leaf_node(("digit", ("i1",)))

        assert wrapped == bare
        assert list(circuit.leaf_nodes) == [("_", ("digit", ("i1",)), ("boolean",))]
        assert circuit.get_leaf_name(bare) == ("digit", ("i1",))

    def test_a_leaf_keeps_the_label_it_is_given(self):
        """A compiler may give the circuit's structure any label: ``fuzzy`` for product."""
        circuit = Circuit("product")
        fuzzy = circuit.get_leaf_node(("_", ("a",), ("fuzzy",)))
        named = circuit.get_leaf_node(("a",))

        assert fuzzy != named
        assert list(circuit.leaf_nodes) == [
            ("_", ("a",), ("fuzzy",)),
            ("_", ("a",), ("product",)),
        ]
        assert list(circuit._reachable_leaves([fuzzy])) == [("_", ("a",), ("fuzzy",))]

    def test_a_lowered_circuit_reads_and_names_its_values_under_their_labels(self):
        circuit = Circuit("product")
        a = circuit.get_leaf_node(("_", ("a",), ("fuzzy",)))
        b = circuit.get_leaf_node(("_", ("b",), ("fuzzy",)))
        root = circuit.get_operator("and")(a, b)

        module = circuit.to_module({root: ("_", ("out",), ("fuzzy",))})

        assert list(module.get_input_shape()) == [
            ("_", ("a",), ("fuzzy",)),
            ("_", ("b",), ("fuzzy",)),
        ]
        assert list(module.get_output_shape()) == [("_", ("out",), ("fuzzy",))]
        torch.testing.assert_close(
            module(torch.tensor([[0.5, 0.4]])), torch.tensor([[0.2]])
        )

    def test_neutral_elements_not_tracked_as_leaves(self):
        circuit = Circuit("boolean")
        circuit.get_leaf_node(("false",))
        circuit.get_leaf_node(("true",))
        circuit.get_leaf_node(("a",))
        # The leaf is exposed under its labelled name.
        assert list(circuit.leaf_nodes.keys()) == [("_", ("a",), ("boolean",))]

    def test_operators_create_new_nodes(self):
        circuit = Circuit("boolean")
        a = circuit.get_leaf_node(("a",))
        b = circuit.get_leaf_node(("b",))
        result = circuit.get_operator("and")(a, b)
        assert result != a and result != b


class TestCircuitToModule:
    """Test circuit.to_module() produces correct outputs."""

    @pytest.mark.parametrize(
        "structure,op,inputs,expected",
        [
            ("boolean", "and", [1.0, 1.0], 1.0),
            ("boolean", "and", [1.0, 0.0], 0.0),
            ("boolean", "or", [0.0, 0.0], 0.0),
            ("boolean", "or", [1.0, 0.0], 1.0),
            ("probability", "times", [0.5, 0.6], 0.3),
            ("probability", "plus", [0.3, 0.4], 0.7),
        ],
    )
    def test_binary_operators(self, structure, op, inputs, expected):
        circuit = Circuit(structure)
        a = circuit.get_leaf_node(("a",))
        b = circuit.get_leaf_node(("b",))
        result = circuit.get_operator(op)(a, b)
        module = circuit.to_module({result: ("result",)})
        output = module(torch.tensor([inputs], dtype=torch.float32))
        assert output[0].item() == pytest.approx(expected, rel=1e-5)

    @pytest.mark.parametrize(
        "structure,op,input_val,expected",
        [
            ("boolean", "not", 1.0, 0.0),
            ("boolean", "not", 0.0, 1.0),
            ("probability", "negate", 0.7, 0.3),
            ("probability", "negate", 0.2, 0.8),
        ],
    )
    def test_unary_operators(self, structure, op, input_val, expected):
        circuit = Circuit(structure)
        x = circuit.get_leaf_node(("x",))
        result = circuit.get_operator(op)(x)
        module = circuit.to_module({result: ("result",)})
        output = module(torch.tensor([[input_val]], dtype=torch.float32))
        assert output[0].item() == pytest.approx(expected, rel=1e-5)

    def test_neutral_elements(self):
        """true AND x = x, false OR x = x."""
        circuit = Circuit("boolean")
        a = circuit.get_leaf_node(("a",))
        true_node = circuit.get_leaf_node(("true",))
        result = circuit.get_operator("and")(a, true_node)
        module = circuit.to_module({result: ("result",)})
        for val in [0.0, 1.0]:
            output = module(torch.tensor([[val]], dtype=torch.float32))
            assert output[0].item() == pytest.approx(val)

    def test_nested_operations(self):
        """(a AND b) OR c."""
        circuit = Circuit("boolean")
        a, b, c = [circuit.get_leaf_node((x,)) for x in "abc"]
        and_op, or_op = circuit.get_operator("and"), circuit.get_operator("or")
        result = or_op(and_op(a, b), c)
        module = circuit.to_module({result: ("result",)})

        test_cases = [
            ([1.0, 1.0, 0.0], 1.0),  # (1 AND 1) OR 0 = 1
            ([0.0, 1.0, 0.0], 0.0),  # (0 AND 1) OR 0 = 0
            ([0.0, 0.0, 1.0], 1.0),  # (0 AND 0) OR 1 = 1
        ]
        for inputs, expected in test_cases:
            output = module(torch.tensor([inputs], dtype=torch.float32))
            assert output[0].item() == pytest.approx(expected)

    def test_a_negated_compound_lowers(self):
        """Not (a and (b or not c)): negation pushed down to the atoms."""
        circuit = Circuit("boolean")
        a, b, c = [circuit.get_leaf_node((x,)) for x in "abc"]
        and_op, or_op = circuit.get_operator("and"), circuit.get_operator("or")
        not_op = circuit.get_operator("not")
        result = not_op(and_op(a, or_op(b, not_op(c))))
        module = circuit.to_module({result: ("result",)})

        rows = torch.tensor(
            [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
        )
        expected = [float(not (x and (y or not z))) for x, y, z in rows.tolist()]
        assert module(rows).flatten().tolist() == expected

    def test_roots_whose_negations_cancel_keep_their_columns(self):
        """Not not a is a: two roots on one node are still two columns."""
        circuit = Circuit("boolean")
        a = circuit.get_leaf_node(("a",))
        not_op = circuit.get_operator("not")
        module = circuit.to_module({not_op(not_op(a)): ("twice",), a: ("once",)})

        torch.testing.assert_close(
            module(torch.tensor([[1.0], [0.0]])), torch.tensor([[1.0, 1.0], [0.0, 0.0]])
        )

    def test_the_negation_of_an_identity_is_the_other(self):
        circuit = Circuit("boolean")
        a = circuit.get_leaf_node(("a",))
        true = circuit.get_leaf_node(("true",))
        result = circuit.get_operator("not")(circuit.get_operator("or")(a, true))
        module = circuit.to_module({result: ("result",)})

        torch.testing.assert_close(
            module(torch.tensor([[1.0], [0.0]])), torch.tensor([[0.0], [0.0]])
        )

    def test_godel_lowers_to_klay_with_its_negations_pushed_down(self):
        """Not (a and (b or not c)), and a implies c, in Gödel logic.

        ``GODEL`` is a De Morgan algebra, so the negations are pushed down to the
        atoms; ``implies`` is cut and applied beside Klay.
        """
        from deeplog.circuit.lower.generic import GenericCircuitModule

        circuit = Circuit("godel")
        a, b, c = [circuit.get_leaf_node((x,)) for x in "abc"]
        and_op, or_op = circuit.get_operator("and"), circuit.get_operator("or")
        not_op, implies = circuit.get_operator("not"), circuit.get_operator("implies")
        result = and_op(not_op(and_op(a, or_op(b, not_op(c)))), implies(a, c))
        module = circuit.to_module({result: ("result",)})

        torch.manual_seed(0)
        x, y, z = torch.rand(16, 3).unbind(dim=1)
        negated = 1 - torch.minimum(x, torch.maximum(y, 1 - z))
        expected = torch.minimum(negated, torch.where(x <= z, 1.0, z))
        assert not any(isinstance(m, GenericCircuitModule) for m in module.modules())
        torch.testing.assert_close(
            module(torch.stack([x, y, z], dim=1)).flatten(), expected
        )

    def test_real_lowers_to_klay(self):
        """Klay's ``real`` semiring is the reals' own sum and product, signs and constants included."""
        from deeplog.circuit.lower.generic import GenericCircuitModule

        circuit = Circuit("real")
        a, b, c = [circuit.get_leaf_node((x,)) for x in "abc"]
        times, plus = circuit.get_operator("times"), circuit.get_operator("plus")
        result = plus(times(a, b), times(c, plus(a, circuit.get_leaf_node(("2.5",)))))
        module = circuit.to_module({result: ("result",)})

        torch.manual_seed(0)
        x, y, z = (3 * torch.randn(16, 3)).unbind(dim=1)
        assert not any(isinstance(m, GenericCircuitModule) for m in module.modules())
        torch.testing.assert_close(
            module(torch.stack([x, y, z], dim=1)).flatten(), x * y + z * (x + 2.5)
        )

    def test_lowering_leaves_the_circuit_as_it_was(self):
        """Pushing negations down adds no node to the circuit, however often it is lowered."""
        circuit = Circuit("boolean")
        a, b = [circuit.get_leaf_node((x,)) for x in "ab"]
        true = circuit.get_leaf_node(("true",))
        and_op, or_op = circuit.get_operator("and"), circuit.get_operator("or")
        result = circuit.get_operator("not")(and_op(a, or_op(b, true)))
        nodes = {node: circuit.operation(node) for node in circuit._graph}

        for _ in range(2):
            circuit.to_module({result: ("result",)})

        assert {node: circuit.operation(node) for node in circuit._graph} == nodes

    @pytest.mark.parametrize(
        "structure,operator,expected",
        [
            ("probability", "plus", 1 - (0.2 + 0.3)),
            ("probability", "times", 1 - 0.2 * 0.3),
            ("logprobability", "plus", math.log(1 - (0.2 + 0.3))),
            ("mpe", "plus", 1 - max(0.2, 0.3)),
        ],
    )
    def test_a_complement_of_a_compound_is_cut_where_de_morgan_does_not_hold(
        self, structure, operator, expected
    ):
        """Klay negates only literals: the operand is lowered, then complemented."""
        circuit = Circuit(structure)
        a, b = [circuit.get_leaf_node((x,)) for x in "ab"]
        negation = circuit.structure.negation
        result = circuit.get_operator(negation)(circuit.get_operator(operator)(a, b))
        module = circuit.to_module({result: ("result",)})

        inputs = torch.tensor([[0.2, 0.3]])
        if structure == "logprobability":
            inputs = inputs.log()
        assert module(inputs).item() == pytest.approx(expected)

    def test_a_complement_of_an_identity_is_cut_where_de_morgan_does_not_hold(self):
        """``negate(1)`` is ``1 - 1``, and ``negate(0)`` is ``1 - 0``."""
        circuit = Circuit("probability")
        a = circuit.get_leaf_node(("a",))
        negate, plus = circuit.get_operator("negate"), circuit.get_operator("plus")
        one, zero = circuit.get_leaf_node(("1",)), circuit.get_leaf_node(("0",))
        module = circuit.to_module(
            {plus(a, negate(one)): ("with_one",), plus(a, negate(zero)): ("with_zero",)}
        )

        torch.testing.assert_close(
            module(torch.tensor([[0.2]])), torch.tensor([[0.2, 1.2]])
        )

    def test_klay_cuts_a_complement_only_where_its_operand_is_no_literal(self):
        """A complement of a leaf, of a constant or of such a complement is Klay's own."""
        circuit = Circuit("probability")
        a, b = [circuit.get_leaf_node((x,)) for x in "ab"]
        negate, plus = circuit.get_operator("negate"), circuit.get_operator("plus")
        literals = plus(negate(negate(a)), negate(circuit.get_leaf_node(("0.25",))))
        compound = negate(plus(a, b))

        assert find_cuts(circuit, [literals], "klay") == set()
        assert find_cuts(circuit, [compound], "klay") == {compound}

    @pytest.mark.parametrize(
        ("structure", "value"),
        [
            ("logprobability", math.log(0.5)),
            ("logprobability", 0.0),
            ("probability", 1.5),
            ("mpe", 1.5),
        ],
    )
    def test_klay_weighs_a_negated_literal_by_the_algebra_s_complement(
        self, structure, value
    ):
        """In value and in gradient, at the edges of the complement too."""
        circuit = Circuit(structure)
        negation = circuit.structure.negation
        negated = circuit.get_operator(negation)(circuit.get_leaf_node(("a",)))
        module = circuit.to_module({negated: ("result",)})
        complement = circuit.structure.get_operator_fn(negation)

        x = torch.tensor([[value]], requires_grad=True)
        torch.testing.assert_close(module(x), complement(x))
        torch.testing.assert_close(
            *torch.autograd.grad(module(x).sum(), x),
            *torch.autograd.grad(complement(x).sum(), x),
        )

    def test_a_literal_at_one_has_a_gradient_in_log_space(self):
        """Its complement is ``-inf``, and the circuit does not read it."""
        circuit = Circuit("logprobability")
        a, b = [circuit.get_leaf_node((x,)) for x in "ab"]
        module = circuit.to_module({circuit.get_operator("times")(a, b): ("result",)})

        x = torch.tensor([[0.0, math.log(0.3)]], requires_grad=True)
        (gradient,) = torch.autograd.grad(module(x).sum(), x)
        assert gradient.tolist() == [[1.0, 1.0]]

    def test_a_negation_de_morgan_cannot_cross_is_cut_in_godel(self):
        """Not (a implies b): the negation stays above the implication, and both are cut."""
        circuit = Circuit("godel")
        a, b = [circuit.get_leaf_node((x,)) for x in "ab"]
        implies = circuit.get_operator("implies")(a, b)
        module = circuit.to_module({circuit.get_operator("not")(implies): ("result",)})

        # a <= b gives 1, else b.
        assert module(torch.tensor([[0.7, 0.3]])).item() == pytest.approx(1 - 0.3)
        assert module(torch.tensor([[0.3, 0.7]])).item() == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "structure,build,inputs,expected",
        [
            (
                "probability",
                lambda op, a, b: op("plus")(op("times")(a, a), op("times")(b, b)),
                [0.3, 0.6],
                0.45,
            ),
            (
                "probability",
                lambda op, a, b: op("plus")(op("times")(op("times")(a, a), b), b),
                [0.3, 0.6],
                0.654,
            ),
            (
                "boolean",
                lambda op, a, b: op("or")(op("and")(a, a), op("and")(b, b)),
                [0.0, 1.0],
                1.0,
            ),
        ],
    )
    def test_a_node_repeating_a_child_keeps_its_own_value(
        self, structure, build, inputs, expected
    ):
        """``a times a`` and ``b times b`` are two nodes, though each repeats a child (#154)."""
        circuit = Circuit(structure)
        a, b = [circuit.get_leaf_node((x,)) for x in "ab"]
        result = build(circuit.get_operator, a, b)
        module = circuit.to_module({result: ("result",)})

        output = module(torch.tensor([inputs], dtype=torch.float32))
        assert output[0].item() == pytest.approx(expected, rel=1e-5)

    @pytest.mark.parametrize("counted", [False, True])
    def test_to_module_input_shape_scoped_to_roots(self, counted):
        """A sub-root compile only takes the leaves reachable from its roots.

        Circuits are shared, so unrelated leaves may coexist in the graph; they
        must not become input slots of a module that cannot use them. True of a
        formula as written and of its knowledge-compiled counterpart, which
        carries the unrelated leaf across too.
        """
        circuit = Circuit("boolean")
        a = circuit.get_leaf_node(("a",))
        b = circuit.get_leaf_node(("b",))
        c = circuit.get_leaf_node(("c",))  # unrelated leaf in the same circuit
        result = circuit.get_operator("and")(a, b)
        structure = "boolean"
        if counted:
            # ``c`` is carried across too, so it stays an unrelated leaf of the
            # circuit being compiled rather than being left behind.
            compiled, compiled_map = knowledge_compile(circuit, [result, c])
            circuit, node_map = transform_circuit(
                compiled, "probability", [compiled_map[result], compiled_map[c]]
            )
            result, structure = node_map[compiled_map[result]], "probability"
        module = circuit.to_module({result: ("result",)})

        assert list(module.get_input_shape()) == [
            ("_", ("a",), (structure,)),
            ("_", ("b",), (structure,)),
        ]
        output = module(torch.tensor([[1.0, 0.0]], dtype=torch.float32))
        assert output[0].item() == pytest.approx(0.0)

    def test_deep_klay_chain_does_not_hit_recursion_limit(self):
        circuit = Circuit("boolean")
        a = circuit.get_leaf_node(("a",))
        result = a
        and_op = circuit.get_operator("and")

        for _ in range(1100):
            result = and_op(result, a)

        module = circuit.to_module({result: ("result",)})
        output = module(torch.tensor([[1.0]], dtype=torch.float32))

        assert output[0].item() == pytest.approx(1.0)


class TestToModuleWithoutRoots:
    """A circuit lowered with no outputs is an empty module, not a crash."""

    @pytest.mark.parametrize("structure", ["probability", "lukasiewicz"])
    def test_to_module_with_no_roots_returns_an_empty_module(self, structure):
        """Klay aborts the process on a circuit with no root, so lower it first.

        Run in a subprocess: on the unfixed code the Klay case ends the
        interpreter instead of failing an assertion.
        """
        script = (
            "from deeplog.circuit import Circuit\n"
            f"module = Circuit({structure!r}).to_module({{}})\n"
            "output = module()\n"
            "print(\n"
            "    module.get_input_shape(),\n"
            "    module.get_output_shape(),\n"
            "    tuple(output.shape),\n"
            ")\n"
        )
        result = subprocess.run(  # noqa: S603 - fixed interpreter and literal script
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "[] [] (1, 0)"


class TestLogProbabilityStructure:
    """Test logprobability semiring operations."""

    def test_times_is_addition_in_log_space(self):
        circuit = Circuit("logprobability")
        a = circuit.get_leaf_node(("a",))
        b = circuit.get_leaf_node(("b",))
        result = circuit.get_operator("times")(a, b)
        module = circuit.to_module({result: ("result",)})

        probs = torch.tensor([[0.6, 0.2]], dtype=torch.float32)
        output = module(torch.log(probs))
        expected = torch.log(torch.tensor(0.6 * 0.2))
        assert output[0].item() == pytest.approx(expected.item(), rel=1e-5)

    def test_plus_is_logsumexp(self):
        circuit = Circuit("logprobability")
        a = circuit.get_leaf_node(("a",))
        b = circuit.get_leaf_node(("b",))
        result = circuit.get_operator("plus")(a, b)
        module = circuit.to_module({result: ("result",)})

        probs = torch.tensor([[0.4, 0.3]], dtype=torch.float32)
        output = module(torch.log(probs))
        expected = torch.log(torch.tensor(0.4 + 0.3))
        assert output[0].item() == pytest.approx(expected.item(), rel=1e-5)


class TestGenericEvaluator:
    """Test the pure-PyTorch fallback for custom operator structures."""

    def _make_fuzzy_circuit(self):
        from deeplog.algebraic import AlgebraicStructure

        fuzzy = AlgebraicStructure(
            name="fuzzy",
            operator_fns={
                "and": lambda a, b: a * b,
                "or": lambda a, b: a + b - a * b,
                "not": lambda x: 1.0 - x,
                "implies": lambda a, b: 1.0 - a + a * b,
            },
        )
        circuit = Circuit(fuzzy)
        return circuit, fuzzy

    def test_implies_operator(self):
        """Fuzzy implication: 1 - a + a*b (LTN-style)."""
        circuit, _ = self._make_fuzzy_circuit()
        a = circuit.get_leaf_node(("a",))
        b = circuit.get_leaf_node(("b",))
        impl = circuit.get_operator("implies")(a, b)
        module = circuit.to_module({impl: ("result",)})

        # implies(1, 0) = 0, implies(0, 0) = 1, implies(0.5, 0.5) = 0.75
        inputs = torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.5, 0.5]])
        out = module(inputs)
        torch.testing.assert_close(out[:, 0], torch.tensor([0.0, 1.0, 0.75]))

    def test_custom_operator_uses_generic_module(self):
        """Circuits with non-klay operators produce a GenericCircuitModule."""
        from deeplog.circuit.lower.generic import GenericCircuitModule

        circuit, _ = self._make_fuzzy_circuit()
        a = circuit.get_leaf_node(("a",))
        b = circuit.get_leaf_node(("b",))
        impl = circuit.get_operator("implies")(a, b)
        module = circuit.to_module({impl: ("result",)})
        assert isinstance(module, GenericCircuitModule)

    def test_generic_and_operator(self):
        """Product t-norm via generic path.

        Even though 'and' is klay-compatible, the fuzzy structure also defines
        'implies' which makes the entire structure klay-incompatible.
        """
        circuit, _ = self._make_fuzzy_circuit()
        a = circuit.get_leaf_node(("a",))
        b = circuit.get_leaf_node(("b",))
        result = circuit.get_operator("and")(a, b)
        module = circuit.to_module({result: ("result",)})

        inputs = torch.tensor([[0.5, 0.4]])
        out = module(inputs)
        torch.testing.assert_close(out[:, 0], torch.tensor([0.2]), atol=1e-5, rtol=1e-5)

    def test_multi_root_output(self):
        """Multiple roots produce a (batch, n_roots) tensor."""
        circuit, _ = self._make_fuzzy_circuit()
        a = circuit.get_leaf_node(("a",))
        b = circuit.get_leaf_node(("b",))
        impl = circuit.get_operator("implies")(a, b)
        conj = circuit.get_operator("and")(a, b)
        module = circuit.to_module({impl: ("impl",), conj: ("conj",)})
        inputs = torch.tensor([[0.5, 0.5]])
        out = module(inputs)
        assert out.shape == (1, 2)
        # implies(0.5, 0.5) = 0.75, and(0.5, 0.5) = 0.25
        torch.testing.assert_close(out[0, 0], torch.tensor(0.75))
        torch.testing.assert_close(out[0, 1], torch.tensor(0.25))

    def test_the_generic_module_reads_its_leaves_in_one_operation(self):
        """Its input reaches the gradient through one node, however many leaves it has."""
        circuit, _ = self._make_fuzzy_circuit()
        a = circuit.get_leaf_node(("a",))
        b = circuit.get_leaf_node(("b",))
        impl = circuit.get_operator("implies")(a, b)
        conj = circuit.get_operator("and")(a, b)
        module = circuit.to_module({impl: ("impl",), conj: ("conj",)})
        inputs = torch.tensor([[0.5, 0.4]], requires_grad=True)

        seen, stack, readers = set(), [module(inputs).grad_fn], 0
        while stack:
            node = stack.pop()
            if node is None or node in seen:
                continue
            seen.add(node)
            feeding = [fn for fn, _ in node.next_functions]
            readers += any(getattr(fn, "variable", None) is inputs for fn in feeding)
            stack.extend(feeding)

        assert readers == 1

    def test_the_nodes_of_a_depth_applying_one_operator_are_one_call(self):
        """A thousand conjunctions of leaves are computed by one call of ``and``."""
        from deeplog.algebraic import AlgebraicStructure

        calls = []

        def conjoin(a, b):
            calls.append(a.shape)
            return a * b

        circuit = Circuit(
            AlgebraicStructure(name="counted", operator_fns={"and": conjoin})
        )
        leaves = [circuit.get_leaf_node((f"x{i}",)) for i in range(40)]
        conjunction = circuit.get_operator("and")
        pairs = [(i % 40, (7 * i + 3) % 40) for i in range(1000)]
        roots = [conjunction(leaves[i], leaves[j]) for i, j in pairs]
        module = circuit.to_module({root: (f"r{k}",) for k, root in enumerate(roots)})
        inputs = torch.rand(2, 40)

        out = module(inputs)

        assert calls == [torch.Size([2, 1000])]
        first, second = zip(*pairs, strict=True)
        torch.testing.assert_close(
            out, inputs[:, list(first)] * inputs[:, list(second)], rtol=0, atol=0
        )

    def test_each_node_has_the_value_of_its_operator_on_its_operands(self):
        """Nodes of several depths read leaves, constants and each other out of order."""
        circuit, _ = self._make_fuzzy_circuit()
        a, b, c = (circuit.get_leaf_node((name,)) for name in ("a", "b", "c"))
        half = circuit.get_leaf_node(("0.5",))
        conjoin, disjoin, negate, implies = (
            circuit.get_operator(name) for name in ("and", "or", "not", "implies")
        )
        ba = conjoin(b, a)
        not_c = negate(c)
        either = disjoin(not_c, conjoin(half, ba))
        top = implies(either, disjoin(a, not_c))
        module = circuit.to_module({top: ("top",), not_c: ("not_c",), ba: ("ba",)})
        inputs = torch.tensor([[0.2, 0.7, 0.4], [0.9, 0.1, 0.6]])
        x, y, z = inputs.unbind(-1)

        out = module(inputs)

        def disjunction(p, q):
            return p + q - p * q

        expected_either = disjunction(1.0 - z, 0.5 * (y * x))
        expected_top = 1.0 - expected_either + expected_either * disjunction(x, 1.0 - z)
        torch.testing.assert_close(
            out, torch.stack([expected_top, 1.0 - z, y * x], dim=-1)
        )

    def test_single_leaf_root_is_pass_through(self):
        """Item C: a circuit whose root is just a leaf compiles to an identity
        — the degenerate case is handled on the circuit side, no special module.
        """
        circuit, _ = self._make_fuzzy_circuit()
        leaf = circuit.get_leaf_node(("a",))
        module = circuit.to_module({leaf: ("a",)})

        x = torch.tensor([[0.3], [0.9]])
        torch.testing.assert_close(module(x), x)

    def test_constant_root_compiles_to_constant_module(self):
        """Item C: a circuit whose root is a numeric constant compiles to a
        constant module (empty input shape), which composes for a batched call
        through construct_transformation just like any other generic module.
        """
        from deeplog import Sequential
        from deeplog.module.reshape import construct_transformation
        from deeplog.shape import SymTensor

        circuit, _ = self._make_fuzzy_circuit()
        # constant_fn resolves the numeric symbol to a constant node.
        const = circuit.get_leaf_node(("1.0",))
        assert circuit._get_node(const).node_type == "constant"
        module = circuit.to_module({const: ("c",)})
        assert module.get_input_shape() == SymTensor([])

        # Directly callable with a (batch, 0) tensor.
        torch.testing.assert_close(module(torch.zeros(3, 0)), torch.ones(3, 1))

        # And composes for a batched input: construct_transformation maps the
        # canonical variables onto the (empty) leaf order, batch flows through.
        canonical = SymTensor([("a",), ("b",)])
        composed = Sequential(
            construct_transformation(canonical, module.get_input_shape()), module
        )
        out = composed(torch.tensor([[0.2, 0.7], [0.1, 0.9]]))
        torch.testing.assert_close(out, torch.ones(2, 1))


class TestModelCountVsAsWritten:
    """The two readings of one graph, and what tells them apart."""

    def test_the_two_readings_agree_on_a_conjunction_of_distinct_leaves(self):
        """A product of distinct literals is the same number either way."""
        inputs = torch.tensor([[0.5, 0.6], [1.0, 0.0], [0.0, 0.0]], dtype=torch.float32)

        as_written = Circuit("probability")
        a = as_written.get_leaf_node(("a",))
        b = as_written.get_leaf_node(("b",))
        product = as_written.get_operator("times")(a, b)
        written = as_written.to_module({product: ("result",)})(inputs)

        boolean = Circuit("boolean")
        x = boolean.get_leaf_node(("a",))
        y = boolean.get_leaf_node(("b",))
        conjunction = boolean.get_operator("and")(x, y)
        counted_circuit, node_map = transform_circuit(
            boolean, "probability", [conjunction]
        )
        counted = counted_circuit.to_module({node_map[conjunction]: ("result",)})(
            inputs
        )

        torch.testing.assert_close(written, counted)

    def test_a_leaf_used_twice_is_where_counting_parts_from_arithmetic(self):
        """``a AND a`` counted is ``a``; ``a * a`` as written is ``a²``.

        Same algebra, same graph — the difference is knowledge compilation, which
        rewrites ``a ∧ a`` to ``a`` before anything reads it as arithmetic. That
        rewrite is the whole content of "this is a model count"; nothing has to
        be recorded on the circuit for it.
        """
        inputs = torch.tensor([[0.8], [0.5], [0.3]], dtype=torch.float32)

        as_written = Circuit("probability")
        a = as_written.get_leaf_node(("a",))
        squared = as_written.to_module(
            {as_written.get_operator("times")(a, a): ("result",)}
        )(inputs)
        torch.testing.assert_close(squared, inputs**2, rtol=1e-5, atol=1e-5)

        boolean = Circuit("boolean")
        x = boolean.get_leaf_node(("a",))
        conjunction = boolean.get_operator("and")(x, x)
        compiled, compiled_map = knowledge_compile(boolean, [conjunction])
        counted_circuit, node_map = transform_circuit(
            compiled, "probability", [compiled_map[conjunction]]
        )

        counted = counted_circuit.to_module(
            {node_map[compiled_map[conjunction]]: ("result",)}
        )(inputs)
        torch.testing.assert_close(counted, inputs, rtol=1e-5, atol=1e-5)


class TestCompiledDtype:
    """A compiled circuit evaluates in its input's dtype, whichever backend runs it.

    Neither backend pins a dtype of its own, so an algebra whose behaviour is
    derived from ``torch.finfo`` — the semifield division floor — sees the dtype
    the caller actually passed.
    """

    @pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.float16])
    def test_klay_preserves_dtype(self, dtype):
        circuit = Circuit("probability")
        a = circuit.get_leaf_node(("a",))
        b = circuit.get_leaf_node(("b",))
        result = circuit.get_operator("times")(a, b)
        module = circuit.to_module({result: ("result",)})

        out = module(torch.tensor([[0.5, 0.25]], dtype=dtype))
        assert out.dtype == dtype
        assert out.item() == pytest.approx(0.125, rel=1e-3)

    @pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.float16])
    def test_klay_preserves_dtype_through_a_prefilled_constant(self, dtype):
        """A numeric constant is a pre-filled input slot, so it is a dtype too."""
        circuit = Circuit("probability")
        a = circuit.get_leaf_node(("a",))
        half = circuit.get_leaf_node(("0.5",))
        result = circuit.get_operator("times")(a, half)
        module = circuit.to_module({result: ("result",)})

        out = module(torch.tensor([[0.25]], dtype=dtype))
        assert out.dtype == dtype
        assert out.item() == pytest.approx(0.125, rel=1e-3)

    @pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
    def test_klay_evaluates_integer_truth_values_in_a_batch(self, dtype):
        circuit = Circuit("boolean")
        a, b = [circuit.get_leaf_node((x,)) for x in "ab"]
        result = circuit.get_operator("or")(a, circuit.get_operator("and")(a, b))
        module = circuit.to_module({result: ("result",)})

        out = module(torch.tensor([[0, 1], [1, 0], [0, 0]], dtype=dtype))
        assert out.dtype == dtype
        assert out.flatten().tolist() == [0, 1, 0]

    @pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.float16])
    def test_generic_preserves_dtype_through_a_constant(self, dtype):
        from deeplog.algebraic import AlgebraicStructure

        fuzzy = AlgebraicStructure(
            name="fuzzy_dtype",
            operator_fns={"implies": lambda a, b: 1.0 - a + a * b},
        )
        circuit = Circuit(fuzzy)
        a = circuit.get_leaf_node(("a",))
        half = circuit.get_leaf_node(("0.5",))
        result = circuit.get_operator("implies")(a, half)
        module = circuit.to_module({result: ("result",)})

        out = module(torch.tensor([[0.5]], dtype=dtype))
        assert out.dtype == dtype
        assert out.item() == pytest.approx(0.75, rel=1e-3)


class TestReachableLeafNames:
    """The leaves-only boundary: the named leaves a set of roots reads."""

    def test_only_leaves_reachable_from_the_roots_are_reported(self):
        """An unrelated atom sharing the circuit stays out of the boundary."""
        circuit = Circuit("boolean")
        b = circuit.get_leaf_node(("=", ("B",), ("true",)))
        e = circuit.get_leaf_node(("=", ("E",), ("true",)))
        circuit.get_leaf_node(("=", ("U",), ("true",)))
        root = circuit.get_operator("or")(b, e)

        assert set(circuit.reachable_leaf_names([root])) == {
            ("_", ("=", ("B",), ("true",)), ("boolean",)),
            ("_", ("=", ("E",), ("true",)), ("boolean",)),
        }

    def test_a_root_that_is_itself_a_leaf_reports_that_leaf(self):
        circuit = Circuit("boolean")
        leaf = circuit.get_leaf_node(("x",))
        assert circuit.reachable_leaf_names([leaf]) == [("_", ("x",), ("boolean",))]

    def test_constants_are_not_part_of_the_boundary(self):
        """A constant carries no leaf name, so nothing feeds it."""
        circuit = Circuit("boolean")
        x = circuit.get_leaf_node(("x",))
        false = circuit.get_leaf_node(("false",))
        root = circuit.get_operator("or")(x, false)

        assert circuit.reachable_leaf_names([root]) == [("_", ("x",), ("boolean",))]
