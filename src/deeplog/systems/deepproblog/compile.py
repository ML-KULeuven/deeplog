#  Copyright (c) 2024-2026. KU Leuven
"""Compile DeepProbLog engine results into DeepLogModules.

A proof is the expectation of its formula, modelled as the DeepLog paper models
ProbLog: each random atom is reified by a variable of its own. A probabilistic
fact is a two-valued binder, and an annotated disjunction one binder over its
values. The formula's atoms become tests of their binders' values, and its
distribution is the product of the atoms themselves in probability, each
extended with its binder, such as
``burglary(B)`` or ``digit(i1, D)``. What the program's labels say is those
atoms' labelling function, which :func:`compile_to_module` declares to the
compiler for their predicates. A variable whose every value is labelled by the
atom asserting it has no labelling of the program's own: the compiler computes
its factor as it computes any atom, with its builder for it or from an input per
ground atom.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from functools import reduce
from typing import TYPE_CHECKING
from typing import cast

import torch

from deeplog import BOOLEAN
from deeplog import OPEN
from deeplog import PROBABILITY
from deeplog import Aggregation
from deeplog import Atom
from deeplog import BinaryOp
from deeplog import Domain
from deeplog import Symbol
from deeplog import SymTensor
from deeplog import UnaryOp
from deeplog import WrappedModule
from deeplog import apply_substitution
from deeplog import compose_modules
from deeplog import symbol_to_pretty_string
from deeplog import with_structure
from deeplog import without_structure

from .solver import EngineResult


if TYPE_CHECKING:
    from deeplog import AtomBuilder
    from deeplog import Compiler
    from deeplog import DeepLogModule
    from deeplog import FormulaNode


def compile_to_module(result: EngineResult, compiler: Compiler) -> DeepLogModule:
    """Compile an engine result to a DeepLogModule with a column per answer.

    Each of ``result.formulas`` is compiled as the expectation of it under the
    program's labels. With evidence (``result.evidence`` set) each column is the
    posterior ``P(q | e) = E[q ∧ e] / E[e]`` instead, every answer dividing by
    the one expectation of the evidence. ``compiler`` compiles them together,
    declaring the program's variables and their labelling function, and a label
    naming an atom it has a builder for, such as a network's output, is that
    builder's value. Columns are named by the answer atoms; two answers with
    equal proofs still get one column each.

    Raises:
        ValueError: If a random atom whose label is not itself has a predicate
            that already has a builder in ``compiler``, or a label is neither a
            number nor an atom in probability.
    """
    lifting = _Lifting(result)
    queries = [lifting.expectation(formula) for formula in result.formulas.values()]
    if result.evidence is not None:
        evidence = lifting.expectation(result.evidence)
        queries = [lifting.posterior(query, evidence) for query in queries]
    compiler = compiler.declaring(
        {variable.binder: variable.domain for variable in lifting.variables},
        lifting.labelling(compiler),
    )
    return compiler.compile(dict(zip(result.formulas, queries, strict=True)))


@dataclass(frozen=True)
class _Label:
    """A value's probability: a number or an atom's value, or the complement of one."""

    source: float | Symbol
    complement: bool = False


@dataclass(frozen=True, eq=False)
class _Variable:
    """A random variable of the program, and how it is reified.

    ``atoms`` maps each program atom asserting a value to that value, and
    ``labels`` gives each value of ``domain`` its probability, in value order.
    ``factor`` is the atom standing for the variable in the distribution, with
    ``binder`` in the position its value takes.
    """

    binder: Symbol
    domain: Domain
    factor: Symbol
    atoms: dict[Symbol, Symbol]
    labels: tuple[_Label, ...]

    def at(self, value: Symbol) -> Symbol:
        """The factor with ``value`` in the binder's position."""
        return apply_substitution(self.factor, {self.binder: value})

    @property
    def labels_itself(self) -> bool:
        """Whether every value is labelled by the factor at that value."""
        return all(
            not label.complement and label.source == self.at(value)
            for value, label in zip(self.domain.values, self.labels, strict=True)
        )


#: The truth values, which a fact's binder ranges over.
_TRUTH = Domain.of_structure(BOOLEAN)
_TRUE, _FALSE = BOOLEAN.one, BOOLEAN.zero

#: The values, the domain of a factor's arguments other than its binder.
_VALUES = Domain.of_values()


class _Lifting:
    """Lifts a result's proofs into expectations over the program's variables.

    A proof's atoms become tests of their variables' values, and every node it
    makes is interned, so equal proofs become one formula and are compiled once.
    """

    def __init__(self, result: EngineResult) -> None:
        """Read the disjunctions' variables off ``result``; facts are read as reached.

        Raises:
            ValueError: If a disjunction's values have no names, so no atom
                asserts them.
        """
        self._labels = result.labels
        self._variables: dict[Symbol, _Variable] = {}
        binders: set[Symbol] = set()
        for variable, occurrences in result.variables.items():
            (occurrence,) = occurrences
            disjunction = _disjunction(
                variable.name, variable.domain, occurrence, self._labels, binders
            )
            binders.add(disjunction.binder)
            self._add(disjunction)
        #: What each proof node became, by id, beside the node, which keeps its id.
        self._lifted: dict[int, tuple[FormulaNode, FormulaNode]] = {}
        #: Every node made, by what it is made of, which interns it.
        self._made: dict[tuple, FormulaNode] = {}
        #: The binders each node made tests, by node id.
        self._tested: dict[int, frozenset[Symbol]] = {}

    @property
    def variables(self) -> list[_Variable]:
        """Every variable a lifted proof may test."""
        return list({id(v): v for v in self._variables.values()}.values())

    def expectation(self, formula: FormulaNode) -> FormulaNode:
        """The expectation of ``formula`` under the program's labels."""
        body = self._lift(formula)
        key = ("expectation", id(body))
        if key not in self._made:
            self._made[key] = self._expect(body)
        return self._made[key]

    def posterior(self, joint: FormulaNode, evidence: FormulaNode) -> FormulaNode:
        """``joint`` divided by ``evidence``."""
        key = ("posterior", id(joint), id(evidence))
        if key not in self._made:
            self._made[key] = BinaryOp(PROBABILITY.division, joint, evidence)
        return self._made[key]

    def labelling(self, compiler: Compiler) -> dict[tuple[str, int, str], AtomBuilder]:
        """The builder of each factor's predicate: the variables' labelling function.

        A label naming an atom ``compiler`` has a builder for is that builder's
        value, and one it has none for is an input named after the atom. A
        variable that labels itself has no builder here.
        """
        keys: dict[tuple[str, int, str], list[_Variable]] = {}
        for variable in self.variables:
            if variable.labels_itself:
                continue
            key = (variable.factor[0], len(variable.factor) - 1, PROBABILITY.name)
            keys.setdefault(key, []).append(variable)
        return {
            key: partial(_labelling, variables, compiler)
            for key, variables in keys.items()
        }

    def _lift(self, formula: FormulaNode) -> FormulaNode:
        """``formula`` with each atom a test of its variable's value.

        Operands before operators, with an explicit stack: a proof can be a
        chain of disjunctions thousands deep.
        """
        stack: list[tuple[FormulaNode, bool]] = [(formula, False)]
        while stack:
            node, ready = stack.pop()
            if id(node) in self._lifted:
                continue
            if ready:
                self._lifted[id(node)] = (node, self._lifted_node(node))
                continue
            stack.append((node, True))
            match node:
                case UnaryOp(_, operand):
                    stack.append((operand, False))
                case BinaryOp(_, lhs, rhs):
                    stack.extend(((rhs, False), (lhs, False)))
        return self._lifted[id(formula)][1]

    def _lifted_node(self, node: FormulaNode) -> FormulaNode:
        """``node`` lifted, its operands already lifted and interned.

        Raises:
            TypeError: If ``node`` is not an atom or an operator.
        """
        match node:
            case Atom(atom):
                return self._test(atom)
            case UnaryOp(operator, operand):
                lifted = self._lifted[id(operand)][1]
                key = ("unary", operator, id(lifted))
                made = self._made.get(key)
                if made is None:
                    made = self._made[key] = UnaryOp(operator, lifted)
                    self._tested[id(made)] = self._tested[id(lifted)]
                return made
            case BinaryOp(operator, lhs, rhs):
                left = self._lifted[id(lhs)][1]
                right = self._lifted[id(rhs)][1]
                key = ("binary", operator, id(left), id(right))
                made = self._made.get(key)
                if made is None:
                    made = self._made[key] = BinaryOp(operator, left, right)
                    below, above = self._tested[id(left)], self._tested[id(right)]
                    self._tested[id(made)] = below if above <= below else below | above
                return made
        raise TypeError(f"A proof is built of atoms and operators, got {node!r}.")

    def _test(self, atom: Symbol) -> FormulaNode:
        """A random atom's test of its variable's value; a constant as it is."""
        ground = cast("Symbol", atom[1])
        if ground in (_TRUE, _FALSE):
            return self._intern(("atom", atom), frozenset(), lambda: Atom(atom))
        variable = self._variables.get(ground) or self._add(
            _fact(ground, self._labels.get(ground, ground))
        )
        test = with_structure(
            ("=", variable.binder, variable.atoms[ground]), BOOLEAN.name
        )
        return self._intern(
            ("atom", test), frozenset((variable.binder,)), lambda: Atom(test)
        )

    def _intern(
        self, key: tuple, tested: frozenset[Symbol], make: Callable[[], FormulaNode]
    ) -> FormulaNode:
        """The one node for ``key``, testing ``tested``, made the first time."""
        node = self._made.get(key)
        if node is None:
            node = self._made[key] = make()
            self._tested[id(node)] = tested
        return node

    def _expect(self, body: FormulaNode) -> Aggregation:
        """The expectation of the lifted ``body`` over the variables it tests."""
        binders = tuple(sorted(self._tested[id(body)], key=symbol_to_pretty_string))
        if not binders:
            return Aggregation("expectation", (), (), body)
        distribution = reduce(
            partial(BinaryOp, PROBABILITY.product),
            (
                Atom(with_structure(self._variables[binder].factor, PROBABILITY.name))
                for binder in binders
            ),
        )
        return Aggregation("expectation", binders, (distribution,), body)

    def _add(self, variable: _Variable) -> _Variable:
        """Record ``variable`` under its binder and every atom asserting its values."""
        self._variables[variable.binder] = variable
        for atom in variable.atoms:
            self._variables[atom] = variable
        return variable


def _fact(atom: Symbol, label: Symbol) -> _Variable:
    """The variable of the probabilistic fact ``atom``: whether it holds."""
    binder = ("_" + symbol_to_pretty_string(atom),)
    probability = _label(label)
    return _Variable(
        binder,
        _TRUTH,
        (*atom, binder),
        {atom: _TRUE},
        (_Label(probability.source, complement=True), probability),
    )


def _disjunction(
    name: Symbol,
    domain: Domain,
    occurrence: Symbol,
    labels: dict[Symbol, Symbol],
    taken_binders: set[Symbol],
) -> _Variable:
    """The variable of an annotated disjunction: which of its values holds.

    Its factor is the atom asserting a value, with the binder in the value's
    position, or, where the values are unrelated atoms, the variable's name
    extended with the binder. Two disjunctions can share a name and occurrence
    with disjoint domains (``d(1); d(2).`` beside ``d(3); d(4).``); each is a
    variable of its own, so a binder already in ``taken_binders`` names the
    variable's first value to stay distinct.
    """
    atoms = {apply_substitution(occurrence, {OPEN: v}): v for v in domain.values}
    if occurrence == OPEN:
        binder = _unique_binder(
            ("_" + symbol_to_pretty_string(name),), domain, taken_binders
        )
        factor = (*name, binder)
    else:
        binder = _unique_binder(
            ("_" + symbol_to_pretty_string(occurrence),), domain, taken_binders
        )
        factor = apply_substitution(occurrence, {OPEN: binder})
    return _Variable(
        binder,
        domain,
        factor,
        atoms,
        tuple(_label(labels.get(atom, atom)) for atom in atoms),
    )


def _unique_binder(
    binder: Symbol, domain: Domain, taken_binders: set[Symbol]
) -> Symbol:
    """``binder``, or one naming the domain's first value when it is taken."""
    if binder not in taken_binders:
        return binder
    stem = f"{binder[0]}_{symbol_to_pretty_string(domain.values[0])}"
    candidate = (stem,)
    suffix = 2
    while candidate in taken_binders:
        candidate = (f"{stem}_{suffix}",)
        suffix += 1
    return candidate


def _label(label: Symbol) -> _Label:
    """What the program's ``label`` says a probability is.

    Raises:
        ValueError: If ``label`` is an atom in another algebra than probability.
    """
    if len(label) == 3 and label[0] == "_":
        if label[2] != (PROBABILITY.name,):
            raise ValueError(
                f"The label {symbol_to_pretty_string(label)} is not a probability."
            )
        label = label[1]
    if len(label) == 1:
        try:
            return _Label(float(label[0]))
        except (TypeError, ValueError):
            pass
    return _Label(label)


def _labelling(
    variables: Sequence[_Variable],
    compiler: Compiler,
    atoms: Sequence[Symbol],
) -> DeepLogModule:
    """The module labelling the factor atoms ``atoms``.

    A factor atom with a value in its binder's position is labelled by that
    value's label, a column named by the atom. One with its binder there is
    held by its ground atoms, the factor at each value of its variable, so the
    module reads no variable. The module declares the domain of the binder's
    position, its variable's.

    Raises:
        ValueError: If an atom asked for is no variable's factor.
    """
    known: dict[Symbol, tuple[_Variable, int | None]] = {}
    for variable in variables:
        known[variable.factor] = (variable, None)
        for position, value in enumerate(variable.domain.values):
            known[variable.at(value)] = (variable, position)
    factors = [without_structure(atom) for atom in atoms]
    missing = [factor for factor in factors if factor not in known]
    if missing:
        raise ValueError(
            f"{symbol_to_pretty_string(missing[0])} is not the factor of a variable "
            "of this program."
        )
    labels: dict[Symbol, _Label] = {}
    for factor in factors:
        variable, position = known[factor]
        held = range(len(variable.labels)) if position is None else (position,)
        for index in held:
            ground = variable.at(variable.domain.values[index])
            labels.setdefault(
                with_structure(ground, PROBABILITY.name), variable.labels[index]
            )
    table = _Table(list(labels.values()))
    output = SymTensor(list(labels))
    gather = WrappedModule(table, SymTensor(table.inputs), output, name="labelling")
    built = _label_modules(table.label_atoms, compiler)
    return _Labels(
        compose_modules([*built, gather], output) if built else gather,
        {
            factor[1:]: (variable.factor.index(variable.binder) - 1, variable.domain)
            for factor, (variable, _) in known.items()
        },
    )


class _Labels(WrappedModule):
    """Factor atoms' labels, declaring the domain of each binder's position."""

    def __init__(
        self,
        module: DeepLogModule,
        domains: dict[tuple[Symbol, ...], tuple[int, Domain]],
    ) -> None:
        """Wrap ``module``; ``domains`` gives each factor's binder position and domain."""
        super().__init__(
            module,
            module.get_input_shape(),
            module.get_output_shape(),
            name="labelling",
        )
        self._domains = domains

    def domains_of(self, arguments: tuple[Symbol, ...], /) -> tuple[Domain, ...]:
        """The variable's domain at the binder's position, the values elsewhere."""
        position, domain = self._domains[arguments]
        return tuple(
            domain if index == position else _VALUES for index in range(len(arguments))
        )


def _label_modules(atoms: Sequence[Symbol], compiler: Compiler) -> list[DeepLogModule]:
    """A module computing the label ``atoms`` ``compiler`` has builders for."""
    grouped: dict[tuple[str, int, str], list[Symbol]] = {}
    for atom in atoms:
        grouped.setdefault((atom[0], len(atom) - 1, PROBABILITY.name), []).append(
            with_structure(atom, PROBABILITY.name)
        )
    modules = []
    for key, labelled in grouped.items():
        builder = compiler.atom_builder(*key)
        if builder is not None:
            modules.append(builder(labelled))
    return modules


class _Table(torch.nn.Module):
    """Reads each ground factor atom's label off a bank of constants and label columns.

    Its inputs are the label atoms' columns (:attr:`inputs`).
    """

    _sources: torch.Tensor
    _complements: torch.Tensor

    def __init__(self, labels: Sequence[_Label]) -> None:
        """Lay out ``labels``, one output column each."""
        super().__init__()
        sources = list(dict.fromkeys(label.source for label in labels))
        constants = [source for source in sources if not isinstance(source, tuple)]
        atoms = [source for source in sources if isinstance(source, tuple)]
        bank = {source: i for i, source in enumerate([*constants, *atoms])}
        #: The label atoms read as columns.
        self.label_atoms = atoms
        self.inputs = [with_structure(atom, PROBABILITY.name) for atom in atoms]
        #: Held exactly, and made a tensor in the dtype of the values they meet,
        #: or the default dtype where there are none.
        self.constants = constants
        self.register_buffer(
            "_sources", torch.tensor([bank[label.source] for label in labels])
        )
        self.register_buffer(
            "_complements",
            torch.tensor([label.complement for label in labels], dtype=torch.bool),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Each ground factor atom's label, one column each."""
        dtype = (
            values.dtype if values.is_floating_point() else torch.get_default_dtype()
        )
        constants = torch.tensor(self.constants, dtype=dtype, device=values.device)
        bank = torch.cat([constants.expand(values.shape[0], -1), values], dim=1)
        chosen = bank[:, self._sources]
        return torch.where(self._complements, 1 - chosen, chosen)
