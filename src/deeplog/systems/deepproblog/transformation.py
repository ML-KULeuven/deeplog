#  Copyright (c) 2024-2026. KU Leuven
"""Transformations that rewrite DeepProbLog programs before grounding."""

from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Sequence
from itertools import count
from typing import cast

from deeplog import Symbol
from deeplog import apply_substitution
from deeplog import calculate_mgu
from deeplog import flatten_symbol
from deeplog import get_predicate
from deeplog import get_term_variables
from deeplog.grounding.prolog import RuleType
from deeplog.grounding.prolog import create_rule
from deeplog.grounding.prolog import is_constraint
from deeplog.grounding.prolog import is_fact
from deeplog.grounding.prolog import is_query

from .ad import declare_branches
from .ad import get_ad_branches
from .ad import is_annotated_disjunction
from .parser import create_labeled_atom
from .parser import get_atom
from .parser import get_label


#: The ``(atom, label)`` branches of a probabilistic clause, as written.
type Branches = list[tuple[Symbol, Symbol]]


def remove_labeled_rules(program: Iterable[RuleType]) -> Iterable[RuleType]:
    """Give each probabilistic clause that is no choice as written a choice of its own.

    A probabilistic fact is a choice as written, and so is an annotated
    disjunction without a body whose values hold no variable
    (:func:`~deeplog.systems.deepproblog.ad.declare_branches`). Every other
    probabilistic clause chooses once for each grounding of its variables, as
    in ProbLog: ``p::h :- b.`` becomes the fact ``p::aux(V).`` and the rule
    ``h :- b, aux(V).``, and ``p1::h1; ...; pn::hn :- b.``, with a body or not,
    the disjunction ``p1::aux(V, 0); ...; pn::aux(V, n-1).`` and a rule
    ``hi :- b, aux(V, i).`` for each branch. ``V`` is the variables of the
    clause in the order they first occur in its heads, its labels and its
    body, less those that occur only under a negation, which binds none. Each
    clause gets a predicate ``aux<k>`` of its own, named apart from every name
    in the program. Every other clause is unchanged.
    """
    rules = list(program)
    used = _names(rules)
    fresh = (f"aux{k}" for k in count() if f"aux{k}" not in used)
    for rule in rules:
        branches = list(flatten_symbol(rule[1], ";"))
        if any(get_label(branch) is None for branch in branches):
            yield rule
            continue
        heads = [get_atom(branch) for branch in branches]
        labels = [cast("Symbol", get_label(branch)) for branch in branches]
        if is_fact(rule) and (
            len(heads) == 1
            or not any(map(_is_non_ground, declare_branches(heads)[1].values))
        ):
            yield rule
            continue
        variables = _variables([*heads, *labels, *_outside_negation(rule[2])])
        name = next(fresh)
        values = [()] if len(heads) == 1 else [((str(k),),) for k in range(len(heads))]
        choices = [(name, *variables, *value) for value in values]
        yield create_rule(
            [
                create_labeled_atom(choice, label)
                for choice, label in zip(choices, labels, strict=True)
            ],
            [],
        )
        body = [] if is_fact(rule) else list(flatten_symbol(rule[2], ","))
        for head, choice in zip(heads, choices, strict=True):
            yield create_rule([head], [*body, choice])


def _variables(terms: Iterable[Symbol]) -> list[Symbol]:
    """The variables of ``terms``, each once, in the order they first occur."""
    return list(
        dict.fromkeys(
            variable for term in terms for variable in get_term_variables(term)
        )
    )


def _outside_negation(goal: Symbol) -> Iterable[Symbol]:
    """The literals of the body ``goal`` that are under no ``not``."""
    if len(goal) == 3 and goal[0] in (",", ";"):
        yield from _outside_negation(goal[1])
        yield from _outside_negation(goal[2])
    elif not (len(goal) == 2 and goal[0] == "not"):
        yield goal


def _names(terms: Iterable[Symbol]) -> set[str]:
    """Every name in ``terms``: each functor and each constant."""
    names: set[str] = set()
    stack = list(terms)
    while stack:
        term = stack.pop()
        names.add(cast("str", term[0]))
        stack.extend(cast("tuple[Symbol, ...]", term[1:]))
    return names


def separate_choices(program: Iterable[RuleType]) -> list[RuleType]:
    """Give each probabilistic clause atoms of its own where another clause proves them.

    A probabilistic fact, a neural fact and an annotated disjunction are each a
    choice of their own, and an atom holds when any clause proves it:
    ``0.5::a. 0.3::a.`` makes ``a`` hold with probability 0.65. When a predicate
    also has a clause that is no such choice, a rule or an unlabeled fact, or two
    probabilistic clauses assert a common atom, every probabilistic clause at
    position ``n`` asserts that predicate's atoms as ``p@n`` instead, and a rule
    derives ``p`` from them: ``0.5::a. a :- b.`` becomes
    ``0.5::'a@0'. a :- 'a@0'. a :- b.``. Every other clause is unchanged.
    """
    rules = list(program)
    choices = [_choice(rule) for rule in rules]
    shared = _shared_predicates(rules, choices)
    separated: list[RuleType] = []
    for position, (rule, branches) in enumerate(zip(rules, choices, strict=True)):
        own = {
            predicate: f"{predicate[0]}@{position}"
            for predicate in dict.fromkeys(
                get_predicate(atom) for atom, _ in branches or ()
            )
            if predicate in shared
        }
        if not own:
            separated.append(rule)
            continue
        separated.append(
            create_rule(
                [
                    create_labeled_atom(_asserted_as(atom, own), label)
                    for atom, label in cast("Branches", branches)
                ],
                [],
            )
        )
        for (name, arity), own_name in own.items():
            arguments = [(f"X{index}",) for index in range(1, arity + 1)]
            separated.append(
                create_rule([(name, *arguments)], [(own_name, *arguments)])
            )
    return separated


def _choice(rule: RuleType) -> Branches | None:
    """The branches of ``rule``, if it is a probabilistic fact or disjunction."""
    if is_annotated_disjunction(rule):
        return [
            (get_atom(branch), cast("Symbol", get_label(branch)))
            for branch in get_ad_branches(rule)
        ]
    label = get_label(rule[1]) if is_fact(rule) else None
    return None if label is None else [(get_atom(rule[1]), label)]


def _shared_predicates(
    rules: Sequence[RuleType], choices: Sequence[Branches | None]
) -> set[tuple[str, int]]:
    """The predicates of probabilistic clauses that another clause proves atoms of."""
    defined = {
        get_predicate(rule[1])
        for rule, branches in zip(rules, choices, strict=True)
        if branches is None and not is_query(rule) and not is_constraint(rule)
    }
    asserted: dict[tuple[str, int], list[tuple[int, Symbol]]] = defaultdict(list)
    for position, branches in enumerate(choices):
        for atom, _ in branches or ():
            asserted[get_predicate(atom)].append((position, atom))
    return {
        predicate
        for predicate, atoms in asserted.items()
        if predicate in defined or _overlap(atoms)
    }


def _overlap(atoms: Sequence[tuple[int, Symbol]]) -> bool:
    """Whether two clauses assert a common atom, given ``(position, atom)`` pairs."""
    positions: dict[Symbol, set[int]] = defaultdict(set)
    for position, atom in atoms:
        if not _is_non_ground(atom):
            positions[atom].add(position)
    if any(len(clauses) > 1 for clauses in positions.values()):
        return True
    return any(
        position != other and calculate_mgu(atom, _apart(other_atom)) is not None
        for position, atom in atoms
        if _is_non_ground(atom)
        for other, other_atom in atoms
    )


def _apart(atom: Symbol) -> Symbol:
    """``atom`` with its logical variables renamed apart from any clause's."""
    return apply_substitution(
        atom, {variable: (f"{variable[0]}'",) for variable in get_term_variables(atom)}
    )


def _asserted_as(atom: Symbol, own: dict[tuple[str, int], str]) -> Symbol:
    """``atom``, asserted through the predicate ``own`` gives its predicate, if any."""
    name = own.get(get_predicate(atom))
    return atom if name is None else (name, *atom[1:])


def _is_non_ground(term: Symbol) -> bool:
    """Whether ``term`` contains a logical variable."""
    return next(iter(get_term_variables(term)), None) is not None
