#  Copyright (c) 2024-2026. KU Leuven
"""Transformations that rewrite DeepProbLog programs before grounding."""

from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Sequence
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

from .ad import get_ad_branches
from .ad import is_annotated_disjunction
from .parser import create_labeled_atom
from .parser import create_labeled_fact
from .parser import get_atom
from .parser import get_label


#: The ``(atom, label)`` branches of a probabilistic clause, as written.
type Branches = list[tuple[Symbol, Symbol]]


def remove_labeled_rules(program: Iterable[RuleType]) -> Iterable[RuleType]:
    """Remove labeled rules from a program by introducing a new probabilistic fact and putting it in the body.

    The aux fact is keyed on the head's arguments plus any variables that
    appear in the label but not in the head (e.g. ``Idx`` in
    ``classifier(Img, Idx) :: class(Img, Class) :- nth0(Idx, ..., Class)``).
    Without those extra variables, the aux fact would unify with the head
    fine, but the label term would still carry unbound variables, and the
    resulting label probability lookup would be ambiguous.
    """
    nr_aux_facts = 0
    for rule in program:
        head = rule[1]
        label = get_label(head) if not is_fact(rule) else None
        if label is not None:
            head = get_atom(head)
            seen: set = set()
            for v in get_term_variables(head):
                seen.add(v)
            extra_label_vars: list = []
            for v in get_term_variables(label):
                if v not in seen:
                    seen.add(v)
                    extra_label_vars.append(v)
            aux_symbol = (f"aux{nr_aux_facts}", *head[1:], *extra_label_vars)
            nr_aux_facts += 1
            aux_fact = create_labeled_fact(aux_symbol, label)
            new_rule = create_rule(
                [head], list(flatten_symbol(rule[2], ",")) + [aux_symbol]
            )
            yield aux_fact
            yield new_rule
        else:
            yield rule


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
