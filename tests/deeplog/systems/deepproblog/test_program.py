#  Copyright (c) 2024-2026. KU Leuven

from deeplog.grounding.prolog import str_to_rule
from deeplog.grounding.prolog import str_to_rules
from deeplog.systems.deepproblog.parser import get_fact_atom
from deeplog.systems.deepproblog.parser import get_fact_label
from deeplog.systems.deepproblog.transformation import remove_labeled_rules


def test_remove_labeled_rules():
    program = (str_to_rule("l::a(X):-x(X)."),)
    expected_program = tuple(
        str_to_rules("""
        l::aux0(X).
        a(X) :- x(X), aux0(X).
    """)
    )

    assert tuple(remove_labeled_rules(program)) == expected_program


def test_a_disjunction_with_a_body_becomes_a_disjunction_and_a_rule_per_branch():
    program = tuple(str_to_rules("0.3::a(X); 0.7::b(X) :- c(X)."))
    expected_program = tuple(
        str_to_rules("""
        0.3::aux0(X, 0); 0.7::aux0(X, 1).
        a(X) :- c(X), aux0(X, 0).
        b(X) :- c(X), aux0(X, 1).
    """)
    )

    assert tuple(remove_labeled_rules(program)) == expected_program


def test_the_fact_of_a_labeled_rule_is_named_apart_from_the_program():
    program = tuple(str_to_rules("aux0(a). 0.3::a(X) :- x(X), aux1."))
    expected_program = tuple(
        str_to_rules("""
        aux0(a).
        0.3::aux2(X).
        a(X) :- x(X), aux1, aux2(X).
    """)
    )

    assert tuple(remove_labeled_rules(program)) == expected_program


def test_the_fact_of_a_labeled_rule_holds_each_variable_its_clause_binds():
    """``Y`` is bound by the body and joins the fact. ``Z``, under a negation, is not."""
    program = tuple(str_to_rules("0.5::a(X) :- b(X, Y), not(c(Y, Z))."))
    expected_program = tuple(
        str_to_rules("""
        0.5::aux0(X, Y).
        a(X) :- b(X, Y), not(c(Y, Z)), aux0(X, Y).
    """)
    )

    assert tuple(remove_labeled_rules(program)) == expected_program


def test_a_disjunction_whose_values_hold_a_variable_gets_a_choice_of_its_own():
    """``c(X, 0); c(X, 1)`` names the two values of ``c(X, _)``. ``a(X); b(X)`` names none."""
    program = tuple(str_to_rules("0.3::a(X); 0.7::b(X). 0.3::c(X, 0); 0.7::c(X, 1)."))
    expected_program = tuple(
        str_to_rules("""
        0.3::aux0(X, 0); 0.7::aux0(X, 1).
        a(X) :- aux0(X, 0).
        b(X) :- aux0(X, 1).
        0.3::c(X, 0); 0.7::c(X, 1).
    """)
    )

    assert tuple(remove_labeled_rules(program)) == expected_program


def test_a_label_survives_the_grounders_parser():
    """DeepProbLog reads its label off the term the plain parser produces.

    There is one parser: ``::`` is a binary term to it, and the DeepProbLog
    reading of that term lives in the accessors, not in a second parser.
    """
    fact = str_to_rule("0.8::coin(c1).")
    assert get_fact_label(fact) == ("0.8",)
    assert get_fact_atom(fact) == ("coin", ("c1",))
