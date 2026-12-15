#  Copyright (c) 2024-2026. KU Leuven
"""What grounding through Janus leaves behind in Prolog."""

import pytest


pytest.importorskip("janus_swi")

import janus_swi as janus

from deeplog.grounding.prolog import JanusGrounder
from deeplog.grounding.prolog import UnknownPredicateException
from deeplog.grounding.prolog import str_to_rules


#: The sum of two digits, which has 19 answers over 100 proofs.
ADDITION = (
    "addition(I1,I2,S) :- between(0,9,N1), between(0,9,N2), "
    "digit(I1,N1), digit(I2,N2), is(S,+(N1,N2)).\n"
    "digit(I,N).\n"
    "?- addition(i1,i2,S)."
)


def _tables() -> int:
    """The number of tables the calling Prolog thread holds."""
    return janus.query_once("aggregate_all(count, current_table(_:_, _), N)")["N"]


def _counting_tables(grounder: JanusGrounder) -> list[int]:
    """Give ``grounder`` the goal ``tables``, which notes the tables held when it is proved."""
    counts: list[int] = []

    def tables():
        counts.append(_tables())
        yield {}

    grounder.add_builtin("tables", 0, tables)
    return counts


def _prove(grounder: JanusGrounder, code: str):
    program = tuple(str_to_rules(code))
    return grounder.ground(program, program[-1][2], {("digit", 2)})


def test_a_proof_leaves_no_table_behind():
    """A proof tables the goals it proves, and drops the tables when it ends.

    Each proof tables its goals under a builder of its own, so a table that
    stayed would be read by no later proof, and would hold what that proof
    built.
    """
    grounder = JanusGrounder()
    during = _counting_tables(grounder)

    answers = _prove(
        grounder, ADDITION.replace("is(S,+(N1,N2)).", "is(S,+(N1,N2)), tables.")
    )

    assert len(answers) == 19
    assert min(during) > 0
    assert _tables() == 0


def test_a_proof_that_fails_leaves_no_table_behind():
    """An error, here after the digits are proved, ends a proof as its answers do."""
    grounder = JanusGrounder()
    during = _counting_tables(grounder)

    with pytest.raises(UnknownPredicateException):
        _prove(
            grounder,
            ADDITION.replace("is(S,+(N1,N2)).", "is(S,+(N1,N2)), tables, odd(S)."),
        )

    assert min(during) > 0
    assert _tables() == 0
