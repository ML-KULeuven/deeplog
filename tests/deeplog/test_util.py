#  Copyright (c) 2024-2026. KU Leuven
import torch

from deeplog.util import bracket_aware_split
from deeplog.util import broadcast_tensors


def test_broadcast_tensors():
    a = torch.tensor([[1]])  # (1, 1)
    b = torch.tensor([[1, 2, 3]])  # (1, 3)
    c = torch.tensor([[[5, 6], [7, 8]]])  # (1, 2, 2)

    a_b, b_b, c_b = broadcast_tensors(a, b, c)

    # Each tensor is expanded along dim 1 to the cartesian product 1*3*2 = 6,
    # with trailing dims preserved.
    assert a_b.shape == (1, 6)
    assert b_b.shape == (1, 6)
    assert c_b.shape == (1, 6, 2)
    torch.testing.assert_close(a_b, torch.tensor([[1, 1, 1, 1, 1, 1]]))
    torch.testing.assert_close(b_b, torch.tensor([[1, 2, 3, 1, 2, 3]]))
    torch.testing.assert_close(
        c_b,
        torch.tensor([[[5, 6], [5, 6], [5, 6], [7, 8], [7, 8], [7, 8]]]),
    )


def test_bracket_aware_split_splits_on_a_separator_outside_brackets():
    assert list(bracket_aware_split("a :- b(c :- d), [e :- f]", " :- ")) == [
        "a",
        "b(c :- d), [e :- f]",
    ]
    assert list(bracket_aware_split("f(a,b),c", ",")) == ["f(a,b)", "c"]


def test_bracket_aware_split_keeps_a_separator_inside_quotes():
    assert list(bracket_aware_split("label('x, y'), b", ",")) == [
        "label('x, y')",
        " b",
    ]
    assert list(bracket_aware_split("q :- label('x :- y')", ":-")) == [
        "q ",
        " label('x :- y')",
    ]
    assert list(bracket_aware_split(r"'it\'s, here', b", ",")) == [
        r"'it\'s, here'",
        " b",
    ]
