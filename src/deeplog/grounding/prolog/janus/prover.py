#  Copyright (c) 2024-2026. KU Leuven
"""Run a prover written as an SWI-Prolog module through Janus."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from deeplog.symbol import Symbol
from deeplog.symbol import apply_substitution
from deeplog.symbol import get_predicate

from ..grounder import Builtin
from ..grounder import UnknownPredicateException


try:
    from janus_swi import PrologError
    from janus_swi import janus

    #: Whether ``janus_swi`` imported, so a :class:`JanusProver` can be built.
    JANUS_AVAILABLE = True
except (ModuleNotFoundError, RuntimeError):
    JANUS_AVAILABLE = False


#: The directory the ``deeplog`` file search path names.
LIBRARY = Path(__file__).parent

#: How many consulted programs stay loaded, the most recently consulted ones.
LOADED_PROGRAMS = 64


class JanusNotAvailableException(Exception):
    """Raised when a Janus prover is built but janus_swi is unavailable."""


class JanusProver:
    """A prover written as an SWI-Prolog module, run through Janus."""

    def __init__(self, module_file: Path):
        """Load the prover in ``module_file``, unless it is loaded already.

        The file is an SWI-Prolog module. It reaches DeepLog's Prolog library
        with ``:- use_module(deeplog(grounding)).``

        Raises:
            JanusNotAvailableException: ``janus_swi`` cannot be imported.
        """
        if not JANUS_AVAILABLE:
            raise JanusNotAvailableException()
        janus.query_once(
            "user:file_search_path(deeplog, Library) -> true"
            " ; assertz(user:file_search_path(deeplog, Library))",
            {"Library": str(LIBRARY)},
        )
        loaded = janus.query_once(
            "use_module(File, []),"
            " absolute_file_name(File, Path, [file_type(prolog), access(read)]),"
            " module_property(Module, file(Path))",
            {"File": str(module_file)},
        )
        if not loaded["truth"]:
            raise ValueError(f"{module_file} defines no Prolog module.")
        self._module: str = loaded["Module"]
        self._builtins: dict[tuple[str, int], Builtin] = {}

    def add_builtin(self, functor: str, arity: int, builtin_function: Builtin) -> None:
        """Make ``functor/arity`` a builtin of the goals this prover runs."""
        self._builtins[(functor, arity)] = builtin_function

    def consult(self, clauses: Iterable[str]) -> str:
        """Load ``clauses``, in order, into a module of their own, and return its name.

        The :data:`~deeplog.grounding.prolog.janus.prover.LOADED_PROGRAMS` most
        recently consulted programs stay loaded, whichever prover consulted
        them, so consulting one of them again loads nothing. A new program takes
        the module of the least recently consulted one once that many are
        loaded, so query a module before consulting as many other programs.
        Loading reports no singleton variables.
        """
        return _PROGRAMS.load("\n".join(clauses))

    def query(
        self, goal: str, bindings: Mapping[str, object]
    ) -> Iterator[dict[str, Any]]:
        """The solutions of ``goal``, run in the prover's module.

        A goal that reaches ``unknown_predicate/1`` raises
        :class:`~deeplog.grounding.prolog.UnknownPredicateException`, one that
        reaches ``non_ground_open_predicate/1`` raises :class:`ValueError`, and
        one that runs out of Prolog's memory, such as its stack limit, raises
        :class:`MemoryError`.
        """
        try:
            yield from janus.query(f"{self._module}:({goal})", dict(bindings))
        except PrologError as err:
            translated = _translate(err)
            if translated is None:
                raise
            raise translated from err

    def _is_builtin(self, functor: str, arity: int) -> bool:
        return (functor, arity) in self._builtins

    def _call_builtin(self, goal: Symbol) -> list[Symbol]:
        return [
            apply_substitution(goal, answer)
            for answer in self._builtins[get_predicate(goal)](*goal[1:])
        ]


class _Programs:
    """The modules consulted programs are loaded in, at most :data:`LOADED_PROGRAMS`.

    A program goes into a module no program is in, or else into the module of
    the least recently consulted one, whose predicates are abolished first, so
    the program finds it as it would a new module.
    """

    def __init__(self) -> None:
        self._loaded: OrderedDict[str, str] = OrderedDict()
        self._free = [
            f"deeplog_program_{index}" for index in reversed(range(LOADED_PROGRAMS))
        ]

    def load(self, text: str) -> str:
        """The module the program ``text`` is loaded in, loading it if it is not."""
        key = hashlib.sha256(text.encode()).hexdigest()
        module = self._loaded.get(key)
        if module is not None:
            self._loaded.move_to_end(key)
            return module
        module = self._free.pop() if self._free else self._loaded.popitem(last=False)[1]
        try:
            _clear(module)
            # On the first line, so the clauses keep their line numbers.
            janus.consult(
                module, data=f":- style_check(-singleton). {text}", module=module
            )
        except BaseException:
            self._free.append(module)
            raise
        self._loaded[key] = module
        return module


def _clear(module: str) -> None:
    """Abolish every predicate ``module`` defines, its clauses and properties alike."""
    predicates = [
        (row["Name"], row["Arity"])
        for row in janus.query(
            "atom_string(Module, ModuleName), current_predicate(Module:_Name/Arity),"
            " functor(_Head, _Name, Arity),"
            " \\+ predicate_property(Module:_Head, imported_from(_)),"
            " atom_string(_Name, Name)",
            {"ModuleName": module},
        )
    ]
    for name, arity in predicates:
        janus.query_once(
            "atom_string(Module, ModuleName), atom_string(Name, NameString),"
            " abolish(Module:Name/Arity)",
            {"ModuleName": module, "NameString": name, "Arity": arity},
        )


_PROGRAMS = _Programs()


def _translate(err: PrologError) -> Exception | None:
    """The Python exception for an error a query throws, if it has one.

    The error is matched as a Prolog term, not read back from its text: the text
    of its context, such as a stack overflow's frames, need not parse.
    """
    error = {"Error": err.term}
    if janus.query_once("Error = error(resource_error(_), _)", error)["truth"]:
        return MemoryError(f"Prolog ran out of memory: {str(err).splitlines()[0]}")
    thrown = janus.query_once(
        "Error = error(_Formal, _), _Formal =.. [_Kind, _Name, Arity],"
        " atom(_Kind), atom(_Name), integer(Arity),"
        " atom_string(_Kind, Kind), atom_string(_Name, Name)",
        error,
    )
    if not thrown["truth"]:
        return None
    predicate = (thrown["Name"], thrown["Arity"])
    if thrown["Kind"] == "unknown_procedure":
        return UnknownPredicateException(f"No clauses known for {predicate}.")
    if thrown["Kind"] == "open_predicate_not_ground":
        return ValueError(
            f"Open predicate instance of {predicate} is not ground "
            "after proving its rule body."
        )
    return None
