#  Copyright (c) 2024-2026. KU Leuven
"""The top-down walk that lowers constructed formulas to one module.

After construction a formula is lumps (:class:`~deeplog.formula.ast.CircuitNode`)
and the symbolic nodes between them. :meth:`Lowering.lower` lowers formulas into
one module graph, a *level* at a time: everything reachable from them without
passing through an :class:`~deeplog.formula.ast.Aggregation`, the aggregations
included. Every node computes one column: an atom's is named by its symbol, a
cast's by :func:`~deeplog.formula.circuit_node.cast_name`, and every other
node's ``@c<k>`` over the variables free in it, numbered in the order the
lowering names them, one number per distinct node. One handler per AST type
builds the modules computing the columns of every node of that type in the
graph, which are wired by those names, and in which each runs once per forward.

An aggregation's builder lowers what lies beneath it through
:meth:`Lowering.lower`, which starts a module graph of its own.
:func:`~deeplog.formula.lowering.reduction.reduction` instead has its
aggregations' operands lowered into the graph they are in, one level down, so
however deeply aggregations nest, the walk and the module it returns do not
recurse.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Collection
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from functools import cache
from functools import partial
from itertools import product
from typing import TYPE_CHECKING
from typing import assert_never

import torch
from torch import Tensor

from ...module.aggregation_modules import AggregationOpModule
from ...module.deeplog_module import DeepLogModule
from ...module.module_circuit import compose_modules
from ...module.reshape import construct_transformation
from ...module.reshape import reshape
from ...module.wrappers import WrappedModule
from ...shape import SymTensor
from ...shape import get_all_symbols
from ...shape import map_shape
from ...symbol import Symbol
from ...symbol import apply_substitution
from ...symbol import free_variables
from ...symbol import get_args
from ...symbol import get_predicate
from ...symbol import get_term_variables
from ...symbol import is_variable
from ...symbol import retag
from ...symbol import structure_of
from ...symbol import symbol_to_str
from ...symbol import unwrap_structure
from ...symbol import with_structure
from ...variable import Domain
from ...variable import SymbolicDomain
from ..ast import Aggregation
from ..ast import AggregationOp
from ..ast import Atom
from ..ast import BinaryOp
from ..ast import CircuitNode
from ..ast import FormulaNode
from ..ast import Transformation
from ..ast import UnaryOp
from ..ast import children
from ..ast import map_children
from ..ast import operands
from ..ast import subformulas
from ..circuit_node import cast_name
from ..circuit_node import to_module as circuit_to_module
from ..predicates.predicate import Predicate
from .builder_protocols import DeclaresDomains
from .reduction import aggregator
from .reduction import reduction
from .sorts import Sorts


if TYPE_CHECKING:
    from .compiler import Compiler


class Lowering:
    """One compile's walk: lowers constructed formulas top-down, a level at a time.

    An aggregation builder receives the walk, and lowers through :meth:`lower`
    what its method needs, with the domains and builders of its :attr:`compiler`,
    which declares the domain of each binder of the aggregations it builds.

    The walk's handlers mirror the construction factory's eliminators, one per
    AST type, but each receives every node of its type in a module graph,
    unlowered, and the aggregations' those of a level:

    - atoms are computed by their predicate's module, one per predicate;
    - unary and binary operators become the algebra's operator functions, read
      over their operands' columns;
    - aggregations of operands become the algebra's aggregators, one module
      reading all their operands' columns;
    - casts go to the builder registered for their pair of algebras;
    - aggregations go to the builder registered for their operation, one call
      per operation, apart from those where one binds a variable another
      reads free, or two bind one name over different domains; those of an
      operation with no builder are reduced in the module graph they are in
      (:func:`~deeplog.formula.lowering.reduction.reduction`);
    - lumps of one circuit compile into one core, apart from a lump that reads
      another of its circuit through a cast or an aggregation.
    """

    def __init__(self, compiler: Compiler) -> None:
        """Lower with ``compiler``'s domains, algebras and builders."""
        self._compiler = compiler
        self._sorts = Sorts(compiler)
        #: The column of every node named so far, by node id. The node is kept
        #: beside it, so its id is not reused while the walk runs.
        self._columns: dict[int, tuple[FormulaNode, Symbol]] = {}
        #: The number in the column name of every node named ``@c<k>`` so far.
        self._numbers: dict[FormulaNode, int] = {}
        #: The module graph being lowered, while :meth:`lower` runs.
        self._current: _Graph | None = None
        #: While a builder runs, each atom of the formulas of the aggregations
        #: it is given, or of one above them, that no builder computes and that
        #: reads variables they bind, with those variables, computed when a
        #: module graph is lowered for the builder.
        self._bound: Callable[[], dict[Symbol, tuple[Symbol, ...]]] = dict
        #: Each subformula renamed so far, by the subformula and the renaming
        #: of the variables free in it (:meth:`_renamed`).
        self._renames: dict[tuple[FormulaNode, frozenset], FormulaNode] = {}
        #: The names minted for each binder renamed so far, each with the
        #: domain it ranges over.
        self._fresh: dict[Symbol, list[tuple[Symbol, Domain]]] = {}
        #: Each module built for atoms' sorts that is decided whether it labels
        #: them, by id, with itself if it does (:meth:`_label`) and ``None`` if not.
        self._labellers: dict[int, DeepLogModule | None] = {}
        #: The labeller computing each symbol a labeller computes, the first
        #: decided.
        self._labelled: dict[Symbol, DeepLogModule] = {}
        #: The symbols each module reads and holds, by its id. The module is
        #: kept beside them, so its id is not reused.
        self._symbols: dict[int, tuple[DeepLogModule, frozenset, frozenset]] = {}

    @property
    def _graph(self) -> _Graph:
        """The module graph being lowered."""
        assert self._current is not None, "a module graph is lowered"
        return self._current

    @property
    def compiler(self) -> Compiler:
        """The compiler whose domains, algebras and builders this walk lowers with."""
        return self._compiler

    def lower(self, *nodes: FormulaNode) -> DeepLogModule:
        """One module with a column per node, in the order given.

        A variable free in ``nodes`` that the :attr:`compiler` does not declare
        ranges over the domain its arguments there give it, from then on. What
        the module of a predicate reading none of its atoms' variables computes,
        such as a network fed no variable, is an input, which the compile
        computes once, before the formulas that read it.

        Raises:
            ValueError: If two nodes name one column.
        """
        undeclared = {
            variable: domain
            for variable, domain in self._sorts.free(nodes).items()
            if variable not in self._compiler.variables
        }
        if undeclared:
            self._compiler = self._compiler._binding(undeclared)
        graph = _Graph(
            frozenset().union(*map(self._sorts.variables, nodes)), self._bound()
        )
        enclosing, self._current = self._current, graph
        try:
            return self._composed(nodes, graph)
        finally:
            self._current = enclosing

    def _composed(self, nodes: Sequence[FormulaNode], graph: _Graph) -> DeepLogModule:
        """The module graph computing ``nodes``, lowered a level at a time.

        Each level's aggregations are lowered first, and the operands of those
        reduced in the graph are the next level's roots. The nodes of every
        level are then lowered together, by type.
        """
        roots = list(nodes)
        lowered: list[FormulaNode] = []
        vertices: list[DeepLogModule] = []
        seen: set[int] = set()
        pending = roots
        while pending:
            level = [
                node
                for node in subformulas(
                    pending,
                    lambda node: (
                        not isinstance(node, Aggregation) and id(node) not in seen
                    ),
                )
                if id(node) not in seen
            ]
            seen.update(map(id, level))
            lowered += level
            vertices += self._lower_aggregations(_of_type(level, Aggregation))
            pending, graph.pending = graph.pending, []
            roots += pending
        vertices += self._lower_atoms(
            _one_per_column(_of_type(lowered, Atom), self._column)
        )
        vertices += self._lower_circuits(_of_type(lowered, CircuitNode))
        vertices += self._lower_transformations(
            _one_per_column(_of_type(lowered, Transformation), self._column)
        )
        vertices += self._lower_unary_nodes(
            _one_per_column(_of_type(lowered, UnaryOp), self._column)
        )
        vertices += self._lower_binary_nodes(
            _one_per_column(_of_type(lowered, BinaryOp), self._column)
        )
        vertices += self._lower_aggregation_ops(
            _one_per_column(_of_type(lowered, AggregationOp), self._column)
        )
        read = set(get_all_symbols(v.get_input_shape() for v in vertices))
        made = set(get_all_symbols(v.get_output_shape() for v in vertices))
        vertices += [
            self._values(axis)
            for axis in sorted(graph.axes, key=symbol_to_str)
            if axis in read and axis not in made
        ]
        return _compose(vertices, _distinct([self._column(node) for node in nodes]))

    def _lower_roots(self, *nodes: FormulaNode) -> DeepLogModule:
        """:meth:`lower` the formulas of a compile, with the labellers they read in front.

        A labeller runs once, however many aggregations read what it computes
        and however deep. The labellers among the modules built for the sorts
        of ``nodes`` are decided first, so an atom a builder makes later that
        one of them computes is read from it.
        """
        self._sorts.free(nodes)
        for module, atoms in self._sorts.modules():
            self._label(module, atoms)
        main = self.lower(*nodes)
        read = set(get_all_symbols(main.get_input_shape()))
        reading = {id(m) for symbol, m in self._labelled.items() if symbol in read}
        used = [
            m for m in self._labellers.values() if m is not None and id(m) in reading
        ]
        if not used:
            return main
        return compose_modules([*used, main], main.get_output_shape())

    def _labeller(self, node: Atom) -> DeepLogModule | None:
        """The labeller computing ``node`` or its ground atoms, if one does.

        A labeller computing ``node`` itself comes first; else the module built
        for its sorts, if it labels.
        """
        if node.atom in self._labelled:
            return self._labelled[node.atom]
        built = self._sorts.module(node)
        return None if built is None else self._label(*built)

    def _label(
        self, module: DeepLogModule, atoms: frozenset[Symbol]
    ) -> DeepLogModule | None:
        """``module`` if it labels ``atoms``, the atoms it was built for; else ``None``.

        A module labels its atoms when it reads none of their variables, as a
        network fed no variable does: what it computes, an atom or its ground
        atoms, is then the same at every value of every variable, and the
        formula reads it as it reads an atom no builder computes.
        """
        if id(module) not in self._labellers:
            variables = {v for atom in atoms for v in free_variables(atom)}
            labels = not variables & self._reads(module)
            self._labellers[id(module)] = module if labels else None
            if labels:
                for symbol in self._produced(module):
                    self._labelled.setdefault(symbol, module)
        return self._labellers[id(module)]

    def _reads(self, module: DeepLogModule) -> frozenset[Symbol]:
        """The symbols ``module`` reads."""
        return self._symbols_of(module)[1]

    def _produced(self, module: DeepLogModule) -> frozenset[Symbol]:
        """The symbols ``module`` holds among its outputs."""
        return self._symbols_of(module)[2]

    def _symbols_of(
        self, module: DeepLogModule
    ) -> tuple[DeepLogModule, frozenset[Symbol], frozenset[Symbol]]:
        if id(module) not in self._symbols:
            self._symbols[id(module)] = (
                module,
                frozenset(get_all_symbols(module.get_input_shape())),
                frozenset(get_all_symbols(module.get_output_shape())),
            )
        return self._symbols[id(module)]

    def _over(self, node: Aggregation) -> tuple[tuple[Symbol, ...], tuple[Symbol, ...]]:
        """The names of ``node``'s binders in the module graph being lowered, and its operands' columns there.

        The operands are lowered into that graph, one level down, each with an
        axis for every binder free in it. A binder keeps its name unless the
        graph is given a value of that name per row, or reduces another binder of
        that name over another domain; then the operands are lowered with it
        renamed (:meth:`_axis`).
        """
        graph = self._graph
        domains = self._sorts.binders(node)
        names = {binder: self._axis(binder, domains[binder]) for binder in node.binders}
        renaming = {binder: name for binder, name in names.items() if binder != name}
        lowered = [self._renamed(o, renaming) for o in (node.child, *node.params)]
        graph.pending += lowered
        return tuple(names.values()), tuple(map(self._column, lowered))

    def _height(self, node: FormulaNode) -> int:
        """The number of nodes sharing a module on the longest path down from ``node``, itself included.

        Lumps, aggregations and aggregations of operands share a module with
        others of their kind. One that reaches another is the higher of the
        two, so a module whose nodes have one height never reads what it
        computes.
        """
        heights = self._graph.heights
        for below in subformulas([node], lambda other: id(other) not in heights):
            if id(below) not in heights:
                shares = isinstance(below, CircuitNode | Aggregation | AggregationOp)
                heights[id(below)] = shares + max(
                    (heights[id(child)] for child in children(below)), default=0
                )
        return heights[id(node)]

    def _axis(self, binder: Symbol, domain: Domain) -> Symbol:
        """The name ``binder``, over ``domain``, has as an axis of the module graph being lowered.

        It is ``binder``, or else the first name minted for ``binder`` over
        ``domain`` the graph does not give another meaning, or else a new one,
        ``binder@k``.
        """
        graph = self._graph
        minted = self._fresh.setdefault(binder, [])
        for name in (binder, *(name for name, over in minted if over == domain)):
            if name not in graph.free and graph.axes.get(name, domain) == domain:
                graph.axes[name] = domain
                return name
        name = (f"{symbol_to_str(binder)}@{len(minted) + 2}",)
        minted.append((name, domain))
        graph.axes[name] = domain
        return name

    def _renamed(
        self, node: FormulaNode, renaming: dict[Symbol, Symbol]
    ) -> FormulaNode:
        """``node``, each variable ``renaming`` maps that is free in it renamed.

        A subformula is renamed once for each renaming of the variables free in
        it, so the renamed formula shares what the formula shares.
        """

        def scoped(below: FormulaNode, pairs: frozenset) -> frozenset:
            free = self._sorts.variables(below)
            return frozenset(pair for pair in pairs if pair[0] in free)

        top = scoped(node, frozenset(renaming.items()))
        stack = [(node, top, False)]
        while stack:
            below, pairs, ready = stack.pop()
            if (below, pairs) in self._renames:
                continue
            if not pairs:
                self._renames[below, pairs] = below
                continue
            if isinstance(below, Aggregation):
                pairs_within = frozenset(p for p in pairs if p[0] not in below.binders)
            else:
                pairs_within = pairs
            within = {child: scoped(child, pairs_within) for child in children(below)}
            if not ready:
                stack.append((below, pairs, True))
                stack.extend((child, inner, False) for child, inner in within.items())
                continue
            if isinstance(below, Atom):
                bare = apply_substitution(unwrap_structure(below.atom), dict(pairs))
                renamed: FormulaNode = Atom(retag(bare, below.atom))
            else:
                done = {child: self._renames[child, w] for child, w in within.items()}
                renamed = map_children(below, done.__getitem__)
            self._renames[below, pairs] = renamed
        return self._renames[node, top]

    def _domain(self, variable: Symbol) -> Domain:
        """The domain ``variable`` ranges over in the module graph being lowered."""
        axes = self._graph.axes
        return axes[variable] if variable in axes else self._compiler.domain(variable)

    def _values(self, binder: Symbol) -> DeepLogModule:
        """The module giving ``binder``'s values along its axis, as its domain enumerates them."""
        values = self._domain(binder).as_tensor()
        return WrappedModule(
            partial(_spread, values), SymTensor([]), SymTensor([binder]), name="values"
        )

    def _column(self, node: FormulaNode) -> Symbol:
        """The column ``node`` computes, naming it and the nodes beneath it first if it is unnamed.

        Naming builds nothing, so an operand an aggregation's builder did not
        lower is named too, since the aggregation's column varies with the
        variables free in it. The nodes are named children first, so each is
        named from named children.
        """
        if id(node) not in self._columns:
            for below in subformulas(
                [node], lambda below: id(below) not in self._columns
            ):
                if id(below) not in self._columns:
                    self._columns[id(below)] = (below, self._name(below))
        return self._columns[id(node)][1]

    def _name(self, node: FormulaNode) -> Symbol:
        """The column ``node`` computes, named from the ``_column`` of each child.

        An atom's column is its symbol and a cast's the cast of its operand's.
        Any other is ``@c<k>`` over the variables free in what it reads, those an
        aggregation binds left out, labelled with its algebra: an aggregation's
        own, a lump's its circuit's, and an operator's that of its operands.

        Raises:
            NotImplementedError: If the formula gives an aggregation no algebra.
            ValueError: If an operator's operands are values of different
                algebras.
        """
        bound: tuple[Symbol, ...] = ()
        match node:
            case Atom(atom):
                return atom
            case Transformation(structure, child):
                return cast_name(structure, self._column(child))
            case CircuitNode():
                structure = node.structure
                read = [self._column(fed) for _, fed in node.boundary]
            case Aggregation(operation, bound, params, child):
                structure = node.structure
                if structure is None:
                    raise NotImplementedError(
                        f"The {operation!r} aggregation over {child!r} is a value "
                        "of no algebra: its formula gives it none."
                    )
                read = [self._column(operand) for operand in (child, *params)]
            case UnaryOp(operator) | BinaryOp(operator) | AggregationOp(operator):
                read = [self._column(operand) for operand in operands(node)]
                structure = _shared_structure(operator, read)
            case _:
                assert_never(node)
        variables = dict.fromkeys(
            v for column in read for v in free_variables(column) if v not in bound
        )
        number = self._numbers.setdefault(node, len(self._numbers))
        return with_structure((f"@c{number}", *variables), structure)

    # -- One handler per AST type ---------------------------------------------

    def _lower_atoms(self, atoms: list[Atom]) -> list[DeepLogModule]:
        """Compute every atom, one module per predicate.

        A builder's module holds each atom it is given, by name, anywhere among
        its outputs and in any shape, so a network whose rows give several atoms
        runs once for them. It may hold an atom's ground atoms in its place, at
        the variables of the atom it does not read, and the atom is then read
        from them at those variables' values (:meth:`_ground`). The module
        built for the atoms' sorts computes them where it was built for them
        alone; else the builder is called for them. An atom a labeller computes
        is an input, and one whose ground atoms it computes is read from them
        (:meth:`_label`). An atom with no builder, a baked constant among them,
        is an input of the module the walk returns, or, where it reads
        variables an aggregation binds, its ground atoms are
        (:class:`~deeplog.formula.lowering.compiler.Compiler`). A variable whose
        named domain is part of its argument's reaches the predicate as a
        position in the argument's (:meth:`_translated`).

        The symbols the atoms of one predicate give an argument position share
        that position's input tensor, so they must share a feature shape.

        Raises:
            ValueError: If an atom carries no structure label, or a builder's
                module holds neither an atom it was given nor its ground atoms.
            NotImplementedError: If a module other than a predicate reads a
                variable over part of its argument's named domain.
        """
        builders = self._compiler._atom_builders
        graph = self._graph
        axes = frozenset(graph.axes)
        grouped: dict[tuple, dict[Symbol, Atom]] = {}
        modules: list[DeepLogModule] = []
        for node in atoms:
            structure = structure_of(node.atom)
            if structure is None:
                raise ValueError(f"Invalid atom: {node.atom}")
            if (labeller := self._labeller(node)) is not None:
                if node.atom not in self._labelled:
                    held = self._holding(labeller, [node.atom])
                    modules.append(self._ground(node.atom, held[node.atom]))
                continue
            key = (
                *get_predicate(unwrap_structure(node.atom)),
                structure,
                frozenset(free_variables(node.atom)) & axes,
            )
            if key[:3] in builders:
                grouped.setdefault(key, {})[node.atom] = node
            elif read := _joined(
                graph.bound.get(node.atom, ()),
                _read(unwrap_structure(node.atom), axes),
            ):
                modules.append(self._ground(node.atom, read))
        for key, members in grouped.items():
            module = self._built(key[:3], list(members.values()))
            held = self._holding(module, list(members))
            modules.append(self._translated(module, list(members)))
            modules += [
                self._ground(atom, variables) for atom, variables in held.items()
            ]
        return modules

    def _built(self, key: tuple, atoms: list[Atom]) -> DeepLogModule:
        """The module computing ``atoms``, of the predicate ``key``.

        It is the module built for their sorts where it was built for them
        alone, and the builder's for them otherwise.
        """
        built = self._sorts.module(atoms[0])
        if built is not None and built[1] == {node.atom for node in atoms}:
            return built[0]
        return self._compiler._atom_builders[key]([node.atom for node in atoms])

    def _holding(
        self, module: DeepLogModule, atoms: list[Symbol]
    ) -> dict[Symbol, tuple[Symbol, ...]]:
        """Each of ``atoms`` ``module`` holds by its ground atoms, with their variables.

        Those are the variables of the atom ``module`` does not read, in the
        order the atom's arguments give them.

        Raises:
            ValueError: If ``module`` holds an atom neither by name nor by its
                ground atoms.
        """
        produced = self._produced(module)
        read = self._reads(module)
        held: dict[Symbol, tuple[Symbol, ...]] = {}
        for atom in atoms:
            if atom in produced:
                continue
            held[atom] = tuple(
                dict.fromkeys(
                    variable
                    for argument in get_args(unwrap_structure(atom))
                    for variable in get_term_variables(argument)
                    if variable not in read
                )
            )
        if missing := [
            atom
            for atom, variables in held.items()
            if not set(self._ground_atoms(atom, variables) or [atom]) <= produced
        ]:
            functor, arity = get_predicate(unwrap_structure(missing[0]))
            raise ValueError(
                f"The builder for {functor}/{arity} in "
                f"{structure_of(missing[0])!r} returned a module holding no "
                f"{', '.join(map(symbol_to_str, missing))}; it holds "
                f"{module.get_output_shape()}. A builder's module holds each atom "
                "it is given among its outputs, or its ground atoms at the "
                "variables it does not read."
            )
        return held

    def _translated(self, module: DeepLogModule, atoms: list[Symbol]) -> DeepLogModule:
        """``module``, reading each variable it reads over part of its argument's named domain there.

        A variable is fed its value's position in its own domain; where its
        argument's sort is a larger named domain, the position is translated
        into that domain's before ``module`` reads it.

        Raises:
            NotImplementedError: If ``module`` is not a predicate and needs a
                translation, since which input an argument is is a predicate's.
            ValueError: If one input of ``module`` needs two translations.
        """
        if not isinstance(module, DeclaresDomains):
            return module
        read = set(get_all_symbols(module.get_input_shape()))
        tables: dict[tuple[int, int], torch.Tensor] = {}
        for atom in atoms:
            arguments = get_args(unwrap_structure(atom))
            for index, (argument, sort) in enumerate(
                zip(arguments, module.domains_of(arguments), strict=True)
            ):
                if (
                    not is_variable(argument)
                    or argument not in read
                    or not isinstance(sort, SymbolicDomain)
                ):
                    continue
                own = self._domain(argument)
                if own == sort:
                    continue
                if not isinstance(module, Predicate):
                    raise NotImplementedError(
                        f"{symbol_to_str(atom)} reads {symbol_to_str(argument)} "
                        "over part of its argument's domain, which only a "
                        "Predicate can be fed translated."
                    )
                key = module._input_of(argument, index)
                table = torch.tensor([sort.index(value) for value in own.values])
                if key in tables and not torch.equal(tables[key], table):
                    raise ValueError(
                        f"{symbol_to_str(argument)} is read over two domains at "
                        f"argument {index + 1} of {module}."
                    )
                tables[key] = table
        return _Translated(module, tables) if tables else module

    def _ground(self, atom: Symbol, binders: tuple[Symbol, ...]) -> DeepLogModule:
        """The module reading ``atom`` from its ground atoms at its ``binders``' values.

        A binder the module graph reduces gives the atom its axis; for each other,
        an input gives its value per row, a named value as its position in its
        domain and a number as itself, and the atom is read at that value. The
        ground atoms are the last input (:meth:`_ground_atoms`).

        Raises:
            ValueError: If a binder's domain does not write its values, so the
                ground atoms have no names.
        """
        ground = self._ground_atoms(atom, binders)
        if ground is None:
            raise ValueError(
                f"{symbol_to_str(atom)} has no builder and reads a variable of "
                f"{', '.join(map(symbol_to_str, binders))} whose values have no "
                "names, so it has no ground atoms to read; register a builder for "
                f"{'/'.join(map(str, get_predicate(unwrap_structure(atom))))} "
                f"in {structure_of(atom)!r}."
            )
        domains = [self._domain(binder) for binder in binders]
        reduced = self._graph.axes
        given = tuple(binder for binder in binders if binder not in reduced)
        axes = tuple(v for v in free_variables(atom) if v in reduced and v in binders)
        return WrappedModule(
            partial(
                _look_up,
                tuple(map(len, domains)),
                tuple(
                    None if isinstance(domain, SymbolicDomain) else domain.as_tensor()
                    for domain, binder in zip(domains, binders, strict=True)
                    if binder in given
                ),
                tuple(binders.index(binder) for binder in given),
                tuple(binders.index(binder) for binder in axes),
            ),
            (*(SymTensor([binder]) for binder in given), SymTensor(ground)),
            SymTensor([atom]),
            name="ground",
        )

    def _ground_atoms(
        self, atom: Symbol, variables: tuple[Symbol, ...]
    ) -> list[Symbol] | None:
        """``atom`` at each combination of ``variables``' values, the last changing fastest.

        A value is substituted as its domain writes it
        (:attr:`~deeplog.variable.Domain.values`). ``None`` if a variable's
        domain does not write its values.
        """
        try:
            names = [self._domain(variable).values for variable in variables]
        except ValueError:
            return None
        bare = unwrap_structure(atom)
        return [
            retag(
                apply_substitution(bare, dict(zip(variables, values, strict=True))),
                atom,
            )
            for values in product(*names)
        ]

    def _lower_unary_nodes(self, nodes: list[UnaryOp]) -> list[DeepLogModule]:
        """Apply each operator's function to its operand's column."""
        return [
            self._operator(
                node.operator, self._column(node), self._column(node.operand)
            )
            for node in nodes
        ]

    def _lower_binary_nodes(self, nodes: list[BinaryOp]) -> list[DeepLogModule]:
        """Apply each operator's function to its operands' columns.

        ``divide`` is not special here: a :class:`~deeplog.algebraic.Semifield`
        defines it like any other operator.
        """
        return [
            self._operator(
                node.operator,
                self._column(node),
                self._column(node.lhs),
                self._column(node.rhs),
            )
            for node in nodes
        ]

    def _lower_aggregation_ops(self, nodes: list[AggregationOp]) -> list[DeepLogModule]:
        """Aggregate each node's operands' columns with its algebra's aggregator.

        Nodes over the same variables and of one height (:meth:`_height`) share
        a module.

        Raises:
            NotImplementedError: If a node's algebra has no aggregator for its
                operation.
        """
        axes = frozenset(self._graph.axes)
        groups: dict[tuple, list[AggregationOp]] = {}
        for node in nodes:
            over = frozenset(free_variables(self._column(node))) & axes
            groups.setdefault((self._height(node), over), []).append(node)
        modules = []
        for members in groups.values():
            inputs = list(
                dict.fromkeys(
                    self._column(o) for node in members for o in node.operands
                )
            )
            position = {column: index for index, column in enumerate(inputs)}
            modules.append(
                AggregationOpModule(
                    inputs,
                    [
                        (
                            self._column(node),
                            aggregator(node, self._compiler),
                            [position[self._column(o)] for o in node.operands],
                        )
                        for node in members
                    ],
                )
            )
        return modules

    def _lower_transformations(
        self, nodes: list[Transformation]
    ) -> list[DeepLogModule]:
        """Cast each source column with the builder for its pair of algebras.

        Raises:
            NotImplementedError: If no cast is registered for the pair.
        """
        vertices = []
        for node in nodes:
            source = self._column(node.child)
            pair = (_structure(source, "cast"), node.structure)
            builder = self._compiler._transformation_builder(*pair)
            if builder is None:
                raise NotImplementedError(
                    f"no cast from {pair[0]!r} to {pair[1]!r}; registered: "
                    f"{sorted(self._compiler._transformation_builders)}."
                )
            module = builder(SymTensor([source]))
            vertices.append(_named(module, self._column(node), f"The {pair} cast"))
        return vertices

    def _lower_aggregations(self, nodes: list[Aggregation]) -> list[DeepLogModule]:
        """Build each aggregation's module.

        The aggregations go to the builder registered for their operation, one
        call per operation and set of them whose variables agree
        (:meth:`_aggregate`, :meth:`_agreeing`).
        """
        operations: dict[str, list[Aggregation]] = {}
        for node in nodes:
            operations.setdefault(node.operation, []).append(node)
        return [
            vertex
            for operation, members in operations.items()
            for agreeing in self._agreeing(members)
            for vertex in self._aggregate(operation, agreeing)
        ]

    def _agreeing(self, nodes: list[Aggregation]) -> list[list[Aggregation]]:
        """``nodes``, in order, in sets whose variables agree.

        No node of a set binds a variable another reads free, or a name another
        binds over another domain.
        """
        sets: list[tuple[list[Aggregation], dict[Symbol, Domain], set[Symbol]]] = []
        for node in nodes:
            binds = self._sorts.binders(node)
            reads = self._sorts.variables(node)
            for members, bound, free in sets:
                if (
                    reads.isdisjoint(bound)
                    and free.isdisjoint(binds)
                    and all(
                        bound.get(b, domain) == domain for b, domain in binds.items()
                    )
                ):
                    members.append(node)
                    bound.update(binds)
                    free.update(reads)
                    break
            else:
                sets.append(([node], dict(binds), set(reads)))
        return [members for members, _, _ in sets]

    def _lower_circuits(self, lumps: list[CircuitNode]) -> list[DeepLogModule]:
        """Compile the lumps of each circuit into one core.

        Lumps of one circuit, over the same variables and of one height
        (:meth:`_height`), share a core. A core reads each leaf of its lumps at
        the column of the child that feeds it.
        """
        axes = frozenset(self._graph.axes)
        groups: dict[tuple, dict[Symbol, CircuitNode]] = {}
        feeds: dict[tuple, dict[Symbol, Symbol]] = {}
        for lump in lumps:
            over = frozenset(free_variables(self._column(lump))) & axes
            key = (id(lump.circuit), self._height(lump), over)
            groups.setdefault(key, {}).setdefault(self._column(lump), lump)
            fed = feeds.setdefault(key, {})
            for leaf, child in lump.boundary:
                column = fed.setdefault(leaf, self._column(child))
                assert column == self._column(child), "one core feeds a leaf once"
        return [
            _fed(circuit_to_module(*group.values(), names=tuple(group)), feeds[key])
            for key, group in groups.items()
        ]

    # -- What the handlers share ----------------------------------------------

    def _operator(
        self, operator: str, column: Symbol, *operands: Symbol
    ) -> DeepLogModule:
        """The module applying ``operator``'s function to the ``operands`` columns.

        The operator function comes from the operands' algebra
        (:attr:`~deeplog.algebraic.AlgebraicStructure.operator_fns`).

        Raises:
            NotImplementedError: If the algebra does not define ``operator``.
        """
        algebra = self._compiler.algebra(_shared_structure(operator, operands))
        operator_fn = algebra.get_operator_fn(operator)
        if operator_fn is None:
            raise NotImplementedError(
                f"structure {algebra.name!r} has no operator {operator!r}; "
                f"available: {sorted(algebra.operators)}."
            )
        inputs = tuple(SymTensor([operand]) for operand in operands)
        return WrappedModule(
            operator_fn,
            inputs[0] if len(inputs) == 1 else inputs,
            SymTensor([column]),
            name=operator,
        )

    def _aggregate(
        self, operation: str, nodes: list[Aggregation]
    ) -> list[DeepLogModule]:
        """The vertices computing ``nodes``, from the builder registered for ``operation``, or by reduction.

        An aggregation other than an expectation needs an aggregator in its
        algebra, whichever builder computes it. Each module the builder reports
        becomes a vertex computing the columns of the nodes it serves, under the
        names the walk gives them, and none of its other columns. While the
        builder runs, the :attr:`compiler` declares the domain of each of the
        nodes' binders and of each variable the module graph reduces, and in
        what it lowers, an atom that no builder computes and that reads one of
        them, or a variable bound above, lowers to its ground atoms
        (:meth:`_ground`).

        Raises:
            NotImplementedError: If an algebra has no aggregator for
                ``operation``.
            ValueError: If the builder reports other than one column per node,
                a column its module does not compute, or a column labelled
                with other than its node's algebra.
        """
        if operation != "expectation":
            for node in nodes:
                aggregator(node, self._compiler)
        builder = self._compiler._aggregation_builders.get(operation, reduction)
        domains = {
            binder: domain
            for node in nodes
            for binder, domain in self._sorts.binders(node).items()
        }
        graph = self._graph
        enclosing = self._compiler, self._bound
        self._compiler = self._compiler._binding({**graph.axes, **domains})
        self._bound = cache(
            partial(
                self._reading,
                graph.bound,
                (*graph.axes, *domains),
                [operand for node in nodes for operand in operands(node)],
            )
        )
        try:
            reports = list(builder(nodes, self))
        finally:
            self._compiler, self._bound = enclosing
        if len(reports) != len(nodes):
            raise ValueError(
                f"The {operation!r} builder reported {len(reports)} columns for "
                f"{len(nodes)} aggregations; it reports one per aggregation."
            )
        served: dict[int, tuple[DeepLogModule, dict[Symbol, Symbol]]] = {}
        outputs: dict[int, list[Symbol]] = {}
        for node, (module, index) in zip(nodes, reports, strict=True):
            if id(module) not in outputs:
                outputs[id(module)] = list(get_all_symbols(module.get_output_shape()))
            source = _reported_column(outputs[id(module)], index, operation)
            name = self._column(node)
            if structure_of(source) != structure_of(name):
                raise ValueError(
                    f"The {operation!r} builder reported the column {source!r} for "
                    f"an aggregation whose formula makes it a value of "
                    f"{structure_of(name)!r}. A builder computes an aggregation "
                    "in its formula's algebra; to aggregate in another, cast the "
                    "body into it."
                )
            served.setdefault(id(module), (module, {}))[1].setdefault(name, source)
        return [_renamed(module, names) for module, names in served.values()]

    def _reading(
        self,
        bound: dict[Symbol, tuple[Symbol, ...]],
        binders: Sequence[Symbol],
        formulas: Sequence[FormulaNode],
    ) -> dict[Symbol, tuple[Symbol, ...]]:
        """``bound``, joined by the atoms of ``formulas`` that read ``binders``.

        Only atoms no builder computes are kept, each with the binders it
        reads, those it is kept with in ``bound`` included. The walk enters
        aggregations in ``formulas``, which ``binders`` still bind.
        """
        joined = dict(bound)
        builders = self._compiler._atom_builders
        for below in subformulas(formulas):
            if not isinstance(below, Atom):
                continue
            bare = unwrap_structure(below.atom)
            key = (*get_predicate(bare), structure_of(below.atom))
            read = _read(bare, binders)
            if read and key not in builders:
                joined[below.atom] = _joined(joined.get(below.atom, ()), read)
        return joined


def _joined(first: tuple[Symbol, ...], then: tuple[Symbol, ...]) -> tuple[Symbol, ...]:
    """``first``, followed by those of ``then`` it does not hold."""
    return first + tuple(variable for variable in then if variable not in first)


def _read(atom: Symbol, binders: Collection[Symbol]) -> tuple[Symbol, ...]:
    """The ``binders`` among ``atom``'s arguments, in the order they first occur."""
    arguments = get_args(atom)
    return tuple(
        dict.fromkeys(
            variable
            for argument in arguments
            for variable in get_term_variables(argument)
            if variable in binders
        )
    )


@dataclass(eq=False)
class _Graph:
    """A module graph being lowered: its variables, and the operands it has yet to lower.

    It is given a value per row of each variable in ``free``, the variables free
    in its roots. Each variable an aggregation reduced in it binds is in
    ``axes``, with the domain it ranges over: a column holding one has its axis.
    Each atom of the formula of an aggregation outside it that no builder
    computes and that reads variables the aggregation binds is in ``bound``,
    with those variables.
    """

    free: frozenset[Symbol]
    bound: dict[Symbol, tuple[Symbol, ...]]
    axes: dict[Symbol, Domain] = field(default_factory=dict)
    #: The height of each node of the formulas lowered into it, by id
    #: (:meth:`Lowering._height`).
    heights: dict[int, int] = field(default_factory=dict)
    #: The operands of aggregations reduced in it that the next level lowers.
    pending: list[FormulaNode] = field(default_factory=list)


class _Translated(DeepLogModule):
    """A module whose inputs are translated before it reads them.

    ``tables`` maps an input's index and a column of it to the table that
    translates the column's values: a value ``v`` becomes ``table[v]``.
    """

    def __init__(
        self, module: DeepLogModule, tables: dict[tuple[int, int], Tensor]
    ) -> None:
        """Translate ``module``'s inputs by ``tables``."""
        super().__init__(module.get_input_shape(), module.get_output_shape())
        self._module = module
        self._columns = list(tables)
        for i, table in enumerate(tables.values()):
            self.register_buffer(f"_table_{i}", table)

    def forward(self, *x: Tensor) -> Tensor:
        """``module`` at ``x``, its translated columns translated."""
        inputs = list(x)
        for i, (index, column) in enumerate(self._columns):
            table = getattr(self, f"_table_{i}")
            values = inputs[index].clone()
            values[:, column] = table[values[:, column].long()].to(values.dtype)
            inputs[index] = values
        return self._module(*inputs)


def _look_up(
    sizes: tuple[int, ...],
    numbers: tuple[Tensor | None, ...],
    given: tuple[int, ...],
    axes: tuple[int, ...],
    *x: Tensor,
) -> Tensor:
    """The last of ``x``, a column per combination of values, at the values the others give.

    The columns are the combinations of values of variables of the sizes
    ``sizes``, row-major. The variables at ``given`` are read at a value per
    row, each from one of the others of ``x``: a position, or, where
    ``numbers`` gives the domain's numbers, one of them. The result has an axis
    for each variable at ``axes``, in that order, behind its one column.

    Raises:
        ValueError: If a number is not one of its domain's.
    """
    *values, table = x
    batch = table.shape[0]
    table = table.reshape(batch, *sizes).permute(
        0, *(1 + k for k in given), *(1 + k for k in axes)
    )
    if given:
        index = torch.zeros(batch, dtype=torch.long, device=table.device)
        for value, k, domain in zip(values, given, numbers, strict=True):
            position = value.reshape(-1, 1)
            if domain is not None:
                matches = position == domain.to(position.device).reshape(1, -1)
                found = matches.any(dim=1)
                if not bool(found.all()):
                    raise ValueError(
                        f"A variable is given {position[~found][0].item()}, which is "
                        "not a value of its domain."
                    )
                position = matches.int().argmax(dim=1, keepdim=True)
            index = index * sizes[k] + position.reshape(-1).long()
        table = table.reshape(batch, -1, *table.shape[1 + len(given) :])
        table = table[torch.arange(batch, device=table.device), index]
    return table.unsqueeze(1)


def _spread(values: Tensor, x: Tensor) -> Tensor:
    """``values``, one row per value, along an axis behind one column, for every row of ``x``."""
    return (
        values.to(x.device)
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(x.shape[0], 1, *values.shape)
    )


def _of_type[N](level: list[FormulaNode], kind: type[N]) -> list[N]:
    """The nodes of ``level`` of AST type ``kind``, in level order."""
    return [node for node in level if isinstance(node, kind)]


def _one_per_column[N: FormulaNode](
    nodes: list[N], column: Callable[[FormulaNode], Symbol]
) -> list[N]:
    """``nodes`` less those computing a column an earlier one computes."""
    kept: dict[Symbol, N] = {}
    for node in nodes:
        kept.setdefault(column(node), node)
    return list(kept.values())


def _shared_structure(operator: str, operands: Sequence[Symbol]) -> str:
    """The one algebra the ``operands`` columns are values of.

    Raises:
        ValueError: If they are values of different algebras.
    """
    found = {_structure(operand, f"apply {operator!r} to") for operand in operands}
    if len(found) > 1:
        raise ValueError(
            f"The operands of {operator!r} must share a structure, got "
            f"{sorted(found)!r}."
        )
    return found.pop()


def _structure(column: Symbol, action: str) -> str:
    """The algebra ``column`` is labelled with.

    Raises:
        NotImplementedError: If it is labelled with none: guessing an algebra
            would return plausible wrong numbers.
    """
    structure = structure_of(column)
    if structure is None:
        raise NotImplementedError(
            f"cannot {action} {column!r}: it carries no algebraic structure. Every "
            "module in a formula must label its output symbols, e.g. "
            "with_structure(symbol, 'probability')."
        )
    return structure


def _reported_column(outputs: list[Symbol], index: int, operation: str) -> Symbol:
    """The column at ``index`` among a reported module's ``outputs``.

    Raises:
        ValueError: If the module computes no column at ``index``.
    """
    if not 0 <= index < len(outputs):
        raise ValueError(
            f"The {operation!r} builder reported column {index} of a module "
            f"computing {len(outputs)}."
        )
    return outputs[index]


def _named(module: DeepLogModule, column: Symbol, what: str) -> DeepLogModule:
    """``module``, its one output column named ``column``.

    Raises:
        ValueError: If ``module`` computes more or fewer than one column.
    """
    outputs = list(get_all_symbols(module.get_output_shape()))
    if len(outputs) != 1:
        raise ValueError(f"{what} computes {len(outputs)} columns for one value.")
    return _renamed(module, {column: outputs[0]})


def _renamed(module: DeepLogModule, columns: dict[Symbol, Symbol]) -> DeepLogModule:
    """The ``columns`` values among ``module``'s outputs, named for their keys.

    ``module``'s other output columns are left out, so a name only its builder
    chose never reaches the module graph.
    """
    output = SymTensor(list(columns))
    if module.get_output_shape() == output:
        return module
    selected = reshape(module, output=SymTensor(list(columns.values())))
    return WrappedModule(selected, selected.get_input_shape(), output, name="rename")


def _fed(core: DeepLogModule, columns: dict[Symbol, Symbol]) -> DeepLogModule:
    """``core``, reading each leaf at the column ``columns`` gives it."""
    if all(leaf == column for leaf, column in columns.items()):
        return core
    reads = map_shape(lambda leaf: columns.get(leaf, leaf), core.get_input_shape())
    return WrappedModule(core, reads, core.get_output_shape(), name="fed")


def _distinct(names: list[Symbol]) -> list[Symbol]:
    """Return ``names``, or raise naming the column two roots would collide on."""
    seen: set[Symbol] = set()
    for name in names:
        if name in seen:
            raise ValueError(
                f"Two formulas compile to the same output column {name}; "
                f"compile them separately, or relabel one."
            )
        seen.add(name)
    return names


def _compose(vertices: list[DeepLogModule], outputs: list[Symbol]) -> DeepLogModule:
    """One module graph over ``vertices``, computing the ``outputs`` columns.

    Each vertex appears once, however many columns it computes.
    With no vertex, every output is an input: atoms no builder computes.
    """
    output = SymTensor(outputs)
    if not vertices:
        return construct_transformation(output, output)
    return compose_modules(list({id(v): v for v in vertices}.values()), output)
