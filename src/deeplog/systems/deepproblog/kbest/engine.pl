%  Copyright (c) 2024-2026. KU Leuven
% K-best heap-based prover. Adapted from DeepProbLog's engine_heap.pl, but
% targets deeplog's ID:fact/2 and ID:rule/2 program representation. Search
% records proof steps in pure Prolog and materializes formulas through the
% Python-side factory only for the winning (<= K) proofs.

:- module(deeplog_kbest, [kbest_prove_query/8]).
:- use_module(library(heaps)).
:- use_module(library(assoc)).
:- use_module(deeplog(grounding)).
:- include("heuristics.pl").

:- thread_local prob_cache/3.

% --- Entry point -----------------------------------------------------------

% Enumerates up to K top-ranked proof formulas for each answer to Query; each
% solution returns one (GroundQuery, Formula) pair. Python collects the set
% and folds them with factory.disjoin to build the per-answer result.
kbest_prove_query(ID, Prover, QuerySymbol, Factory, K, HeuristicName, GroundQuery, Formula) :-
    from_symbol(QuerySymbol, Query),
    initial_heuristic(HeuristicName, InitialHeur),
    singleton_heap(Heap, InitialHeur, n([ID:Query], Query, [], [])),
    empty_assoc(Found),
    flag(deeplog_kbest_qid, QueryId, QueryId + 1),
    setup_call_cleanup(
        true,
        step(Heap, Query, K, Prover, QueryId, Factory, Found, [], RawProofs),
        retractall(prob_cache(QueryId, _, _))
    ),
    materialize_proofs(RawProofs, Factory, Proofs),
    member(GroundTerm-Formula, Proofs),
    to_symbol(GroundTerm, GroundQuery).

initial_heuristic(pp, H) :- partial_probability(H).
initial_heuristic(gm, H) :- geometric_mean(H).

% --- Scalar probability resolution -----------------------------------------
%
% Numeric fact labels resolve directly in Prolog without crossing into Python.
% Non-numeric (e.g. neural) labels call Factory:get_scalar_probability once
% per distinct ground label per query and reuse the cached value.

scalar_probability(Label, _QueryId, _Factory, P) :-
    number(Label), !,
    P is float(Label).
scalar_probability(Label, QueryId, _Factory, P) :-
    ground(Label),
    prob_cache(QueryId, Label, CachedP), !,
    P = CachedP.
scalar_probability(Label, QueryId, Factory, P) :-
    to_symbol(Label, LabelSym),
    py_call(Factory:get_scalar_probability(LabelSym), P),
    (   ground(Label)
    ->  assertz(prob_cache(QueryId, Label, P))
    ;   true
    ).

% --- Proof materialization -------------------------------------------------
%
% Convert the winning proof traces (each stored as a reversed list of pure
% Prolog steps) into Python FormulaNode objects via Factory. For each
% annotated disjunction that appears in a winning proof, all ground sibling
% branches of that CatId are registered once on Factory so the resulting
% categorical variable has its complete domain and labels.

materialize_proofs([], _, []) :- !.
materialize_proofs(RawProofs, Factory, Proofs) :-
    py_call(Factory:get_true(), True),
    empty_assoc(Reg0),
    materialize_list(RawProofs, Factory, True, Reg0, Proofs).

materialize_list([], _, _, _, []).
materialize_list([GroundTerm-RevSteps|Rest], Factory, True, Reg0,
                 [GroundTerm-Formula|OutRest]) :-
    reverse(RevSteps, Steps),
    materialize_steps(Steps, Factory, True, Reg0, Formula, Reg1),
    materialize_list(Rest, Factory, True, Reg1, OutRest).

materialize_steps([], _, Acc, Reg, Acc, Reg).
materialize_steps([Step|Rest], Factory, Acc, Reg0, Formula, RegOut) :-
    materialize_step(Step, Factory, Acc, Reg0, Acc1, Reg1),
    materialize_steps(Rest, Factory, Acc1, Reg1, Formula, RegOut).

materialize_step(bool_pos(Goal, Label), Factory, Acc, Reg, NewAcc, Reg) :-
    to_symbol(Goal, GoalSym),
    to_symbol(Label, LabelSym),
    py_call(Factory:get_boolean(GoalSym, LabelSym), Leaf),
    py_call(Factory:conjoin(Acc, Leaf), NewAcc).

materialize_step(bool_neg(Goal, Label), Factory, Acc, Reg, NewAcc, Reg) :-
    to_symbol(Goal, GoalSym),
    to_symbol(Label, LabelSym),
    py_call(Factory:get_boolean(GoalSym, LabelSym), Leaf),
    py_call(Factory:negate(Leaf), NegLeaf),
    py_call(Factory:conjoin(Acc, NegLeaf), NewAcc).

materialize_step(cat_pos(ID, Goal, InnerLabel, CatId, ValueIdx),
                 Factory, Acc, Reg0, NewAcc, Reg1) :-
    to_symbol(CatId, CatIdSym),
    ensure_cat_registered(ID, CatId, CatIdSym, Factory, Reg0, Reg1),
    to_symbol(Goal, GoalSym),
    to_symbol(InnerLabel, LabelSym),
    py_call(Factory:get_categorical_value(GoalSym, LabelSym, CatIdSym, ValueIdx),
            Leaf),
    py_call(Factory:conjoin(Acc, Leaf), NewAcc).

materialize_step(cat_none(ID, CatId, Branches), Factory, Acc, Reg0, NewAcc, Reg1) :-
    to_symbol(CatId, CatIdSym),
    py_call(Factory:get_false(), False),
    foldl(cat_branch_disjoin(CatIdSym, Factory), Branches, False, AnyBranch),
    py_call(Factory:negate(AnyBranch), NoBranch),
    py_call(Factory:conjoin(Acc, NoBranch), NewAcc),
    cat_reg_key(ID, CatId, Key),
    put_assoc(Key, Reg0, true, Reg1).

ensure_cat_registered(ID, CatId, CatIdSym, Factory, Reg0, Reg1) :-
    cat_reg_key(ID, CatId, Key),
    (   get_assoc(Key, Reg0, true)
    ->  Reg1 = Reg0
    ;   findall(BGoal-BIdx-BInner,
                ID:fact(BGoal, '@cat'(BInner, CatId, BIdx)),
                Branches),
        register_cat_branches(Branches, CatIdSym, Factory),
        put_assoc(Key, Reg0, true, Reg1)
    ).

cat_reg_key(ID, CatId, ID-Key) :-
    answer_key(CatId, Key).

register_cat_branches([], _, _).
register_cat_branches([BGoal-BIdx-BInner|Rest], CatIdSym, Factory) :-
    (   ground(BGoal), ground(BInner)
    ->  to_symbol(BGoal, BGoalSym),
        to_symbol(BInner, BLabelSym),
        py_call(Factory:get_categorical_value(BGoalSym, BLabelSym, CatIdSym, BIdx), _)
    ;   true
    ),
    register_cat_branches(Rest, CatIdSym, Factory).

% --- Heap step loop --------------------------------------------------------
%
% Found maps each answer, as answer_key/2 writes it, to the number of its
% proofs found so far. A proof is kept while its answer has fewer than K. A
% partial proof whose GroundTerm is ground has its answer already, and is
% dropped unexpanded once that answer has K. The search ends when the heap is
% empty, or when the one answer of a ground Query has K proofs.

step(Heap, _, _, _, _, _, _, Proofs, FinalProofs) :-
    empty_heap(Heap), !,
    reverse(Proofs, FinalProofs).

step(_, Query, K, _, _, _, Found, Proofs, FinalProofs) :-
    ground(Query), proofs_found(Query, Found, N), N >= K, !,
    reverse(Proofs, FinalProofs).

step(Heap, Query, K, Prover, QueryId, Factory, Found, Acc, Proofs) :-
    get_from_heap(Heap, Heur, n(Goals, GroundTerm, Steps, Assigned), RestHeap),
    (   Goals == []
    ->  answer_key(GroundTerm, Answer),
        proofs_found(Answer, Found, N),
        (   N >= K
        ->  step(RestHeap, Query, K, Prover, QueryId, Factory, Found, Acc, Proofs)
        ;   N1 is N + 1,
            put_assoc(Answer, Found, N1, Found1),
            step(RestHeap, Query, K, Prover, QueryId, Factory, Found1,
                 [GroundTerm-Steps|Acc], Proofs)
        )
    ;   ground(GroundTerm), proofs_found(GroundTerm, Found, N), N >= K
    ->  step(RestHeap, Query, K, Prover, QueryId, Factory, Found, Acc, Proofs)
    ;   findall(NewHeur-NewNode,
                expand(Heur, n(Goals, GroundTerm, Steps, Assigned),
                       Prover, QueryId, Factory, NewHeur, NewNode),
                Children),
        foldl(add_pair, Children, RestHeap, NewHeap),
        step(NewHeap, Query, K, Prover, QueryId, Factory, Found, Acc, Proofs)
    ).

add_pair(Key-Value, H0, H1) :- add_to_heap(H0, Key, Value, H1).

% The answer GroundTerm is, the same for every variant of it.
answer_key(GroundTerm, Answer) :-
    (   ground(GroundTerm)
    ->  Answer = GroundTerm
    ;   copy_term(GroundTerm, Answer),
        numbervars(Answer, 0, _)
    ).

proofs_found(Answer, Found, N) :-
    (   get_assoc(Answer, Found, N0)
    ->  N = N0
    ;   N = 0
    ).

% --- Node expansion --------------------------------------------------------
%
% A node is n(Goals, GroundTerm, Steps, Assigned) paired with a heuristic
% key in the heap. Prover is the JanusProver whose builtins the goals may
% call. Goals is a list of ID:Goal items still to prove; GroundTerm is the
% top-level query term (becomes ground as the proof unifies); Steps is the
% reversed list of pure-Prolog proof steps accumulated so far (materialized
% via Factory only for winning proofs); Assigned is the per-branch list of
% Goal-Bool commitments for probabilistic facts (Goal ground; true if
% committed positively, false if committed negatively via NAF hoisting).

% Top-level conjunction: push both goals in head order.
expand(Heur, n([ID:','(G1,G2)|Rest], GT, S, A), _, _, _, Heur,
       n([ID:G1, ID:G2|Rest], GT, S, A)) :- !.

% Disjunction: spawn a child for each branch.
expand(Heur, n([ID:';'(G1,_G2)|Rest], GT, S, A), _, _, _, Heur,
       n([ID:G1|Rest], GT, S, A)).
expand(Heur, n([ID:';'(_G1,G2)|Rest], GT, S, A), _, _, _, Heur,
       n([ID:G2|Rest], GT, S, A)) :- !.

% `true` — consume with no effect.
expand(Heur, n([_:true|Rest], GT, S, A), _, _, _, Heur, n(Rest, GT, S, A)) :- !.

% Negation as failure, restricted to the deterministic part of the proof.
% Resolves Goal against the per-branch assignment A; on the first
% uncommitted probabilistic fact encountered, hoists that choice into the
% outer heap and re-attempts NAF on the next pop. This preserves
% ProbLog's distribution semantics: NAF's truth in a world is determined
% by RV values that must be committed beforehand.
%
% Two kinds of hoist:
%   - Boolean: an ordinary probabilistic fact splits into two children
%     (Goal-true / Goal-false).
%   - Categorical: an AD splits into N+1 children — one per branch
%     value (cat(CatId)-Idx) plus one "none" child (cat(CatId)-none)
%     whose probability is the residual 1 - Σ P_i.
expand(Heur, n([ID:not(Goal)|Rest], GT, S, A), Prover, QueryId, Factory, NewHeur, NewNode) :- !,
    catch(
        catch(
            (   naf_resolve(ID:Goal, Prover, A)
            ->  Outcome = success
            ;   Outcome = failure
            ),
            naf_needs_choice(ChoiceGoal, ChoiceLabel),
            Outcome = needs_choice(ChoiceGoal, ChoiceLabel)
        ),
        naf_needs_categorical_choice(CID, CatId),
        Outcome = needs_cat_choice(CID, CatId)
    ),
    naf_dispatch(Outcome, Heur, n([ID:not(Goal)|Rest], GT, S, A),
                 QueryId, Factory, NewHeur, NewNode).

% Builtin: prove it, binding its arguments, and consume.
expand(Heur, n([_:Goal|Rest], GT, S, A), Prover, _, _, Heur, n(Rest, GT, S, A)) :-
    is_builtin(Prover, Goal), !,
    call_builtin(Prover, Goal).

% Categorical (annotated-disjunction) fact: enforces per-proof mutual
% exclusivity. AD branches arrive in the program with their probability
% wrapped as '@cat'(InnerLabel, CatId, ValueIdx), where CatId holds the
% variables the branches share, so it names one ground instance of the
% AD once Goal is ground. The clause head
% matches this shape directly, so Prolog backtracks over each AD branch
% as a separate proof; the non-categorical fact clause below is guarded
% with `Label \= '@cat'(_,_,_)` to keep the two clauses mutually
% exclusive.
%
% Three cases against the per-branch assignment A:
%   (a) cat(CatId)-ValueIdx already in A → this exact branch was
%       committed earlier in the proof; the step is already in S and
%       the heuristic is already updated, so consume without redoing
%       work.
%   (b) cat(CatId)-Other already in A with Other \= ValueIdx → another
%       outcome of the same AD has been committed (different value, or
%       the "none" outcome from a NAF hoist); the proof is inconsistent,
%       so fail the branch.
%   (c) No cat(CatId) entry in A → fresh consumption; record the step,
%       update the heuristic with the inner probability, and record
%       cat(CatId)-ValueIdx in A.
expand(Heur, n([ID:Goal|Rest], GT, S, A), _, QueryId, Factory, NewHeur,
       n(Rest, GT, NewS, NewA)) :-
    ID:fact(Goal, '@cat'(InnerLabel, CatId, ValueIdx)),
    (   member(cat(CatId)-Choice, A)
    ->  Choice == ValueIdx,
        NewHeur = Heur, NewS = S, NewA = A
    ;   scalar_probability(InnerLabel, QueryId, Factory, P),
        add_probability_to_heuristic(P, Heur, NewHeur),
        NewS = [cat_pos(ID, Goal, InnerLabel, CatId, ValueIdx)|S],
        NewA = [cat(CatId)-ValueIdx|A]
    ).

% Fact: record the proof step, update the heuristic with the fact's scalar
% probability, and record the positive commitment in the assignment so
% later NAF subproofs can see it.
%
% The `Label \= '@cat'(_,_,_)` guard keeps this clause mutually
% exclusive with the categorical-fact clause above.
%
% Three cases against the per-branch assignment A:
%   (a) Goal-false already in A → this branch was committed by a NAF
%       hoist to Goal=false; consuming the fact positively would be
%       inconsistent, so fail the branch.
%   (b) Goal-true already in A → already committed positively (either
%       by a prior fact consumption or by a NAF hoist's true branch);
%       the step is already in S and the heuristic is already updated,
%       so consume the goal without re-recording or re-multiplying.
%   (c) Goal not in A → fresh consumption; record the step, update
%       the heuristic, and record Goal-true in A.
expand(Heur, n([ID:Goal|Rest], GT, S, A), _, QueryId, Factory, NewHeur,
       n(Rest, GT, NewS, NewA)) :-
    ID:fact(Goal, Label),
    Label \= '@cat'(_,_,_),
    (   member(Goal-false, A)
    ->  fail
    ;   member(Goal-true, A)
    ->  NewHeur = Heur, NewS = S, NewA = A
    ;   scalar_probability(Label, QueryId, Factory, P),
        add_probability_to_heuristic(P, Heur, NewHeur),
        NewS = [bool_pos(Goal, Label)|S],
        NewA = [Goal-true|A]
    ).

% Rule: replace the head goal with the rule body (a nested conjunction).
expand(Heur, n([ID:Goal|Rest], GT, S, A), _, _, _, Heur, n([ID:Body|Rest], GT, S, A)) :-
    ID:rule(Goal, Body).

% Unknown predicate: fires only when no other expand clause applies.
expand(_, n([ID:Goal|_], _, _, _), Prover, _, _, _, _) :-
    nonvar(Goal),
    Goal \= ','(_,_),
    Goal \= ';'(_,_),
    Goal \= true,
    Goal \= not(_),
    \+ is_builtin(Prover, Goal),
    functor(Goal, Name, Arity),
    functor(Probe, Name, Arity),
    \+ ID:fact(Probe, _),
    \+ ID:rule(Probe, _),
    unknown_predicate(Goal).

% --- NAF dispatch ----------------------------------------------------------

% NAF subproof failed → not(Goal) succeeds → consume goal, no formula change.
naf_dispatch(failure, Heur, n([_|Rest], GT, S, A), _, _, Heur, n(Rest, GT, S, A)).

% NAF subproof succeeded → not(Goal) fails → branch dies (no children).
naf_dispatch(success, _, _, _, _, _, _) :- fail.

% NAF subproof needs an undecided RV → spawn two outer-heap children with
% the choice committed positively / negatively. The not(Goal) goal stays
% on the goal stack; it'll be re-resolved on the next pop under the
% extended assignment.
naf_dispatch(needs_choice(ChoiceGoal, ChoiceLabel),
             Heur, n(Goals, GT, S, A), QueryId, Factory, NewHeur,
             n(Goals, GT, NewS, NewA)) :-
    scalar_probability(ChoiceLabel, QueryId, Factory, P),
    (   % True branch.
        NewA = [ChoiceGoal-true|A],
        NewS = [bool_pos(ChoiceGoal, ChoiceLabel)|S],
        add_probability_to_heuristic(P, Heur, NewHeur)
    ;   % False branch.
        NewA = [ChoiceGoal-false|A],
        NewS = [bool_neg(ChoiceGoal, ChoiceLabel)|S],
        Q is 1.0 - P,
        add_probability_to_heuristic(Q, Heur, NewHeur)
    ).

% NAF subproof needs an undecided categorical RV → spawn N+1 outer-heap
% children: one per AD branch (cat(CatId)-Idx committed positively,
% heuristic multiplied by P_i) plus a "none" child (cat(CatId)-none
% committed, heuristic multiplied by the residual 1 - Σ P_i).
%
% After the split, not(Goal) stays on the goal stack and is re-resolved
% on the next pop. The single child whose committed value matches the
% goal's own value-idx will see naf_resolve succeed, naf_dispatch will
% fail it, and the branch dies. The remaining N children survive — that
% disjunctive set is exactly the worlds where the queried AD branch is
% false.
naf_dispatch(needs_cat_choice(CID, CatId),
             Heur, n(Goals, GT, S, A), QueryId, Factory, NewHeur,
             n(Goals, GT, NewS, NewA)) :-
    findall(BGoal-BIdx-BInner,
            CID:fact(BGoal, '@cat'(BInner, CatId, BIdx)),
            Branches),
    (   % Per-branch positive child.
        member(BGoal-BIdx-BInner, Branches),
        scalar_probability(BInner, QueryId, Factory, P),
        add_probability_to_heuristic(P, Heur, NewHeur),
        NewS = [cat_pos(CID, BGoal, BInner, CatId, BIdx)|S],
        NewA = [cat(CatId)-BIdx|A]
    ;   % "None" child: none of the branches holds.
        cat_residual_probability(Branches, QueryId, Factory, 0.0, SumP),
        Residual is 1.0 - SumP,
        add_probability_to_heuristic(Residual, Heur, NewHeur),
        NewS = [cat_none(CID, CatId, Branches)|S],
        NewA = [cat(CatId)-none|A]
    ).

% Disjoin the leaf of one AD branch onto Acc, recording it as a value.
cat_branch_disjoin(CatIdSym, Factory, BGoal-BIdx-BInner, Acc, NewAcc) :-
    to_symbol(BGoal, GoalSym),
    to_symbol(BInner, LabelSym),
    py_call(Factory:get_categorical_value(GoalSym, LabelSym, CatIdSym, BIdx),
            Leaf),
    py_call(Factory:disjoin(Acc, Leaf), NewAcc).

% Sum the scalar probabilities of all branches under a CatId — used by
% the categorical-NAF "none" child to compute its residual probability.
cat_residual_probability([], _, _, AccP, AccP).
cat_residual_probability([_BGoal-_BIdx-BInner|Rest], QueryId, Factory, AccP, OutP) :-
    scalar_probability(BInner, QueryId, Factory, P),
    NextP is AccP + P,
    cat_residual_probability(Rest, QueryId, Factory, NextP, OutP).

% --- NAF subproof resolver -------------------------------------------------
%
% Stripped-down SLD resolver that mirrors the main engine's control flow
% but does not introduce probabilistic choices: probabilistic facts are
% looked up in the per-branch assignment A. On an uncommitted RV it
% throws naf_needs_choice/2, which the outer engine catches and turns
% into a heap-level split (see naf_dispatch).

naf_resolve(_:true, _, _) :- !.
naf_resolve(ID:','(G1,G2), Prover, A) :- !,
    naf_resolve(ID:G1, Prover, A),
    naf_resolve(ID:G2, Prover, A).
naf_resolve(ID:';'(G1,G2), Prover, A) :- !,
    (   naf_resolve(ID:G1, Prover, A)
    ;   naf_resolve(ID:G2, Prover, A)
    ).
naf_resolve(ID:not(G), Prover, A) :- !,
    \+ naf_resolve(ID:G, Prover, A).
naf_resolve(_:Goal, Prover, _) :-
    is_builtin(Prover, Goal), !,
    call_builtin(Prover, Goal).
% NAF over a categorical fact: look up the per-branch assignment for
% this CatId. If the AD has been committed to some outcome, succeed
% iff the committed value matches this branch's index (any other value
% — or the "none" outcome — means this Goal is false in the world).
% Otherwise, throw to trigger the multi-way hoist in naf_dispatch.
naf_resolve(ID:Goal, _, A) :-
    ID:fact(Goal, '@cat'(_, CatId, ValueIdx)), !,
    (   member(cat(CatId)-Choice, A)
    ->  Choice == ValueIdx
    ;   throw(naf_needs_categorical_choice(ID, CatId))
    ).
naf_resolve(ID:Goal, _, A) :-
    ID:fact(Goal, Label),
    Label \= '@cat'(_,_,_),
    (   member(Goal-true, A)
    ->  true
    ;   member(Goal-false, A)
    ->  fail
    ;   throw(naf_needs_choice(Goal, Label))
    ).
naf_resolve(ID:Goal, Prover, A) :-
    ID:rule(Goal, Body),
    naf_resolve(ID:Body, Prover, A).

% Unknown predicate inside a NAF subproof: mirror the main engine's
% behavior and throw, rather than silently treating it as failure.
% Fires only when no fact, rule or builtin exists for the predicate
% name+arity (matching the bottom-of-stack expand clause).
naf_resolve(ID:Goal, Prover, _) :-
    nonvar(Goal),
    Goal \= ','(_,_),
    Goal \= ';'(_,_),
    Goal \= true,
    Goal \= not(_),
    \+ is_builtin(Prover, Goal),
    functor(Goal, Name, Arity),
    functor(Probe, Name, Arity),
    \+ ID:fact(Probe, _),
    \+ ID:rule(Probe, _),
    unknown_predicate(Goal).

% --- Performance optimization notes ----------------------------------------
%
% The current NAF implementation prioritizes simplicity over performance.
% Things to consider revisiting:
%
%   1. Assignment representation. `Assigned` is a plain list with O(n)
%      member/2 lookups. Switch to library(assoc) or a hashed term for
%      O(log n) lookups; this matters on long proofs with many facts.
%
%   2. Eager-throw policy in naf_resolve. The resolver throws on the
%      *first* uncommitted RV it encounters, even if a different proof
%      branch could have decided NAF without that RV. Collecting all
%      possible-success branches first (and only hoisting if no branch
%      succeeds without a fresh choice) would avoid unnecessary outer-
%      heap fan-out.
%
%   3. Dependency-driven hoisting. Rather than discovering RVs lazily,
%      a static pass over the program could pre-compute the RV-dependency
%      set of each predicate. NAF over a goal whose dependency set is
%      already a subset of the committed assignment can skip resolution
%      entirely; otherwise hoist the missing RVs as a batch.
%
%   4. NAF result caching. naf_resolve is re-run from scratch after each
%      hoist. Memoizing partial results (keyed by the relevant slice of
%      A) would avoid redoing deterministic work.
%
%   5. Multi-valued (annotated-disjunction) RVs. The current hoist
%      hardcodes a Boolean split (P / 1-P). For ADs, the false branch
%      should distribute residual probability across the remaining
%      values rather than collapsing them.
