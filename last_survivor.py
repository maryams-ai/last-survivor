"""
===============================================================================
 THE LAST SURVIVOR  -  AI-driven disaster survival planning in a 3D city
 CSC262 Artificial Intelligence Lab - Final Project
===============================================================================
 GROUP (fill in before submission; file name = leader's registration number)
   Leader : <NAME>  <REG-NO>
   Member : <NAME>  <REG-NO>
   Member : <NAME>  <REG-NO>

 REAL-WORLD PROBLEM
   A person trapped in a disaster area must decide where to go, which route is
   safest and which scarce supplies to fetch first, while hazards keep moving.
   Zombies play the part of the moving hazard (fire, flood, violence).

 AI TECHNIQUES
   A* / UCS / BFS / DFS / IDS  routes, hazard avoidance, sound propagation
   Mini-Prolog expert system   zombie decisions + explained survival advice
   CSP (MRV + forward check)   places key items so every mission is solvable
   Genetic Algorithm           order of a supply run (vs hill climbing, greedy)

 RUN
   pip install panda3d numpy
   python last_survivor.py            play the game
   python last_survivor.py --test     automatic correctness tests
   python last_survivor.py --bench    experiments used in the report
===============================================================================
"""
import heapq
import itertools
import json
import math
import os
import random
import re
import sys
import time
from collections import deque

INF = float("inf")
SQRT2 = math.sqrt(2)

# =============================================================================
# 1. SEARCH ALGORITHMS  (cells are numbered i = y * n + x)
# =============================================================================


class SearchResult:
    """Path plus the statistics we compare in the report."""

    def __init__(self, path, cost, expanded, peak):
        self.path, self.cost, self.expanded, self.peak = path, cost, expanded, peak

    def __bool__(self):
        return self.path is not None


def neighbours(cost, n, i):
    """8-connected moves. A diagonal is refused if it would cut a corner."""
    x, y = i % n, i // n
    w = x > 0 and cost[i - 1] < INF
    e = x < n - 1 and cost[i + 1] < INF
    s = y > 0 and cost[i - n] < INF
    t = y < n - 1 and cost[i + n] < INF
    out = []
    if w: out.append((i - 1, 1.0))
    if e: out.append((i + 1, 1.0))
    if s: out.append((i - n, 1.0))
    if t: out.append((i + n, 1.0))
    if s and w and cost[i - n - 1] < INF: out.append((i - n - 1, SQRT2))
    if s and e and cost[i - n + 1] < INF: out.append((i - n + 1, SQRT2))
    if t and w and cost[i + n - 1] < INF: out.append((i + n - 1, SQRT2))
    if t and e and cost[i + n + 1] < INF: out.append((i + n + 1, SQRT2))
    return out


def rebuild(parent, i):
    path = [i]
    while parent[i] is not None:
        i = parent[i]
        path.append(i)
    path.reverse()
    return path


def path_cost(cost, n, path, extra=None):
    total = 0.0
    for a, b in zip(path, path[1:]):
        step = SQRT2 if (a % n != b % n and a // n != b // n) else 1.0
        total += step * (cost[b] + (extra[b] if extra else 0.0))
    return total


def astar(cost, n, start, goal, extra=None, use_h=True, max_nodes=10 ** 9):
    """A*. f = g + h, h = octile distance. Every terrain cost is >= 1 and the
    extra hazard cost is >= 0, so h never overestimates: the path is optimal.
    use_h=False turns the same code into Uniform Cost Search."""
    if cost[goal] == INF:
        return SearchResult(None, INF, 0, 0)
    gx, gy = goal % n, goal // n

    def h(i):
        if not use_h:
            return 0.0
        dx, dy = abs(i % n - gx), abs(i // n - gy)
        return dx + dy - (2 - SQRT2) * (dx if dx < dy else dy)

    g = {start: 0.0}
    parent = {start: None}
    heap = [(h(start), 0, start)]
    closed = set()
    tick = expanded = 0
    peak = 1
    while heap:
        _, _, i = heapq.heappop(heap)
        if i in closed:
            continue
        if i == goal:
            return SearchResult(rebuild(parent, i), g[i], expanded, peak)
        closed.add(i)
        expanded += 1
        if expanded > max_nodes:
            break
        gi = g[i]
        for j, step in neighbours(cost, n, i):
            if j in closed:
                continue
            ng = gi + step * (cost[j] + (extra[j] if extra else 0.0))
            if ng < g.get(j, INF):
                g[j] = ng
                parent[j] = i
                tick += 1
                heapq.heappush(heap, (ng + h(j), -tick, j))
        if len(heap) > peak:
            peak = len(heap)
    return SearchResult(None, INF, expanded, peak)


def ucs(cost, n, start, goal, extra=None):
    return astar(cost, n, start, goal, extra, use_h=False)


def bfs(cost, n, start, goal):
    """Fewest steps; ignores terrain cost."""
    parent = {start: None}
    q = deque([start])
    expanded, peak = 0, 1
    while q:
        i = q.popleft()
        if i == goal:
            p = rebuild(parent, i)
            return SearchResult(p, path_cost(cost, n, p), expanded, peak)
        expanded += 1
        for j, _ in neighbours(cost, n, i):
            if j not in parent:
                parent[j] = i
                q.append(j)
        peak = max(peak, len(q))
    return SearchResult(None, INF, expanded, peak)


def dfs(cost, n, start, goal):
    """Finds a path quickly, but normally a very poor one."""
    parent = {start: None}
    stack = [start]
    expanded, peak = 0, 1
    while stack:
        i = stack.pop()
        if i == goal:
            p = rebuild(parent, i)
            return SearchResult(p, path_cost(cost, n, p), expanded, peak)
        expanded += 1
        for j, _ in neighbours(cost, n, i):
            if j not in parent:
                parent[j] = i
                stack.append(j)
        peak = max(peak, len(stack))
    return SearchResult(None, INF, expanded, peak)


def ids(cost, n, start, goal, max_depth=60, max_expanded=2_000_000):
    """Iterative deepening. The table 'best' stops a state being expanded again
    at an equal or deeper level inside one iteration."""
    expanded = peak = 0
    for limit in range(max_depth + 1):
        best = {start: 0}
        stack = [(start, 0, (start, None))]
        while stack:
            i, d, link = stack.pop()
            if i == goal:
                p = []
                while link:
                    p.append(link[0])
                    link = link[1]
                p.reverse()
                return SearchResult(p, path_cost(cost, n, p), expanded, peak)
            if d == limit or best[i] < d:
                continue
            expanded += 1
            if expanded > max_expanded:
                return SearchResult(None, INF, expanded, peak)
            for j, _ in neighbours(cost, n, i):
                if best.get(j, INF) > d + 1:
                    best[j] = d + 1
                    stack.append((j, d + 1, (j, link)))
            peak = max(peak, len(stack) + len(best))
    return SearchResult(None, INF, expanded, peak)


def flood(cost, n, start, max_steps):
    """Bounded BFS: {cell: steps}. Models sound, which bends round corners but
    does not go through walls."""
    dist = {start: 0}
    q = deque([start])
    while q:
        i = q.popleft()
        d = dist[i]
        if d >= max_steps:
            continue
        for j, _ in neighbours(cost, n, i):
            if j not in dist:
                dist[j] = d + 1
                q.append(j)
    return dist


def distances_from(cost, n, start, extra=None):
    """Dijkstra: cheapest cost from start to every reachable cell."""
    g = {start: 0.0}
    heap = [(0.0, start)]
    while heap:
        gi, i = heapq.heappop(heap)
        if gi > g[i]:
            continue
        for j, step in neighbours(cost, n, i):
            ng = gi + step * (cost[j] + (extra[j] if extra else 0.0))
            if ng < g.get(j, INF):
                g[j] = ng
                heapq.heappush(heap, (ng, j))
    return g


# =============================================================================
# 2. EXPERT SYSTEM  (a small Prolog interpreter: unification + backtracking)
# =============================================================================


class Var:
    __slots__ = ("name", "ref")

    def __init__(self, name):
        self.name, self.ref = name, None


def deref(t):
    while isinstance(t, Var) and t.ref is not None:
        t = t.ref
    return t


TOKEN = re.compile(r"\s*(?:%[^\n]*|(\d+\.\d+|\d+|:-|\\\+|=<|>=|=:=|\\=|[A-Za-z_]\w*|[-+*/<>=(),.]))")
COMPARE = {"<": lambda a, b: a < b, ">": lambda a, b: a > b,
           "=<": lambda a, b: a <= b, ">=": lambda a, b: a >= b,
           "=:=": lambda a, b: a == b}
ARITH = {"+": lambda a, b: a + b, "-": lambda a, b: a - b,
         "*": lambda a, b: a * b, "/": lambda a, b: a / b}


class Prolog:
    """Terms: atom = str, number = int/float, compound = (name, arg1, ...).
    A clause is stored as (head, [goal, ...]); a fact has no goals."""

    def __init__(self, source=""):
        self.db = {}
        self.inferences = 0
        self.parse(source)

    # ---- parser ------------------------------------------------------------
    def parse(self, src):
        toks, pos = [], 0
        src = src.rstrip()
        while pos < len(src):
            m = TOKEN.match(src, pos)
            if not m:
                raise SyntaxError("Prolog syntax near: " + src[pos:pos + 30])
            if m.group(1):
                toks.append(m.group(1))
            pos = m.end()
        self.toks, self.p = toks, 0
        while self.p < len(toks):
            self.vars = {}
            head = self._term()
            body = []
            if self._peek() == ":-":
                self.p += 1
                body.append(self._goal())
                while self._peek() == ",":
                    self.p += 1
                    body.append(self._goal())
            self._expect(".")
            self.db.setdefault(self._key(head), []).append((head, body))

    def query_term(self, text):
        self.toks = [t for t in TOKEN.findall(text) if t]
        self.p, self.vars = 0, {}
        return self._goal(), dict(self.vars)

    def _peek(self):
        return self.toks[self.p] if self.p < len(self.toks) else None

    def _expect(self, t):
        if self._peek() != t:
            raise SyntaxError("expected %r, got %r" % (t, self._peek()))
        self.p += 1

    def _goal(self):
        if self._peek() == "\\+":
            self.p += 1
            return ("\\+", self._goal())
        left = self._expr()
        op = self._peek()
        if op in COMPARE or op in ("is", "=", "\\="):
            self.p += 1
            return (op, left, self._expr())
        return left

    def _expr(self):
        t = self._mul()
        while self._peek() in ("+", "-"):
            op = self.toks[self.p]
            self.p += 1
            t = (op, t, self._mul())
        return t

    def _mul(self):
        t = self._term()
        while self._peek() in ("*", "/"):
            op = self.toks[self.p]
            self.p += 1
            t = (op, t, self._term())
        return t

    def _term(self):
        t = self._peek()
        self.p += 1
        if t == "(":
            e = self._expr()
            self._expect(")")
            return e
        if t[0].isdigit():
            return float(t) if "." in t else int(t)
        if t == "_":
            return Var("_")
        if t[0].isupper() or t[0] == "_":
            return self.vars.setdefault(t, Var(t))
        if self._peek() == "(":
            self.p += 1
            args = [self._expr()]
            while self._peek() == ",":
                self.p += 1
                args.append(self._expr())
            self._expect(")")
            return (t,) + tuple(args)
        return t

    # ---- inference engine ----------------------------------------------------
    @staticmethod
    def _key(t):
        return (t[0], len(t) - 1) if isinstance(t, tuple) else (t, 0)

    def _fresh(self, t, m):
        if isinstance(t, Var):
            v = m.get(t)
            if v is None:
                v = m[t] = Var(t.name)
            return v
        if isinstance(t, tuple):
            return (t[0],) + tuple([self._fresh(a, m) for a in t[1:]])
        return t

    def _unify(self, a, b, trail):
        a, b = deref(a), deref(b)
        if a is b:
            return True
        if isinstance(a, Var):
            a.ref = b
            trail.append(a)
            return True
        if isinstance(b, Var):
            b.ref = a
            trail.append(b)
            return True
        if isinstance(a, tuple) and isinstance(b, tuple):
            if a[0] != b[0] or len(a) != len(b):
                return False
            for x, y in zip(a[1:], b[1:]):
                if not self._unify(x, y, trail):
                    return False
            return True
        return a == b

    @staticmethod
    def _undo(trail, mark):
        while len(trail) > mark:
            trail.pop().ref = None

    def _eval(self, t):
        t = deref(t)
        if isinstance(t, (int, float)):
            return t
        if isinstance(t, tuple) and t[0] in ARITH and len(t) == 3:
            return ARITH[t[0]](self._eval(t[1]), self._eval(t[2]))
        raise ValueError("not a number: %r" % (t,))

    def _solve(self, goals, facts, trail, proof):
        """goals and proof are linked lists (item, rest)."""
        if goals is None:
            yield proof
            return
        goal, rest = goals
        goal = deref(goal)
        self.inferences += 1
        name = goal[0] if isinstance(goal, tuple) else goal
        mark = len(trail)
        if name == "\\+":                              # negation as failure
            for _ in self._solve((goal[1], None), facts, trail, None):
                self._undo(trail, mark)
                return
            yield from self._solve(rest, facts, trail, (goal, proof))
            return
        if name in COMPARE:
            if COMPARE[name](self._eval(goal[1]), self._eval(goal[2])):
                yield from self._solve(rest, facts, trail, (goal, proof))
            return
        if name == "is" or name == "=":
            value = self._eval(goal[2]) if name == "is" else goal[2]
            if self._unify(goal[1], value, trail):
                yield from self._solve(rest, facts, trail, proof)
            self._undo(trail, mark)
            return
        if name == "\\=":
            same = self._unify(goal[1], goal[2], trail)
            self._undo(trail, mark)
            if not same:
                yield from self._solve(rest, facts, trail, proof)
            return
        key = self._key(goal)
        for f in facts.get(key, ()):
            if self._unify(goal, f, trail):
                yield from self._solve(rest, facts, trail, (goal, proof))
            self._undo(trail, mark)
        for head, body in self.db.get(key, ()):
            m = {}
            if self._unify(goal, self._fresh(head, m), trail):
                new = rest
                for g in reversed(body):
                    new = (self._fresh(g, m), new)
                yield from self._solve(new, facts, trail,
                                       proof if body else (goal, proof))
            self._undo(trail, mark)

    @staticmethod
    def show(t):
        t = deref(t)
        if isinstance(t, Var):
            return "_"
        if isinstance(t, float):
            return "%.4g" % t
        if not isinstance(t, tuple):
            return str(t)
        if t[0] == "\\+":
            return "not " + Prolog.show(t[1])
        if t[0] in COMPARE or t[0] in ARITH:
            return "%s %s %s" % (Prolog.show(t[1]), t[0], Prolog.show(t[2]))
        return "%s(%s)" % (t[0], ", ".join(Prolog.show(a) for a in t[1:]))

    @staticmethod
    def _value(t):
        t = deref(t)
        if isinstance(t, tuple):
            return (t[0],) + tuple(Prolog._value(a) for a in t[1:])
        return t

    def query(self, text, facts=()):
        """Yield ({variable: value}, [proof lines]) for each solution."""
        index = {}
        for f in facts:
            index.setdefault(self._key(f), []).append(f)
        goal, names = self.query_term(text)
        for proof in self._solve((goal, None), index, [], None):
            lines, p = [], proof
            while p:
                lines.append(self.show(p[0]))
                p = p[1]
            lines.reverse()
            yield {k: self._value(v) for k, v in names.items()}, lines

    def once(self, text, facts=()):
        for sol in self.query(text, facts):
            return sol
        return None


ZOMBIE_RULES = r"""
% ---- perception ---------------------------------------------------------
base_range(R) :- night, R is 11.
base_range(R) :- \+ night, R is 18.
light_bonus(B) :- night, flashlight_on, B is 9.
light_bonus(B) :- \+ night, B is 0.
light_bonus(B) :- \+ flashlight_on, B is 0.
stance(0.5) :- crouching.
stance(1.0) :- \+ crouching.
sight_range(R) :- base_range(A), light_bonus(B), stance(S), R is (A + B) * S.
sees :- line_of_sight, distance(D), D < 2.5.
sees :- line_of_sight, in_view_cone, distance(D), sight_range(R), D =< R.
% ---- decision: the first rule that succeeds wins -------------------------
decide(attack)      :- line_of_sight, distance(D), D =< 1.7.
decide(breach)      :- barrier_ahead.
decide(chase)       :- sees.
decide(investigate) :- heard_sound.
decide(search)      :- lost_player(T), T < 12.
decide(siege)       :- horde, night.
decide(wander).
"""

ADVISOR_RULES = r"""
% ---- situation assessment ----------------------------------------------
badly_hurt   :- health(H), H < 40.
thirsty      :- thirst(T), T < 35.
hungry       :- hunger(F), F < 35.
low(water)   :- thirsty, \+ have(water).
low(food)    :- hungry, \+ have(food).
low(medicine):- badly_hurt, \+ have(medicine).
outnumbered  :- attackers(N), N >= 4.
weak         :- health(H), H < 30.
unarmed      :- \+ have(axe), \+ have(gun).
must_flee    :- attackers(N), N >= 1, unarmed.
must_flee    :- outnumbered.
must_flee    :- attackers(N), N >= 1, weak.
close_threat :- nearest(D), D < 7.
% ---- advice(Action, Priority): highest priority is shown ----------------
advice(heal, 100)     :- badly_hurt, have(medicine).
advice(flee, 95)      :- close_threat, must_flee, \+ in_shelter.
advice(fight, 90)     :- attackers(N), N >= 1, nearest(D), D < 5, \+ unarmed.
advice(drink, 80)     :- thirsty, have(water).
advice(eat, 78)       :- hungry, have(food).
advice(find(X), 75)   :- low(X).
advice(repair, 72)    :- in_shelter, barricade_weak, have(wood).
advice(sleep, 70)     :- night, in_shelter, \+ under_siege.
advice(hold, 68)      :- night, in_shelter, under_siege.
advice(shelter, 65)   :- night, \+ in_shelter, shelter_distance(D), D < 90, \+ final_mission.
advice(upgrade, 55)   :- in_shelter, can_upgrade.
advice(mission, 50).
"""

# =============================================================================
# 3. CONSTRAINT SATISFACTION  (which container holds which key item)
# =============================================================================


class CSP:
    """Backtracking search over binary constraints.
    smart=True adds MRV + degree ordering and forward checking."""

    def __init__(self, domains, constraint):
        self.domains = {v: list(d) for v, d in domains.items()}
        self.ok = constraint                    # ok(var1, val1, var2, val2)
        self.nodes = self.backtracks = 0

    def solve(self, smart=True, max_nodes=200_000):
        self.nodes = self.backtracks = 0
        self.limit = max_nodes
        dom = {v: list(d) for v, d in self.domains.items()}
        return self._smart({}, dom) if smart else self._plain({}, list(dom))

    def _smart(self, done, dom):
        if len(done) == len(self.domains):
            return dict(done)
        var = min((v for v in dom if v not in done), key=lambda v: len(dom[v]))
        for val in dom[var]:
            self.nodes += 1
            if self.nodes > self.limit:
                return None
            pruned, alive = {}, True
            for other in dom:                   # forward checking
                if other == var or other in done:
                    continue
                keep = [x for x in dom[other] if self.ok(var, val, other, x)]
                pruned[other] = keep
                if not keep:
                    alive = False
                    break
            if alive:
                done[var] = val
                child = dict(dom)
                child.update(pruned)
                sol = self._smart(done, child)
                if sol:
                    return sol
                del done[var]
            self.backtracks += 1
        return None

    def _plain(self, done, order):
        if len(done) == len(order):
            return dict(done)
        var = order[len(done)]
        for val in self.domains[var]:
            self.nodes += 1
            if self.nodes > self.limit:
                return None
            if all(self.ok(var, val, o, x) for o, x in done.items()):
                done[var] = val
                sol = self._plain(done, order)
                if sol:
                    return sol
                del done[var]
            self.backtracks += 1
        return None


# =============================================================================
# 4. GENETIC ALGORITHM  (which containers to visit, and in what order)
# =============================================================================


class SupplyRun:
    """Choose an order of stops. dist[0] is the start, dist[1..k] the stops and
    dist[k+1] the shelter. A stop is skipped if visiting it would leave too
    little budget to get home, so every chromosome decodes to a legal trip."""

    def __init__(self, dist, value, budget, capacity):
        self.dist, self.value = dist, value
        self.budget, self.capacity = budget, capacity
        self.k = len(value)
        self.evaluations = 0

    def decode(self, order):
        here, used, gain, trip = 0, 0.0, 0.0, []
        home = self.k + 1
        for s in order:
            leg = self.dist[here][s + 1]
            if used + leg + self.dist[s + 1][home] <= self.budget:
                used += leg
                gain += self.value[s]
                here = s + 1
                trip.append(s)
                if len(trip) == self.capacity:
                    break
        return trip, gain, used + self.dist[here][home]

    def fitness(self, order):
        self.evaluations += 1
        _, gain, used = self.decode(order)
        return gain - 0.05 * used


def genetic(prob, rng, pop_size=60, generations=80, mutation=0.25):
    """Generator: yields (generation, best order, best fitness), so the game
    can run a few generations per frame without freezing."""
    k = prob.k
    pop = [rng.sample(range(k), k) for _ in range(pop_size)]
    scored = sorted(((prob.fitness(c), c) for c in pop), reverse=True)

    def pick():                                             # tournament of 3
        return max(rng.sample(scored, 3))[1]

    for gen in range(generations):
        yield gen, scored[0][1], scored[0][0]
        nxt = [scored[0][1], scored[1][1]]                  # elitism
        while len(nxt) < pop_size:
            a, b = pick(), pick()
            i, j = sorted(rng.sample(range(k + 1), 2))      # order crossover
            mid = a[i:j]
            inside = set(mid)
            rest = [g for g in b if g not in inside]
            child = rest[:i] + mid + rest[i:]
            if rng.random() < mutation:
                x, y = rng.randrange(k), rng.randrange(k)
                if rng.random() < 0.5:
                    child[x], child[y] = child[y], child[x]          # swap
                else:
                    child.insert(y, child.pop(x))                    # move
            nxt.append(child)
        scored = sorted(((prob.fitness(c), c) for c in nxt), reverse=True)
    yield generations, scored[0][1], scored[0][0]


def hill_climb(prob, rng, restarts=1):
    """Steepest-ascent hill climbing on swaps, with random restarts."""
    best, best_f = None, -INF
    for _ in range(restarts):
        cur = rng.sample(range(prob.k), prob.k)
        f = prob.fitness(cur)
        while True:
            top, top_f = None, f
            for i, j in itertools.combinations(range(prob.k), 2):
                c = cur[:]
                c[i], c[j] = c[j], c[i]
                fc = prob.fitness(c)
                if fc > top_f + 1e-9:
                    top, top_f = c, fc
            if top is None:
                break
            cur, f = top, top_f
        if f > best_f:
            best, best_f = cur, f
    return best, best_f


def greedy_run(prob):
    """Always walk to the nearest remaining stop."""
    left, here, order = set(range(prob.k)), 0, []
    while left:
        s = min(left, key=lambda s: prob.dist[here][s + 1])
        left.discard(s)
        order.append(s)
        here = s + 1
    return order, prob.fitness(order)


def exhaustive(prob):
    best = max(itertools.permutations(range(prob.k)), key=prob.fitness)
    return list(best), prob.fitness(best)


# =============================================================================
# 5. CITY MAP
# =============================================================================
N = 72                  # map is N x N cells
CELL = 2.0              # metres per cell
ROAD, WALK, GRASS, FOREST, FLOOR, PAVE = range(6)
TERRAIN_COST = {ROAD: 1.0, WALK: 1.0, GRASS: 1.3, FOREST: 1.7, FLOOR: 1.0, PAVE: 1.1}
FREE, WALL, LOW, BARRIER, TREE = range(5)


def cell_of(x, y):
    return int(y // CELL) * N + int(x // CELL)


def centre(i):
    return ((i % N + 0.5) * CELL, (i // N + 0.5) * CELL)


class Container:
    def __init__(self, cell, zone, kind):
        self.cell, self.zone, self.kind = cell, zone, kind
        self.items, self.searched, self.access = [], False, cell


class Barrier:
    """Door or window. hp > 0 stops zombies, who can break it down."""

    def __init__(self, cell, kind, hp, vertical):
        self.cell, self.kind, self.hp, self.vertical = cell, kind, hp, vertical
        self.max_hp = 200


class City:
    def __init__(self, seed):
        self.seed = seed
        for attempt in range(50):
            self.rng = random.Random(seed * 1000 + attempt)
            if self._build():
                break
        else:
            raise RuntimeError("could not build a connected city")
        self._place_items()

    # ---- helpers -------------------------------------------------------------
    def put(self, x, y, block, h):
        i = y * N + x
        self.block[i], self.height[i] = block, h

    def area(self, x0, y0, x1, y1, tile=None, zone=None):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if tile is not None:
                    self.tile[y * N + x] = tile
                if zone is not None:
                    self.zone[y * N + x] = zone

    def solid(self, x0, y0, x1, y1, h):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                self.put(x, y, WALL, h)
        self.solids.append((x0, y0, x1, y1, h))

    def hollow(self, x0, y0, x1, y1, h, zone, gaps):
        self.area(x0, y0, x1, y1, FLOOR, zone)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if (x in (x0, x1) or y in (y0, y1)) and (x, y) not in gaps:
                    self.put(x, y, WALL, h)
        self.hollows.append((x0, y0, x1, y1, h, zone))

    def box(self, x, y, zone, kind):
        self.put(x, y, LOW, 1.1)
        self.containers.append(Container(y * N + x, zone, kind))

    def free(self, x, y):
        return self.block[y * N + x] == FREE

    # ---- construction ----------------------------------------------------------
    def _build(self):
        rng = self.rng
        self.tile = [PAVE] * (N * N)
        self.block = [FREE] * (N * N)
        self.height = [0.0] * (N * N)
        self.zone = ["city"] * (N * N)
        self.solids, self.hollows, self.containers = [], [], []
        self.barriers, self.trees, self.cars, self.lamps = {}, [], [], []
        self.shelves = []

        for y in range(N):
            for x in range(N):
                if 21 <= x <= 25 or 45 <= x <= 49 or 21 <= y <= 25 or 45 <= y <= 49:
                    self.tile[y * N + x] = WALK
        for k in range(N):
            for r in (22, 23, 24, 46, 47, 48):
                self.tile[r * N + k] = ROAD
                self.tile[k * N + r] = ROAD
        for k in range(N):                                    # outer wall
            for x, y in ((k, 0), (k, N - 1), (0, k), (N - 1, k)):
                self.put(x, y, WALL, 5.0)

        # -- shelter block
        self.area(1, 1, 20, 20, GRASS)
        for b in ((2, 2, 5, 6, 6), (9, 2, 13, 5, 7), (17, 2, 20, 6, 6),
                  (2, 16, 5, 20, 7), (9, 18, 13, 20, 6), (17, 15, 20, 19, 7)):
            self.solid(*b)
        openings = {(14, 11): "door", (10, 14): "window", (7, 11): "window", (10, 8): "window"}
        self.hollow(7, 8, 14, 14, 3.2, "shelter", openings)
        for (x, y), kind in openings.items():
            self._barrier(x, y, kind, 120 if kind == "door" else 70, x in (7, 14))
        for x, y in ((8, 9), (8, 13), (12, 13)):
            self.box(x, y, "shelter", "crate")
        self.stash, self.bench, self.bed = 9 * N + 13, 9 * N + 12, 12 * N + 8
        for i in (self.stash, self.bench, self.bed):
            self.block[i], self.height[i] = LOW, 0.9
        self.home = 11 * N + 11

        # -- south city, centre, apartments
        for b in ((26, 2, 32, 9, 14), (36, 2, 44, 8, 18), (26, 13, 31, 20, 10),
                  (35, 12, 39, 20, 22), (42, 12, 44, 20, 12),
                  (26, 26, 31, 31, 16), (39, 26, 44, 31, 24),
                  (26, 39, 31, 44, 20), (39, 39, 44, 44, 12),
                  (50, 26, 56, 33, 26), (60, 26, 69, 32, 18),
                  (50, 37, 55, 44, 15), (60, 37, 69, 44, 20),
                  (26, 64, 30, 69, 12), (40, 64, 44, 69, 15)):
            self.solid(*b)
        for y in range(34, 37):
            for x in range(34, 37):
                self.put(x, y, LOW, 0.8)                      # fountain
        for x, y in ((33, 5), (34, 16), (41, 10), (33, 29), (29, 35), (41, 34),
                     (58, 30), (57, 41), (66, 35), (20, 9), (32, 60), (41, 53)):
            self.box(x, y, "city", "dumpster")

        # -- supermarket
        self.hollow(51, 4, 68, 18, 4.5, "supermarket",
                    {(51, 10), (51, 11), (60, 18), (61, 18)})
        stock = {(54, 7), (57, 7), (63, 7), (66, 10), (55, 10), (62, 13), (57, 13), (65, 13), (66, 5)}
        for y in (7, 10, 13):
            for x in list(range(54, 59)) + list(range(62, 67)):
                if (x, y) not in stock:
                    self.put(x, y, LOW, 1.1)
                    self.shelves.append((x, y))
        for x, y in sorted(stock):
            self.box(x, y, "supermarket", "shelf")

        # -- hospital
        self.hollow(51, 52, 68, 68, 4.5, "hospital", {(59, 52), (60, 52)})
        for x in range(52, 68):
            if x not in (54, 60, 65):
                self.put(x, 58, WALL, 4.5)
            if x not in (55, 60, 66):
                self.put(x, 62, WALL, 4.5)
        for y in range(63, 68):
            self.put(57, y, WALL, 4.5)
            self.put(63, y, WALL, 4.5)
        for x, y in ((52, 54), (66, 55), (52, 60), (67, 60), (53, 67), (56, 65), (59, 67), (62, 66), (67, 66)):
            self.box(x, y, "hospital", "cabinet")

        # -- forest and bunker
        self.area(1, 26, 20, 44, FOREST, "forest")
        self.area(1, 50, 20, 70, FOREST, "forest")
        self.hollow(4, 58, 13, 67, 3.2, "bunker", {(13, 62)})
        self._barrier(13, 62, "bunker", 9999, True)
        for x, y in ((5, 59), (5, 66), (9, 66), (11, 59), (5, 63)):
            self.box(x, y, "bunker", "locker")
        for x, y in ((5, 30), (12, 40), (18, 33), (8, 35), (17, 54), (17, 66), (5, 53)):
            self.box(x, y, "forest", "log")

        # -- helipad
        self.area(29, 51, 41, 62, PAVE)
        self.heli = 57 * N + 35
        for y in range(56, 59):
            self.put(35, y, LOW, 2.0)

        keep = {self.home, self.heli - 1, 62 * N + 14, 62 * N + 15}
        for c in self.containers:                       # keep access free
            for d in (1, -1, N, -N):
                keep.add(c.cell + d)
        for _ in range(420):
            x, y = rng.randrange(1, 21), rng.choice([rng.randrange(26, 45), rng.randrange(50, 71)])
            i = y * N + x
            if self.zone[i] == "forest" and self.block[i] == FREE and i not in keep:
                near = sum(self.block[i + d] == TREE for d in (1, -1, N, -N, N + 1, N - 1, 1 - N, -N - 1))
                if near == 0:
                    self.put(x, y, TREE, rng.uniform(5, 9))
                    self.trees.append((x, y))
        lanes = (22, 24, 46, 48)
        for _ in range(26):                             # wrecked cars (2 cells)
            r, k = rng.choice(lanes), rng.randrange(3, N - 4)
            horiz = rng.random() < 0.5
            cells = [(k, r), (k + 1, r)] if horiz else [(r, k), (r, k + 1)]
            if all(self.free(x, y) and y * N + x not in keep for x, y in cells):
                for x, y in cells:
                    self.put(x, y, LOW, 1.1)
                self.cars.append((cells[0], horiz, rng.randrange(6)))
        for x in (21, 25, 45, 49):
            for y in range(6, N - 3, 11):
                self.lamps.append((x, y))

        # -- movement cost for the player and for zombies
        self.cost_p, self.cost_z = [INF] * (N * N), [INF] * (N * N)
        for i in range(N * N):
            if self.block[i] == FREE:
                self.cost_p[i] = self.cost_z[i] = TERRAIN_COST[self.tile[i]]
        for b in self.barriers.values():
            self.refresh(b)
        self.has_keycard = True
        self.refresh_all()
        self.reach = distances_from(self.cost_p, N, self.home)
        self.has_keycard = False
        self.refresh_all()
        for c in self.containers:
            spots = [c.cell + d for d in (1, -1, N, -N) if c.cell + d in self.reach]
            if not spots:
                return False
            c.access = min(spots, key=lambda i: self.reach[i])
        return self.heli - 1 in self.reach

    def _barrier(self, x, y, kind, hp, vertical):
        i = y * N + x
        self.put(x, y, BARRIER, 3.2)
        self.barriers[i] = Barrier(i, kind, hp, vertical)

    def refresh(self, b):
        """Update both movement grids after a door/window changes."""
        if b.kind == "bunker":
            self.cost_z[b.cell] = INF
            self.cost_p[b.cell] = 1.0 if getattr(self, "has_keycard", False) else INF
        else:
            self.cost_z[b.cell] = 1.0 + max(0, b.hp) / 15.0   # cost of breaking in
            self.cost_p[b.cell] = 1.0 if b.kind == "door" else INF

    def refresh_all(self):
        for b in self.barriers.values():
            self.refresh(b)

    # ---- CSP: item placement -----------------------------------------------------
    def placement_csp(self):
        zones = {}
        for k, c in enumerate(self.containers):
            zones.setdefault(c.zone, []).append(k)
        want = {"axe": ["shelter"], "flashlight": ["shelter"], "pistol": ["city"],
                "shotgun": ["bunker"], "keycard": ["hospital"]}
        for k in (1, 2, 3):
            want["food%d" % k] = ["supermarket"]
            want["water%d" % k] = ["supermarket"]
            want["fuel%d" % k] = ["city", "forest", "supermarket", "hospital"]
            want["clue%d" % k] = ["bunker"]
        for k in (1, 2):
            want["antiviral%d" % k] = ["hospital"]
            want["medicine%d" % k] = ["supermarket", "hospital"]
        rng = random.Random(self.seed + 7)
        domains = {}
        for var, zs in want.items():
            d = [c for z in zs for c in zones[z]]
            if var.startswith("pistol"):          # unary: must be near the start
                d = [c for c in d if self.reach[self.containers[c].access] < 60]
            rng.shuffle(d)
            domains[var] = d
        cs = self.containers

        def gap(a, b):
            ax, ay = centre(cs[a].cell)
            bx, by = centre(cs[b].cell)
            return math.hypot(ax - bx, ay - by)

        def ok(v1, a, v2, b):
            if a == b:
                return False                      # one key item per container
            k1, k2 = v1.rstrip("123"), v2.rstrip("123")
            if k1 == k2 == "fuel":                # spread fuel over the city
                return cs[a].zone != cs[b].zone and gap(a, b) >= 40
            if {k1, k2} == {"keycard", "antiviral"}:
                return gap(a, b) >= 8             # explore more than one room
            return True

        return CSP(domains, ok)

    def _place_items(self):
        self.csp = self.placement_csp()
        self.placement = self.csp.solve()
        if not self.placement:
            raise RuntimeError("item placement has no solution")
        for var, k in self.placement.items():
            self.containers[k].items.append(var.rstrip("123"))
        rng = random.Random(self.seed + 11)
        loot = {"shelter": ["wood", "water", "food"],
                "city": ["wood", "scrap", "ammo", "bottle", "food", "water", "battery"],
                "supermarket": ["food", "water", "battery", "bottle", "food", "water"],
                "hospital": ["medicine", "medicine", "water", "battery", "ammo"],
                "forest": ["wood", "wood", "food", "scrap", "ammo"],
                "bunker": ["ammo", "ammo", "food", "water", "scrap", "medicine"]}
        for c in self.containers:
            for _ in range(rng.choice((1, 2, 2, 3))):
                c.items.append(rng.choice(loot[c.zone]))

    # ---- geometry queries ------------------------------------------------------------
    def opaque(self, i):
        b = self.block[i]
        if b == BARRIER:
            return self.barriers[i].hp > 0
        return b == WALL or b == TREE

    def visible(self, x0, y0, x1, y1, low_blocks=False):
        """Line of sight, sampled every quarter cell."""
        d = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(d / (CELL * 0.25)))
        end = cell_of(x1, y1)
        start = cell_of(x0, y0)
        for k in range(1, steps):
            t = k / steps
            i = cell_of(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
            if i == end or i == start:
                continue
            if self.opaque(i) or (low_blocks and self.block[i] == LOW):
                return False
        return True

    def slide(self, x, y, dx, dy, r, cost, over_low=False):
        """Move a circle, sliding along walls."""

        def hit(px, py):
            for ox in (-r, r):
                for oy in (-r, r):
                    i = cell_of(px + ox, py + oy)
                    if cost[i] == INF and not (over_low and self.block[i] == LOW):
                        return True
            return False
        if hit(x, y):                     # already stuck: move to nearest free cell
            i = cell_of(x, y)
            if cost[i] < INF:
                cx, cy = centre(i)
                return x + (cx - x) * 0.2, y + (cy - y) * 0.2
            for rad in range(1, 5):
                for j in (i + a * N + b for a in range(-rad, rad + 1) for b in range(-rad, rad + 1)):
                    if 0 <= j < N * N and cost[j] < INF:
                        return centre(j)
        if not hit(x + dx, y):
            x += dx
        if not hit(x, y + dy):
            y += dy
        return x, y


# =============================================================================
# 6. GAME SIMULATION  (no graphics here, so it can also run in tests)
# =============================================================================
DAY_SECONDS = 420.0
KINDS = {"walker": dict(hp=100, speed=3.0, damage=9, size=1.0),
         "runner": dict(hp=65, speed=5.0, damage=7, size=0.95),
         "brute": dict(hp=260, speed=2.6, damage=20, size=1.35)}
GUNS = {"axe": dict(damage=45, range=2.6, wait=0.65, noise=3, cone=0.9),
        "pistol": dict(damage=42, range=38, wait=0.35, noise=20, cone=0.10),
        "shotgun": dict(damage=130, range=14, wait=0.95, noise=26, cone=0.28)}
MISSIONS = {1: "The Awakening", 2: "Find Supplies", 3: "The Hospital", 4: "The Secret", 5: "The Escape"}
CLUES = ["Lab log: the virus spreads by bite. Sound draws the infected.",
         "Army order: the city is sealed. Evacuation helicopter left on the north pad.",
         "Pilot's note: tanks are empty. Three fuel cans are hidden around the city."]


class Command:
    """What the player (or the autopilot) wants to do this frame."""

    def __init__(self):
        self.mx = self.my = 0.0
        self.sprint = self.crouch = self.jump = self.attack = self.interact = False
        self.yaw = None


class Zombie:
    ids = itertools.count()

    def __init__(self, x, y, kind, horde=False):
        self.id = next(Zombie.ids)
        self.x, self.y, self.kind, self.horde = x, y, kind, horde
        k = KINDS[kind]
        self.hp, self.speed, self.damage, self.size = k["hp"], k["speed"], k["damage"], k["size"]
        self.yaw = random.uniform(-math.pi, math.pi)
        self.state, self.path, self.goal = "wander", [], None
        self.think = random.uniform(0, 0.3)
        self.wait = self.stagger = 0.0
        self.sound = self.last_seen = None
        self.lost = INF
        self.moving = 0.0
        self.why = []
        self.dead = 0.0


class Sim:
    def __init__(self, seed=1, risk_weight=6.0):
        random.seed(seed)
        self.rng = random.Random(seed + 99)
        self.city = City(seed)
        self.zrules, self.arules = Prolog(ZOMBIE_RULES), Prolog(ADVISOR_RULES)
        self.x, self.y = centre(self.city.home)
        self.z = self.vz = 0.0
        self.yaw = 0.0
        self.health = self.hunger = self.thirst = self.stamina = 100.0
        self.inv = {"bottle": 3}
        self.stored = {}
        self.found = {}                       # everything ever collected
        self.weapon = None
        self.weapon_level = self.light_level = 1
        self.light, self.charge = False, 100.0
        self.crouching = self.sprinting = self.sleeping = False
        self.speed_now = 0.0
        self.hour, self.day, self.time = 8.0, 1, 0.0
        self.mission, self.returning = 1, False
        self.clues = 0
        self.fuelled, self.countdown = False, None
        self.won = self.over = False
        self.cause = ""
        self.cool = self.noise_timer = self.hurt = 0.0
        self.zombies, self.kills, self.damage_taken, self.walked = [], 0, 0.0, 0.0
        self.events, self.log = [], deque(maxlen=6)
        self.known = {}                       # zombie id -> (x, y, time seen)
        self.sound_cells = {}
        self.sound_age = 9.0
        self.advice, self.why = "mission", []
        self.advice_timer = 0.0
        self.risk_weight = risk_weight
        self.route, self.route_goal, self.route_timer = [], None, 0.0
        self.danger = None
        self.plan, self.plan_stops, self.ga, self.ga_info = [], [], None, None
        self.horde_day = 0
        self.spawn_timer = 0.0
        self.path_budget = 0
        self._populate()
        self.say("You wake up alone. Search the house.")

    # ---- small helpers ----------------------------------------------------------
    @property
    def night(self):
        return self.hour >= 20 or self.hour < 6

    @property
    def cell(self):
        return cell_of(self.x, self.y)

    @property
    def zone(self):
        return self.city.zone[self.cell]

    @property
    def in_shelter(self):
        return self.zone == "shelter"

    def have(self, item):
        return self.inv.get(item, 0)

    def say(self, text):
        self.log.append((self.time, text))
        self.events.append(("say", text))

    def dist(self, i):
        x, y = centre(i)
        return math.hypot(x - self.x, y - self.y)

    def _populate(self):
        cells = [i for i in self.city.reach if self.city.zone[i] not in ("shelter", "bunker")
                 and self.dist(i) > 26]
        rng = self.rng
        hospital = [i for i in cells if self.city.zone[i] == "hospital"]
        market = [i for i in cells if self.city.zone[i] == "supermarket"]
        for i in rng.sample(hospital, 6):
            self.zombies.append(Zombie(*centre(i), rng.choice(("walker", "runner", "brute"))))
        for i in rng.sample(market, 3):
            self.zombies.append(Zombie(*centre(i), "walker"))
        for i in rng.sample(cells, 13):
            self.zombies.append(Zombie(*centre(i), rng.choice(("walker", "walker", "walker", "runner"))))

    def _spawn(self, count, horde, near=None):
        x, y = near or (self.x, self.y)
        cells = [i for i in self.city.reach if self.city.zone[i] in ("city", "forest")
                 and 34 < math.hypot(centre(i)[0] - x, centre(i)[1] - y) < 70 and self.dist(i) > 30]
        for i in self.rng.sample(cells, min(count, len(cells))):
            if sum(not z.dead for z in self.zombies) >= 34:
                break
            self.zombies.append(Zombie(*centre(i), self.rng.choice(("walker", "walker", "runner")), horde))

    # ---- sound: bounded BFS -------------------------------------------------------
    def make_noise(self, x, y, steps, show=True):
        i = cell_of(x, y)
        if self.city.cost_z[i] == INF:
            free = [j for j in (i + 1, i - 1, i + N, i - N) if self.city.cost_z[j] < INF]
            if not free:
                return
            i = free[0]
        cells = flood(self.city.cost_z, N, i, steps)
        if show:
            self.sound_cells, self.sound_age = cells, 0.0
        for z in self.zombies:
            if not z.dead and cell_of(z.x, z.y) in cells:
                z.sound = (x, y)

    # ---- hazard map for risk-aware A* ------------------------------------------------
    def danger_map(self):
        """Cost added around zombies the player has actually seen or heard."""
        extra = [0.0] * (N * N)
        for x, y, seen in self.known.values():
            fade = max(0.0, 1.0 - (self.time - seen) / 25.0)
            cx, cy = int(x // CELL), int(y // CELL)
            for yy in range(max(0, cy - 5), min(N, cy + 6)):
                for xx in range(max(0, cx - 5), min(N, cx + 6)):
                    d = math.hypot(xx - cx, yy - cy)
                    if d < 5.5:
                        extra[yy * N + xx] += self.risk_weight * fade * (1 - d / 5.5)
        return extra

    def safest_route(self, goal):
        self.danger = self.danger_map() if self.risk_weight else None
        return astar(self.city.cost_p, N, self.cell, goal, self.danger)

    # ---- objective ---------------------------------------------------------------------
    def objective(self):
        f = self.found.get
        if self.mission == 1:
            return "Search the house: axe %d/1, flashlight %d/1" % (min(1, f("axe", 0)), min(1, f("flashlight", 0)))
        if self.mission == 2:
            if self.returning:
                return "Return to the shelter and store the supplies"
            return "Supermarket: food %d/3, water %d/3, medicine %d/1" % (
                min(3, f("food", 0)), min(3, f("water", 0)), min(1, f("medicine", 0)))
        if self.mission == 3:
            if self.returning:
                return "Return to the shelter and store the medicine"
            return "Hospital: antiviral %d/2, bunker keycard %d/1" % (f("antiviral", 0), f("keycard", 0))
        if self.mission == 4:
            return "Forest bunker: read the secret files %d/3" % self.clues
        if self.countdown is not None:
            return "Helicopter ready in %d s - survive!" % max(0, math.ceil(self.countdown)) \
                if self.countdown > 0 else "GET IN THE HELICOPTER!"
        return "Collect fuel %d/3, then refuel the helicopter" % min(3, f("fuel", 0))

    def target(self):
        """Cell to walk to for the mission, using only what the player may know:
        contents are hidden, except fuel, whose place the clues reveal."""
        c = self.city
        if self.returning:
            return self._beside(c.stash)
        if self.mission == 5:
            if self.found.get("fuel", 0) >= 3 or self.fuelled:
                return c.heli - 1
            pool = [k for k in c.containers if "fuel" in k.items and not k.searched]
        else:
            zone = {1: "shelter", 2: "supermarket", 3: "hospital", 4: "bunker"}[self.mission]
            pool = [k for k in c.containers if k.zone == zone and not k.searched]
            if self.mission == 2 and not pool:
                pool = [k for k in c.containers if k.zone in ("city", "hospital") and not k.searched]
        if self.plan and self.mission in (2, 3):              # follow the GA plan
            self.plan = [k for k in self.plan if not k.searched]
            if self.plan and self.plan[0] in pool:
                return self.plan[0].access
        if not pool:
            return self._beside(c.stash)
        return min(pool, key=lambda k: self.dist(k.access)).access

    def _beside(self, i):
        return min((i + d for d in (1, -1, N, -N) if self.city.cost_p[i + d] < INF), key=self.dist)

    def _progress(self):
        f = self.found.get
        if self.mission == 1 and f("axe") and f("flashlight"):
            self._next("Mission 2: the supermarket is east. Go in daylight.")
        elif self.mission == 2 and not self.returning and f("food", 0) >= 3 and f("water", 0) >= 3 and f("medicine", 0) >= 1:
            self.returning = True
            self.say("Enough supplies. Get back to the shelter.")
        elif self.mission == 3 and not self.returning and f("antiviral", 0) >= 2 and f("keycard"):
            self.returning = True
            self.say("You have the antiviral and a keycard. Go home.")
        elif self.mission == 4 and self.clues >= 3:
            self._next("Fuel caches are now marked on your map.")

    def _next(self, text):
        self.mission += 1
        self.returning = False
        self.plan, self.plan_stops, self.route_goal = [], [], None
        self.events.append(("mission", self.mission))
        self.say(text)

    # ---- interaction ------------------------------------------------------------------------
    def nearest_interactive(self):
        """(prompt, action, argument) for the closest usable object."""
        c, best, best_d = self.city, None, 2.9
        options = [(k.cell, "Search " + k.kind, "search", k) for k in c.containers if not k.searched]
        options += [(c.stash, "Store / restock supplies", "stash", None),
                    (c.bed, "Sleep until morning" if self.night else "Rest", "sleep", None)]
        up = self.can_upgrade()
        options.append((c.bench, "Upgrade " + up if up else "Workbench: need scrap / batteries", "upgrade", None))
        for b in c.barriers.values():
            if b.kind != "bunker" and b.hp < b.max_hp and self.in_shelter:
                options.append((b.cell, "Barricade %s (%d%%, 1 wood)" % (b.kind, 100 * max(0, b.hp) / b.max_hp), "repair", b))
            if b.kind == "bunker" and not c.has_keycard:
                options.append((b.cell, "Bunker is locked: keycard needed", "locked", b))
        if self.mission == 5:
            text = "Refuel helicopter" if not self.fuelled else "Board helicopter"
            for i in (c.heli, c.heli + N, c.heli - N):
                options.append((i, text, "heli", None))
        for cell, text, act, arg in options:
            d = self.dist(cell)
            if d < best_d and c.visible(self.x, self.y, *centre(cell)):
                best, best_d = (text, act, arg), d
        return best

    def can_upgrade(self):
        if self.light_level < 3 and self.have("battery") >= 1 and self.have("scrap") >= 1 and self.found.get("flashlight"):
            return "flashlight (1 battery + 1 scrap)"
        if self.weapon_level < 3 and self.have("scrap") >= 2:
            return "weapons (2 scrap)"
        return None

    def interact(self):
        opt = self.nearest_interactive()
        if not opt:
            return False
        _, act, arg = opt
        c = self.city
        if act == "search":
            arg.searched = True
            for item in arg.items:
                self._gain(item)
            self.events.append(("pickup", arg))
            self.say("Found: " + ", ".join(arg.items))
            self.route_goal = None
            self._progress()
        elif act == "stash":
            limit = {"food": 2, "water": 2, "medicine": 3, "battery": 2}
            for k in ("food", "water", "medicine", "battery", "antiviral"):
                total = self.have(k) + self.stored.get(k, 0)
                keep = min(total, limit.get(k, 0))
                self.inv[k], self.stored[k] = keep, total - keep
            self.events.append(("click",))
            self.say("Supplies stored, backpack restocked.")
            if self.returning:
                if self.mission == 2:
                    self._next("Mission 3: search the hospital, north-east.")
                elif self.mission == 3:
                    self._next("Mission 4: find the bunker in the north-west forest.")
        elif act == "upgrade":
            up = self.can_upgrade()
            if up and up.startswith("flash"):
                self.inv["battery"] -= 1
                self.inv["scrap"] -= 1
                self.light_level += 1
            elif up:
                self.inv["scrap"] -= 2
                self.weapon_level += 1
            if up:
                self.events.append(("click",))
                self.say("Upgraded " + up.split(" (")[0])
        elif act == "repair":
            if self.have("wood"):
                self.inv["wood"] -= 1
                arg.hp = min(arg.max_hp, max(0, arg.hp) + 80)
                c.refresh(arg)
                self.events.append(("hammer", arg))
        elif act == "sleep":
            if self._besieged():
                self.say("Too dangerous to sleep now!")
            else:
                self.sleeping = True
                self.sleep_until = self.time + 25
        elif act == "heli":
            if not self.fuelled:
                if self.have("fuel") >= 3:
                    self.fuelled, self.countdown = True, 30.0
                    self.say("Engine starting. The noise is drawing them in!")
                    self.events.append(("heli",))
                    self._spawn(12, True, centre(c.heli))
                else:
                    self.say("The tanks are empty: 3 fuel cans needed.")
            elif self.countdown <= 0:
                self.won = self.over = True
                self.events.append(("win",))
        return True

    def _gain(self, item):
        self.found[item] = self.found.get(item, 0) + 1
        amount = 8 if item == "ammo" else 1
        if item == "clue":
            self.say(CLUES[self.clues % 3])
            self.clues += 1
            return
        self.inv[item] = self.inv.get(item, 0) + amount
        if item in GUNS:
            if item != "axe":
                self.inv["ammo"] = self.inv.get("ammo", 0) + 10
            self.weapon = item if self.weapon in (None, "axe") else self.weapon
        if item == "keycard":
            self.city.has_keycard = True
            self.city.refresh_all()

    def use(self, item):
        if not self.have(item):
            return False
        if item == "food":
            self.hunger = min(100, self.hunger + 45)
        elif item == "water":
            self.thirst = min(100, self.thirst + 50)
        elif item == "medicine":
            if self.health >= 100:
                return False
            self.health = min(100, self.health + 50)
        elif item == "battery":
            self.charge = 100
        elif item == "bottle":                               # decoy noise
            tx, ty = self.x, self.y
            for k in range(1, 15):
                nx, ny = self.x + math.cos(self.yaw) * k, self.y + math.sin(self.yaw) * k
                if self.city.opaque(cell_of(nx, ny)):
                    break
                tx, ty = nx, ny
            self.make_noise(tx, ty, 14)
            self.events.append(("bottle", tx, ty))
        else:
            return False
        self.inv[item] -= 1
        self.events.append(("use", item))
        return True

    # ---- combat ----------------------------------------------------------------------------------
    def attack(self):
        if self.cool > 0 or not self.weapon:
            return
        g = GUNS[self.weapon]
        gun = self.weapon != "axe"
        if gun and not self.have("ammo"):
            self.events.append(("empty",))
            self.cool = 0.4
            if self.have("axe"):
                self.weapon = "axe"
            return
        self.cool = g["wait"]
        if gun:
            self.inv["ammo"] -= 1
        self.events.append(("shot" if gun else "swing", self.weapon))
        self.make_noise(self.x, self.y, g["noise"], show=gun)
        targets = []
        for z in self.zombies:
            if z.dead:
                continue
            dx, dy = z.x - self.x, z.y - self.y
            d = math.hypot(dx, dy)
            off = abs(wrap(math.atan2(dy, dx) - self.yaw))
            # a body 0.5 m wide covers a larger angle when it is close
            if d < g["range"] and off < g["cone"] + math.atan2(0.5, max(d, 0.1)):
                if self.city.visible(self.x, self.y, z.x, z.y):
                    targets.append((d, z))
        targets.sort(key=lambda t: t[0])
        for d, z in targets[:1 if self.weapon == "pistol" else 3]:
            dmg = g["damage"] * (1 + 0.3 * (self.weapon_level - 1))
            if self.weapon == "shotgun":
                dmg *= max(0.35, 1 - d / 18)
            z.hp -= dmg
            z.stagger = 0.35 if z.kind != "brute" else 0.12
            z.last_seen, z.lost = (self.x, self.y), 0.0
            self.events.append(("hit", z))
            if z.hp <= 0:
                z.dead = 0.001
                self.kills += 1

    # ---- zombie reasoning --------------------------------------------------------------------------
    def zombie_facts(self, z):
        dx, dy = self.x - z.x, self.y - z.y
        d = math.hypot(dx, dy)
        facts = [("distance", d)]
        if d < 30 and self.city.visible(z.x, z.y, self.x, self.y, low_blocks=self.crouching):
            facts.append("line_of_sight")
        if abs(wrap(math.atan2(dy, dx) - z.yaw)) < 1.05:
            facts.append("in_view_cone")
        if self.night: facts.append("night")
        if self.light: facts.append("flashlight_on")
        if self.crouching: facts.append("crouching")
        if z.sound: facts.append("heard_sound")
        if z.horde: facts.append("horde")
        if z.last_seen: facts.append(("lost_player", z.lost))
        if self._barrier_ahead(z): facts.append("barrier_ahead")
        return facts

    def _barrier_ahead(self, z):
        for i in z.path[:2]:
            b = self.city.barriers.get(i)
            if b and b.hp > 0 and math.hypot(centre(i)[0] - z.x, centre(i)[1] - z.y) < 2.4:
                return b
        return None

    def _zombie_think(self, z):
        sol, z.why = self.zrules.once("decide(A)", self.zombie_facts(z))
        old, z.state = z.state, sol["A"]
        if z.state in ("chase", "attack"):
            if old not in ("chase", "attack"):
                self.events.append(("alert", z))
            z.last_seen, z.lost, z.sound = (self.x, self.y), 0.0, None
            goal = (self.x, self.y)
        elif z.state == "breach":
            return
        elif z.state == "investigate":
            goal = z.sound
            if math.hypot(goal[0] - z.x, goal[1] - z.y) < 2.5:
                z.sound = None
                z.last_seen, z.lost = goal, 6.0
        elif z.state == "search":
            goal = z.last_seen
            if math.hypot(goal[0] - z.x, goal[1] - z.y) < 3 or not z.path:
                goal = self._random_near(z.last_seen, 4)
        elif z.state == "siege":
            goal = (self.x, self.y) if self.mission == 5 and self.fuelled else centre(self.city.home)
        else:
            if z.path or self.rng.random() < 0.9:
                return
            goal = self._random_near((z.x, z.y), 6)
        g = cell_of(*goal)
        here = cell_of(z.x, z.y)
        if self.city.cost_z[g] == INF:
            near = [j for j in (g + 1, g - 1, g + N, g - N, g + N + 1, g + N - 1, g - N + 1, g - N - 1)
                    if 0 <= j < N * N and self.city.cost_z[j] < INF]
            if not near:
                return
            g = min(near, key=lambda j: abs(j % N - here % N) + abs(j // N - here // N))
        if (g != z.goal or not z.path) and self.path_budget > 0 and self.city.cost_z[here] < INF:
            self.path_budget -= 1
            r = astar(self.city.cost_z, N, here, g, max_nodes=2500)
            z.path, z.goal = (r.path[1:] if r else []), g

    def _random_near(self, p, r):
        i = cell_of(*p)
        x, y = i % N + self.rng.randint(-r, r), i // N + self.rng.randint(-r, r)
        x, y = min(N - 2, max(1, x)), min(N - 2, max(1, y))
        return centre(y * N + x) if self.city.cost_z[y * N + x] < INF else p

    def _zombie_step(self, z, dt):
        z.moving = 0.0
        if z.dead:
            z.dead += dt
            return
        z.lost += dt
        z.wait -= dt
        z.stagger -= dt
        z.think -= dt
        if z.think <= 0:
            z.think = 0.25 if math.hypot(z.x - self.x, z.y - self.y) < 45 or z.horde else 0.8
            self._zombie_think(z)
        if z.stagger > 0:
            return
        d = math.hypot(self.x - z.x, self.y - z.y)
        boost = 1.2 if self.night else 1.0
        if z.state == "attack":
            z.yaw = turn(z.yaw, math.atan2(self.y - z.y, self.x - z.x), dt * 8)
            if d < 1.9 and z.wait <= 0 and self.z < 1.8:
                z.wait = 1.1 / boost
                self.hurt_player(z.damage * boost, "the infected")
                self.events.append(("bite", z))
            return
        if z.state == "breach":
            b = self._barrier_ahead(z)
            if b and z.wait <= 0:
                z.wait = 1.2
                b.hp -= z.damage * 1.3
                self.events.append(("bang", b))
                self.city.refresh(b)
                if b.hp <= 0:
                    self.say("A %s has been broken!" % b.kind)
            return
        if z.state == "chase" and d < 9 and self.city.cost_p[self.cell] < INF \
                and self.city.visible(z.x, z.y, self.x, self.y, True):
            tx, ty = self.x, self.y
        elif z.path:
            tx, ty = centre(z.path[0])
            if math.hypot(tx - z.x, ty - z.y) < 0.6:
                z.path.pop(0)
                return
            b = self.city.barriers.get(z.path[0])
            if b and b.hp > 0 and math.hypot(tx - z.x, ty - z.y) < 1.7:
                z.think = min(z.think, 0.0)
                return
        else:
            return
        speed = {"chase": z.speed, "investigate": z.speed * 0.7, "search": z.speed * 0.6,
                 "siege": z.speed * 0.7}.get(z.state, 0.9) * boost
        a = math.atan2(ty - z.y, tx - z.x)
        z.yaw = turn(z.yaw, a, dt * 7)
        z.moving = speed
        z.x, z.y = self.city.slide(z.x, z.y, math.cos(a) * speed * dt, math.sin(a) * speed * dt,
                                   0.35, self.city.cost_z)

    def hurt_player(self, amount, cause):
        self.health -= amount
        self.damage_taken += amount
        self.hurt = 1.0
        self.sleeping = False
        if self.health <= 0 and not self.over:
            self.health, self.over, self.cause = 0, True, cause
            self.events.append(("dead",))

    def _besieged(self):
        return any(not z.dead and z.state in ("chase", "breach", "attack", "siege")
                   and math.hypot(z.x - self.x, z.y - self.y) < 22 for z in self.zombies)

    # ---- survival advisor -----------------------------------------------------------------------------
    def advisor_facts(self):
        near = [(math.hypot(z.x - self.x, z.y - self.y), z) for z in self.zombies
                if not z.dead and z.id in self.known]
        facts = [("health", round(self.health)), ("hunger", round(self.hunger)), ("thirst", round(self.thirst)),
                 ("attackers", sum(d < 12 and z.state in ("chase", "attack") for d, z in near)),
                 ("nearest", round(min([d for d, _ in near], default=99), 1)),
                 ("shelter_distance", round(self.dist(self.city.home)))]
        for item, count in self.inv.items():
            if count > 0:
                facts.append(("have", item))
        if self.have("ammo") and (self.have("pistol") or self.have("shotgun")):
            facts.append(("have", "gun"))
        if self.night: facts.append("night")
        if self.in_shelter: facts.append("in_shelter")
        if self.mission == 5: facts.append("final_mission")
        if self._besieged(): facts.append("under_siege")
        if self.can_upgrade(): facts.append("can_upgrade")
        if any(b.kind != "bunker" and b.hp < 60 for b in self.city.barriers.values()):
            facts.append("barricade_weak")
        return facts

    def _advise(self):
        best = max(self.arules.query("advice(A, P)", self.advisor_facts()), key=lambda s: s[0]["P"])
        self.advice, self.why = best[0]["A"], best[1]

    # ---- GA supply planner -------------------------------------------------------------------------------
    def start_plan(self, max_stops=10):
        """Plan a supply run over unopened containers near the player's zone."""
        prior = {"supermarket": 5.0, "hospital": 5.0, "city": 2.5, "forest": 2.0, "bunker": 4.0, "shelter": 1.0}
        focus = {2: "supermarket", 3: "hospital", 4: "bunker"}.get(self.mission)
        cost = self.city.cost_p
        extra = self.danger_map()
        first = distances_from(cost, N, self.cell, extra)
        pool = [k for k in self.city.containers if not k.searched and k.access in first]
        value = lambda k: prior[k.zone] * (3 if k.zone == focus else 1)
        pool.sort(key=lambda k: value(k) - 0.03 * first[k.access], reverse=True)
        pool = pool[:max_stops]
        if len(pool) < 3:
            return False
        home = self.city.home
        points = [k.access for k in pool] + [home]
        dist = [[0.0] + [first.get(p, 1e6) for p in points]]
        for k in pool:
            g = distances_from(cost, N, k.access, extra)
            dist.append([g.get(self.cell, 1e6)] + [g.get(p, 1e6) for p in points])
        dist.append([0.0] * (len(pool) + 2))
        prob = SupplyRun(dist, [value(k) for k in pool], budget=230, capacity=8)
        self.ga_prob, self.ga_pool = prob, pool
        self.ga = genetic(prob, random.Random(self.city.seed), 40, 60)
        self.ga_info = (0, 0.0)
        return True

    def _run_plan(self, generations=2):
        for _ in range(generations):
            step = next(self.ga, None)
            if step is None:
                self.ga = None
                self.say("Supply plan ready: %d stops" % len(self.plan))
                return
            gen, order, fit = step
            trip, _, _ = self.ga_prob.decode(order)
            self.plan = [self.ga_pool[s] for s in trip]
            self.plan_stops = list(self.plan)
            self.ga_info = (gen, fit)

    # ---- main step -------------------------------------------------------------------------------------------
    def step(self, dt, cmd):
        if self.over:
            return
        self.time += dt
        fast = 14.0 if self.sleeping else 1.0
        self.hour += dt * fast * 24 / DAY_SECONDS
        if self.hour >= 24:
            self.hour -= 24
            self.day += 1
        self._needs(dt)
        self._player(dt, cmd)
        self.cool -= dt
        self.sound_age += dt
        self.hurt = max(0.0, self.hurt - dt * 1.5)

        # zombies seen, or heard moving close by, enter the player's memory
        for z in self.zombies:
            if z.dead:
                self.known.pop(z.id, None)
            elif (int(self.time * 4) + z.id) % 4 == 0:
                d = math.hypot(z.x - self.x, z.y - self.y)
                if d < 9 or (d < (22 if self.night else 40) and self.city.visible(self.x, self.y, z.x, z.y)):
                    self.known[z.id] = (z.x, z.y, self.time)
        for k in [k for k, v in self.known.items() if self.time - v[2] > 25]:
            del self.known[k]

        self.path_budget = 3
        for z in self.zombies:
            self._zombie_step(z, dt)
        self._separate()
        self.zombies = [z for z in self.zombies if z.dead < 12]

        # population: a horde every night, slow repopulation in the day
        if self.hour >= 21 and self.horde_day != self.day:
            self.horde_day = self.day
            self._spawn(3 + 2 * self.day, True, centre(self.city.home))
            self.say("Night %d: a horde is moving towards the shelter." % self.day)
            self.events.append(("horde",))
        self.spawn_timer += dt
        if self.spawn_timer > 14:
            self.spawn_timer = 0
            if sum(not z.dead for z in self.zombies) < 18:
                self._spawn(1, False)
        if self.countdown is not None and self.countdown > 0:
            self.countdown -= dt
            if int(self.countdown * 2) % 6 == 0:
                self.make_noise(*centre(self.city.heli - 1), 30, show=False)
            if self.countdown <= 0:
                self.say("Helicopter ready. Get in!")
        if self.ga:
            self._run_plan()

        self.advice_timer -= dt
        if self.advice_timer <= 0:
            self.advice_timer = 0.4
            self._advise()
        self.route_timer -= dt
        goal = self.route_target()
        if self.route_timer <= 0 or goal != self.route_goal:
            self.route_timer, self.route_goal = 1.0, goal
            r = self.safest_route(goal)
            self.route = r.path if r else []

    def route_target(self):
        a = self.advice
        if a in ("shelter", "sleep", "hold", "repair"):
            return self.city.home
        if isinstance(a, tuple) and a[0] == "find":
            zones = {"water": ("supermarket", "city"), "food": ("supermarket", "city", "forest"),
                     "medicine": ("hospital", "supermarket")}.get(a[1], ("city",))
            if self.stored.get(a[1]):
                return self._beside(self.city.stash)
            pool = [k for k in self.city.containers if not k.searched and k.zone in zones]
            if pool:
                return min(pool, key=lambda k: self.dist(k.access)).access
        return self.target()

    def _needs(self, dt):
        m = 3.0 if self.sleeping else 1.0
        self.hunger = max(0.0, self.hunger - 0.20 * m * dt)
        self.thirst = max(0.0, self.thirst - 0.27 * m * dt)
        starving = (self.hunger <= 0) + (self.thirst <= 0)
        if starving:
            self.health -= 1.2 * starving * dt
            if self.health <= 0:
                self.hurt_player(1, "hunger and thirst")
        elif self.hunger > 50 and self.thirst > 50:
            self.health = min(100, self.health + (3.0 if self.sleeping else 0.35) * dt)
        if self.light:
            self.charge = max(0.0, self.charge - 0.55 * dt / self.light_level)
            if self.charge <= 0:
                if self.have("battery"):
                    self.use("battery")
                else:
                    self.light = False
        if self.sleeping and (not self.night and self.hour >= 6 and self.time > self.sleep_until - 20
                              or self._besieged()):
            self.sleeping = False
            self.say("You wake up.")

    def _player(self, dt, cmd):
        if cmd.yaw is not None:
            self.yaw = cmd.yaw
        length = math.hypot(cmd.mx, cmd.my)
        if length > 0.1 or cmd.attack:
            self.sleeping = False
        if self.sleeping:
            self.speed_now = 0
            return
        self.crouching = cmd.crouch and self.z <= 0.01
        top = 100 if self.thirst > 25 else 45                 # thirst cuts stamina
        self.sprinting = cmd.sprint and length > 0.1 and not self.crouching and self.stamina > 1
        if self.sprinting:
            self.stamina = max(0.0, self.stamina - 13 * dt)
        else:
            self.stamina = min(top, self.stamina + 11 * dt) if self.stamina < top else top
        speed = 1.9 if self.crouching else 6.4 if self.sprinting else 3.9
        speed /= 1 + 0.25 * (self.city.cost_p[self.cell] - 1) if self.city.cost_p[self.cell] < INF else 1
        self.speed_now = 0.0
        if length > 0.1:
            nx, ny = self.city.slide(self.x, self.y, cmd.mx / length * speed * dt, cmd.my / length * speed * dt,
                                     0.38, self.city.cost_p, over_low=self.z > 0.9)
            moved = math.hypot(nx - self.x, ny - self.y)
            self.walked += moved
            self.speed_now = moved / dt
            self.x, self.y = nx, ny
        ground = 1.1 if self.city.block[self.cell] == LOW else 0.0     # stand on cars
        if cmd.jump and self.z <= ground + 0.01 and self.stamina > 8:
            self.vz = 6.2
            self.stamina -= 8
        self.vz -= 15 * dt
        self.z += self.vz * dt
        if self.z <= ground:
            self.z, self.vz = ground, 0.0
        self.noise_timer -= dt
        if self.noise_timer <= 0 and self.speed_now > 0.5:
            self.noise_timer = 0.45
            self.make_noise(self.x, self.y, 1 if self.crouching else 7 if self.sprinting else 3)
        if cmd.attack:
            self.attack()
        if cmd.interact:
            self.interact()

    def _separate(self):
        live = [z for z in self.zombies if not z.dead]
        for a, b in itertools.combinations(live, 2):
            dx, dy = b.x - a.x, b.y - a.y
            if abs(dx) < 0.8 and abs(dy) < 0.8:
                d = math.hypot(dx, dy) or 0.01
                if d < 0.8:
                    p = (0.8 - d) * 0.25 / d
                    a.x, a.y = self.city.slide(a.x, a.y, -dx * p, -dy * p, 0.35, self.city.cost_z)
                    b.x, b.y = self.city.slide(b.x, b.y, dx * p, dy * p, 0.35, self.city.cost_z)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def turn(a, b, amount):
    d = wrap(b - a)
    return a + max(-amount, min(amount, d))


# =============================================================================
# 7. AUTOPILOT  (an agent that plays by following the expert system)
# =============================================================================


class Autopilot:
    def __init__(self, sim):
        self.sim = sim
        self.stuck = 0.0
        self.last = (sim.x, sim.y)
        self.flee_path, self.flee_time = [], 0.0
        self.planned = 0
        self.press = 0.0

    def command(self, dt):
        s, cmd = self.sim, Command()
        a = s.advice
        self.press -= dt
        if a in ("heal", "drink", "eat"):
            s.use({"heal": "medicine", "drink": "water", "eat": "food"}[a])
            s.advice_timer = 0
        s.light = bool(s.night and s.found.get("flashlight") and s.charge > 0 and not s.in_shelter)
        live = [(math.hypot(z.x - s.x, z.y - s.y), z) for z in s.zombies if not z.dead and z.id in s.known]
        d, foe = min(live, key=lambda t: t[0], default=(99, None))

        if a == "flee":
            return self._flee(cmd, live)
        hunters = [(d, z) for d, z in live if z.state in ("chase", "attack")
                   and s.city.visible(s.x, s.y, z.x, z.y)]
        if hunters and s.weapon:
            d, foe = min(hunters, key=lambda t: t[0])
            gun = s.have("ammo") and (("shotgun" if s.have("shotgun") and d < 9 else None)
                                      or ("pistol" if s.have("pistol") else None))
            s.weapon = gun or ("axe" if s.have("axe") else s.weapon)
            reach = 2.4 if s.weapon == "axe" else 14
            if d < reach:
                cmd.yaw = math.atan2(foe.y - s.y, foe.x - s.x)
                cmd.attack = True
                if s.weapon != "axe" and d < 5 or s.weapon == "axe" and d < 1.5 and s.cool > 0.15:
                    cmd.mx, cmd.my = -math.cos(cmd.yaw), -math.sin(cmd.yaw)
                return cmd
            if d < 5 and s.weapon == "axe":             # let it come to us
                cmd.yaw = math.atan2(foe.y - s.y, foe.x - s.x)
                return cmd
        if a in ("sleep", "repair", "upgrade") and s.in_shelter:
            return self._chore(cmd, a)
        if a == "hold":
            return cmd
        if s.mission in (2, 3) and not s.returning and self.planned != s.mission and not s.ga:
            self.planned = s.mission
            s.start_plan()
        return self._follow(cmd, s.route, s.route_goal, dt)

    def _follow(self, cmd, path, goal, dt):
        s = self.sim
        if s.cell == goal or not path:
            if self.press <= 0:
                self.press = 0.4
                cmd.interact = True
            gx, gy = centre(goal) if goal is not None else (s.x, s.y)
            if math.hypot(gx - s.x, gy - s.y) > 0.4:
                cmd.mx, cmd.my = gx - s.x, gy - s.y
            return cmd
        self._steer(cmd, path)
        cmd.sprint = s.stamina > 35 and any(z.state == "chase" for z in s.zombies if not z.dead and z.id in s.known)
        return cmd

    def _steer(self, cmd, path):
        s = self.sim
        # string pulling: aim at the furthest nearby path cell we can walk to
        k = min(range(len(path)), key=lambda k: s.dist(path[k]))
        aim = path[k]
        for j in path[k + 1:k + 5]:
            if not self._walkable(centre(j)):
                break
            aim = j
        tx, ty = centre(aim)
        cmd.mx, cmd.my = tx - s.x, ty - s.y
        cmd.yaw = turn(s.yaw, math.atan2(cmd.my, cmd.mx), 0.25)

    def _walkable(self, p):
        s, cost = self.sim, self.sim.city.cost_p
        steps = max(1, int(math.hypot(p[0] - s.x, p[1] - s.y) / 0.5))
        for k in range(steps + 1):
            x = s.x + (p[0] - s.x) * k / steps
            y = s.y + (p[1] - s.y) * k / steps
            for ox in (-0.42, 0.42):
                for oy in (-0.42, 0.42):
                    if k and cost[cell_of(x + ox, y + oy)] == INF:
                        return False
        return True

    def _flee(self, cmd, live):
        """Bounded search for the reachable cell furthest from known zombies."""
        s = self.sim
        if s.time > self.flee_time:
            self.flee_time = s.time + 0.8
            cells = flood(s.city.cost_p, N, s.cell, 11)

            def safety(i):
                x, y = centre(i)
                return min(math.hypot(z.x - x, z.y - y) for _, z in live) - 0.15 * s.dist(i) if live else 0
            goal = max(cells, key=safety)
            r = s.safest_route(goal)
            self.flee_path = r.path or []
        if self.flee_path:
            self._steer(cmd, self.flee_path)
        cmd.sprint = True
        return cmd

    def _chore(self, cmd, what):
        s, c = self.sim, self.sim.city
        if what == "repair":
            weak = min((b for b in c.barriers.values() if b.kind != "bunker"), key=lambda b: b.hp)
            spot = min((weak.cell + d for d in (1, -1, N, -N) if c.zone[weak.cell + d] == "shelter"
                        and c.cost_p[weak.cell + d] < INF), key=s.dist)
        else:
            spot = s._beside(c.bed if what == "sleep" else c.bench)
        if s.sleeping:
            return cmd
        if s.cell == spot:
            if self.press <= 0:
                self.press = 0.4
                opt = s.nearest_interactive()
                want = {"sleep": "sleep", "repair": "repair", "upgrade": "upgrade"}[what]
                if opt and opt[1] == want:
                    cmd.interact = True
                else:                                   # stand nearer to the object
                    obj = {"sleep": c.bed, "upgrade": c.bench}.get(what) or weak.cell
                    ox, oy = centre(obj)
                    cmd.mx, cmd.my = ox - s.x, oy - s.y
            else:
                obj = {"sleep": c.bed, "upgrade": c.bench}.get(what) or weak.cell
                ox, oy = centre(obj)
                cmd.mx, cmd.my = ox - s.x, oy - s.y
            return cmd
        r = astar(c.cost_p, N, s.cell, spot)
        if r:
            self._steer(cmd, r.path)
        return cmd


def simulate(args):
    """Play one whole game without graphics. Returns a result dictionary."""
    seed, risk, limit = args
    s = Sim(seed, risk)
    bot = Autopilot(s)
    dt = 1 / 20
    while not s.over and s.time < limit:
        s.step(dt, bot.command(dt))
        s.events.clear()
    return dict(seed=seed, risk=risk, won=s.won, mission=s.mission, time=round(s.time, 1), day=s.day,
                damage=round(s.damage_taken, 1), kills=s.kills, walked=round(s.walked), cause=s.cause,
                state=(s.advice, round(s.x), round(s.y), s.route_goal, s.objective()))


# =============================================================================
# 8. TESTS AND EXPERIMENTS
# =============================================================================


def run_tests():
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print("[%s] %s %s" % ("PASS" if ok else "FAIL", name, detail))

    rng = random.Random(5)
    city = City(3)
    cells = sorted(city.reach)
    pairs = [rng.sample(cells, 2) for _ in range(25)]
    cost = city.cost_p[:]
    for b in city.barriers.values():
        if b.kind == "bunker":
            cost[b.cell] = 1.0
    same = all(abs(astar(cost, N, a, b).cost - ucs(cost, N, a, b).cost) < 1e-6 for a, b in pairs)
    check("A* is as cheap as UCS on 25 random routes", same)
    check("A* expands fewer nodes than UCS",
          sum(astar(cost, N, a, b).expanded for a, b in pairs) < sum(ucs(cost, N, a, b).expanded for a, b in pairs))
    check("BFS never beats A* on cost", all(bfs(cost, N, a, b).cost >= astar(cost, N, a, b).cost - 1e-6 for a, b in pairs))
    tiny = [1.0] * 36
    for i in (8, 14, 20, 26):
        tiny[i] = INF
    check("IDS finds the same number of steps as BFS",
          len(ids(tiny, 6, 0, 17).path) == len(bfs(tiny, 6, 0, 17).path))
    boxed = [1.0] * 25
    for i in (6, 7, 8, 11, 13, 16, 17, 18):
        boxed[i] = INF
    check("Unreachable goal is reported as no path (failure case)", not astar(boxed, 5, 0, 12))
    corner = [1.0, INF, INF, 1.0]
    check("Diagonal cannot squeeze between two walls (failure case)", not astar(corner, 2, 0, 3))

    p = Prolog("parent(ali, sara). parent(sara, omar). parent(omar, zain)."
               "anc(X, Y) :- parent(X, Y). anc(X, Y) :- parent(X, Z), anc(Z, Y).")
    check("Prolog: recursion and backtracking", [s["W"] for s, _ in p.query("anc(ali, W)")] == ["sara", "omar", "zain"])
    check("Prolog: a false query fails", p.once("anc(zain, ali)") is None)
    z = Prolog(ZOMBIE_RULES)
    see = [("distance", 12.0), "line_of_sight", "in_view_cone"]
    decide = lambda f: z.once("decide(A)", f)[0]["A"]
    check("Zombie: visible player in daylight -> chase", decide(see) == "chase")
    check("Zombie: same distance but crouching -> not seen", decide(see + ["crouching"]) == "wander")
    check("Zombie: dark hides you, flashlight reveals you",
          decide(see + ["night"]) == "wander" and decide(see + ["night", "flashlight_on"]) == "chase")
    check("Zombie: close player -> attack", decide([("distance", 1.0), "line_of_sight"]) == "attack")
    adv = Prolog(ADVISOR_RULES)
    base = [("health", 90), ("hunger", 90), ("thirst", 90), ("attackers", 0), ("nearest", 99), ("shelter_distance", 10)]
    top = lambda f: max((s for s, _ in adv.query("advice(A, P)", f)), key=lambda s: s["P"])["A"]
    check("Advisor: healthy player -> continue mission", top(base) == "mission")
    check("Advisor: hurt with medicine -> heal", top([("health", 20)] + base[1:] + [("have", "medicine")]) == "heal")
    check("Advisor: thirsty without water -> find water", top(base[:2] + [("thirst", 10)] + base[3:]) == ("find", "water"))
    check("Advisor: four attackers -> flee",
          top(base[:3] + [("attackers", 4), ("nearest", 4)] + base[5:] + [("have", "axe")]) == "flee")

    good = 0
    for seed in range(1, 21):
        c = City(seed)
        a = c.placement
        good += all(c.csp.ok(v, a[v], w, a[w]) for v, w in itertools.combinations(a, 2))
    check("CSP: all constraints hold in 20 cities", good == 20)
    check("CSP: impossible problem is detected (failure case)",
          CSP({"a": [1], "b": [1]}, lambda v, x, w, y: x != y).solve() is None)

    prob = random_supply(random.Random(2), 7)
    _, best = exhaustive(prob)
    *_, (_, order, fit) = genetic(prob, random.Random(1))
    check("GA reaches the true optimum on a 7-stop run", abs(fit - best) < 1e-6)
    trip, _, used = prob.decode(order)
    check("GA trip respects budget and capacity", used <= prob.budget and len(trip) <= prob.capacity)

    s = Sim(1)
    s.zombies = []
    s.health, s.inv["medicine"] = 40, 1
    s.use("medicine")
    check("Medicine restores 50 health", s.health == 90)
    s.hunger = s.thirst = 0
    for _ in range(100):
        s.step(0.05, Command())
    check("Starvation damages health", s.health < 80)
    x, y = centre(s.city.home)
    print("\n%d of %d tests passed" % (sum(results), len(results)))
    return all(results)


def random_supply(rng, k):
    pts = [(rng.uniform(0, 70), rng.uniform(0, 70)) for _ in range(k + 2)]
    dist = [[math.hypot(a[0] - b[0], a[1] - b[1]) for b in pts] for a in pts]
    return SupplyRun(dist, [rng.choice((2, 3, 5, 8)) for _ in range(k)], budget=150, capacity=8)


def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else 0.0


def run_bench(games=12):
    out = {}
    rng = random.Random(42)
    print("1) SEARCH: 30 random routes in the city (IDS: short routes only)")
    city = City(1)
    cost = city.cost_p[:]
    for b in city.barriers.values():
        if b.kind == "bunker":
            cost[b.cell] = 1.0
    cells = sorted(city.reach)
    pairs = [rng.sample(cells, 2) for _ in range(30)]
    short = []
    while len(short) < 10:
        a, b = rng.sample(cells, 2)
        if len(bfs(cost, N, a, b).path) <= 13:
            short.append((a, b))

    def measure(fn, ps):
        rows = []
        for a, b in ps:
            t = time.perf_counter()
            r = fn(cost, N, a, b)
            rows.append(((time.perf_counter() - t) * 1000, r.expanded, r.peak, r.cost, r.cost / astar(cost, N, a, b).cost))
        return [round(mean(c), 3) for c in zip(*rows)]
    for name, fn, ps in (("A*", astar, pairs), ("UCS", ucs, pairs), ("BFS", bfs, pairs), ("DFS", dfs, pairs),
                         ("IDS short", ids, short), ("A* short", astar, short), ("BFS short", bfs, short)):
        out.setdefault("search", {})[name] = m = measure(fn, ps)
        print("   %-10s %9.2f ms  expanded %9.1f  peak frontier %7.1f  cost %7.1f  cost/optimal %.3f" % (name, *m))

    print("2) CSP: item placement in 20 cities (limit 200000 nodes)")
    rows = {"smart": [], "plain": []}
    for seed in range(1, 21):
        c = City(seed)
        for key in rows:
            csp = c.placement_csp()
            t = time.perf_counter()
            sol = csp.solve(smart=key == "smart")
            rows[key].append(((time.perf_counter() - t) * 1000, csp.nodes, csp.backtracks, sol is not None))
    for key, r in rows.items():
        out.setdefault("csp", {})[key] = m = [round(mean(c), 2) for c in zip(*r)] + [max(x[1] for x in r)]
        print("   %-6s %8.2f ms  nodes %9.1f  backtracks %9.1f  solved %.0f%%  worst nodes %d" % (key, m[0], m[1], m[2], m[3] * 100, m[4]))

    print("3) SUPPLY RUN: percentage of the best known fitness, 15 problems each")
    for k in (8, 14):
        table = {}
        for q in range(15):
            prob = random_supply(random.Random(100 * k + q), k)
            res = {}
            methods = {"GA": lambda: list(genetic(prob, random.Random(q)))[-1][2],
                       "Hill climbing": lambda: hill_climb(prob, random.Random(q))[1],
                       "HC, 10 restarts": lambda: hill_climb(prob, random.Random(q), 10)[1],
                       "Nearest first": lambda: greedy_run(prob)[1]}
            if k == 8:
                methods["Exhaustive"] = lambda: exhaustive(prob)[1]
            for name, fn in methods.items():
                prob.evaluations = 0
                t = time.perf_counter()
                f = fn()
                res[name] = (f, (time.perf_counter() - t) * 1000, prob.evaluations)
            top = max(r[0] for r in res.values())
            for name, (f, ms, ev) in res.items():
                table.setdefault(name, []).append((100 * f / top, ms, ev, f >= top - 1e-6))
        for name, r in table.items():
            out.setdefault("ga%d" % k, {})[name] = m = [round(mean(c), 2) for c in zip(*r)]
            print("   k=%-2d %-16s %6.2f%%  %8.1f ms  evaluations %8.0f  best found in %3.0f%%" % (k, name, m[0], m[1], m[2], 100 * m[3]))

    print("4) FULL GAMES by the AI agent: shortest path versus risk-aware A*")
    from multiprocessing import Pool
    jobs = [(s, r, 1500) for s in range(101, 101 + games) for r in (0.0, 6.0)]
    with Pool(max(1, min(4, (os.cpu_count() or 2) - 2))) as pool:
        res = pool.map(simulate, jobs, chunksize=1)
    out["games"] = res
    for r in (0.0, 6.0):
        g = [x for x in res if x["risk"] == r]
        print("   risk weight %.0f: escaped %d/%d  damage %.0f  damage per minute %.1f  kills %.1f  walked %.0f m  time %.0f s" % (
            r, sum(x["won"] for x in g), len(g), mean(x["damage"] for x in g),
            60 * sum(x["damage"] for x in g) / sum(x["time"] for x in g),
            mean(x["kills"] for x in g), mean(x["walked"] for x in g), mean(x["time"] for x in g)))
    return out


# =============================================================================
# 9. SOUND AND MUSIC  (synthesised with numpy: no audio files needed)
# =============================================================================
RATE = 22050


def make_audio(folder, progress=lambda t: None):
    """Create every sound once and cache it as WAV files."""
    import wave
    import numpy as np
    os.makedirs(folder, exist_ok=True)
    rs = np.random.RandomState(7)
    tt = lambda d: np.arange(int(d * RATE)) / RATE
    noise = lambda d: rs.uniform(-1, 1, int(d * RATE))

    def band(x, lo, hi):
        """Band-pass filter in the frequency domain."""
        f = np.fft.rfft(x)
        w = np.fft.rfftfreq(len(x), 1 / RATE)
        f *= 1 / (1 + (w / hi) ** 6) * (1 - 1 / (1 + (w / max(lo, 1)) ** 6))
        return np.fft.irfft(f, len(x))

    def add(buf, at, sig):                     # wraps round, so loops are seamless
        idx = (int(at * RATE) + np.arange(len(sig))) % len(buf)
        np.add.at(buf, idx, sig)

    def reverb(x, seconds=2.5, wet=0.5):
        n = min(len(x), int(seconds * RATE))
        ir = np.zeros(len(x))
        ir[:n] = rs.normal(size=n) * np.exp(-np.arange(n) / RATE * 5 / seconds)
        w = np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(ir), len(x))
        return x + wet * w * (np.abs(x).max() + 1e-9) / (np.abs(w).max() + 1e-9)

    def save(name, x, level=0.85):
        x = np.asarray(x) / (np.abs(x).max() + 1e-9) * level
        with wave.open(os.path.join(folder, name + ".wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes((x * 32767).astype("<i2").tobytes())

    hz = lambda m: 440 * 2 ** ((m - 69) / 12)

    def saw(f, t, parts=9):
        return sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, parts))

    def pad(m, d):
        t = tt(d)
        env = np.minimum(t / 1.4, 1) * np.minimum((d - t) / 1.4, 1)
        return env * sum(np.sin(2 * np.pi * hz(m) * r * t + p) / k for k in (1, 2, 3)
                         for r, p in ((k * 0.997, 0), (k * 1.003, 1)))

    def piano(m, d=2.5):
        t = tt(d)
        return np.minimum(t * 200, 1) * sum(np.sin(2 * np.pi * hz(m) * k * t) * np.exp(-t * (1.6 + k)) / k for k in range(1, 6))

    progress("Composing music...")
    # calm daytime theme: Am - F - C - G with a sparse piano line
    b = np.zeros(32 * RATE)
    for k, (root, ch) in enumerate([(45, (57, 60, 64)), (41, (57, 60, 65)), (48, (55, 60, 64)), (43, (55, 59, 62))] * 2):
        at = k * 4
        for m in ch:
            add(b, at, 0.16 * pad(m, 5.2))
        add(b, at, 0.34 * pad(root - 12, 5.0))
        for j, m in enumerate((ch[0] + 12, ch[2], ch[1] + 12, ch[2] + 12)):
            if (k * 4 + j) % 5 != 3:
                add(b, at + j, 0.5 * piano(m))
    for at, m in ((2, 76), (6.5, 72), (10, 74), (14, 71), (18, 76), (21, 79), (22.5, 77), (26, 76), (30, 71)):
        add(b, at, 0.7 * piano(m, 3.5))
    save("music_day", reverb(b, 3, 0.7), 0.7)
    # night: drone, wind, dissonant bells and a slow heartbeat
    b = np.zeros(32 * RATE)
    t = tt(32)
    b += 0.5 * np.sin(2 * np.pi * 36.71875 * t) + 0.3 * np.sin(2 * np.pi * 55 * t) * (1 + 0.6 * np.sin(2 * np.pi * t / 8))
    b += 2.2 * band(noise(32), 180, 520) * (0.6 + 0.4 * np.sin(2 * np.pi * t / 16))
    for at, m in ((1, 74), (3.5, 75), (9, 68), (12, 81), (16, 74), (18.4, 73), (23, 80), (27, 69), (28, 70)):
        add(b, at, 0.35 * piano(m, 4))
    for m, at in ((50, 4), (51, 12), (50, 20), (56, 24)):
        add(b, at, 0.12 * pad(m, 7))
    for k in range(20):
        for off, g in ((0, 0.8), (0.28, 0.5)):
            s = tt(0.25)
            add(b, k * 1.6 + off, g * np.sin(2 * np.pi * 48 * s) * np.exp(-s * 18))
    save("music_night", reverb(b, 3, 0.6), 0.75)
    # chase: 150 bpm drums, driving bass, string stabs
    beat = 0.4
    b = np.zeros(int(32 * beat * RATE))
    s = tt(0.3)
    kick = np.sin(2 * np.pi * (45 * s + 9 * (1 - np.exp(-s * 30)))) * np.exp(-s * 13)
    snare = band(noise(0.25), 700, 6000) * np.exp(-tt(0.25) * 20)
    hat = band(noise(0.06), 5000, 10000) * np.exp(-tt(0.06) * 70)
    for k in range(32):
        add(b, k * beat, 1.1 * kick)
        if k % 2:
            add(b, k * beat, 1.2 * snare)
        if k % 8 == 7:
            add(b, (k + 0.5) * beat, 0.8 * snare)
        for h in (0, 0.25, 0.5, 0.75):
            add(b, (k + h) * beat, (0.7 if h == 0.5 else 0.3) * hat)
        root = (33, 33, 29, 32)[k // 8]
        for h in range(2):
            u = tt(beat / 2)
            add(b, (k + h / 2) * beat, 0.45 * saw(hz(root + (12 if (k * 2 + h) % 8 in (3, 6) else 0)), u) * np.exp(-u * 7))
        if k % 4 in (0, 3):
            u = tt(0.5)
            for m in ((57, 60, 64), (57, 60, 64), (53, 57, 60), (56, 59, 64))[k // 8]:
                add(b, k * beat, 0.16 * saw(hz(m), u, 7) * np.minimum(u * 60, 1) * np.exp(-u * 6))
    save("music_chase", reverb(b, 1.0, 0.25), 0.8)

    progress("Creating sound effects...")
    save("pistol", noise(0.5) * np.exp(-tt(0.5) * 22) + 0.9 * np.sin(2 * np.pi * 70 * tt(0.5)) * np.exp(-tt(0.5) * 14))
    save("shotgun", band(noise(1.0), 30, 5000) * np.exp(-tt(1.0) * 8) * 2 + np.sin(2 * np.pi * 52 * tt(1.0)) * np.exp(-tt(1.0) * 9))
    save("axe", band(noise(0.3), 500, 2200) * np.sin(np.pi * tt(0.3) / 0.3) ** 2, 0.5)
    save("hit", band(noise(0.25), 60, 900) * np.exp(-tt(0.25) * 18) + 0.5 * np.sin(2 * np.pi * 85 * tt(0.25)) * np.exp(-tt(0.25) * 20))
    for k in range(3):
        d = 1.3 + 0.3 * k
        t = tt(d)
        f = 78 + 14 * k + 9 * np.sin(2 * np.pi * 2.3 * t) + 4 * np.sin(2 * np.pi * 9 * t)
        ph = 2 * np.pi * np.cumsum(f) / RATE
        voice = sum(np.sin(ph * j) / j ** 0.6 for j in range(1, 22)) * (1 + 0.5 * np.sin(2 * np.pi * 27 * t)) + 1.5 * noise(d)
        save("groan%d" % k, (band(voice, 250, 750) + 0.4 * band(voice, 1000, 1700)) * np.sin(np.pi * t / d) ** 0.8)
    t = tt(0.55)
    ph = 2 * np.pi * np.cumsum(170 - 120 * t) / RATE
    save("alert", band(sum(np.sin(ph * j) / j ** 0.4 for j in range(1, 20)) * (1 + noise(0.55)), 300, 2400) * np.sin(np.pi * t / 0.55))
    save("bite", band(noise(0.35), 200, 1800) * np.exp(-tt(0.35) * 10) * (1 + np.sin(2 * np.pi * 38 * tt(0.35))))
    save("hurt", band(saw(130, tt(0.3), 14) + 0.5 * noise(0.3), 250, 1100) * np.exp(-tt(0.3) * 9), 0.6)
    save("step", band(noise(0.12), 90, 700) * np.exp(-tt(0.12) * 38), 0.6)
    save("bang", band(noise(0.4), 40, 500) * np.exp(-tt(0.4) * 14) + np.sin(2 * np.pi * 95 * tt(0.4)) * np.exp(-tt(0.4) * 18))
    save("glass", sum(np.sin(2 * np.pi * f * tt(0.7)) * np.exp(-tt(0.7) * d) for f, d in ((2300, 12), (3170, 9), (4210, 14), (5300, 20))) + noise(0.7) * np.exp(-tt(0.7) * 30))
    save("click", np.sin(2 * np.pi * 900 * tt(0.07)) * np.exp(-tt(0.07) * 60), 0.4)
    b = np.zeros(int(0.7 * RATE))
    for k, m in enumerate((72, 76, 79)):
        add(b, k * 0.07, piano(m, 0.45))
    save("pickup", b, 0.55)
    b = np.zeros(int(5 * RATE))
    for k, m in enumerate((57, 60, 64, 69, 72, 76, 81)):
        add(b, k * 0.18, piano(m, 3))
        add(b, 1.2, 0.2 * pad(m, 3.5))
    save("win", b)
    t = tt(4.0)
    save("heli", band(noise(4.0), 40, 900) * (0.25 + np.abs(np.sin(np.pi * 11 * t)) ** 5) + 0.25 * np.sin(2 * np.pi * 90 * t))
    save("rain", band(noise(6.0), 900, 7000), 0.4)
    b = np.zeros(int(1.0 * RATE))
    for at, g in ((0, 1), (0.25, 0.7)):
        add(b, at, g * np.sin(2 * np.pi * 52 * tt(0.2)) * np.exp(-tt(0.2) * 20))
    save("heart", b)
    open(os.path.join(folder, "done"), "w").close()


# =============================================================================
# 10. 3D GRAPHICS
# =============================================================================
try:
    import numpy as np
    from panda3d.core import (Point2, Point3, AntialiasAttrib, CardMaker, Filename, Geom, GeomEnums, GeomNode, GeomTriangles,
                              GeomVertexArrayFormat, GeomVertexData, GeomVertexFormat, InternalName, KeyboardButton,
                              LineSegs, ModifierButtons, MouseButton, NodePath, PTA_LVecBase4f, SamplerState, Shader,
                              TextNode, Texture, TransparencyAttrib, Vec3, Vec4, WindowProperties, loadPrcFileData)
    from direct.showbase.ShowBase import ShowBase
    from direct.filter.FilterManager import FilterManager
    GRAPHICS = True
except ImportError:
    ShowBase, GRAPHICS = object, False

M_PLAIN, M_BRICK, M_ROAD, M_GRASS, M_WOOD, M_FACADE, M_CONCRETE, M_TILES, M_LEAF, M_CLOTH = range(10)

WORLD_VERT = """#version 130
in vec4 p3d_Vertex; in vec3 p3d_Normal; in vec4 p3d_Color; in vec2 p3d_MultiTexCoord0;
uniform mat4 p3d_ModelViewProjectionMatrix; uniform mat4 p3d_ModelMatrix; uniform vec4 p3d_ColorScale;
out vec3 wpos; out vec3 wn; out vec4 col; out vec2 mat; out vec3 lpos;
void main() {
  gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
  wpos = (p3d_ModelMatrix * p3d_Vertex).xyz; lpos = p3d_Vertex.xyz;
  wn = mat3(p3d_ModelMatrix) * p3d_Normal; col = p3d_Color * p3d_ColorScale; mat = p3d_MultiTexCoord0;
}"""

WORLD_FRAG = """#version 130
in vec3 wpos; in vec3 wn; in vec4 col; in vec2 mat; in vec3 lpos; out vec4 frag;
uniform vec3 sunDir; uniform vec3 sunCol; uniform vec3 ambCol; uniform vec3 fogCol; uniform float fogDen;
uniform vec3 eye; uniform vec3 flashPos; uniform vec3 flashDir; uniform float flashPow; uniform float night; uniform float wet;
uniform vec4 lampPos[6]; uniform vec4 lampCol[6]; uniform sampler2D hmap;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);
  return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y); }
float fbm(vec2 p) { return noise(p)*0.55 + noise(p*2.7)*0.3 + noise(p*7.1)*0.15; }
float top(vec2 p) { return texture(hmap, p / 144.0).r * 32.0; }
float shadow(vec3 p, vec3 d, float len, int n, float jit) {
  for (int k = 0; k < n; k++) { vec3 q = p + d * (len * (float(k) + jit) / float(n)); if (top(q.xy) > q.z + 0.05) return 0.0; }
  return 1.0; }
void main() {
  vec3 n = normalize(wn); vec3 c = col.rgb; int m = int(mat.x + 0.5); float glow = mat.y; float shine = 0.0;
  vec2 uv = abs(n.z) > 0.5 ? wpos.xy : (abs(n.x) > abs(n.y) ? wpos.yz : wpos.xz);
  float dirt = fbm(uv * 0.35);
  if (m == 5 && abs(n.z) > 0.5) m = 6;            // no windows on roofs
  if (m == 1) { vec2 b = uv * vec2(2.2, 5.0); b.x += 0.5 * mod(floor(b.y), 2.0); vec2 f = fract(b);
    float mortar = step(0.06, f.x) * step(0.12, f.y); c *= mix(0.62, 0.85 + 0.3 * hash(floor(b)), mortar); c *= 0.7 + 0.5 * dirt; }
  else if (m == 2) { c *= 0.72 + 0.35 * dirt + 0.18 * noise(uv * 14.0); float crack = abs(fbm(uv * 0.8) - 0.5);
    c *= smoothstep(0.0, 0.018, crack) * 0.45 + 0.55; shine = wet * smoothstep(0.45, 0.6, dirt); }
  else if (m == 3) { float g = fbm(uv * 0.5); c = mix(c, vec3(0.36, 0.29, 0.17), smoothstep(0.5, 0.75, g)); c *= 0.65 + 0.6 * noise(uv * 6.0); }
  else if (m == 4) { float pl = fract(uv.x * 2.0 + uv.y * 0.0); c *= 0.75 + 0.3 * noise(vec2(floor(uv.x * 2.0) * 7.0, uv.y * 3.0)); c *= 0.55 + 0.45 * smoothstep(0.0, 0.08, pl); }
  else if (m == 5) { vec2 w = uv / vec2(2.6, 3.0); vec2 id = floor(w), f = fract(w); float r = hash(id + floor(n.xy * 9.0));
    float win = step(0.22, f.x) * step(f.x, 0.78) * step(0.28, f.y) * step(f.y, 0.82);
    float edge = step(0.17, f.x) * step(f.x, 0.83) * step(0.22, f.y) * step(f.y, 0.87) - win;
    c *= 0.62 + 0.6 * dirt; c *= 1.0 - 0.35 * smoothstep(0.55, 0.8, noise(vec2(uv.x * 1.6, uv.y * 0.12)));
    c = mix(c, c * 1.35, edge);
    vec3 glass = mix(vec3(0.05, 0.07, 0.08), vec3(0.16, 0.2, 0.22), f.y * step(0.35, r));
    float bar = step(0.485, f.x) * step(f.x, 0.515);
    c = mix(c, mix(glass, c, bar), win * step(1.0, id.y + step(0.0, wpos.z - 3.0)));
    glow += win * (1.0 - bar) * step(0.955, r) * night * 0.9; if (r > 0.955 && win > 0.5 && night > 0.3) c = vec3(1.0, 0.62, 0.25);
    float ivy = smoothstep(0.55, 0.62, fbm(uv * 0.55 + 3.0) - 0.022 * wpos.z); c = mix(c, vec3(0.13, 0.22, 0.08) * (0.6 + 0.8 * noise(uv * 9.0)), ivy); }
  else if (m == 6) { c *= 0.7 + 0.45 * dirt; c *= 0.93 + 0.12 * noise(uv * 11.0); }
  else if (m == 7) { vec2 t = floor(uv), f = fract(uv); c *= 0.82 + 0.13 * mod(t.x + t.y, 2.0); c *= step(0.03, f.x) * step(0.03, f.y) * 0.25 + 0.75;
    c *= 0.6 + 0.6 * dirt; shine = 0.15; }
  else if (m == 8) { c *= 0.55 + 0.8 * noise(uv * 3.5) * noise(uv.yx * 7.0 + 2.0) + 0.25; }
  else if (m == 9) { c *= 0.8 + 0.35 * noise(lpos.xz * 17.0 + lpos.y * 5.0); }
  vec3 p = wpos + n * 0.08; float jit = hash(gl_FragCoord.xy * 0.017) ;
  float nl = max(dot(n, sunDir), 0.0); float sh = nl > 0.0 ? shadow(p, sunDir, 26.0, 26, jit) : 0.0;
  float cover = top(wpos.xy + n.xy * 0.3); float indoor = step(0.05, cover) * step(cover, 0.3) * step(wpos.z, 4.4);
  vec3 light = ambCol * (0.72 + 0.28 * n.z) * (1.0 - 0.52 * indoor) + sunCol * nl * sh * (1.0 - 0.9 * indoor);
  if (abs(n.z) > 0.5 && wpos.z < 0.3) {      // soft darkening beside walls
    float ao = 0.0; for (int k = 0; k < 4; k++) { vec2 o = k == 0 ? vec2(.8,0) : k == 1 ? vec2(-.8,0) : k == 2 ? vec2(0,.8) : vec2(0,-.8); ao += step(1.0, top(wpos.xy + o)); }
    light *= 1.0 - 0.15 * ao; }
  vec3 view = normalize(eye - wpos);
  for (int k = 0; k < 6; k++) { vec3 L = lampPos[k].xyz - wpos; float d = length(L); float r = lampPos[k].w;
    if (d < r) { float a = 1.0 - d / r; L /= d; light += lampCol[k].rgb * a * a * (0.35 + 0.65 * max(dot(n, L), 0.0)); } }
  if (flashPow > 0.0) { vec3 L = flashPos - wpos; float d = length(L); L /= d; float cone = smoothstep(0.86, 0.97, dot(-L, flashDir));
    if (cone > 0.0) { float s = shadow(p, L, min(d, 30.0) * 0.96, 10, jit);
      light += vec3(1.0, 0.93, 0.78) * cone * s * flashPow * (0.3 + 0.7 * max(dot(n, L), 0.0)) / (1.0 + 0.012 * d * d); } }
  vec3 outc = c * light;
  outc += shine * pow(1.0 - max(dot(view, n), 0.0), 3.0) * fogCol * 1.2;
  outc = mix(outc, col.rgb * 1.6, clamp(glow, 0.0, 1.0));
  if (m == 5 && glow > 0.0) outc = mix(outc, c * 1.3, glow);
  float dist = length(eye - wpos); float fog = 1.0 - exp(-pow(dist * fogDen, 1.5));
  fog *= mix(1.0, 0.75, clamp(wpos.z / 30.0, 0.0, 1.0));
  frag = vec4(mix(outc, fogCol, fog * (1.0 - 0.5 * clamp(glow, 0.0, 1.0))), col.a);
}"""

SKY_VERT = """#version 130
in vec4 p3d_Vertex; uniform mat4 p3d_ModelViewProjectionMatrix; out vec3 d;
void main() { d = p3d_Vertex.xyz; gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; }"""
SKY_FRAG = """#version 130
in vec3 d; out vec4 frag; uniform vec3 sunDir; uniform vec3 sunCol; uniform vec3 fogCol; uniform vec3 zenith; uniform float night; uniform float clock;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);
  return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y); }
void main() { vec3 v = normalize(d); float h = clamp(v.z, 0.0, 1.0); vec3 c = mix(fogCol, zenith, pow(h, 0.55));
  float s = max(dot(v, sunDir), 0.0); c += sunCol * (pow(s, 400.0) * 1.6 + pow(s, 9.0) * 0.28);
  vec2 q = v.xy / (v.z + 0.12); float cl = noise(q * 1.6 + clock * 0.01) * 0.6 + noise(q * 4.0 - clock * 0.015) * 0.4;
  cl = smoothstep(0.42, 0.85, cl) * smoothstep(0.02, 0.25, v.z);
  vec2 g = floor(v.xy / (v.z + 0.4) * 130.0); c += night * step(0.9965, hash(g)) * h * (1.0 - cl) * 0.9;
  c = mix(c, mix(fogCol * 1.15 + sunCol * 0.18, vec3(0.05, 0.06, 0.09), night), cl * 0.75); frag = vec4(c, 1.0); }"""

POST_VERT = """#version 130
in vec4 p3d_Vertex; in vec2 p3d_MultiTexCoord0; uniform mat4 p3d_ModelViewProjectionMatrix; out vec2 uv;
void main() { gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; uv = p3d_MultiTexCoord0; }"""
POST_FRAG = """#version 130
in vec2 uv; out vec4 frag; uniform sampler2D scene; uniform float hurt; uniform float low; uniform float clock; uniform float night;
void main() { vec3 c = texture(scene, uv).rgb; vec3 g = vec3(0.0);
  for (int k = 0; k < 12; k++) { float a = float(k) * 2.4; float r = 0.004 + 0.0016 * float(k);
    g += max(texture(scene, uv + vec2(cos(a), sin(a) * 1.7) * r).rgb - 0.62, 0.0); }
  c += g / 12.0 * 1.1; float grey = dot(c, vec3(0.3, 0.59, 0.11));
  c = mix(vec3(grey), c, 0.84 - 0.55 * low); c = c * (1.0 + c * 0.22) / (1.0 + c * 0.35); c = pow(c, vec3(0.93, 0.95, 1.0));
  vec2 v = uv - 0.5; float e = dot(v, v); c *= 1.0 - e * 1.15;
  c = mix(c, vec3(0.45, 0.0, 0.0), clamp(e * 2.6 * hurt + e * low * (0.8 + 0.3 * sin(clock * 6.0)), 0.0, 0.85));
  c += (fract(sin(dot(uv * 971.0 + clock, vec2(12.9898, 78.233))) * 43758.5) - 0.5) * 0.028; frag = vec4(c, 1.0); }"""

FACES = [((0, 0, 1), ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))),
         ((0, 0, -1), ((-1, 1, -1), (1, 1, -1), (1, -1, -1), (-1, -1, -1))),
         ((1, 0, 0), ((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1))),
         ((-1, 0, 0), ((-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1))),
         ((0, 1, 0), ((1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1))),
         ((0, -1, 0), ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)))]


class Batch:
    """Collects many simple shapes into one mesh (one draw call)."""
    fmt = None

    def __init__(self):
        self.v, self.i = [], []

    def quad(self, pts, n, col, mat=0, glow=0.0):
        k = len(self.v)
        for p in pts:
            self.v.append((*p, *n, *col, 1.0, mat, glow))
        self.i += (k, k + 1, k + 2, k, k + 2, k + 3)

    def box(self, x, y, z, sx, sy, sz, col, mat=0, glow=0.0, yaw=0.0, skip=()):
        """x, y = centre, z = bottom."""
        c, s = math.cos(yaw), math.sin(yaw)
        hx, hy, hz = sx / 2, sy / 2, sz / 2
        for f, (n, pts) in enumerate(FACES):
            if f in skip:
                continue
            out = []
            for px, py, pz in pts:
                px, py = px * hx, py * hy
                out.append((x + px * c - py * s, y + px * s + py * c, z + hz + pz * hz))
            self.quad(out, (n[0] * c - n[1] * s, n[0] * s + n[1] * c, n[2]), col, mat, glow)

    def ball(self, x, y, z, rx, ry, rz, col, mat=0, glow=0.0, seg=8, rings=5):
        k = len(self.v)
        for r in range(rings + 1):
            a = math.pi * r / rings - math.pi / 2
            for s in range(seg + 1):
                b = 2 * math.pi * s / seg
                n = (math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a))
                self.v.append((x + n[0] * rx, y + n[1] * ry, z + n[2] * rz, *n, *col, 1.0, mat, glow))
        self._grid(k, rings, seg)

    def limb(self, p, q, r0, r1, col, mat=0, glow=0.0, seg=7):
        """Tapered cylinder from p to q."""
        a, b = Vec3(*p), Vec3(*q)
        d = b - a
        d.normalize()
        u = d.cross(Vec3(0, 1, 0) if abs(d.y) < 0.9 else Vec3(1, 0, 0))
        u.normalize()
        w = d.cross(u)
        k = len(self.v)
        for c, r in ((a, r0), (b, r1)):
            for s in range(seg + 1):
                t = 2 * math.pi * s / seg
                n = u * math.cos(t) + w * math.sin(t)
                o = c + n * r
                self.v.append((o.x, o.y, o.z, n.x, n.y, n.z, *col, 1.0, mat, glow))
        self._grid(k, 1, seg)
        for c, r, m in ((a, r0, -d), (b, r1, d)):           # close both ends
            if r > 0.03:
                k = len(self.v)
                self.v.append((*c, *m, *col, 1.0, mat, glow))
                for s in range(seg + 1):
                    t = 2 * math.pi * s / seg
                    self.v.append((*(c + (u * math.cos(t) + w * math.sin(t)) * r), *m, *col, 1.0, mat, glow))
                for s in range(seg):
                    self.i += (k, k + 1 + s, k + 2 + s) if m == d else (k, k + 2 + s, k + 1 + s)

    def _grid(self, k, rows, seg):
        for r in range(rows):
            for s in range(seg):
                a = k + r * (seg + 1) + s
                self.i += (a, a + 1, a + seg + 2, a, a + seg + 2, a + seg + 1)

    def node(self, parent, name="mesh"):
        if Batch.fmt is None:
            arr = GeomVertexArrayFormat()
            F, G = GeomEnums.NT_float32, GeomEnums
            arr.addColumn(InternalName.getVertex(), 3, F, G.C_point)
            arr.addColumn(InternalName.getNormal(), 3, F, G.C_normal)
            arr.addColumn(InternalName.getColor(), 4, F, G.C_color)
            arr.addColumn(InternalName.getTexcoord(), 2, F, G.C_texcoord)
            f = GeomVertexFormat()
            f.addArray(arr)
            Batch.fmt = GeomVertexFormat.registerFormat(f)
        g = GeomNode(name)
        if self.v:
            data = GeomVertexData(name, Batch.fmt, Geom.UHStatic)
            data.uncleanSetNumRows(len(self.v))
            memoryview(data.modifyArray(0)).cast("B")[:] = np.asarray(self.v, np.float32).tobytes()
            tri = GeomTriangles(Geom.UHStatic)
            tri.setIndexType(GeomEnums.NT_uint32)
            ia = tri.modifyVertices()
            ia.uncleanSetNumRows(len(self.i))
            memoryview(ia).cast("B")[:] = np.asarray(self.i, np.uint32).tobytes()
            geom = Geom(data)
            geom.addPrimitive(tri)
            g.addGeom(geom)
        return parent.attachNewNode(g)


def make_person(parent, skin, shirt, trousers, hair, pack=None, zombie=False):
    """Jointed low-poly person facing +Y. Returns the nodes that are animated."""
    root = parent.attachNewNode("person")
    body = root.attachNewNode("body")
    body.setZ(0.92)
    C, blood = M_CLOTH, (0.17, 0.015, 0.015)
    b = Batch()
    b.limb((0, 0, 0.0), (0, 0, 0.3), 0.165, 0.18, shirt, C)
    b.limb((0, 0, 0.3), (0, 0, 0.52), 0.18, 0.2, shirt, C)
    b.ball(0, 0, 0.52, 0.225, 0.13, 0.09, shirt, C)
    b.ball(0, 0, 0.0, 0.17, 0.13, 0.11, trousers, C)
    b.limb((0, 0, 0.55), (0, 0.02, 0.68), 0.06, 0.055, skin, C)
    if zombie:
        b.ball(0.05, 0.14, 0.32, 0.08, 0.05, 0.12, blood, C)
        b.ball(-0.07, 0.13, 0.16, 0.05, 0.05, 0.07, blood, C)
    if pack:
        b.box(0, -0.24, 0.08, 0.34, 0.2, 0.46, pack, C)
        b.box(0, -0.36, 0.12, 0.24, 0.07, 0.2, tuple(c * 0.8 for c in pack), C)
        b.limb((-0.18, -0.24, 0.6), (0.18, -0.24, 0.6), 0.07, 0.07, (0.3, 0.27, 0.2), C)
        for s in (-1, 1):
            b.box(s * 0.12, 0.155, 0.2, 0.045, 0.03, 0.36, tuple(c * 0.7 for c in pack), C)
    b.node(body)
    head = body.attachNewNode("head")
    head.setZ(0.68)
    b = Batch()
    b.ball(0, 0.02, 0.12, 0.1, 0.12, 0.14, skin, C, seg=10, rings=7)
    b.ball(0, -0.015, 0.165, 0.112, 0.125, 0.115, hair, C, seg=10, rings=6)
    b.ball(0, 0.14, 0.1, 0.018, 0.025, 0.03, skin, C, seg=5, rings=3)
    for s in (-1, 1):
        b.ball(s * 0.042, 0.125, 0.135, 0.016, 0.014, 0.013, (1.0, 0.75, 0.2) if zombie else (0.05, 0.05, 0.05), 0, 0.9 if zombie else 0, seg=5, rings=3)
    if zombie:
        b.ball(0, 0.125, 0.045, 0.045, 0.025, 0.03, blood, 0, seg=6, rings=3)
    b.node(head)
    parts = dict(root=root, body=body, head=head)
    for s, k in ((-1, "L"), (1, "R")):
        arm = body.attachNewNode("arm")
        arm.setPos(s * 0.24, 0, 0.5)
        b = Batch()
        b.limb((0, 0, 0), (0, 0, -0.28), 0.07, 0.055, shirt, C)
        b.node(arm)
        fore = arm.attachNewNode("fore")
        fore.setZ(-0.28)
        b = Batch()
        b.ball(0, 0, 0, 0.055, 0.055, 0.055, shirt, C, seg=6, rings=4)
        b.limb((0, 0, 0), (0, 0, -0.24), 0.05, 0.036, skin, C)
        b.ball(0, 0, -0.29, 0.04, 0.045, 0.065, blood if zombie else skin, C, seg=6, rings=4)
        b.node(fore)
        leg = root.attachNewNode("leg")
        leg.setPos(s * 0.095, 0, 0.92)
        b = Batch()
        b.limb((0, 0, 0), (0, 0, -0.44), 0.092, 0.068, trousers, C)
        b.node(leg)
        shin = leg.attachNewNode("shin")
        shin.setZ(-0.44)
        b = Batch()
        b.ball(0, 0, 0, 0.068, 0.068, 0.068, trousers, C, seg=6, rings=4)
        b.limb((0, 0, 0), (0, 0, -0.4), 0.065, 0.048, trousers, C)
        b.box(0, 0.05, -0.48, 0.1, 0.25, 0.1, (0.09, 0.07, 0.06), C)
        b.node(shin)
        parts.update({"arm" + k: arm, "fore" + k: fore, "leg" + k: leg, "shin" + k: shin})
    return parts


class CityView:
    """Builds the 3D city once from the map data."""

    def __init__(self, city, render):
        self.city, self.root = city, render.attachNewNode("city")
        self.chunks = {}
        rng = random.Random(city.seed)
        self.roofs, self.boxes, self.barriers = [], {}, {}
        self._ground()
        self._buildings(rng)
        self._props(rng)
        for b in self.chunks.values():
            b.node(self.root)
        self._dynamic()

    def at(self, x, y):
        return self.chunks.setdefault((int(x // 36), int(y // 36)), Batch())

    def _ground(self):
        look = {ROAD: ((0.2, 0.2, 0.21), M_ROAD, 0.0), WALK: ((0.42, 0.41, 0.39), M_CONCRETE, 0.0),
                GRASS: ((0.2, 0.29, 0.1), M_GRASS, 0.0), FOREST: ((0.15, 0.23, 0.08), M_GRASS, 0.0),
                PAVE: ((0.34, 0.33, 0.31), M_CONCRETE, 0.0)}
        zones = {"supermarket": (0.6, 0.58, 0.52), "hospital": (0.5, 0.6, 0.58), "shelter": (0.4, 0.28, 0.18), "bunker": (0.36, 0.37, 0.36)}
        c = self.city
        for y in range(N):
            x = 0
            while x < N:
                key = (c.tile[y * N + x], c.zone[y * N + x])
                x1 = x
                while x1 < N and (c.tile[y * N + x1], c.zone[y * N + x1]) == key and x1 // 18 == x // 18:
                    x1 += 1
                if key[0] == FLOOR:
                    col, mat = zones[key[1]], M_WOOD if key[1] == "shelter" else M_TILES
                else:
                    col, mat, _ = look[key[0]]
                a, b, p, q = x * CELL, x1 * CELL, y * CELL, (y + 1) * CELL
                self.at(a, p).quad(((a, p, 0), (b, p, 0), (b, q, 0), (a, q, 0)), (0, 0, 1), col, mat)
                x = x1
        for r in (23, 47):                                # lane markings
            for k in range(1, N - 1, 2):
                for x, y, sx, sy in ((k, r, 1.8, 0.16), (r, k, 0.16, 1.8)):
                    if (22 <= k <= 24 or 46 <= k <= 48):
                        continue
                    px, py = (x + 0.5) * CELL, (y + 0.5) * CELL
                    self.at(px, py).box(px, py, 0, sx, sy, 0.02, (0.62, 0.58, 0.42), M_ROAD, skip=(1, 2, 3, 4, 5))
        for r in (22, 25, 46, 49):                        # kerbs
            for s in range(1, N - 1):
                if 22 <= s <= 24 or 46 <= s <= 48:
                    continue
                p = (s + 0.5) * CELL
                self.at(p, r * CELL).box(p, r * CELL, 0, CELL, 0.18, 0.1, (0.46, 0.45, 0.42), M_CONCRETE, skip=(1, 2, 3))
                self.at(r * CELL, p).box(r * CELL, p, 0, 0.18, CELL, 0.1, (0.46, 0.45, 0.42), M_CONCRETE, skip=(1, 4, 5))

    def _buildings(self, rng):
        c = self.city
        tones = [(0.46, 0.36, 0.3), (0.44, 0.43, 0.4), (0.5, 0.45, 0.35), (0.36, 0.38, 0.4), (0.42, 0.3, 0.26), (0.48, 0.47, 0.42)]
        for x0, y0, x1, y1, h in c.solids:
            col = rng.choice(tones)
            cx, cy = (x0 + x1 + 1) / 2 * CELL, (y0 + y1 + 1) / 2 * CELL
            sx, sy = (x1 - x0 + 1) * CELL, (y1 - y0 + 1) * CELL
            b = self.at(cx, cy)
            b.box(cx, cy, 0, sx, sy, h, col, M_FACADE, skip=(1,))
            b.box(cx, cy, 0, sx + 0.24, sy + 0.24, 0.7, tuple(k * 0.6 for k in col), M_CONCRETE, skip=(1,))
            for z in ([3.1] if h > 5 else []):
                b.box(cx, cy, z, sx + 0.3, sy + 0.3, 0.28, tuple(k * 0.8 for k in col), M_CONCRETE)
            for ox, oy, wx, wy in ((0, sy / 2, sx + 0.4, 0.4), (0, -sy / 2, sx + 0.4, 0.4), (sx / 2, 0, 0.4, sy + 0.4), (-sx / 2, 0, 0.4, sy + 0.4)):
                b.box(cx + ox, cy + oy, h - 0.1, wx, wy, 0.8, tuple(k * 0.75 for k in col), M_CONCRETE)
            for _ in range(3):                             # roof tanks, broken floors
                px, py = cx + rng.uniform(-0.32, 0.32) * sx, cy + rng.uniform(-0.32, 0.32) * sy
                b.box(px, py, h, rng.uniform(1, 3), rng.uniform(1, 3), rng.uniform(0.8, 2.4), (0.33, 0.32, 0.31), M_CONCRETE)
            b.limb((cx, cy, h), (cx + rng.uniform(-1, 1), cy, h + rng.uniform(2, 5)), 0.06, 0.03, (0.2, 0.2, 0.2))
            side = rng.choice((-1, 1))                     # fire escape
            if h > 10:
                for f in range(1, int(h // 3)):
                    b.box(cx + sx * 0.25 * side, cy - sy / 2 - 0.5, f * 3.0, 3, 1.0, 0.08, (0.22, 0.17, 0.14))
                    b.box(cx + sx * 0.25 * side, cy - sy / 2 - 1.0, f * 3.0, 3, 0.05, 0.9, (0.25, 0.18, 0.14), skip=(0,))
        style = {"shelter": ((0.5, 0.36, 0.27), M_BRICK), "supermarket": ((0.55, 0.52, 0.45), M_CONCRETE),
                 "hospital": ((0.56, 0.62, 0.6), M_CONCRETE), "bunker": ((0.33, 0.36, 0.31), M_CONCRETE)}
        for x0, y0, x1, y1, h, zone in c.hollows:
            col, mat = style[zone]
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    i = y * N + x
                    px, py = (x + 0.5) * CELL, (y + 0.5) * CELL
                    if c.block[i] == WALL:
                        skip = [1] + [f for f, d in ((2, 1), (3, -1), (4, N), (5, -N)) if c.block[i + d] == WALL]
                        self.at(px, py).box(px, py, 0, CELL, CELL, h, col, mat, skip=skip)
                        self.at(px, py).box(px, py, 0, CELL + 0.06, CELL + 0.06, 0.25, tuple(k * 0.5 for k in col), mat, skip=skip)
                    elif x in (x0, x1) or y in (y0, y1):            # lintel over openings
                        low = 2.3 if c.block[i] == BARRIER else 2.8
                        self.at(px, py).box(px, py, low, CELL, CELL, h - low, col, mat)
            b = Batch()
            cx, cy = (x0 + x1 + 1) / 2 * CELL, (y0 + y1 + 1) / 2 * CELL
            sx, sy = (x1 - x0 + 1) * CELL, (y1 - y0 + 1) * CELL
            if zone == "shelter":
                k, t = sx / 2 + 0.6, sy / 2 + 0.6
                r = (0.3, 0.16, 0.12)
                for s in (-1, 1):
                    pts = [(cx - k, cy + s * t, h), (cx + k, cy + s * t, h), (cx + k, cy, h + 3), (cx - k, cy, h + 3)]
                    b.quad(pts if s < 0 else pts[::-1], (0, s * 0.6, 0.8), r, M_WOOD)
                    b.quad(pts[::-1] if s < 0 else pts, (0, 0, -1), r, M_WOOD)
                for s in (-1, 1):
                    q = [(cx + s * (k - 0.6), cy - t, h), (cx + s * (k - 0.6), cy + t, h), (cx + s * (k - 0.6), cy, h + 3)]
                    b.quad(q + [q[2]] if s > 0 else q[::-1] + [q[0]], (s, 0, 0), style[zone][0], M_BRICK)
            else:
                b.box(cx, cy, h, sx + 0.5, sy + 0.5, 0.5, (0.34, 0.33, 0.31), M_CONCRETE)
                for _ in range(4):
                    b.box(cx + rng.uniform(-0.35, 0.35) * sx, cy + rng.uniform(-0.35, 0.35) * sy, h + 0.5, 2, 1.6, 1.2, (0.4, 0.4, 0.4), M_CONCRETE)
            self.roofs.append(((x0, y0, x1, y1), b.node(self.root)))
        for x, y in c.shelves:
            px, py = (x + 0.5) * CELL, (y + 0.5) * CELL
            self._shelf(self.at(px, py), px, py, rng)
        far = random.Random(3)                                       # skyline in the fog
        for k in range(46):
            a = k / 46 * 2 * math.pi
            r = far.uniform(112, 140)
            x, y = 72 + math.cos(a) * r, 72 + math.sin(a) * r
            self.at(0, 0).box(x, y, 0, far.uniform(12, 24), far.uniform(12, 24), far.uniform(12, 52), (0.32, 0.32, 0.33), M_FACADE)
        for k in range(N):                                            # quarantine wall
            for x, y, sx, sy in ((k, 0, 2, 1.2), (k, N - 1, 2, 1.2), (0, k, 1.2, 2), (N - 1, k, 1.2, 2)):
                px, py = (x + 0.5) * CELL, (y + 0.5) * CELL
                self.at(px, py).box(px, py, 0, sx, sy, 5, (0.4, 0.4, 0.38), M_CONCRETE)
        self.at(0, 0).quad(((-150, -150, -0.05), (300, -150, -0.05), (300, 300, -0.05), (-150, 300, -0.05)), (0, 0, 1), (0.2, 0.22, 0.16), M_GRASS)

    def _shelf(self, b, x, y, rng):
        metal = (0.32, 0.34, 0.36)
        for z in (0.05, 0.6, 1.15, 1.7):
            b.box(x, y, z, 2.0, 0.9, 0.05, metal)
            if z < 1.6:
                for k in range(4):
                    if rng.random() < 0.5:
                        s = rng.uniform(0.12, 0.3)
                        b.box(x - 0.75 + k * 0.5, y + rng.choice((-0.2, 0.2)), z + 0.05, s, s, rng.uniform(0.15, 0.4),
                              rng.choice(((0.6, 0.16, 0.1), (0.62, 0.5, 0.15), (0.16, 0.32, 0.5), (0.5, 0.5, 0.46), (0.2, 0.42, 0.2))))
        b.box(x, y, 0, 1.96, 0.04, 1.8, metal)

    def _props(self, rng):
        c = self.city
        for x, y in c.trees:
            px, py = (x + 0.5) * CELL, (y + 0.5) * CELL
            b, h = self.at(px, py), c.height[y * N + x]
            b.limb((px, py, 0), (px + rng.uniform(-0.3, 0.3), py, h * 0.75), 0.28, 0.1, (0.24, 0.17, 0.11), M_LEAF)
            shade = rng.uniform(0.75, 1.15)
            leaf = (0.13 * shade, 0.24 * shade, 0.07 * shade)
            if rng.random() < 0.6:                       # pine
                for k in range(4):
                    b.limb((px, py, h * (0.25 + 0.19 * k)), (px, py, h * (0.55 + 0.19 * k)), 1.9 - 0.42 * k, 0.05, leaf, M_LEAF, seg=8)
            else:
                for _ in range(4):
                    b.ball(px + rng.uniform(-0.8, 0.8), py + rng.uniform(-0.8, 0.8), h * rng.uniform(0.6, 0.95), 1.4, 1.4, 1.1, leaf, M_LEAF, seg=7, rings=5)
        paint = [(0.42, 0.12, 0.09), (0.2, 0.28, 0.35), (0.45, 0.43, 0.38), (0.34, 0.36, 0.2), (0.16, 0.16, 0.17), (0.5, 0.36, 0.12)]
        for (x, y), horiz, k in c.cars:
            px, py = (x + (1.0 if horiz else 0.5)) * CELL, (y + (0.5 if horiz else 1.0)) * CELL
            yaw = (0 if horiz else math.pi / 2) + rng.uniform(-0.12, 0.12)
            self._car(self.at(px, py), px, py, yaw, paint[k])
        self.lamp_points = []
        for x, y in c.lamps:
            px, py = (x + 0.5) * CELL, (y + 0.5) * CELL
            if not c.free(x, y):
                continue
            b = self.at(px, py)
            s = 1 if x in (21, 45) else -1
            b.limb((px, py, 0), (px, py, 5.6), 0.09, 0.06, (0.17, 0.18, 0.18))
            b.limb((px, py, 5.5), (px + s * 1.6, py, 5.8), 0.05, 0.04, (0.17, 0.18, 0.18))
            if rng.random() < 0.6:
                b.box(px + s * 1.6, py, 5.62, 0.6, 0.24, 0.1, (1.0, 0.72, 0.4), 0, 0.8)
                self.lamp_points.append((px + s * 1.6, py, 5.3))
        for _ in range(900):                               # rubble, litter, weeds
            x, y = rng.uniform(2, 142), rng.uniform(2, 142)
            i = cell_of(x, y)
            if c.block[i] != FREE or c.tile[i] == FLOOR:
                continue
            b, t = self.at(x, y), c.tile[i]
            if t in (GRASS, FOREST) or rng.random() < 0.35:
                for _ in range(3):
                    a = rng.uniform(0, 6.3)
                    b.limb((x, y, 0), (x + math.cos(a) * 0.25, y + math.sin(a) * 0.25, rng.uniform(0.25, 0.6)), 0.06, 0.0, (0.2, 0.3, 0.09), M_LEAF, seg=3)
            elif rng.random() < 0.5:
                s = rng.uniform(0.1, 0.4)
                b.box(x, y, 0, s, s * 0.7, s * 0.5, (0.38, 0.36, 0.33), M_CONCRETE, yaw=rng.uniform(0, 3))
            else:
                b.box(x, y, 0.01, 0.3, 0.22, 0.01, (0.6, 0.58, 0.5), yaw=rng.uniform(0, 3), skip=(1, 2, 3, 4, 5))
        x, y = 71, 71                                       # fountain
        b = self.at(x, y)
        b.limb((x, y, 0), (x, y, 0.75), 2.9, 2.9, (0.45, 0.44, 0.41), M_CONCRETE, seg=16)
        b.limb((x, y, 0.55), (x, y, 0.56), 2.9, 0.0, (0.1, 0.14, 0.12), seg=16)
        b.limb((x, y, 0), (x, y, 2.4), 0.45, 0.25, (0.45, 0.44, 0.41), M_CONCRETE)
        b.limb((x, y, 2.3), (x, y, 2.6), 0.4, 1.0, (0.45, 0.44, 0.41), M_CONCRETE, seg=12)
        hx, hy = centre(c.heli)                             # helipad marking
        b = self.at(hx, hy)
        for k in range(36):
            a = k / 36 * 2 * math.pi
            b.box(hx + math.cos(a) * 7, hy + math.sin(a) * 7, 0, 0.35, 1.25, 0.02, (0.7, 0.62, 0.2), M_CONCRETE, yaw=a, skip=(1, 2, 3, 4, 5))
        for k in range(7):                                  # sandbags at the checkpoint
            for z in range(3):
                b.ball(60 + k * 0.9 + (z % 2) * 0.4, 101.2, 0.18 + z * 0.3, 0.5, 0.3, 0.2, (0.42, 0.37, 0.26), M_CLOTH, seg=6, rings=4)
        for (i, what) in ((c.stash, "stash"), (c.bench, "bench"), (c.bed, "bed")):
            px, py = centre(i)
            b = self.at(px, py)
            if what == "bed":
                b.box(px, py, 0.1, 1.2, 1.95, 0.3, (0.3, 0.2, 0.13), M_WOOD)
                b.box(px, py, 0.4, 1.1, 1.85, 0.2, (0.45, 0.43, 0.38), M_CLOTH)
                b.box(px, py - 0.25, 0.58, 1.14, 1.3, 0.08, (0.2, 0.28, 0.24), M_CLOTH)
                b.box(px, py + 0.7, 0.58, 0.7, 0.35, 0.14, (0.6, 0.58, 0.52), M_CLOTH)
            elif what == "bench":
                b.box(px, py, 0.85, 1.9, 0.9, 0.08, (0.36, 0.25, 0.16), M_WOOD)
                for ox in (-0.85, 0.85):
                    for oy in (-0.35, 0.35):
                        b.box(px + ox, py + oy, 0, 0.1, 0.1, 0.85, (0.3, 0.2, 0.13))
                b.box(px - 0.4, py, 0.93, 0.35, 0.2, 0.16, (0.5, 0.12, 0.08))
                b.limb((px + 0.4, py, 0.93), (px + 0.4, py, 1.25), 0.07, 0.05, (1.0, 0.7, 0.35), 0, 0.9)
            else:
                b.box(px, py, 0, 1.6, 1.0, 0.75, (0.24, 0.3, 0.2), M_WOOD)
                b.box(px, py, 0.75, 1.64, 1.04, 0.12, (0.17, 0.22, 0.15), M_WOOD)
                b.box(px, py - 0.53, 0.5, 0.2, 0.04, 0.2, (0.6, 0.5, 0.2))

    def _car(self, b, x, y, yaw, col):
        c, s = math.cos(yaw), math.sin(yaw)
        at = lambda u, v: (x + u * c - v * s, y + u * s + v * c)
        b.box(x, y, 0.32, 4.1, 1.72, 0.5, col, M_CONCRETE, yaw=yaw)
        b.box(*at(-0.2, 0), 0.82, 2.1, 1.5, 0.52, (0.06, 0.08, 0.09), yaw=yaw)
        b.box(*at(-0.2, 0), 1.32, 1.9, 1.46, 0.08, col, M_CONCRETE, yaw=yaw)
        for u in (-1.28, -0.2, 0.86):
            for v in (-0.74, 0.74):
                b.box(*at(u, v), 0.8, 0.09, 0.09, 0.55, col, M_CONCRETE, yaw=yaw)
        for u in (-1.3, 1.3):
            for v in (-0.86, 0.86):
                p, q = at(u, v - 0.1), at(u, v + 0.1)
                b.limb((*p, 0.33), (*q, 0.33), 0.34, 0.34, (0.05, 0.05, 0.05), seg=10)
                b.limb((*at(u, v * 1.13), 0.33), (*at(u, v * 1.135), 0.33), 0.2, 0.0, (0.35, 0.33, 0.31), seg=8)
        for v in (-0.6, 0.6):
            b.box(*at(2.06, v), 0.55, 0.05, 0.3, 0.15, (0.6, 0.58, 0.5), yaw=yaw)
            b.box(*at(-2.06, v), 0.55, 0.05, 0.3, 0.13, (0.4, 0.04, 0.03), yaw=yaw)

    def _dynamic(self):
        for k in self.city.containers:                       # searchable containers
            b, kind = Batch(), k.kind
            if kind in ("crate", "locker"):
                col = (0.38, 0.27, 0.16) if kind == "crate" else (0.26, 0.31, 0.25)
                h = 1.0 if kind == "crate" else 1.9
                b.box(0, 0, 0, 1.3, 1.0, h, col, M_WOOD if kind == "crate" else M_CONCRETE)
                for z in (0.06, h - 0.16):
                    b.box(0, 0, z, 1.38, 1.08, 0.1, tuple(c * 0.65 for c in col))
            elif kind == "dumpster":
                b.box(0, 0, 0.15, 1.85, 1.15, 0.95, (0.14, 0.27, 0.2), M_CONCRETE)
                b.box(0, 0, 1.1, 1.95, 1.25, 0.09, (0.08, 0.1, 0.1))
                b.ball(0.5, 0.75, 0.25, 0.35, 0.3, 0.28, (0.07, 0.07, 0.08), M_CLOTH)
            elif kind == "shelf":
                self._shelf(b, 0, 0, random.Random(k.cell))
                b.box(0, 0.1, 1.2, 0.7, 0.5, 0.4, (0.5, 0.38, 0.22), M_CONCRETE)
            elif kind == "cabinet":
                b.box(0, 0, 0, 1.4, 0.8, 1.7, (0.6, 0.64, 0.63), M_CONCRETE)
                b.box(0, 0, 0.8, 1.44, 0.84, 0.04, (0.3, 0.33, 0.33))
                b.box(0, 0, 1.2, 1.43, 0.83, 0.12, (0.6, 0.08, 0.07))
            else:
                b.limb((-0.9, 0, 0.32), (0.9, 0, 0.32), 0.33, 0.3, (0.25, 0.18, 0.11), M_LEAF, seg=9)
                b.box(0.1, 0.1, 0.55, 0.6, 0.45, 0.35, (0.28, 0.33, 0.2), M_CLOTH)
            np_ = b.node(self.root)
            np_.setPos(*centre(k.cell), 0)
            b = Batch()
            b.ball(0, 0, 0, 0.07, 0.07, 0.1, (1.0, 0.85, 0.35), 0, 1.0, seg=5, rings=3)
            spark = b.node(self.root)
            spark.setPos(*centre(k.cell), 2.15)
            self.boxes[k] = (np_, spark)
        for b in self.city.barriers.values():
            holder = self.root.attachNewNode("barrier")
            holder.setPos(*centre(b.cell), 0)
            holder.setH(90 if b.vertical else 0)
            self.barriers[b] = [holder, None, None]
        self.refresh_barriers()

    def refresh_barriers(self):
        for b, rec in self.barriers.items():
            level = 0 if b.hp <= 0 else 1 + min(4, int(b.hp // 45))
            if rec[1] == level:
                continue
            rec[1] = level
            rec[0].node().removeAllChildren()
            rec[2] = None
            wood = (0.4, 0.28, 0.17)
            if level and b.kind != "window":
                m = Batch()
                col = (0.3, 0.33, 0.3) if b.kind == "bunker" else (0.33, 0.2, 0.12)
                m.box(0.95, 0, 0, 1.9, 0.12, 2.3, col, M_CONCRETE if b.kind == "bunker" else M_WOOD)
                m.ball(1.7, 0, 1.05, 0.06, 0.14, 0.06, (0.6, 0.5, 0.25), seg=6, rings=4)
                for k in range(level - 1 if b.kind == "door" else 0):
                    m.box(0.95, 0, 0.35 + 0.5 * k, 1.85, 0.2, 0.18, wood, M_WOOD)
                rec[2] = m.node(rec[0])
                rec[2].setX(-0.95)
            m = Batch()
            if b.kind == "window":
                m.box(0, 0, 0, 2, 1.9, 0.8, (0.5, 0.36, 0.27), M_BRICK)
                for k in range(level + 1 if level else 0):
                    m.box(0, 0.15 * (-1) ** k, 0.95 + 0.28 * k, 2.0, 0.08, 0.2, wood, M_WOOD)
            elif not level:
                m.box(0.3, 0.5, 0, 1.4, 0.8, 0.08, wood, M_WOOD, yaw=0.5)
            m.node(rec[0])


class Game(ShowBase):
    KEYS = """[W A S D] move   [Arrow keys] walk / turn   [Mouse] look   [Left click] attack   [Shift] sprint   [Ctrl] crouch   [Space] jump
[E] interact   [F] flashlight   [1 2 3] weapon   [H] medicine   [G] food   [J] water   [Q] throw bottle (decoy noise)
[T] plan supply run (Genetic Algorithm)   [Tab] AI View   [M] city map   [P] autopilot   [F1] controls list   [Esc] pause"""
    HELP = (("Up / W", "walk forward"), ("Down / S", "walk back"), ("Left / Right", "turn"), ("Mouse", "look around"),
            ("Left click", "HIT / SHOOT"), ("E", "PICK UP / use"), ("1  2  3", "axe, pistol, shotgun"), ("Shift", "run"),
            ("Ctrl", "walk quietly"), ("H  G  J", "medicine, food, water"), ("Q", "throw bottle (decoy)"), ("F", "flashlight"),
            ("M", "city map"), ("P", "AI plays / stop AI"), ("Esc", "pause"), ("F1", "hide this list"))

    def __init__(self, offscreen=False, size=(1280, 720)):
        loadPrcFileData("", "window-title The Last Survivor\nwin-size %d %d\nsync-video 1\naudio-library-name p3openal_audio\n"
                            "show-frame-rate-meter 0\nnotify-level-text error\ntextures-power-2 none\ntext-pixels-per-unit 60" % size)
        ShowBase.__init__(self, windowType="offscreen" if offscreen else None)
        self.offscreen = offscreen
        self.disableMouse()
        self.setBackgroundColor(0, 0, 0, 1)
        self.camLens.setFov(72)
        self.camLens.setNearFar(0.08, 420)
        self.font = self.bold = None
        for attr, name in (("font", "segoeui.ttf"), ("bold", "segoeuib.ttf")):
            path = Filename.fromOsSpecific(os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", name))
            if path.exists():
                f = self.loader.loadFont(path.getFullpath())
                f.setPixelsPerUnit(64)
                setattr(self, attr, f)
        self.clock_t = 0.0
        self.loading = self.text(self.aspect2d, 0, 0, 0.06, "Loading...", TextNode.ACenter)
        self._show_progress("Loading...")
        self.sfx, self.music = {}, {}
        self._load_audio()
        self._show_progress("Building the city...")
        if not offscreen:                      # Shift/Ctrl must not rename keys
            self.buttonThrowers[0].node().setModifierButtons(ModifierButtons())
            self.mouseWatcherNode.setModifierButtons(ModifierButtons())
        self._setup_shaders()
        self.sim = None
        self.seed = random.randrange(1, 10000)
        self._hud()
        self.new_game()
        self.mode = "menu"
        self._screens()
        self.loading_np.hide()
        for key, fn in {"escape": self.on_escape, "e": lambda: self.tap("interact"), "space": lambda: self.tap("jump"),
                        "f": self.on_light, "h": lambda: self.play_use("medicine"), "g": lambda: self.play_use("food"),
                        "j": lambda: self.play_use("water"), "q": lambda: self.play_use("bottle"), "t": self.on_plan,
                        "tab": self.on_ai, "m": self.on_map, "p": self.on_auto, "enter": self.on_enter, "r": self.on_restart, "f1": self.on_help,
                        "1": lambda: self.pick("axe"), "2": lambda: self.pick("pistol"), "3": lambda: self.pick("shotgun")}.items():
            self.accept(key, fn)
        if not offscreen:
            self.taskMgr.add(self._task, "game")

    # ---- small UI helpers --------------------------------------------------------
    def text(self, parent, x, y, size, content="", align=TextNode.ALeft if GRAPHICS else 0, color=(0.93, 0.92, 0.87, 1), wrap=0, bold=False):
        t = TextNode("t")
        t.setText(content)
        f = self.bold if bold else self.font
        if f:
            t.setFont(f)
        t.setAlign(align)
        t.setTextColor(*color)
        t.setShadow(0.05, 0.05)
        t.setShadowColor(0, 0, 0, 0.8)
        if wrap:
            t.setWordwrap(wrap)
        n = parent.attachNewNode(t)
        n.setScale(size)
        n.setPos(x, 0, y)
        self.last_np = n
        if not hasattr(self, "loading_np"):
            self.loading_np = n
        return t

    def rect(self, parent, x, y, w, h, color, tex=None):
        """Rectangle with its top-left corner at (x, y)."""
        c = CardMaker("r")
        c.setFrame(0, 1, -1, 0)
        n = parent.attachNewNode(c.generate())
        n.setPos(x, 0, y)
        n.setScale(w, 1, h)
        n.setColor(*color)
        n.setTransparency(TransparencyAttrib.MAlpha)
        if tex:
            n.setTexture(tex)
        return n

    def _show_progress(self, t):
        self.loading.setText(t)
        self.graphicsEngine.renderFrame()
        self.graphicsEngine.renderFrame()

    # ---- audio ------------------------------------------------------------------------
    def _load_audio(self):
        import tempfile
        folder = os.path.join(tempfile.gettempdir(), "last_survivor_audio_v1")
        if not os.path.exists(os.path.join(folder, "done")):
            make_audio(folder, self._show_progress)
        load = lambda n: self.loader.loadSfx(Filename.fromOsSpecific(os.path.join(folder, n + ".wav")))
        for n in ("pistol", "shotgun", "axe", "hit", "groan0", "groan1", "groan2", "alert", "bite", "hurt", "step", "bang", "glass", "click", "pickup", "win"):
            self.sfx[n] = [load(n) for _ in range(3)]
        for n in ("music_day", "music_night", "music_chase", "heli", "rain", "heart"):
            s = load(n)
            s.setLoop(True)
            s.setVolume(0)
            s.play()
            self.music[n] = [s, 0.0]

    def sound(self, name, volume=1.0, at=None, rate=None):
        bal = 0.0
        if at:
            dx, dy = at[0] - self.sim.x, at[1] - self.sim.y
            d = math.hypot(dx, dy)
            volume *= max(0.0, 1 - d / 38) ** 1.6
            if d > 1:
                bal = -math.sin(wrap(math.atan2(dy, dx) - self.cam_yaw)) * 0.7
        if volume < 0.02:
            return
        s = self.sfx[name].pop(0)
        self.sfx[name].append(s)
        s.setVolume(volume)
        s.setBalance(bal)
        s.setPlayRate(rate or random.uniform(0.93, 1.07))
        s.play()

    def _mix(self, dt):
        s = self.sim
        want = dict.fromkeys(self.music, 0.0)
        if self.mode == "menu":
            want["music_night"] = 0.5
        elif self.mode in ("play", "leaving"):
            chased = sum(z.state in ("chase", "attack") and not z.dead and math.hypot(z.x - s.x, z.y - s.y) < 26 for z in s.zombies)
            self.tension = min(1.0, self.tension + dt) if chased else max(0.0, self.tension - dt * 0.25)
            t = self.tension
            want["music_chase"] = 0.5 * t
            want["music_night" if s.night else "music_day"] = 0.42 * (1 - 0.8 * t)
            want["rain"] = 0.35 * self.rain
            want["heart"] = 0.8 if s.health < 30 else 0.0
            if s.fuelled:
                want["heli"] = 0.75 * max(0.15, 1 - s.dist(s.city.heli) / 70)
        elif self.mode == "pause":
            want["music_day"] = 0.15
        else:
            want["music_day" if s.won else "music_night"] = 0.4
        for n, rec in self.music.items():
            rec[1] += max(-dt * 0.6, min(dt * 0.6, want[n] - rec[1]))
            rec[0].setVolume(rec[1])

    # ---- shaders and environment ---------------------------------------------------------
    def _setup_shaders(self):
        self.world = self.render.attachNewNode("world")
        self.world.setShader(Shader.make(Shader.SL_GLSL, WORLD_VERT, WORLD_FRAG))
        self.overlay = self.render.attachNewNode("overlay")
        self.overlay.setLightOff()
        b = Batch()
        b.ball(0, 0, 0, 1, 1, 1, (1, 1, 1), seg=20, rings=14)
        self.sky = b.node(self.render)
        self.sky.setScale(300)
        self.sky.setTwoSided(True)
        self.sky.setShader(Shader.make(Shader.SL_GLSL, SKY_VERT, SKY_FRAG))
        self.sky.setBin("background", 0)
        self.sky.setDepthWrite(False)
        self.sky.setDepthTest(False)
        self.lamp_pos, self.lamp_col = PTA_LVecBase4f.emptyArray(6), PTA_LVecBase4f.emptyArray(6)
        self.post = None
        tex = Texture("scene")
        self.filters = FilterManager(self.win, self.cam)
        quad = self.filters.renderSceneInto(colortex=tex)
        if quad:
            quad.setShader(Shader.make(Shader.SL_GLSL, POST_VERT, POST_FRAG))
            quad.setShaderInput("scene", tex)
            self.post = quad
        # rain streaks follow the camera
        ls = LineSegs()
        ls.setThickness(1)
        ls.setColor(0.65, 0.72, 0.8, 0.32)
        r = random.Random(1)
        for _ in range(520):
            x, y, z = r.uniform(-13, 13), r.uniform(-13, 13), r.uniform(0, 12)
            for k in (0, 12):
                ls.moveTo(x, y, z + k)
                ls.drawTo(x + 0.04, y, z + k + 0.5)
        self.rain_np = self.overlay.attachNewNode(ls.create())
        self.rain_np.setTransparency(TransparencyAttrib.MAlpha)
        self.rain = 0.0

    def _environment(self, dt):
        s = self.sim
        h = s.hour
        a = (h - 6) / 14 * math.pi                             # sunrise 6:00, sunset 20:00
        up = math.sin(a) if 6 <= h <= 20 else 0.0
        day = min(1.0, max(0.0, up * 3.2))
        warm = max(0.0, 1 - abs(up - 0.12) / 0.3) if 6 <= h <= 20 else 0
        mix = lambda p, q, t: Vec3(*(p[k] + (q[k] - p[k]) * t for k in range(3)))
        if day > 0:
            sun = Vec3(math.cos(a) * 0.8, -0.45, max(0.16, up))
            sun_col = mix((1.95, 1.75, 1.42), (1.9, 0.95, 0.48), warm) * day
        else:
            sun = Vec3(-0.4, 0.35, 0.8)                         # moon
            sun_col = Vec3(0.16, 0.21, 0.33)
        sun.normalize()
        target = 1.0 if math.sin(s.time / 47 + s.city.seed) > 0.62 else 0.0
        self.rain += max(-dt * 0.12, min(dt * 0.12, target - self.rain))
        sun_col *= 1 - 0.55 * self.rain
        amb = mix((0.13, 0.16, 0.25), (0.78, 0.83, 0.9), day)
        fog = mix(mix((0.035, 0.05, 0.08), (0.66, 0.71, 0.72), day), (0.85, 0.55, 0.36), warm * 0.6) * (1 - 0.25 * self.rain)
        zen = mix((0.01, 0.015, 0.045), (0.2, 0.34, 0.5), day)
        night = 1 - day
        eye = self.camera.getPos(self.render)
        for n in (self.world, self.sky):
            n.setShaderInputs(sunDir=sun, sunCol=sun_col, fogCol=fog, night=night)
        # the six strongest lights near the player
        lights = []
        if night > 0.35:
            for k, p in enumerate(self.view.lamp_points):
                d = math.hypot(p[0] - s.x, p[1] - s.y)
                if d < 48:
                    flick = 1.0 if (k * 7) % 5 else (0.35 if math.sin(self.clock_t * 17 + k) * math.sin(self.clock_t * 5.3) > 0.45 else 1.0)
                    lights.append((d, (*p, 13.0), (1.15 * flick * night, 0.75 * flick * night, 0.38 * flick * night)))
        bx, by = centre(s.city.bench)
        lights.append((math.hypot(bx - s.x, by - s.y), (bx, by, 1.9, 12.0), (0.8 + 0.06 * math.sin(self.clock_t * 9), 0.5, 0.25)))
        for zone, col in (((9 * CELL, 63 * CELL), (0.25, 0.75, 0.4)), ((60 * CELL, 60 * CELL), (0.3, 0.6, 0.72)), ((60 * CELL, 11 * CELL), (0.55, 0.6, 0.5))):
            fl = 0.4 + 0.6 * (math.sin(self.clock_t * 23) * math.sin(self.clock_t * 3.1) < 0.6)
            lights.append((math.hypot(zone[0] - s.x, zone[1] - s.y), (*zone, 2.8, 17.0), tuple(c * fl * 0.8 for c in col)))
        lights.sort(key=lambda t: t[0])
        lights = lights[:5]
        self.flash = max(0.0, self.flash - dt * 14)
        mx, my = s.x + math.cos(s.yaw) * 1.1, s.y + math.sin(s.yaw) * 1.1
        lights.insert(0, (0, (mx, my, 1.6, 14.0), (3.0 * self.flash, 2.1 * self.flash, 1.0 * self.flash)))
        for k in range(6):
            p, c = (lights[k][1], lights[k][2]) if k < len(lights) else ((0, 0, -99, 0.01), (0, 0, 0))
            self.lamp_pos[k], self.lamp_col[k] = Vec4(*p), Vec4(*c, 1)
        pitch = self.cam_pitch
        fd = Vec3(math.cos(self.cam_yaw) * math.cos(pitch), math.sin(self.cam_yaw) * math.cos(pitch), math.sin(pitch))
        power = (1.9 + 0.7 * s.light_level) * (0.3 + 0.7 * night) if s.light else 0.0
        if s.light and s.charge < 12 and math.sin(self.clock_t * 31) > 0.3:
            power *= 0.3
        self.world.setShaderInputs(ambCol=amb, fogDen=(0.0085 + 0.007 * night + 0.005 * self.rain), eye=eye, flashDir=fd,
                                   flashPos=Vec3(s.x + fd.x * 0.35, s.y + fd.y * 0.35, s.z + (0.95 if s.crouching else 1.35)),
                                   flashPow=power, wet=self.rain, lampPos=self.lamp_pos, lampCol=self.lamp_col)
        self.sky.setShaderInputs(zenith=zen * (1 - 0.5 * self.rain), clock=self.clock_t)
        self.sky.setPos(eye)
        if self.post:
            self.post.setShaderInputs(hurt=s.hurt, low=max(0.0, 1 - s.health / 35), clock=self.clock_t % 60, night=night)
        inside = s.city.tile[s.cell] == FLOOR
        if self.rain > 0.05 and not inside:
            self.rain_np.show()
            self.rain_np.setPos(eye.x, eye.y, eye.z - 6 - (self.clock_t * 15) % 12)
            self.rain_np.setAlphaScale(self.rain)
        else:
            self.rain_np.hide()

    # ---- game objects -------------------------------------------------------------------------
    def new_game(self):
        if self.sim:
            self.view.root.removeNode()
            self.actors.removeNode()
            self.over_root.removeNode()
        self.sim = Sim(self.seed)
        self.bot = Autopilot(self.sim)
        self.view = CityView(self.sim.city, self.world)
        self.actors = self.world.attachNewNode("actors")
        self.over_root = self.overlay.attachNewNode("ai")
        c = self.sim.city
        h = np.zeros((N, N), np.uint8)
        for i in range(N * N):
            if c.block[i] == WALL:
                h[i // N, i % N] = min(255, int(c.height[i] * 8))
            elif c.tile[i] == FLOOR:
                h[i // N, i % N] = 1                      # marks a roofed room
        t = Texture("heights")
        t.setup2dTexture(N, N, Texture.TUnsignedByte, Texture.FRed)
        t.setRamImage(h.tobytes())
        t.setMagfilter(SamplerState.FTNearest)
        t.setMinfilter(SamplerState.FTNearest)
        t.setWrapU(SamplerState.WMClamp)
        t.setWrapV(SamplerState.WMClamp)
        self.world.setShaderInput("hmap", t)
        self.player = make_person(self.actors, (0.6, 0.43, 0.33), (0.23, 0.27, 0.2), (0.17, 0.18, 0.23), (0.1, 0.07, 0.05), pack=(0.3, 0.24, 0.15))
        self._weapon_models()
        self._helicopter()
        self.protos = []
        hidden = NodePath("prototypes")
        for skin, shirt, legs in (((0.4, 0.46, 0.34), (0.34, 0.25, 0.18), (0.18, 0.2, 0.25)), ((0.45, 0.47, 0.4), (0.24, 0.29, 0.34), (0.2, 0.17, 0.14)),
                                  ((0.36, 0.42, 0.32), (0.45, 0.42, 0.37), (0.15, 0.16, 0.17)), ((0.42, 0.43, 0.33), (0.36, 0.13, 0.11), (0.23, 0.22, 0.2))):
            self.protos.append(make_person(hidden, skin, shirt, legs, (0.12, 0.1, 0.08), zombie=True)["root"])
        self.zviews, self.particles = {}, []
        b = Batch()
        b.box(0, 0, 0, 1, 1, 1, (1, 1, 1))
        self.cube = b.node(NodePath("cube"))
        self.beam = Batch()
        self.beam.limb((0, 0, 0), (0, 0, 40), 0.12, 0.05, (0.35, 0.95, 0.7), 0, 1.0)
        self.beam = self.beam.node(self.actors)
        self.beam.setTransparency(TransparencyAttrib.MAlpha)
        self.beam.setAlphaScale(0.4)
        self.path_np = self.heat_np = self.wave_np = self.zpath_np = None
        self.cam_yaw, self.cam_pitch, self.cam_dist = 0.0, -0.12, 3.4
        self.auto = False
        self.want = set()
        self.flash = self.shake = self.kick = self.swing = self.step_t = self.anim = self.tension = 0.0
        self.ai_timer = self.hud_timer = self.leave_t = 0.0
        self.banner_t = 5.0
        self.banner_text = ("MISSION 1", MISSIONS[1])
        self._map_texture()

    def _weapon_models(self):
        self.guns = {}
        steel, wood = (0.2, 0.21, 0.23), (0.36, 0.23, 0.13)
        hand = self.player["foreR"].attachNewNode("hand")
        hand.setPos(0, 0.02, -0.3)
        for name in GUNS:
            b = Batch()
            if name == "axe":
                b.limb((0, -0.12, 0), (0, 0.55, 0), 0.02, 0.018, wood)
                b.box(0, 0.5, -0.17, 0.035, 0.12, 0.24, (0.5, 0.1, 0.07))
                b.box(0, 0.5, -0.2, 0.015, 0.16, 0.05, (0.7, 0.7, 0.7))
            elif name == "pistol":
                b.box(0, 0.12, 0.02, 0.035, 0.24, 0.05, steel)
                b.box(0, 0.03, -0.08, 0.032, 0.05, 0.11, (0.1, 0.1, 0.1))
            else:
                b.limb((0, 0.05, 0.03), (0, 0.75, 0.03), 0.02, 0.02, steel)
                b.limb((0, 0.2, -0.01), (0, 0.55, -0.01), 0.026, 0.026, wood)
                b.box(0, -0.18, -0.05, 0.04, 0.34, 0.09, wood)
            self.guns[name] = b.node(hand)
        b = Batch()
        b.limb((0, -0.05, 0), (0, 0.14, 0), 0.022, 0.032, (0.12, 0.12, 0.12))
        b.ball(0, 0.14, 0, 0.03, 0.01, 0.03, (1, 0.95, 0.8), 0, 1.0)
        self.torch = b.node(self.player["foreL"])
        self.torch.setPos(0, 0.02, -0.3)

    def _helicopter(self):
        self.heli = self.actors.attachNewNode("heli")
        self.heli.setPos(*centre(self.sim.city.heli), 0)
        army, dark = (0.24, 0.29, 0.19), (0.08, 0.1, 0.11)
        b = Batch()
        b.ball(0, 0.4, 1.55, 1.1, 2.4, 1.05, army, M_CONCRETE, seg=14, rings=9)
        b.ball(0, 1.75, 1.65, 0.9, 1.15, 0.75, dark, 0, seg=12, rings=8)
        b.limb((0, -1.4, 1.8), (0, -6.2, 2.3), 0.5, 0.16, army, M_CONCRETE, seg=9)
        b.box(0, -6.2, 2.1, 0.1, 0.8, 1.5, army, M_CONCRETE)
        b.box(0, -5.6, 2.25, 1.9, 0.45, 0.07, army, M_CONCRETE)
        b.limb((0, 0.2, 2.5), (0, 0.2, 3.05), 0.3, 0.12, dark)
        for s in (-1, 1):
            b.limb((s * 1.0, -1.6, 0.12), (s * 1.0, 2.3, 0.12), 0.06, 0.06, dark)
            for y in (-0.7, 1.3):
                b.limb((s * 1.0, y, 0.12), (s * 0.6, y, 0.9), 0.05, 0.05, dark)
            b.box(s * 1.04, 0.1, 1.05, 0.12, 1.3, 1.1, (0.12, 0.13, 0.12))
        b.ball(0, -6.3, 3.6, 0.07, 0.07, 0.07, (1, 0.1, 0.05), 0, 1.0)
        b.node(self.heli)
        self.rotor = self.heli.attachNewNode("rotor")
        self.rotor.setPos(0, 0.2, 3.05)
        b = Batch()
        for k in range(4):
            a = k * math.pi / 2
            b.box(math.cos(a) * 2.6, math.sin(a) * 2.6, 0, 5.2, 0.24, 0.04, (0.07, 0.07, 0.07), yaw=a)
        b.node(self.rotor)
        self.tail_rotor = self.heli.attachNewNode("tail")
        self.tail_rotor.setPos(0.14, -6.2, 3.0)
        b = Batch()
        b.box(0, 0, -0.7, 0.04, 0.12, 1.4, dark)
        b.node(self.tail_rotor)
        self.rotor_speed = 0.0

    def _map_texture(self):
        s, k = self.sim.city, 4
        col = {ROAD: (62, 64, 68), WALK: (98, 96, 92), GRASS: (62, 82, 44), FOREST: (42, 64, 36), PAVE: (84, 82, 78)}
        floor = {"supermarket": (158, 140, 84), "hospital": (92, 150, 150), "shelter": (160, 108, 62), "bunker": (110, 122, 104)}
        img = np.zeros((N, N, 4), np.uint8)
        for i in range(N * N):
            c = floor.get(s.zone[i], (90, 90, 90)) if s.tile[i] == FLOOR else col[s.tile[i]]
            c = {WALL: (26, 27, 30), TREE: (28, 48, 24), LOW: tuple(int(v * 0.65) for v in c), BARRIER: (210, 160, 70)}.get(s.block[i], c)
            img[i // N, i % N] = (c[2], c[1], c[0], 255)
        img = img.repeat(k, 0).repeat(k, 1)
        t = Texture("map")
        t.setup2dTexture(N * k, N * k, Texture.TUnsignedByte, Texture.FRgba)
        t.setRamImage(img.tobytes())
        t.setMagfilter(SamplerState.FTNearest)
        t.setWrapU(SamplerState.WMClamp)
        t.setWrapV(SamplerState.WMClamp)
        self.mini["map"].setTexture(t, 1)
        self.big["map"].setTexture(t, 1)

    # ---- HUD ----------------------------------------------------------------------------------------
    def _make_map(self, parent, x, y, size, markers):
        root = parent.attachNewNode("map")
        root.setPos(x, 0, y)
        self.rect(root, -0.008, 0.008, size + 0.016, size + 0.016, (0.02, 0.03, 0.03, 0.85))
        cm = CardMaker("map")
        cm.setFrame(0, size, -size, 0)
        m = root.attachNewNode(cm.generate())
        pool = [self.rect(root, 0, 0, 0.012, 0.012, (1, 1, 1, 1)) for _ in range(markers)]
        arrow = self.text(root, 0, 0, 0.05, "\u25B2", TextNode.ACenter, (1, 1, 1, 1), bold=True)
        holder = root.attachNewNode("arrow")
        self.last_np.reparentTo(holder)
        self.last_np.setPos(0, 0, -0.016)
        return dict(root=root, map=m, size=size, pool=pool, arrow=holder)

    def _hud(self):
        A = TextNode
        self.hud = self.aspect2d.attachNewNode("hud")
        corner = lambda n: self.hud.attachNewNode(n)
        self.tl, self.tr, self.bl, self.br = corner("tl"), corner("tr"), corner("bl"), corner("br")
        self.bars = {}
        self.rect(self.bl, 0.03, 0.335, 0.62, 0.3, (0.02, 0.03, 0.03, 0.55))
        for k, (name, col) in enumerate((("Health", (0.8, 0.2, 0.16, 1)), ("Hunger", (0.87, 0.58, 0.2, 1)), ("Thirst", (0.27, 0.58, 0.85, 1)), ("Stamina", (0.67, 0.48, 0.84, 1)))):
            y = 0.285 - k * 0.066
            self.text(self.bl, 0.055, y - 0.013, 0.036, name)
            self.rect(self.bl, 0.21, y + 0.012, 0.32, 0.022, (0, 0, 0, 0.6))
            self.bars[name.lower()] = (self.rect(self.bl, 0.21, y + 0.012, 0.32, 0.022, col), self.text(self.bl, 0.63, y - 0.013, 0.036, "", A.ARight))
        self.rect(self.tl, 0.03, -0.03, 0.98, 0.17, (0.02, 0.03, 0.03, 0.55))
        self.t_mission = self.text(self.tl, 0.055, -0.08, 0.044, bold=True, color=(1, 0.8, 0.42, 1))
        self.t_goal = self.text(self.tl, 0.055, -0.128, 0.037)
        self.t_clock = self.text(self.tl, 0.055, -0.176, 0.034, color=(0.72, 0.76, 0.76, 1))
        self.adv_box = self.rect(self.tl, 0.03, -0.215, 0.98, 0.15, (0.03, 0.1, 0.08, 0.55))
        self.t_adv = self.text(self.tl, 0.055, -0.262, 0.038, bold=True, color=(0.5, 0.95, 0.72, 1))
        self.t_why = self.text(self.tl, 0.055, -0.302, 0.031, color=(0.78, 0.86, 0.82, 1), wrap=30)
        self.mini = self._make_map(self.tr, -0.47, -0.03, 0.44, 46)
        self.t_weapon = self.text(self.br, -0.04, 0.2, 0.055, align=A.ARight, bold=True)
        self.t_items = self.text(self.br, -0.04, 0.145, 0.034, align=A.ARight, color=(0.82, 0.83, 0.8, 1))
        self.cross = self.text(self.hud, 0, -0.012, 0.05, "+", A.ACenter, (1, 1, 1, 0.75))
        self.cross_np = self.last_np
        self.t_prompt = self.text(self.hud, 0, -0.33, 0.05, align=A.ACenter, bold=True, color=(1, 0.9, 0.6, 1))
        self.t_hint = self.text(self.hud, 0, -0.45, 0.046, align=A.ACenter, bold=True)     # what to press now
        self.t_hint.setCardAsMargin(0.5, 0.5, 0.25, 0.2)
        self.t_mark = self.text(self.hud, 0, 0, 0.042, align=A.ACenter, bold=True, color=(1, 0.88, 0.4, 1))
        self.t_mark.setCardAsMargin(0.3, 0.3, 0.15, 0.1)
        self.t_mark.setCardColor(0.02, 0.03, 0.03, 0.7)
        self.mark_np = self.last_np                         # floats over the nearest unsearched container
        self.help_np = self.tl.attachNewNode("help")
        self.rect(self.help_np, 0.03, -0.385, 0.66, 0.07 + 0.056 * len(self.HELP), (0.02, 0.03, 0.03, 0.55))
        for k, (key, what) in enumerate(self.HELP):
            self.text(self.help_np, 0.055, -0.44 - 0.056 * k, 0.034, key, bold=True, color=(1, 0.8, 0.42, 1))
            self.text(self.help_np, 0.275, -0.44 - 0.056 * k, 0.034, what)
        self.t_msg = self.text(self.hud, 0, -0.6, 0.04, align=A.ACenter)
        self.t_big = self.text(self.hud, 0, 0.42, 0.12, align=A.ACenter, bold=True)
        self.big_np = self.last_np
        self.t_big2 = self.text(self.hud, 0, 0.32, 0.06, align=A.ACenter, color=(1, 0.8, 0.42, 1))
        self.big2_np = self.last_np
        self.big_np.setTransparency(TransparencyAttrib.MAlpha)
        self.big2_np.setTransparency(TransparencyAttrib.MAlpha)
        self.ai_np = self.tr.attachNewNode("aiview")
        self.rect(self.ai_np, -0.95, -0.5, 0.92, 1.02, (0.02, 0.05, 0.05, 0.9))
        self.t_ai = self.text(self.ai_np, -0.925, -0.545, 0.0295, color=(0.8, 0.92, 0.87, 1))
        self.ai_np.hide()
        self.big = self._make_map(self.hud, -0.8, 0.82, 1.5, 140)
        self.t_legend = self.text(self.big["root"], 0, -1.56, 0.034, "Blue: shelter   Green: mission / route   Yellow: unsearched   Red: known infected   White number order: GA supply plan")
        self.plan_labels = []
        for k in range(8):
            self.text(self.big["root"], 0, 0, 0.055, str(k + 1), A.ACenter, bold=True)
            self.plan_labels.append(self.last_np)
        self.big["root"].hide()
        self.ai_view = False
        self._layout()
        self.accept("aspectRatioChanged", self._layout)

    def _layout(self):
        a = self.getAspectRatio()
        self.tl.setPos(-a, 0, 1)
        self.tr.setPos(a, 0, 1)
        self.bl.setPos(-a, 0, -1)
        self.br.setPos(a, 0, -1)

    def _screens(self):
        A = TextNode
        self.screen = self.aspect2d.attachNewNode("screen")
        self.shade = self.rect(self.screen, -3, 1.2, 6, 2.4, (0.01, 0.015, 0.02, 0.38))
        self.s_title = self.text(self.screen, 0, 0.42, 0.19, align=A.ACenter, bold=True)
        self.s_sub = self.text(self.screen, 0, 0.27, 0.055, align=A.ACenter, color=(1, 0.72, 0.35, 1))
        self.s_body = self.text(self.screen, 0, 0.08, 0.043, align=A.ACenter)
        self.s_keys = self.text(self.screen, 0, -0.72, 0.034, self.KEYS, A.ACenter, (0.75, 0.78, 0.77, 1))
        self.show_screen()

    def show_screen(self):
        s, m = self.sim, self.mode
        if m in ("play", "leaving"):
            self.screen.hide()
            self.hud.show() if m == "play" else self.hud.hide()
        else:
            self.screen.show()
            self.hud.hide()
            stats = "Survived %d min %02d s  (day %d)      Infected killed: %d      Distance: %d m" % (s.time // 60, s.time % 60, s.day, s.kills, s.walked)
            title, sub, body = {
                "menu": ("THE LAST SURVIVOR", "The city has fallen. Think before you move.",
                         "Search for supplies, avoid the infected and find a way out.\nThe green AI advisor explains the best next step at any time.\n\n[Enter] Start      [P] Watch the AI play"),
                "pause": ("PAUSED", "Mission %d: %s" % (s.mission, MISSIONS[s.mission]), s.objective() + "\n\n[Esc] Continue      [R] New city      [X] Quit"),
                "dead": ("YOU DIED", "Cause: " + (s.cause or "unknown"), stats + "\n\n[R] Try again in a new city      [Enter] Same city"),
                "won": ("YOU ESCAPED", "The last survivor is safe.", stats + "\n\n[R] Play a new city")}[m]
            self.s_title.setText(title)
            self.s_sub.setText(sub)
            self.s_body.setText(body)
        self.accept("x", self.userExit) if m == "pause" else self.ignore("x")
        if not self.offscreen:
            p = WindowProperties()
            p.setCursorHidden(m == "play")
            self.win.requestProperties(p)
            self._centre_mouse()

    def set_mode(self, m):
        self.mode = m
        self.show_screen()

    # ---- key handlers -----------------------------------------------------------------------------------
    def tap(self, what):
        if self.mode == "play":
            self.want.add(what)

    def on_enter(self):
        if self.mode == "dead":
            self.new_game()
        if self.mode in ("menu", "dead", "pause"):
            self.set_mode("play")

    def on_restart(self):
        if self.mode in ("dead", "won", "pause"):
            self.seed = random.randrange(1, 10000)
            self.new_game()
            self.set_mode("play")

    def on_escape(self):
        if self.mode in ("play", "pause"):
            self.set_mode("pause" if self.mode == "play" else "play")

    def on_auto(self):
        if self.mode == "menu":
            self.set_mode("play")
        if self.mode == "play":
            self.auto = not self.auto
            self.sim.say("Autopilot ON: the AI is playing." if self.auto else "Autopilot off.")

    def on_ai(self):
        self.ai_view = not self.ai_view
        self.ai_np.show() if self.ai_view else self.ai_np.hide()
        self.ai_timer = 0

    def on_help(self):
        self.help_np.show() if self.help_np.isHidden() else self.help_np.hide()

    def on_map(self):
        r = self.big["root"]
        r.show() if r.isHidden() else r.hide()

    def on_light(self):
        s = self.sim
        if self.mode == "play" and s.found.get("flashlight"):
            s.light = not s.light and (s.charge > 0 or s.use("battery"))
            self.sound("click", 0.7)

    def play_use(self, item):
        if self.mode == "play" and not self.sim.use(item):
            self.sim.say("No %s available." % item if not self.sim.have(item) else "Not needed now.")

    def on_plan(self):
        if self.mode == "play" and not self.sim.ga:
            if self.sim.start_plan():
                self.sim.say("Genetic Algorithm is planning a supply run...")

    def pick(self, w):
        if self.sim.have(w):
            self.sim.weapon = w
            self.sound("click", 0.6)

    # ---- per-frame update -----------------------------------------------------------------------------------
    def _centre_mouse(self):
        self.win.movePointer(0, self.win.getXSize() // 2, self.win.getYSize() // 2)

    def _task(self, task):
        self.frame(min(0.05, self.clock.getDt()))
        return task.cont

    def frame(self, dt):
        self.clock_t += dt
        s = self.sim
        if self.mode == "play":
            cmd = self.bot.command(dt) if self.auto else self._read_input(dt)
            s.step(dt, cmd)
            if self.auto:
                self.cam_yaw = turn(self.cam_yaw, s.yaw, dt * 3.2 * max(0.3, min(1.5, abs(wrap(s.yaw - self.cam_yaw)) * 2)))
                self.cam_pitch += (-0.16 - self.cam_pitch) * dt * 2
            self._events()
            if s.over:
                self.leave_t = 0.0
                if s.won:
                    self.set_mode("leaving")
                    self.sound("win", 0.9, rate=1)
                else:
                    self.set_mode("dying")
        elif self.mode in ("leaving", "dying"):
            self.leave_t += dt
            if self.leave_t > (9 if s.won else 2.6):
                self.set_mode("won" if s.won else "dead")
        self._animate(dt)
        self._camera(dt)
        self._environment(dt)
        self._mix(dt)
        if self.mode == "play":
            self._update_hud(dt)

    def _read_input(self, dt):
        cmd = Command()
        if self.offscreen:
            cmd.yaw = self.cam_yaw
            return cmd
        w = self.mouseWatcherNode
        down = lambda k: w.isButtonDown(KeyboardButton.asciiKey(k) if isinstance(k, str) else k)
        if self.win.getProperties().getForeground():
            p = self.win.getPointer(0)
            cx, cy = self.win.getXSize() // 2, self.win.getYSize() // 2
            self.cam_yaw = wrap(self.cam_yaw - (p.getX() - cx) * 0.0023)
            self.cam_pitch = max(-0.9, min(0.55, self.cam_pitch - (p.getY() - cy) * 0.0019))
            self._centre_mouse()
        K = KeyboardButton                               # arrow keys: up/down walk, left/right turn the view
        self.cam_yaw = wrap(self.cam_yaw + (down(K.left()) - down(K.right())) * dt * 2.2)
        f = (down("w") or down(K.up())) - (down("s") or down(K.down()))
        r = down("d") - down("a")
        c, n = math.cos(self.cam_yaw), math.sin(self.cam_yaw)
        cmd.mx, cmd.my = f * c + r * n, f * n - r * c
        cmd.sprint, cmd.crouch = down(KeyboardButton.shift()), down(KeyboardButton.control())
        cmd.attack = w.isButtonDown(MouseButton.one())
        cmd.jump, cmd.interact = "jump" in self.want, "interact" in self.want
        self.want.clear()
        s = self.sim
        aiming = cmd.attack or s.cool > 0 or self.swing > 0
        if aiming:
            cmd.yaw = self._aim()
        elif abs(cmd.mx) + abs(cmd.my) > 0.1:
            cmd.yaw = turn(s.yaw, math.atan2(cmd.my, cmd.mx), dt * 11)
        elif s.light:
            cmd.yaw = turn(s.yaw, self.cam_yaw, dt * 8)
        return cmd

    def _aim(self):
        """The camera sits beside the shoulder, so aim at what the crosshair covers."""
        s, eye = self.sim, self.camera.getPos(self.render)
        best, best_off = None, 0.07
        for z in s.zombies:
            if not z.dead:
                off = abs(wrap(math.atan2(z.y - eye.y, z.x - eye.x) - self.cam_yaw))
                if off < best_off and s.city.visible(s.x, s.y, z.x, z.y):
                    best, best_off = z, off
        if best:
            return math.atan2(best.y - s.y, best.x - s.x)
        return math.atan2(eye.y + math.sin(self.cam_yaw) * 25 - s.y, eye.x + math.cos(self.cam_yaw) * 25 - s.x)

    def _camera(self, dt):
        s = self.sim
        if self.mode in ("menu", "won"):
            a = self.clock_t * 0.05
            self.camera.setPos(71 + math.cos(a) * 46, 71 + math.sin(a) * 46, 38 + 4 * math.sin(a * 0.7))
            self.camera.lookAt(71, 71, 9)
            return
        if self.mode == "leaving":
            x, y = centre(s.city.heli)
            self.camera.setPos(x + 13, y - 13, 5)
            self.camera.lookAt(self.heli.getPos(self.render) + Vec3(0, 0, 2))
            return
        c, n = math.cos(self.cam_yaw), math.sin(self.cam_yaw)
        cp, sp = math.cos(self.cam_pitch), math.sin(self.cam_pitch)
        head = 1.15 if s.crouching else 1.62
        base = (s.x + n * 0.5, s.y - c * 0.5, s.z + head)
        if s.city.block[cell_of(base[0], base[1])] in (WALL, BARRIER):
            base = (s.x, s.y, s.z + head)
        want = 3.3
        d = 0.3
        while d < want:                                  # pull in when a wall is behind us
            x, y, z = base[0] - c * cp * (d + 0.25), base[1] - n * cp * (d + 0.25), base[2] - sp * (d + 0.25)
            i = cell_of(min(143, max(0, x)), min(143, max(0, y)))
            if s.city.block[i] in (WALL, BARRIER) and s.city.height[i] > z or z < 0.25:
                break
            d += 0.1
        self.cam_dist += (d - self.cam_dist) * min(1, dt * (18 if d < self.cam_dist else 4))
        d = min(d, self.cam_dist)
        self.shake = max(0.0, self.shake - dt * 2.5)
        j = self.shake * 0.05
        self.camera.setPos(base[0] - c * cp * d + random.uniform(-j, j), base[1] - n * cp * d, base[2] - sp * d + random.uniform(-j, j))
        self.camera.setHpr(math.degrees(self.cam_yaw) - 90, math.degrees(self.cam_pitch) + self.kick * 2.5, 0)
        self.kick = max(0.0, self.kick - dt * 6)
        self.player["root"].show() if d > 0.75 else self.player["root"].hide()

    def _burst(self, x, y, z, col, n, speed=2.5, size=0.05):
        for _ in range(n):
            if len(self.particles) > 90:
                return
            p = self.cube.copyTo(self.actors)
            p.setPos(x, y, z)
            p.setScale(random.uniform(0.4, 1.2) * size)
            p.setColorScale(*col, 1)
            self.particles.append([p, Vec3(random.gauss(0, speed), random.gauss(0, speed), random.uniform(0, speed * 1.5)), random.uniform(0.4, 0.9)])

    def _events(self):
        s = self.sim
        for e in s.events:
            k = e[0]
            if k == "shot":
                self.sound(e[1], 0.9)
                self.flash, self.kick = 1.0, 1.0 if e[1] == "pistol" else 2.2
                self.shake = 0.5 if e[1] == "pistol" else 1.0
            elif k == "swing":
                self.sound("axe", 0.8)
                self.swing = 0.45
            elif k == "hit":
                z = e[1]
                self.sound("hit", 1.0, (z.x, z.y))
                self._burst(z.x, z.y, 1.25, (0.35, 0.02, 0.02), 12)
            elif k == "alert":
                self.sound("alert", 0.7, (e[1].x, e[1].y))
            elif k == "bite":
                self.sound("bite", 0.9)
                self.sound("hurt", 0.7)
                self.shake = 1.0
            elif k == "bang":
                x, y = centre(e[1].cell)
                self.sound("bang", 1.0, (x, y))
                self._burst(x, y, 1.2, (0.4, 0.28, 0.16), 6)
            elif k == "hammer":
                self.sound("bang", 0.8, rate=1.5)
            elif k == "bottle":
                self.sound("glass", 1.0, (e[1], e[2]))
                self._burst(e[1], e[2], 0.2, (0.5, 0.8, 0.6), 10)
            elif k in ("pickup", "use"):
                self.sound("pickup", 0.7, rate=1.0 if k == "pickup" else 1.25)
            elif k in ("click", "empty"):
                self.sound("click", 0.8)
            elif k == "mission":
                self.banner_t, self.banner_text = 5.0, ("MISSION %d" % e[1], MISSIONS[e[1]])
                self.sound("pickup", 0.8, rate=0.7)
            elif k == "horde":
                self.sound("groan2", 1.0, rate=0.7)
            elif k == "dead":
                self.sound("hurt", 1.0, rate=0.7)
        s.events.clear()

    @staticmethod
    def _walk(p, phase, amount):
        """Swing legs and bend knees for one walking pose."""
        a = math.sin(phase) * amount
        p["legL"].setP(a)
        p["legR"].setP(-a)
        p["shinL"].setP(-max(0.0, math.cos(phase)) * amount * 1.3)
        p["shinR"].setP(-max(0.0, -math.cos(phase)) * amount * 1.3)
        return a

    def _animate(self, dt):
        s, p = self.sim, self.player
        # player
        self.anim += dt * (2.2 + s.speed_now * 1.75)
        self.swing = max(0.0, self.swing - dt)
        root = p["root"]
        root.setPos(s.x, s.y, s.z)
        root.setH(math.degrees(s.yaw) - 90)
        moving = min(1.0, s.speed_now / 3)
        a = self._walk(p, self.anim, moving * (30 if s.speed_now < 5 else 46))
        crouch = 1.0 if s.crouching else 0.0
        p["body"].setZ(0.92 - 0.3 * crouch + abs(math.cos(self.anim)) * 0.035 * moving)
        p["body"].setP(-6 * moving - 22 * crouch - (8 if s.speed_now > 5 else 0))
        for k in "LR":
            p["leg" + k].setZ(0.92 - 0.3 * crouch)
            p["leg" + k].setP(p["leg" + k].getP() + 48 * crouch)
            p["shin" + k].setP(p["shin" + k].getP() - 85 * crouch)
        p["armL"].setP(-a * 0.8 if not s.light else 55)
        p["foreL"].setP(22 if not s.light else 38)
        p["armR"].setP(a * 0.8)
        p["foreR"].setP(26)
        for n, g in self.guns.items():
            g.show() if n == s.weapon else g.hide()
        self.torch.show() if s.light else self.torch.hide()
        gun = s.weapon in ("pistol", "shotgun")
        self.guns["pistol"].setP(-90)
        self.guns["shotgun"].setP(-90)
        self.guns["axe"].setP(-20)
        if gun and (s.cool > -0.6 or self.tension > 0.5):
            p["armR"].setP(80 + self.kick * 5)
            p["foreR"].setP(10)
            p["armL"].setP(72)
            p["foreL"].setP(24)
            p["armL"].setR(-18 if s.weapon == "shotgun" else 0)
        elif gun:
            p["armR"].setP(28 + a * 0.3)
            p["foreR"].setP(42)
        if s.weapon == "axe" and self.swing > 0:
            t = 1 - self.swing / 0.45
            p["armR"].setP(150 - 135 * min(1, t * 1.7))
            p["foreR"].setP(25)
        p["head"].setP(math.degrees(self.cam_pitch) * 0.5)
        if self.mode in ("dying", "dead"):
            root.setP(min(85, self.leave_t * 95) if self.mode == "dying" else 85)
        if self.mode == "play" and s.speed_now > 0.5 and s.z < 0.05:
            self.step_t -= dt * s.speed_now
            if self.step_t <= 0:
                self.step_t = 2.1
                self.sound("step", 0.12 if s.crouching else 0.5 if s.sprinting else 0.28)
        # zombies
        live = set()
        for z in s.zombies:
            live.add(z.id)
            v = self.zviews.get(z.id)
            if v is None:
                n = self.protos[z.id % 4].copyTo(self.actors)
                names = {"body": "body", "head": "body/head"}
                v = {"root": n, "body": n.find("body"), "head": n.find("body/head"), "phase": random.uniform(0, 6), "groan": random.uniform(1, 9), "state": None}
                arms, legs = n.findAllMatches("body/arm"), n.findAllMatches("leg")
                for k, side in enumerate("LR"):
                    v["arm" + side], v["leg" + side] = arms[k], legs[k]
                    v["fore" + side], v["shin" + side] = arms[k].find("fore"), legs[k].find("shin")
                n.setScale(z.size * (1.15 if z.kind == "brute" else 1), z.size, z.size)
                if z.kind == "brute":
                    n.setColorScale(0.85, 0.72, 0.7, 1)
                t = TextNode("label")
                if self.bold:
                    t.setFont(self.bold)
                t.setAlign(TextNode.ACenter)
                v["label"] = t
                v["label_np"] = self.over_root.attachNewNode(t)
                v["label_np"].setBillboardPointEye()
                v["label_np"].setScale(0.26)
                v["label_np"].setDepthTest(False)
                v["label_np"].setBin("fixed", 10)
                self.zviews[z.id] = v
            n = v["root"]
            d = math.hypot(z.x - s.x, z.y - s.y)
            if d > 85 and self.mode == "play":
                n.hide()
                v["label_np"].hide()
                continue
            n.show()
            n.setPos(z.x, z.y, 0)
            n.setH(math.degrees(z.yaw) - 90)
            if z.dead:
                f = min(1.0, z.dead * 2.4)
                n.setP(88 * f * f)
                n.setZ(0.12 * f - max(0.0, z.dead - 9) * 0.15)
                v["label_np"].hide()
                continue
            v["phase"] += dt * (1.5 + z.moving * 2.1)
            run = z.moving > 3.5
            self._walk(v, v["phase"], min(1.0, z.moving) * (44 if run else 22))
            lurch = math.sin(v["phase"] * 0.5)
            v["body"].setHpr(lurch * 7, -12 if not run else -24, lurch * 6 + (14 if z.stagger > 0 else 0))
            v["head"].setHpr(0, 10, lurch * 12)
            angry = z.state in ("chase", "attack", "breach")
            reach = 78 if angry else 24
            hit = 35 * max(0.0, z.wait - 0.75) * 3 if z.state in ("attack", "breach") else 0
            v["armL"].setP(reach + lurch * 9 + hit)
            v["armR"].setP(reach - 14 - lurch * 9 + hit)
            v["foreL"].setP(18)
            v["foreR"].setP(26)
            v["groan"] -= dt
            if v["groan"] < 0 and self.mode == "play":
                v["groan"] = random.uniform(4, 13) * (0.5 if angry else 1)
                self.sound("groan%d" % (z.id % 3), 0.65, (z.x, z.y), random.uniform(0.8, 1.15))
            if self.ai_view and d < 40:
                v["label_np"].show()
                v["label_np"].setPos(z.x, z.y, 2.25 * z.size)
                if v["state"] != z.state:
                    v["state"] = z.state
                    v["label"].setText(z.state.upper())
                    v["label"].setTextColor(*{"chase": (1, 0.3, 0.2, 1), "attack": (1, 0.1, 0.1, 1), "breach": (1, 0.4, 0.1, 1), "investigate": (1, 0.85, 0.3, 1),
                                              "search": (1, 0.65, 0.3, 1), "siege": (0.9, 0.4, 0.9, 1)}.get(z.state, (0.65, 0.85, 0.75, 1)))
            else:
                v["label_np"].hide()
        for i in [i for i in self.zviews if i not in live]:
            v = self.zviews.pop(i)
            v["root"].removeNode()
            v["label_np"].removeNode()
        # particles
        for q in self.particles[:]:
            q[2] -= dt
            q[1].z -= 9 * dt
            q[0].setPos(q[0].getPos() + q[1] * dt)
            if q[2] <= 0 or q[0].getZ() < 0:
                q[0].removeNode()
                self.particles.remove(q)
        # city objects
        for k, (box, spark) in self.view.boxes.items():
            if k.searched:
                if not spark.isHidden():
                    spark.hide()
                    box.setColorScale(0.55, 0.55, 0.55, 1)
            elif abs(k.cell % N - s.x / CELL) < 9 and abs(k.cell // N - s.y / CELL) < 9:
                spark.show()
                spark.setZ(2.2 + 0.1 * math.sin(self.clock_t * 3 + k.cell))
        self.view.refresh_barriers()
        for b, rec in self.view.barriers.items():
            if rec[2]:
                usable = b.kind == "door" or s.city.has_keycard
                goal = 95 if usable and s.dist(b.cell) < 2.6 else 0
                rec[2].setH(rec[2].getH() + (goal - rec[2].getH()) * min(1, dt * 7))
        px, py = s.cell % N, s.cell // N
        for (x0, y0, x1, y1), roof in self.view.roofs:
            inside = x0 <= px <= x1 and y0 <= py <= y1 and self.mode not in ("menu", "won", "leaving")
            roof.hide() if inside else roof.show()
        # helicopter
        spin = 0.0
        if s.fuelled:
            spin = 1.0 if s.countdown <= 0 else 1 - 0.8 * s.countdown / 30
        self.rotor_speed += (spin - self.rotor_speed) * dt
        self.rotor.setH(self.rotor.getH() + 1500 * self.rotor_speed * dt)
        self.tail_rotor.setP(self.tail_rotor.getP() + 1900 * self.rotor_speed * dt)
        if self.mode == "leaving":
            root.hide()
            t = self.leave_t
            x, y = centre(s.city.heli)
            self.heli.setPos(x, y + max(0, t - 3) ** 2 * 1.4, 0.35 * t * t)
            self.heli.setP(-min(12, max(0, t - 2.5) * 5))
        goal = s.route_goal
        if goal is not None and self.mode == "play" and s.dist(goal) > 6:
            self.beam.show()
            self.beam.setPos(*centre(goal), 0)
        else:
            self.beam.hide()
        self._ai_overlay(dt)

    # ---- AI View: draw what the algorithms are doing ---------------------------------------------------
    def _tiles(self, items):
        """Flat coloured squares on the ground: [(cell, size, colour, height)]."""
        b = Batch()
        for i, size, col, z in items:
            x, y = centre(i)
            b.box(x, y, z, size, size, 0.01, col, 0, 1.0, skip=(1, 2, 3, 4, 5))
        n = b.node(self.actors)
        n.setTransparency(TransparencyAttrib.MAlpha)
        return n

    def _ai_overlay(self, dt):
        s = self.sim
        on = self.ai_view and self.mode == "play"
        self.ai_timer -= dt
        if self.wave_np:
            self.wave_np.removeNode()
            self.wave_np = None
        if on and s.sound_age < 1.0 and s.sound_cells:         # BFS sound wave
            front = int(s.sound_age * 30)
            ring = [i for i, d in s.sound_cells.items() if front - 2 < d <= front]
            if ring:
                self.wave_np = self._tiles([(i, 1.7, (0.3, 0.6, 1.0), 0.07) for i in ring[:260]])
                self.wave_np.setAlphaScale(0.45)
        if self.ai_timer > 0:
            return
        self.ai_timer = 0.3
        for n in ("path_np", "heat_np", "zpath_np"):
            if getattr(self, n):
                getattr(self, n).removeNode()
                setattr(self, n, None)
        if not on:
            return
        if s.route:
            self.path_np = self._tiles([(i, 0.5, (0.25, 1.0, 0.6), 0.09) for i in s.route[1:90]])
            self.path_np.setAlphaScale(0.9)
        if s.danger:
            px, py = s.cell % N, s.cell // N
            heat = []
            for y in range(max(0, py - 16), min(N, py + 17)):
                for x in range(max(0, px - 16), min(N, px + 17)):
                    v = s.danger[y * N + x]
                    if v > 0.4 and s.city.cost_p[y * N + x] < INF:
                        k = min(1.0, v / 6)
                        heat.append((y * N + x, 1.9, (0.35 + 0.65 * k, 0.3 * (1 - k), 0.04), 0.05))
            if heat:
                self.heat_np = self._tiles(heat)
                self.heat_np.setAlphaScale(0.32)
        ls = LineSegs()
        ls.setThickness(2.5)
        ls.setColor(1, 0.25, 0.2, 1)
        for z in s.zombies:
            if not z.dead and z.path and math.hypot(z.x - s.x, z.y - s.y) < 40 and z.state != "wander":
                ls.moveTo(z.x, z.y, 0.15)
                for i in z.path[:30]:
                    ls.drawTo(*centre(i), 0.15)
        self.zpath_np = self.over_root.attachNewNode(ls.create())

    def _draw_map(self, m, cx, cy, span):
        """Show the part of the map centred on (cx, cy), span metres wide."""
        s, size = self.sim, m["size"]
        total = N * CELL
        m["map"].setTexScale(TextureStageDefault(), span / total, span / total)
        m["map"].setTexOffset(TextureStageDefault(), (cx - span / 2) / total, (cy - span / 2) / total)
        marks = []
        for k in s.city.containers:
            if not k.searched:
                show_fuel = s.mission == 5 and "fuel" in k.items
                marks.append((*centre(k.cell), (0.3, 1, 0.5) if show_fuel else (0.95, 0.8, 0.3), 0.018 if show_fuel else 0.009))
        marks.append((*centre(s.city.home), (0.35, 0.65, 1), 0.02))
        for i in s.route[::3 if span < 100 else 2]:
            marks.append((*centre(i), (0.3, 0.9, 0.6), 0.006))
        if s.route_goal is not None:
            marks.append((*centre(s.route_goal), (0.3, 1, 0.55), 0.02))
        for x, y, seen in s.known.values():
            marks.append((x, y, (0.95, 0.2, 0.15), 0.014))
        marks.sort(key=lambda t: -t[3])
        used = 0
        for x, y, col, r in marks:
            u, v = (x - cx) / span + 0.5, (y - cy) / span + 0.5
            if not (0.02 < u < 0.98 and 0.02 < v < 0.98) or used >= len(m["pool"]):
                continue
            n = m["pool"][used]
            used += 1
            n.show()
            n.setPos(u * size - r / 2, 0, -(1 - v) * size + r / 2)
            n.setScale(r, 1, r)
            n.setColor(*col, 1)
        for n in m["pool"][used:]:
            n.hide()
        u, v = (s.x - cx) / span + 0.5, (s.y - cy) / span + 0.5
        m["arrow"].setPos(u * size, 0, -(1 - v) * size)
        m["arrow"].setR(90 - math.degrees(s.yaw))

    def _update_hud(self, dt):
        s = self.sim
        self.banner_t -= dt
        a = max(0.0, min(1.0, self.banner_t, 5 - self.banner_t))
        self.big_np.setAlphaScale(a)
        self.big2_np.setAlphaScale(a)
        self.t_big.setText(self.banner_text[0] if a else "")
        self.t_big2.setText(self.banner_text[1] if a else "")
        self.cross_np.show() if not self.auto else self.cross_np.hide()
        self._mark_container()
        self.hud_timer -= dt
        if self.hud_timer > 0:
            return
        self.hud_timer = 0.08
        for k, (bar, label) in self.bars.items():
            v = getattr(s, k)
            bar.setSx(max(0.0001, 0.32 * v / 100))
            label.setText("%d" % math.ceil(v))
        self.t_mission.setText("Mission %d: %s" % (s.mission, MISSIONS[s.mission]))
        self.t_goal.setText(s.objective())
        dist = "" if s.route_goal is None else "   Target %d m" % s.dist(s.route_goal)
        self.t_clock.setText("Day %d  %02d:%02d  %s%s%s" % (s.day, s.hour, s.hour % 1 * 60, "Night" if s.night else "Day", dist, "   AUTOPILOT" if self.auto else ""))
        words = {"heal": "Use medicine now [H]", "flee": "Run! Break line of sight", "fight": "Fight: the attacker is close", "drink": "Drink water [J]", "eat": "Eat food [G]",
                 "repair": "Barricade the shelter", "sleep": "Sleep until morning", "hold": "Stay inside and defend", "shelter": "Night: return to the shelter",
                 "upgrade": "Upgrade at the workbench", "mission": "Continue the mission"}
        adv = words.get(s.advice) or "Find %s soon" % s.advice[1]
        self.t_adv.setText("Advisor: " + adv)
        why = [w for w in s.why if not w.startswith("advice(")]
        self.t_why.setText("Because: " + ", ".join(why[:5]) if why else "Because: no urgent need or threat")
        weapon = (s.weapon or "unarmed").upper()
        if s.weapon in ("pistol", "shotgun"):
            weapon += "  %d" % s.have("ammo")
        self.t_weapon.setText(weapon)
        n = lambda k: s.have(k)
        self.t_items.setText("Medicine %d   Food %d   Water %d   Bottles %d\nWood %d   Scrap %d   Batteries %d   Fuel %d%s" % (
            n("medicine"), n("food"), n("water"), n("bottle"), n("wood"), n("scrap"), n("battery"), n("fuel"),
            "   Light %d%%" % s.charge if s.found.get("flashlight") else ""))
        opt = s.nearest_interactive()
        self.t_prompt.setText("Sleeping..." if s.sleeping else "[E] " + opt[0] if opt else "")
        hint, danger = self._hint(opt)
        self.t_hint.setText(hint if self.big["root"].isHidden() else "")
        self.t_hint.setCardColor(*((0.55, 0.06, 0.04, 0.85) if danger else (0.02, 0.03, 0.03, 0.7)))
        self.t_msg.setText("\n".join(t for when, t in list(s.log)[-3:] if s.time - when < 6))
        self._draw_map(self.mini, s.x, s.y, 62)
        if not self.big["root"].isHidden():
            self._draw_map(self.big, 72, 72, 144)
            for k, lab in enumerate(self.plan_labels):
                if k < len(s.plan_stops) and s.plan_stops[k] in s.plan:
                    x, y = centre(s.plan_stops[k].cell)
                    lab.show()
                    lab.setPos(x / 144 * 1.5 + 0.02, 0, -(1 - y / 144) * 1.5)
                else:
                    lab.hide()
        if self.ai_view:
            self._ai_text()

    def _hint(self, opt):
        """(text, is_danger): the one key press that matters most right now."""
        s = self.sim
        if self.auto:
            return "The AI is playing. Press P to play yourself", False
        if s.sleeping:
            return "", False
        near = [math.hypot(z.x - s.x, z.y - s.y) for z in s.zombies if not z.dead and math.hypot(z.x - s.x, z.y - s.y) < 10 and s.city.visible(s.x, s.y, z.x, z.y)]
        if near:
            if not s.weapon:
                return "ZOMBIE!  You have no weapon: run away (Shift + Up)", True
            if s.weapon != "axe" and s.have("ammo"):
                return "ZOMBIE!  Put the + on it and LEFT CLICK to shoot", True
            if min(near) > GUNS["axe"]["range"]:
                return "ZOMBIE!  Face it, let it come close, then LEFT CLICK", True
            return "LEFT CLICK to hit it!", True
        if s.health < 50 and s.have("medicine"):
            return "You are hurt. Press H to use medicine", False
        if s.thirst < 35 and s.have("water"):
            return "You are thirsty. Press J to drink", False
        if s.hunger < 35 and s.have("food"):
            return "You are hungry. Press G to eat", False
        if opt and opt[1] == "search":
            return "Press E to pick up what is inside", False
        if s.walked < 3:
            return "Hold UP ARROW or W to walk.  LEFT / RIGHT arrows or the mouse to turn", False
        if s.advice == "shelter":
            return "It is night. Go back to the shelter (blue on the map)", False
        if s.mission == 1:
            return "Go to the yellow [E] sign and press E.  Find the axe and the flashlight", False
        if s.returning:
            return "Go back to the shelter (blue on the map) and press E at the supply store", False
        return "Follow the green line on the map (M).  Press E at every yellow [E] sign", False

    def _mark_container(self):
        """Yellow [E] sign over the nearest container that is in sight and not searched yet."""
        s, found = self.sim, False
        if not self.auto and self.big["root"].isHidden():
            seen = sorted((k for k in s.city.containers if not k.searched and s.dist(k.cell) < 16), key=lambda k: s.dist(k.cell))
            for k in seen:
                x, y = centre(k.cell)
                p, at = self.cam.getRelativePoint(self.render, Point3(x, y, 1.5)), Point2()
                if s.city.visible(s.x, s.y, x, y) and self.camLens.project(p, at) and abs(at.x) < 0.95 and abs(at.y) < 0.9:
                    self.t_mark.setText("[E]  %d m" % round(s.dist(k.cell)))
                    self.mark_np.setPos(at.x * self.getAspectRatio(), 0, at.y)
                    found = True
                    break
        self.mark_np.show() if found else self.mark_np.hide()

    def _ai_text(self):
        s = self.sim
        near = min((z for z in s.zombies if not z.dead), key=lambda z: math.hypot(z.x - s.x, z.y - s.y), default=None)
        L = ["AI VIEW", "", "A* ROUTE (green), hazard map (red)"]
        L.append("  steps %d, cost %.0f" % (len(s.route), path_cost(s.city.cost_p, N, s.route, s.danger)) if s.route else "  no route needed")
        L += ["", "EXPERT SYSTEM: advice(A, P)", "  A = %s" % Prolog.show(s.advice)]
        L += ["    " + w for w in s.why[:5]]
        if near:
            L += ["", "NEAREST INFECTED: %s, %d m" % (near.kind, math.hypot(near.x - s.x, near.y - s.y)), "  decide(%s)" % near.state]
            L += ["    " + w for w in near.why[:7]]
        L += ["", "BFS SOUND (blue): reached %d cells" % len(s.sound_cells)]
        L += ["", "GENETIC ALGORITHM [T]"]
        L.append("  generation %d, fitness %.1f, %d stops" % (*s.ga_info, len(s.plan)) if s.ga_info else "  no plan yet")
        L += ["", "CSP ITEM PLACEMENT", "  %d variables, %d nodes, %d backtracks" % (len(s.city.placement), s.city.csp.nodes, s.city.csp.backtracks)]
        self.t_ai.setText("\n".join(L))


def TextureStageDefault():
    from panda3d.core import TextureStage
    return TextureStage.getDefault()


def main():
    if "--test" in sys.argv:
        sys.exit(0 if run_tests() else 1)
    if "--bench" in sys.argv:
        out = run_bench()
        if "--json" in sys.argv:
            with open(sys.argv[sys.argv.index("--json") + 1], "w") as f:
                json.dump(out, f, indent=1)
        return
    if not GRAPHICS:
        print("Please install the libraries first:\n    pip install panda3d numpy")
        sys.exit(1)
    Game().run()


if __name__ == "__main__":
    main()
