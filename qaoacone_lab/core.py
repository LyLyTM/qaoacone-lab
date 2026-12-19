"""Toy simulation of early measurement / truncation of QAOA light cones.

Reference: Q. C. Nguyen, "Early measurement and truncation of QAOA light
cones: exact rules and worst-case error bounds", arXiv:2612.26572 (2026).

Conventions follow the paper exactly:
  |psi> = M_p D_p ... M_1 D_1 |+>^V,
  D_k = exp(i gamma_k * cut),  cut(x) = sum_{(a,b)} J_ab [x_a != x_b],
  M_k = prod_w exp(-i beta_k X_w),
  f = Prob(edge (u,v) is cut).

Everything is exact state-vector arithmetic in pure Python (no deps).
Mid-circuit Z measurements are simulated by branching over outcomes, so
dephasing channels (measurement with averaged outcome) are exact too.
"""
import math
import random

try:
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None
from collections import deque


# ---------------------------------------------------------------- graphs
class Graph:
    """Undirected weighted graph on nodes 0..n-1, edges (a, b, w)."""

    def __init__(self, n, edges):
        self.n = n
        self.edges = tuple((a, b, float(w)) for a, b, w in edges)
        self.adj = [dict() for _ in range(n)]
        for a, b, w in self.edges:
            self.adj[a][b] = w
            self.adj[b][a] = w

    def degree(self, w):
        return len(self.adj[w])

    def neighbours(self, w):
        return self.adj[w].keys()

    def distances_from_edge(self, edge):
        """Distance of every node from {u, v} (edge ends have distance 0)."""
        u, v = edge
        dist = [None] * self.n
        dist[u] = dist[v] = 0
        dq = deque([u, v])
        while dq:
            a = dq.popleft()
            for b in self.adj[a]:
                if dist[b] is None:
                    dist[b] = dist[a] + 1
                    dq.append(b)
        return dist

    def ball(self, edge, r):
        dist = self.distances_from_edge(edge)
        return {w for w in range(self.n)
                if dist[w] is not None and dist[w] <= r}, dist


def g_path(n):
    return Graph(n, [(i, i + 1, 1.0) for i in range(n - 1)])


def g_cycle(n):
    return Graph(n, [(i, (i + 1) % n, 1.0) for i in range(n)])


def g_star(n):
    return Graph(n, [(0, i, 1.0) for i in range(1, n)])


def g_triangle_tail(tail=1):
    edges = [(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)]
    prev = 2
    for i in range(tail):
        edges.append((prev, 3 + i, 1.0))
        prev = 3 + i
    return Graph(3 + tail, edges)


def g_random(n, p, rng, weighted=False):
    edges = []
    for a in range(n):
        for b in range(a + 1, n):
            if rng.random() < p:
                w = rng.uniform(0.3, 1.7) if weighted else 1.0
                edges.append((a, b, w))
    return Graph(n, edges)


def g_regular(n, d, rng):
    """Random d-regular graph by the pairing model with rejection."""
    assert (n * d) % 2 == 0
    while True:
        stubs = [v for v in range(n) for _ in range(d)]
        rng.shuffle(stubs)
        edges = set()
        ok = True
        for i in range(0, len(stubs), 2):
            a, b = stubs[i], stubs[i + 1]
            if a == b or (min(a, b), max(a, b)) in edges:
                ok = False
                break
            edges.add((min(a, b), max(a, b)))
        if ok:
            return Graph(n, [(a, b, 1.0) for a, b in sorted(edges)])


def g_ba(n, m_attach, rng):
    """Barabasi-Albert preferential attachment, m_attach links per node."""
    edges = set()
    repeated = []
    for v in range(m_attach + 1):
        for u in range(v):
            edges.add((u, v))
            repeated += [u, v]
    for v in range(m_attach + 1, n):
        targets = set()
        while len(targets) < m_attach:
            targets.add(rng.choice(repeated))
        for u in targets:
            edges.add((min(u, v), max(u, v)))
            repeated += [u, v]
    return Graph(n, [(a, b, 1.0) for a, b in sorted(edges)])


def g_grid(rows, cols):
    def idx(r, c):
        return r * cols + c
    edges = []
    for r in range(rows):
        for c in range(cols):
            if r + 1 < rows:
                edges.append((idx(r, c), idx(r + 1, c), 1.0))
            if c + 1 < cols:
                edges.append((idx(r, c), idx(r, c + 1), 1.0))
    return Graph(rows * cols, edges)


def g_clique_community(clique_sizes, rng):
    """Overlapping cliques sharing a few nodes (co-authorship-like)."""
    edges = set()
    nxt = 0
    shared = []
    for size in clique_sizes:
        members = []
        for _ in range(size):
            if shared and rng.random() < 0.25:
                members.append(rng.choice(shared))
            else:
                members.append(nxt)
                nxt += 1
        members = sorted(set(members))
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                edges.add((a, b))
        shared += members
    return Graph(nxt, [(a, b, 1.0) for a, b in sorted(edges)])


def g_regular_tree_ball(d, radius):
    """Ball of radius `radius` around an edge of the infinite d-regular
    tree.  Edge is (0, 1); returns (graph, edge).  This is exactly the
    QAOA light cone of that edge at depth p = radius."""
    edges = [(0, 1, 1.0)]
    frontier = [(0, 1), (1, 0)]          # (node, parent)
    nxt = 2
    for _ in range(radius):
        new_frontier = []
        for node, parent in frontier:
            kids = d - 1
            for _ in range(kids):
                edges.append((node, nxt, 1.0))
                new_frontier.append((nxt, node))
                nxt += 1
        frontier = new_frontier
    return Graph(nxt, edges), (0, 1)


def attach_leaves(graph, w, count):
    """Return a copy with `count` fresh leaves attached to node w."""
    edges = list(graph.edges)
    nxt = graph.n
    for _ in range(count):
        edges.append((w, nxt, 1.0))
        nxt += 1
    return Graph(nxt, edges)


# ------------------------------------------------------- state-vector sim
def _cut_values(graph, edges):
    """cut(x) for every basis state x, for the given edge subset (cached
    on the graph object, keyed by the edge subset)."""
    cache = getattr(graph, "_cut_cache", None)
    if cache is None:
        cache = graph._cut_cache = {}
    key = tuple(edges)
    if key in cache:
        return cache[key]
    size = 1 << graph.n
    vals = [0.0] * size
    for a, b, w in edges:
        ma, mb = 1 << a, 1 << b
        for x in range(size):
            if bool(x & ma) != bool(x & mb):
                vals[x] += w
    cache[key] = vals
    return vals


def _apply_cost(state, cut_vals, gamma):
    phases = {}
    out = []
    for x, amp in enumerate(state):
        c = cut_vals[x]
        ph = phases.get(c)
        if ph is None:
            ph = complex(math.cos(gamma * c), math.sin(gamma * c))
            phases[c] = ph
        out.append(amp * ph)
    return out


def _apply_mixer(state, n, beta, nodes=None):
    if nodes is None:
        nodes = range(n)
    cb, sb = math.cos(beta), math.sin(beta)
    st = list(state)
    for w in nodes:
        m = 1 << w
        for x in range(1 << n):
            if not (x & m):
                a0, a1 = st[x], st[x | m]
                st[x] = cb * a0 - 1j * sb * a1
                st[x | m] = -1j * sb * a0 + cb * a1
    return st


def _cut_prob(state, edge):
    u, v = edge
    mu, mv = 1 << u, 1 << v
    return sum(abs(amp) ** 2 for x, amp in enumerate(state)
               if bool(x & mu) != bool(x & mv))


def _simulate_pure(graph, edge, gammas, betas, measure_after_cost=None,
             measure_after_mixer=None, deleted=None, flip_after_mixer=None):
    """Exact f under optional mid-circuit Z measurements / link deletion.

    measure_after_cost: dict layer k (1-based) -> iterable of nodes measured
        between cost layer k and mixer k (dephasing; outcome averaged).
    measure_after_mixer: dict layer k (0 = before cost layer 1) -> nodes
        measured right after mixer k.
    deleted: dict node -> s_w; links of the node are removed from cost
        layers > s_w (deletion rule).
    flip_after_mixer: dict layer k -> (nodes, q): after measuring those
        nodes, flip each stored bit independently with probability q
        (readout error model of eq. (3)).
    """
    p = len(gammas)
    assert len(betas) == p
    measure_after_cost = measure_after_cost or {}
    measure_after_mixer = measure_after_mixer or {}
    deleted = deleted or {}
    flip_after_mixer = flip_after_mixer or {}

    layer_edges = []
    for k in range(1, p + 1):
        es = [e for e in graph.edges
              if not any(w in (e[0], e[1]) and k > s
                         for w, s in deleted.items())]
        layer_edges.append(_cut_values(graph, es))

    amp0 = 1.0 / math.sqrt(1 << graph.n)
    branches = [(1.0, [complex(amp0, 0.0)] * (1 << graph.n))]

    def measure(branches, nodes):
        for w in nodes:
            m = 1 << w
            new = []
            for prob, st in branches:
                for bit in (0, 1):
                    sub = [amp if bool(x & m) == bool(bit) else 0j
                           for x, amp in enumerate(st)]
                    norm2 = sum(abs(a) ** 2 for a in sub)
                    if norm2 > 1e-15:
                        scale = 1.0 / math.sqrt(norm2)
                        new.append((prob * norm2,
                                    [a * scale for a in sub]))
            branches = new
        return branches

    def flip(branches, nodes, q):
        for w in nodes:
            m = 1 << w
            new = []
            for prob, st in branches:
                flipped = [0j] * len(st)
                for x, amp in enumerate(st):
                    flipped[x ^ m] = amp
                new.append((prob * (1 - q), st))
                new.append((prob * q, flipped))
            branches = [(pr, st) for pr, st in new if pr > 1e-15]
        return branches

    if 0 in measure_after_mixer:
        branches = measure(branches, measure_after_mixer[0])
    for k in range(1, p + 1):
        branches = [(pr, _apply_cost(st, layer_edges[k - 1], gammas[k - 1]))
                    for pr, st in branches]
        if k in measure_after_cost:
            branches = measure(branches, measure_after_cost[k])
        branches = [(pr, _apply_mixer(st, graph.n, betas[k - 1]))
                    for pr, st in branches]
        if k in measure_after_mixer:
            branches = measure(branches, measure_after_mixer[k])
        if k in flip_after_mixer:
            nodes, q = flip_after_mixer[k]
            branches = flip(branches, nodes, q)
    return sum(pr * _cut_prob(st, edge) for pr, st in branches)


def exact_f(graph, edge, gammas, betas):
    return simulate(graph, edge, gammas, betas)


def exact_schedule_f(graph, edge, gammas, betas):
    """Theorem 3: node at distance r measured right after mixer p-r."""
    p = len(gammas)
    dist = graph.distances_from_edge(edge)
    sched = {}
    for w in range(graph.n):
        r = dist[w]
        if r is not None and 1 <= r <= p:
            sched.setdefault(p - r, []).append(w)
    return simulate(graph, edge, gammas, betas, measure_after_mixer=sched)


def naive_early_f(graph, edge, gammas, betas):
    """Measure every light-cone node before cost layer 1 (too early)."""
    p = len(gammas)
    dist = graph.distances_from_edge(edge)
    nodes = [w for w in range(graph.n)
             if dist[w] is not None and 1 <= dist[w] <= p]
    return simulate(graph, edge, gammas, betas,
                    measure_after_mixer={0: nodes})


def markov_f(graph, edge, gammas, betas, truncated):
    """Markov rule (Thm 14): node w at distance r is measured between cost
    layer k and mixer k for every k = 1..p-r (a classical Markov chain
    flipping with prob sin^2(beta_k) at mixer k)."""
    p = len(gammas)
    dist = graph.distances_from_edge(edge)
    sched = {}
    for w in truncated:
        r = dist[w]
        for k in range(1, p - r + 1):
            sched.setdefault(k, []).append(w)
    return simulate(graph, edge, gammas, betas, measure_after_cost=sched)


def deletion_f(graph, edge, gammas, betas, truncated, cutoffs=None):
    """Deletion rule (Thm 15): links of w removed from cost layers > s_w
    (default s_w = 1: fair random bit in layer 1, gone afterwards)."""
    if cutoffs is None:
        cutoffs = {w: 1 for w in truncated}
    return simulate(graph, edge, gammas, betas, deleted=cutoffs)


# ------------------------------------------------------------------ bounds
def _dist_to_multiple(x, period):
    return abs(x - period * round(x / period))


def node_params(graph, edge, w, p):
    """c_w, d_w, ell_w (private shell neighbours), r for node w, where the
    shell is L_p \\ L_{p-1} (Theorem 8 setting, w at distance p-1)."""
    dist = graph.distances_from_edge(edge)
    r = dist[w]
    inner = {a for a in range(graph.n)
             if dist[a] is not None and dist[a] <= p - 2}
    ball_pm1 = {a for a in range(graph.n)
                if dist[a] is not None and dist[a] <= p - 1}
    c_w = sum(1 for a in graph.neighbours(w) if a in inner)
    private = [a for a in graph.neighbours(w)
               if dist[a] == p
               and {b for b in graph.neighbours(a)} & ball_pm1 == {w}]
    return {"r": r, "c": c_w, "d": graph.degree(w), "ell": len(private),
            "private": private}


def markov_bound_thm8(graph, edge, gammas, betas, truncated,
                      last_mixer=False):
    """Bound (5); with last_mixer=True use Corollary 11 for c_w = 1 (p=2)."""
    p = len(gammas)
    total = 0.0
    for w in truncated:
        prm = node_params(graph, edge, w, p)
        kappa = math.sin(min(math.pi / 2,
                             prm["c"] * _dist_to_multiple(gammas[1],
                                                          math.pi)))
        if last_mixer and p == 2 and prm["c"] == 1:
            kappa = abs(math.sin(2 * betas[1]) * math.sin(gammas[1]))
        total += (abs(math.sin(2 * betas[0])) / 2.0 * kappa
                  * abs(math.cos(gammas[0])) ** prm["ell"]
                  * math.sqrt(max(0.0, 1.0 - math.cos(gammas[0])
                                  ** (2 * (prm["d"] - prm["ell"])))))
    return total


def deletion_bound_thm8(graph, edge, gammas, betas, truncated,
                        last_mixer=False):
    """Bound (6), first inequality; Corollary 11 variant if requested."""
    p = len(gammas)
    total = 0.0
    for w in truncated:
        prm = node_params(graph, edge, w, p)
        if last_mixer and p == 2 and prm["c"] == 1:
            total += abs(math.sin(2 * betas[1])
                         * math.sin(gammas[1] / 2.0))
        else:
            total += math.sin(min(
                math.pi / 2,
                prm["c"] / 2.0 * _dist_to_multiple(gammas[1],
                                                   2 * math.pi)))
    return total


def _kappa_k(graph, edge, w, gammas, k, p):
    """kappa_k of Section 7 for node w at distance r, m = p - r."""
    dist = graph.distances_from_edge(edge)
    r = dist[w]
    m = p - r
    if k <= m:
        nbrs = list(graph.neighbours(w))
    elif k == m + 1:
        nbrs = [a for a in graph.neighbours(w) if dist[a] <= r - 1]
    else:
        nbrs = []
    s = sum(_dist_to_multiple(graph.adj[w][a] * gammas[k - 1], math.pi)
            for a in nbrs)
    return math.sin(min(math.pi / 2, s))


def markov_epsilon_thm14(graph, edge, gammas, betas, w):
    """epsilon_w of eqs. (8)-(9): Markov bound for one node, any distance,
    weighted graphs."""
    p = len(gammas)
    dist = graph.distances_from_edge(edge)
    r = dist[w]
    m = p - r
    if m <= 0:
        return 0.0
    S = [0.0] + [abs(math.sin(2 * b)) for b in betas] + [0.0, 0.0]
    C = [0.0] + [abs(math.cos(2 * b)) for b in betas] + [0.0, 0.0]
    kappa = {k: _kappa_k(graph, edge, w, gammas, k, p)
             for k in range(2, m + 2)}
    zeta = {m + 1: 0.0}
    omega = {m + 1: 0.0, m + 2: 0.0}
    for k in range(m, 0, -1):
        zeta[k] = min(0.5, 0.5 * kappa[k + 1] + C[k + 1] * zeta[k + 1]
                      + S[k + 1] * omega[k + 2])
        omega[k] = min(0.5, omega[k + 1] + S[k] * zeta[k])
    # tau_1 with private shell neighbours (only when r = p-1)
    prm = node_params(graph, edge, w, p)
    private = set(prm["private"]) if r == p - 1 else set()
    prod_priv = 1.0
    for a in private:
        prod_priv *= abs(math.cos(graph.adj[w][a] * gammas[0]))
    prod_rest = 1.0
    for a in graph.neighbours(w):
        if a not in private:
            prod_rest *= math.cos(graph.adj[w][a] * gammas[0]) ** 2
    tau = {1: prod_priv * math.sqrt(max(0.0, 1.0 - prod_rest))}
    for k in range(2, m + 1):
        tau[k] = min(1.0, C[k - 1] * tau[k - 1] + kappa[k])
    eps = min(0.5, omega[2] + S[1] * tau[1] * zeta[1])
    eps += sum(S[k - 1] * tau[k - 1] * omega[k] for k in range(2, m + 1))
    return eps


def markov_bound_thm14(graph, edge, gammas, betas, truncated):
    return sum(markov_epsilon_thm14(graph, edge, gammas, betas, w)
               for w in truncated)


def deletion_bound_thm15(graph, edge, gammas, betas, truncated,
                         cutoffs=None):
    """Theorem 15 bound for the deletion rule, any distance, weighted."""
    p = len(gammas)
    dist = graph.distances_from_edge(edge)
    if cutoffs is None:
        cutoffs = {w: 1 for w in truncated}
    total = 0.0
    for w in truncated:
        r = dist[w]
        for k in range(cutoffs[w] + 1, p - r + 2):
            if k <= p - r:
                nbrs = list(graph.neighbours(w))
            else:
                nbrs = [a for a in graph.neighbours(w) if dist[a] <= r - 1]
            s = sum(_dist_to_multiple(graph.adj[w][a] * gammas[k - 1],
                                      2 * math.pi) for a in nbrs)
            total += math.sin(min(math.pi / 2, 0.5 * s))
    return total


def readout_bound(graph, edge, gammas, betas, q):
    """Eq. (3): |f_q - f| <= q * sum_{w in N_1} kappa_w (p = 2)."""
    dist = graph.distances_from_edge(edge)
    n1 = [w for w in range(graph.n) if dist[w] == 1]
    total = 0.0
    for w in n1:
        prm = node_params(graph, edge, w, 2)
        if prm["c"] == 1:
            total += abs(math.sin(2 * betas[1]) * math.sin(gammas[1]))
        else:
            total += math.sin(min(
                math.pi / 2,
                prm["c"] * _dist_to_multiple(gammas[1], math.pi)))
    return q * total


# ------------------------------------------------- register size at p = 2
def _open_count(order_mask_nodes, processed, graph):
    """b = # unprocessed nodes in the set with a neighbour processed."""
    return sum(1 for w in order_mask_nodes
               if w not in processed
               and any(a in processed for a in graph.neighbours(w)))


def schedule_width(graph, edge, order, late_end):
    """Proposition 5 width for a given order of N_1 and late end v."""
    processed = set()
    width = 2
    for w in order:
        processed.add(w)
        b = _open_count(set(order), processed, graph)
        e = 1 if any(a in processed for a in graph.neighbours(late_end)) \
            and late_end not in processed else 0
        width = max(width, 2 + b + e)
    return width


def best_order_width(graph, edge, late_end, exact_limit=14):
    """Minimum sequential-schedule width over orders of N_1 (DP over
    subsets when |N_1| <= exact_limit, else greedy).  Returns
    (width, order, exact_flag)."""
    dist = graph.distances_from_edge(edge)
    n1 = [w for w in range(graph.n) if dist[w] == 1]
    if not n1:
        return 2, [], True
    if len(n1) > exact_limit:
        order = greedy_order(graph, n1)
        return schedule_width(graph, edge, order, late_end), order, False
    idx = {w: i for i, w in enumerate(n1)}
    nbr_mask = []
    for w in n1:
        mask = 0
        for a in graph.neighbours(w):
            if a in idx:
                mask |= 1 << idx[a]
        nbr_mask.append(mask)
    late_nbrs = {a for a in graph.neighbours(late_end) if a in idx}
    m = len(n1)
    full = (1 << m) - 1
    inf = float("inf")
    dp = [inf] * (1 << m)
    parent = [-1] * (1 << m)
    dp[0] = 2
    for mask in range(1 << m):
        if dp[mask] == inf:
            continue
        for i in range(m):
            if mask & (1 << i):
                continue
            nmask = mask | (1 << i)
            b = sum(1 for j in range(m)
                    if not (nmask & (1 << j)) and (nbr_mask[j] & nmask))
            e = 1 if any((nmask >> idx[a]) & 1 for a in late_nbrs) else 0
            cand = max(dp[mask], 2 + b + e)
            if cand < dp[nmask]:
                dp[nmask] = cand
                parent[nmask] = i
    order = []
    mask = full
    while mask:
        i = parent[mask]
        order.append(n1[i])
        mask &= ~(1 << i)
    order.reverse()
    return dp[full], order, True


def greedy_order(graph, nodes):
    """Greedy order keeping the number of open qubits small."""
    node_set = set(nodes)
    remaining = set(nodes)
    frontier = set()   # unprocessed nodes with a processed neighbour
    order = []
    while remaining:
        def cost(w):
            new_frontier = (frontier - {w}) | {
                a for a in graph.neighbours(w)
                if a in remaining and a != w}
            return len(new_frontier)
        w = min(remaining, key=lambda x: (cost(x), -graph.degree(x)))
        order.append(w)
        remaining.discard(w)
        frontier.discard(w)
        for a in graph.neighbours(w):
            if a in remaining and a in node_set:
                frontier.add(a)
    return order


def pathwidth_upper(graph, nodes):
    """Vertex-separation number of G[nodes] (= pathwidth): exact DP for
    <= 14 nodes, greedy order otherwise.  Returns (value, exact_flag)."""
    nodes = list(nodes)
    if not nodes:
        return 0, True
    if len(nodes) > 14:
        order = greedy_order(graph, nodes)
        processed = set()
        worst = 0
        for w in order:
            processed.add(w)
            worst = max(worst, _open_count(set(nodes), processed, graph))
        return worst, False
    idx = {w: i for i, w in enumerate(nodes)}
    nbr_mask = []
    for w in nodes:
        mask = 0
        for a in graph.neighbours(w):
            if a in idx:
                mask |= 1 << idx[a]
        nbr_mask.append(mask)
    m = len(nodes)
    dp = [float("inf")] * (1 << m)
    dp[0] = 0
    for mask in range(1 << m):
        for i in range(m):
            if mask & (1 << i):
                continue
            nmask = mask | (1 << i)
            b = sum(1 for j in range(m)
                    if not (nmask & (1 << j)) and (nbr_mask[j] & nmask))
            dp[nmask] = min(dp[nmask], max(dp[mask], b))
    return dp[(1 << m) - 1], True


def register_p2(graph, edge):
    """Register sizes at p=2: inner ball |L_1|, both-ends-early 3+pw,
    one-late-end sequential schedule (better end)."""
    dist = graph.distances_from_edge(edge)
    n1 = [w for w in range(graph.n) if dist[w] == 1]
    pw, pw_exact = pathwidth_upper(graph, n1)
    best = None
    for late in edge:
        width, _, exact = best_order_width(graph, edge, late)
        if best is None or width < best[0]:
            best = (width, exact)
    return {"inner_ball": 2 + len(n1), "n1": len(n1),
            "both_early": 3 + pw if n1 else 2, "pw": pw,
            "pw_exact": pw_exact, "late_end": best[0],
            "late_exact": best[1]}


# ------------------------------------------------------------- optimisation
def nelder_mead(func, x0, step=0.3, max_iter=800, tol=1e-10):
    """Minimise func; returns (x_best, f_best)."""
    n = len(x0)
    simplex = [list(x0)]
    for i in range(n):
        x = list(x0)
        x[i] += step
        simplex.append(x)
    vals = [func(x) for x in simplex]
    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if max(abs(vals[i] - vals[0]) for i in range(1, n + 1)) < tol:
            break
        centroid = [sum(simplex[i][j] for i in range(n)) / n
                    for j in range(n)]
        worst = simplex[-1]
        xr = [centroid[j] + (centroid[j] - worst[j]) for j in range(n)]
        fr = func(xr)
        if fr < vals[0]:
            xe = [centroid[j] + 2 * (centroid[j] - worst[j])
                  for j in range(n)]
            fe = func(xe)
            if fe < fr:
                simplex[-1], vals[-1] = xe, fe
            else:
                simplex[-1], vals[-1] = xr, fr
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = [centroid[j] + 0.5 * (worst[j] - centroid[j])
                  for j in range(n)]
            fc = func(xc)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                best = simplex[0]
                for i in range(1, n + 1):
                    simplex[i] = [best[j] + 0.5 * (simplex[i][j] - best[j])
                                  for j in range(n)]
                    vals[i] = func(simplex[i])
    i = min(range(n + 1), key=lambda k: vals[k])
    return simplex[i], vals[i]


def optimal_angles_p2(graph, edge, rng, restarts=6):
    """Maximise f over (gamma1, gamma2, beta1, beta2) by Nelder-Mead."""
    best = None
    starts = [[0.4, 0.8, -0.6, -0.3]]
    for _ in range(restarts - 1):
        starts.append([rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2),
                       rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)])
    for x0 in starts:
        x, fx = nelder_mead(
            lambda x: -exact_f(graph, edge, x[:2], x[2:]), x0, step=0.25)
        if best is None or fx < best[1]:
            best = (x, fx)
    x = list(best[0])
    if x[0] < 0:  # (gamma, beta) -> (-gamma, -beta) conjugates the state
        x = [-v for v in x]
    # beta -> beta +- pi/2 inserts a global bit flip, which commutes with
    # every cost layer and leaves the cut projector invariant.
    betas = [b - math.pi / 2 * round(b / (math.pi / 2)) if abs(b) > math.pi / 4
             else b for b in x[2:]]
    # the wrap above can overshoot for |b| near pi/2; only accept if f holds
    if abs(exact_f(graph, edge, x[:2], betas) + best[1]) > 1e-9:
        betas = x[2:]
    return x[:2], betas, -best[1]


def random_angles(p, rng, gamma_range=(0.0, 1.2), beta_range=(-0.8, 0.8)):
    gammas = [rng.uniform(*gamma_range) for _ in range(p)]
    betas = [rng.uniform(*beta_range) for _ in range(p)]
    return gammas, betas


def kendall_tau(xs, ys):
    conc = disc = 0
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            s = (xs[i] - xs[j]) * (ys[i] - ys[j])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    if conc + disc == 0:
        return 0.0
    return (conc - disc) / (conc + disc)


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def mean(vals):
    return sum(vals) / len(vals) if vals else float("nan")


# ------------------------------------------------- numpy fast path (optional)
def _simulate_np(graph, edge, gammas, betas, measure_after_cost=None,
                 measure_after_mixer=None, deleted=None,
                 flip_after_mixer=None):
    np = _np
    p = len(gammas)
    measure_after_cost = measure_after_cost or {}
    measure_after_mixer = measure_after_mixer or {}
    deleted = deleted or {}
    flip_after_mixer = flip_after_mixer or {}
    n = graph.n
    size = 1 << n
    cache = getattr(graph, "_np_cache", None)
    if cache is None:
        cache = graph._np_cache = {}
    layer_cut = []
    for k in range(1, p + 1):
        es = tuple(e for e in graph.edges
                   if not any(w in (e[0], e[1]) and k > s
                              for w, s in deleted.items()))
        if es not in cache:
            cache[es] = np.array(_cut_values(graph, list(es)))
        layer_cut.append(cache[es])
    idx = np.arange(size)

    def mixer(st, beta):
        cb, sb = math.cos(beta), math.sin(beta)
        for w in range(n):
            step = 1 << w
            view = st.reshape(-1, 2, step)
            a0 = view[:, 0, :].copy()
            a1 = view[:, 1, :]
            out = np.empty_like(view)
            out[:, 0, :] = cb * a0 - 1j * sb * a1
            out[:, 1, :] = -1j * sb * a0 + cb * a1
            st = out.reshape(size)
        return st

    def measure(branches, nodes):
        for w in nodes:
            m = 1 << w
            new = []
            for prob, st in branches:
                for bit in (0, 1):
                    mask = ((idx & m) != 0) == bool(bit)
                    sub = np.where(mask, st, 0.0)
                    norm2 = float(np.sum(np.abs(sub) ** 2))
                    if norm2 > 1e-15:
                        new.append((prob * norm2, sub / math.sqrt(norm2)))
            branches = new
        return branches

    def flip(branches, nodes, q):
        for w in nodes:
            m = 1 << w
            new = []
            for prob, st in branches:
                new.append((prob * (1 - q), st))
                new.append((prob * q, st[idx ^ m]))
            branches = [(pr, st) for pr, st in new if pr > 1e-15]
        return branches

    branches = [(1.0, np.full(size, 1.0 / math.sqrt(size), dtype=complex))]
    if 0 in measure_after_mixer:
        branches = measure(branches, measure_after_mixer[0])
    for k in range(1, p + 1):
        phase = np.exp(1j * gammas[k - 1] * layer_cut[k - 1])
        branches = [(pr, st * phase) for pr, st in branches]
        if k in measure_after_cost:
            branches = measure(branches, measure_after_cost[k])
        branches = [(pr, mixer(st, betas[k - 1])) for pr, st in branches]
        if k in measure_after_mixer:
            branches = measure(branches, measure_after_mixer[k])
        if k in flip_after_mixer:
            nodes, q = flip_after_mixer[k]
            branches = flip(branches, nodes, q)
    u, v = edge
    cut_mask = (((idx >> u) & 1) != ((idx >> v) & 1))
    return sum(pr * float(np.sum(np.abs(st[cut_mask]) ** 2))
               for pr, st in branches)


def simulate(graph, edge, gammas, betas, measure_after_cost=None,
             measure_after_mixer=None, deleted=None, flip_after_mixer=None):
    """Exact f; uses numpy when available, pure Python otherwise.
    See _simulate_pure for the argument semantics."""
    if _np is not None:
        return _simulate_np(graph, edge, gammas, betas, measure_after_cost,
                            measure_after_mixer, deleted, flip_after_mixer)
    return _simulate_pure(graph, edge, gammas, betas, measure_after_cost,
                          measure_after_mixer, deleted, flip_after_mixer)
