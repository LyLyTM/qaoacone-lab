import math
import random
import unittest

from qaoacone_lab.core import (
    Graph, attach_leaves, best_order_width, deletion_bound_thm15,
    deletion_bound_thm8, deletion_f, exact_f, exact_schedule_f, g_ba,
    g_cycle, g_grid, g_path, g_random, g_regular, g_regular_tree_ball,
    g_star, markov_bound_thm14, markov_bound_thm8, markov_epsilon_thm14,
    markov_f, naive_early_f, node_params, pathwidth_upper, random_angles,
    readout_bound, register_p2, schedule_width, simulate,
)


def connected_edge(graph, rng):
    a, b, _ = rng.choice(graph.edges)
    return (a, b)


class TestExactRules(unittest.TestCase):
    def test_p1_closed_form_triangle(self):
        # p=1: f depends only on degrees; brute force vs schedule agree,
        # and gamma=beta=0 gives f=1/2.
        tri = Graph(3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)])
        self.assertAlmostEqual(exact_f(tri, (0, 1), [0.0], [0.0]), 0.5)
        self.assertAlmostEqual(exact_f(tri, (0, 1), [0.7], [0.0]), 0.5)

    def test_theorem3_schedule_exact(self):
        rng = random.Random(11)
        for p in (1, 2, 3, 4):
            for _ in range(6):
                g = g_random(8, 0.4, rng)
                if not g.edges:
                    continue
                e = connected_edge(g, rng)
                gam, bet = random_angles(p, rng, (-3, 3), (-3, 3))
                self.assertAlmostEqual(
                    exact_f(g, e, gam, bet),
                    exact_schedule_f(g, e, gam, bet), places=10)

    def test_naive_early_has_error(self):
        rng = random.Random(3)
        errs = []
        for _ in range(10):
            g = g_regular(10, 3, rng)
            e = connected_edge(g, rng)
            gam, bet = random_angles(2, rng)
            errs.append(abs(exact_f(g, e, gam, bet)
                            - naive_early_f(g, e, gam, bet)))
        self.assertGreater(max(errs), 0.01)

    def test_shell_bits_average(self):
        # Corollary 4: measuring shell (distance p) at the start is exact.
        rng = random.Random(5)
        g = g_regular(12, 3, rng)
        e = connected_edge(g, rng)
        gam, bet = random_angles(2, rng)
        dist = g.distances_from_edge(e)
        shell = [w for w in range(g.n) if dist[w] == 2]
        val = simulate(g, e, gam, bet, measure_after_mixer={0: shell})
        self.assertAlmostEqual(val, exact_f(g, e, gam, bet), places=10)


class TestAttainedBounds(unittest.TestCase):
    def test_markov_attained_triangle(self):
        tau = (math.sqrt(5) - 1) / 2
        g2 = 0.5 * math.acos(-tau)
        g1 = math.acos(-math.sqrt(tau))
        b1, b2 = math.pi / 2 - g2, math.pi / 2 + g2
        tri = Graph(3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)])
        f = exact_f(tri, (0, 1), [g1, g2], [b1, b2])
        fm = markov_f(tri, (0, 1), [g1, g2], [b1, b2], [2])
        self.assertAlmostEqual(f, (3 - math.sqrt(5)) / 4, places=10)
        self.assertAlmostEqual(fm, 0.5, places=10)
        self.assertAlmostEqual(abs(fm - f), tau / 2, places=10)
        self.assertAlmostEqual(
            markov_bound_thm8(tri, (0, 1), [g1, g2], [b1, b2], [2]),
            tau / 2, places=10)

    def test_private_leaves_multiply_error(self):
        tau = (math.sqrt(5) - 1) / 2
        g2 = 0.5 * math.acos(-tau)
        g1 = math.acos(-math.sqrt(tau))
        b1, b2 = math.pi / 2 - g2, math.pi / 2 + g2
        tri = Graph(3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)])
        for ell in range(4):
            g = attach_leaves(tri, 2, ell)
            err = abs(markov_f(g, (0, 1), [g1, g2], [b1, b2], [2])
                      - exact_f(g, (0, 1), [g1, g2], [b1, b2]))
            self.assertAlmostEqual(
                err, tau / 2 * abs(math.cos(g1)) ** ell, places=9)
            self.assertAlmostEqual(
                markov_bound_thm8(g, (0, 1), [g1, g2], [b1, b2], [2]),
                err, places=9)

    def test_deletion_attained_4cycle(self):
        c4 = Graph(4, [(0, 1, 1), (0, 2, 1), (1, 3, 1), (2, 3, 1)])
        for gam2 in (0.3, 1.0, 2 * math.pi / 3, -0.7):
            f = exact_f(c4, (0, 1), [math.pi / 2, gam2],
                        [math.pi / 8, math.pi / 4])
            fd = deletion_f(c4, (0, 1), [math.pi / 2, gam2],
                            [math.pi / 8, math.pi / 4], [2])
            self.assertAlmostEqual(f, 0.5 * (1 - math.sin(2 * gam2)),
                                   places=10)
            self.assertAlmostEqual(fd, 0.5 * (1 - math.sin(gam2)),
                                   places=10)
        gam2 = 2 * math.pi / 3
        err = abs(deletion_f(c4, (0, 1), [math.pi / 2, gam2],
                             [math.pi / 8, math.pi / 4], [2])
                  - exact_f(c4, (0, 1), [math.pi / 2, gam2],
                            [math.pi / 8, math.pi / 4]))
        self.assertAlmostEqual(err, math.sqrt(3) / 2, places=10)
        self.assertAlmostEqual(
            deletion_bound_thm8(c4, (0, 1), [math.pi / 2, gam2],
                                [math.pi / 8, math.pi / 4], [2]),
            math.sqrt(3) / 2, places=10)

    def test_small_angle_markov_formula(self):
        c4 = Graph(4, [(0, 1, 1), (0, 2, 1), (1, 3, 1), (2, 3, 1)])
        for b1, g2 in ((0.2, 0.3), (0.05, 0.07), (-0.4, 0.9)):
            diff = (markov_f(c4, (0, 1), [math.pi / 2, g2],
                             [b1, math.pi / 4], [2])
                    - exact_f(c4, (0, 1), [math.pi / 2, g2],
                              [b1, math.pi / 4]))
            self.assertAlmostEqual(
                diff, math.sin(4 * b1) * math.sin(2 * g2) / 8, places=10)


class TestBoundsValidity(unittest.TestCase):
    def test_thm8_random(self):
        rng = random.Random(21)
        for _ in range(60):
            g = g_random(9, 0.35, rng)
            if not g.edges:
                continue
            e = connected_edge(g, rng)
            gam, bet = random_angles(2, rng, (-2, 2), (-2, 2))
            dist = g.distances_from_edge(e)
            n1 = [w for w in range(g.n) if dist[w] == 1]
            if not n1:
                continue
            trunc = rng.sample(n1, rng.randint(1, min(3, len(n1))))
            f = exact_f(g, e, gam, bet)
            self.assertLessEqual(
                abs(markov_f(g, e, gam, bet, trunc) - f),
                markov_bound_thm8(g, e, gam, bet, trunc) + 1e-9)
            self.assertLessEqual(
                abs(markov_f(g, e, gam, bet, trunc) - f),
                markov_bound_thm8(g, e, gam, bet, trunc,
                                  last_mixer=True) + 1e-9)
            self.assertLessEqual(
                abs(deletion_f(g, e, gam, bet, trunc) - f),
                deletion_bound_thm8(g, e, gam, bet, trunc) + 1e-9)

    def test_thm14_15_random_weighted(self):
        rng = random.Random(31)
        for _ in range(40):
            g = g_random(9, 0.35, rng, weighted=True)
            if not g.edges:
                continue
            e = connected_edge(g, rng)
            p = rng.choice((2, 3))
            gam, bet = random_angles(p, rng, (-2, 2), (-2, 2))
            dist = g.distances_from_edge(e)
            cand = [w for w in range(g.n)
                    if dist[w] is not None and 1 <= dist[w] <= p - 1]
            if not cand:
                continue
            trunc = rng.sample(cand, rng.randint(1, min(2, len(cand))))
            f = exact_f(g, e, gam, bet)
            self.assertLessEqual(
                abs(markov_f(g, e, gam, bet, trunc) - f),
                markov_bound_thm14(g, e, gam, bet, trunc) + 1e-9)
            self.assertLessEqual(
                abs(deletion_f(g, e, gam, bet, trunc) - f),
                deletion_bound_thm15(g, e, gam, bet, trunc) + 1e-9)

    def test_thm14_reduces_to_thm8(self):
        rng = random.Random(41)
        for _ in range(20):
            g = g_random(9, 0.4, rng)
            if not g.edges:
                continue
            e = connected_edge(g, rng)
            gam, bet = random_angles(2, rng, (-2, 2), (-2, 2))
            dist = g.distances_from_edge(e)
            for w in range(g.n):
                if dist[w] == 1:
                    self.assertAlmostEqual(
                        markov_epsilon_thm14(g, e, gam, bet, w),
                        markov_bound_thm8(g, e, gam, bet, [w]), places=9)
                    self.assertAlmostEqual(
                        deletion_bound_thm15(g, e, gam, bet, [w]),
                        deletion_bound_thm8(g, e, gam, bet, [w]), places=9)

    def test_worked_example_epsilon(self):
        # Section 7: 3-regular tree p=3, one neighbour truncated,
        # epsilon_w = 0.696 (bound at its cap 1/2 + 0.196).
        g, e = g_regular_tree_ball(3, 3)
        gam = [0.422, 0.798, 0.937]
        bet = [-0.609, -0.460, -0.236]
        self.assertAlmostEqual(
            markov_epsilon_thm14(g, e, gam, bet, 2), 0.696, places=2)

    def test_deletion_equals_classical_bit(self):
        # Deleting later links = measuring w before layer 1 (random bit).
        rng = random.Random(51)
        g = g_regular(10, 3, rng)
        e = connected_edge(g, rng)
        gam, bet = random_angles(2, rng)
        dist = g.distances_from_edge(e)
        w = [x for x in range(g.n) if dist[x] == 1][0]
        via_delete = deletion_f(g, e, gam, bet, [w])
        via_bit = simulate(g, e, gam, bet, measure_after_mixer={0: [w]},
                           deleted={w: 1})
        self.assertAlmostEqual(via_delete, via_bit, places=10)

    def test_markov_harmless_angles(self):
        rng = random.Random(61)
        g = g_regular(10, 3, rng)
        e = connected_edge(g, rng)
        dist = g.distances_from_edge(e)
        w = [x for x in range(g.n) if dist[x] == 1][0]
        # sin(2 beta1) = 0 -> Markov exact; gamma1 = 0 -> exact.
        self.assertAlmostEqual(
            markov_f(g, e, [0.6, 0.9], [0.0, 0.4], [w]),
            exact_f(g, e, [0.6, 0.9], [0.0, 0.4]), places=10)
        self.assertAlmostEqual(
            markov_f(g, e, [0.0, 0.9], [0.5, 0.4], [w]),
            exact_f(g, e, [0.0, 0.9], [0.5, 0.4]), places=10)
        # gamma2 = pi -> second layer cannot feel the bit.
        self.assertAlmostEqual(
            markov_f(g, e, [0.6, math.pi], [0.5, 0.4], [w]),
            exact_f(g, e, [0.6, math.pi], [0.5, 0.4]), places=9)

    def test_readout_bound(self):
        rng = random.Random(71)
        g = g_regular(10, 3, rng)
        e = connected_edge(g, rng)
        gam, bet = random_angles(2, rng)
        dist = g.distances_from_edge(e)
        n1 = [w for w in range(g.n) if dist[w] == 1]
        f = exact_f(g, e, gam, bet)
        for q in (0.01, 0.05, 0.2):
            fq = simulate(g, e, gam, bet,
                          measure_after_mixer={1: n1},
                          flip_after_mixer={1: (n1, q)})
            self.assertLessEqual(abs(fq - f),
                                 readout_bound(g, e, gam, bet, q) + 1e-9)


class TestRegister(unittest.TestCase):
    def test_pathwidth_known(self):
        # clique K_m: pw = m-1; path/star/cycle: pw = 1, 1, 2.
        clique = Graph(6, [(a, b, 1) for a in range(6)
                           for b in range(a + 1, 6)])
        self.assertEqual(pathwidth_upper(clique, range(6))[0], 5)
        self.assertEqual(pathwidth_upper(g_path(8), range(8))[0], 1)
        self.assertEqual(pathwidth_upper(g_star(8), range(8))[0], 1)
        self.assertEqual(pathwidth_upper(g_cycle(8), range(8))[0], 2)
        self.assertEqual(pathwidth_upper(g_grid(3, 3), range(9))[0], 3)

    def test_no_linked_neighbours_three_qubits(self):
        # Tree ball: neighbours of the edge are unlinked -> 3 qubits.
        g, e = g_regular_tree_ball(5, 2)
        reg = register_p2(g, e)
        self.assertEqual(reg["n1"], 8)
        self.assertEqual(reg["inner_ball"], 10)
        self.assertEqual(reg["late_end"], 3)

    def test_clique_neighbourhood_no_saving(self):
        # N_1 = clique of m nodes linked to both ends: width m+2.
        m = 6
        edges = [(0, 1, 1)]
        for i in range(m):
            w = 2 + i
            edges += [(0, w, 1), (1, w, 1)]
            for j in range(i):
                edges.append((2 + j, w, 1))
        g = Graph(2 + m, edges)
        reg = register_p2(g, (0, 1))
        self.assertEqual(reg["late_end"], m + 2)
        self.assertEqual(reg["pw"], m - 1)

    def test_width_formula_matches_dp(self):
        rng = random.Random(81)
        g = g_ba(60, 2, rng)
        for a, b, _ in g.edges[:20]:
            width, order, exact = best_order_width(g, (a, b), b)
            self.assertTrue(exact or len(order) > 14)
            self.assertEqual(width, schedule_width(g, (a, b), order, b))

    def test_node_params_private(self):
        # triangle + 2 leaves on w: leaves are private shell neighbours.
        tri = Graph(3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)])
        g = attach_leaves(tri, 2, 2)
        prm = node_params(g, (0, 1), 2, 2)
        self.assertEqual((prm["c"], prm["d"], prm["ell"]), (2, 4, 2))


if __name__ == "__main__":
    unittest.main()
