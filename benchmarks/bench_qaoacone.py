"""15 bang mo phong cat cut light cone QAOA (arXiv:2612.26572).

Chay: PYTHONPATH=. python3 benchmarks/bench_qaoacone.py
Moi bang in so do duoc; README trich cac phat hien chinh.
"""
import math
import random
import time

from qaoacone_lab.core import (
    Graph, attach_leaves, best_order_width, deletion_bound_thm15,
    deletion_bound_thm8, deletion_f, exact_f, exact_schedule_f, g_ba,
    g_clique_community, g_grid, g_random, g_regular, g_regular_tree_ball,
    kendall_tau, markov_bound_thm14, markov_bound_thm8,
    markov_epsilon_thm14, markov_f, mean, median, naive_early_f,
    node_params, optimal_angles_p2, random_angles, readout_bound,
    register_p2, simulate,
)

RNG = random.Random(20261220)


def head(i, title):
    print(f"\n=== Bang {i}: {title} ===")


def tree_angles_d3():
    g, e = g_regular_tree_ball(3, 2)
    gam, bet, f = optimal_angles_p2(g, e, random.Random(7), restarts=4)
    return g, e, gam, bet, f


def main():
    t0 = time.time()
    tg, te, tgam, tbet, tf = tree_angles_d3()
    print(f"goc toi uu cay 3-regular p=2 (NM): gamma={[round(x,4) for x in tgam]}"
          f" beta={[round(x,4) for x in tbet]} f={tf:.4f} (bai bao Bang 4: 0.7559)")

    # ---------------------------------------------------------- Bang 1
    head(1, "Lich do chinh xac Thm 3 vs do som ngau tho (do truoc lop 1)")
    for p in (1, 2, 3, 4):
        err_exact, err_naive = [], []
        for _ in range(25 if p <= 2 else 10):
            g = g_regular(10, 3, RNG)
            a, b, _ = RNG.choice(g.edges)
            gam, bet = random_angles(p, RNG, (-2.5, 2.5), (-2.5, 2.5))
            f = exact_f(g, (a, b), gam, bet)
            err_exact.append(abs(f - exact_schedule_f(g, (a, b), gam, bet)))
            err_naive.append(abs(f - naive_early_f(g, (a, b), gam, bet)))
        print(f"p={p}: sai so lich Thm3 max={max(err_exact):.2e} | "
              f"do som ngau tho trung vi={median(err_naive):.4f} "
              f"max={max(err_naive):.4f}")

    # ---------------------------------------------------------- Bang 2
    head(2, "Prop 13 Markov dat can: tam giac + ell la rieng (private)")
    tau = (math.sqrt(5) - 1) / 2
    g2 = 0.5 * math.acos(-tau)
    g1 = math.acos(-math.sqrt(tau))
    b1, b2 = math.pi / 2 - g2, math.pi / 2 + g2
    tri = Graph(3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)])
    for ell in range(6):
        g = attach_leaves(tri, 2, ell)
        f = exact_f(g, (0, 1), [g1, g2], [b1, b2])
        err = abs(markov_f(g, (0, 1), [g1, g2], [b1, b2], [2]) - f)
        bound = markov_bound_thm8(g, (0, 1), [g1, g2], [b1, b2], [2])
        print(f"ell={ell}: f={f:.4f} sai so={err:.4f} can={bound:.4f} "
              f"ti le={err/bound:.4f} |cos gamma1|^ell="
              f"{abs(math.cos(g1))**ell:.4f}")

    # ---------------------------------------------------------- Bang 3
    head(3, "Prop 13 xoa lien ket dat can: 4-cycle, quet gamma2")
    c4 = Graph(4, [(0, 1, 1), (0, 2, 1), (1, 3, 1), (2, 3, 1)])
    for gam2 in (0.2, 0.6, 1.0, 1.4, 2 * math.pi / 3, 2.6):
        f = exact_f(c4, (0, 1), [math.pi / 2, gam2], [math.pi / 8, math.pi / 4])
        fd = deletion_f(c4, (0, 1), [math.pi / 2, gam2],
                        [math.pi / 8, math.pi / 4], [2])
        bound = deletion_bound_thm8(c4, (0, 1), [math.pi / 2, gam2],
                                    [math.pi / 8, math.pi / 4], [2])
        print(f"gamma2={gam2:.3f}: f={f:.4f} fD={fd:.4f} sai so={abs(fd-f):.4f} "
              f"can={bound:.4f} ti le={abs(fd-f)/bound:.4f}")
    print("ti le sai so Markov / can Cor 11 khi beta1,gamma2 -> 0 (4-cycle):")
    for s in (0.4, 0.2, 0.1, 0.05, 0.02):
        f = exact_f(c4, (0, 1), [math.pi / 2, s], [s, math.pi / 4])
        err = abs(markov_f(c4, (0, 1), [math.pi / 2, s], [s, math.pi / 4],
                           [2]) - f)
        bound = markov_bound_thm8(c4, (0, 1), [math.pi / 2, s],
                                  [s, math.pi / 4], [2], last_mixer=True)
        print(f"  s={s}: sai so={err:.2e} can={bound:.2e} ti le={err/bound:.4f}")

    # ---------------------------------------------------------- Bang 4
    head(4, "Bac sai so khi co goc nho (scale tat ca goc cung luc)")
    def slope(errs, scales):
        pts = [(math.log(s), math.log(e)) for s, e in zip(scales, errs)
               if e > 1e-13]
        if len(pts) < 2:
            return float("nan")
        mx = mean([p[0] for p in pts])
        my = mean([p[1] for p in pts])
        return (sum((x - mx) * (y - my) for x, y in pts)
                / sum((x - mx) ** 2 for x, y in pts))
    scales = [0.3, 0.22, 0.16, 0.11, 0.08]
    for label, cwant in (("c_w=1", 1), ("c_w=2", 2)):
        slopes_m, slopes_d = [], []
        for _ in range(30):
            g = g_random(9, 0.35, RNG)
            if not g.edges:
                continue
            a, b, _ = RNG.choice(g.edges)
            dist = g.distances_from_edge((a, b))
            cand = [w for w in range(g.n) if dist[w] == 1
                    and node_params(g, (a, b), w, 2)["c"] == cwant]
            if not cand:
                continue
            w = cand[0]
            gam0, bet0 = random_angles(2, RNG, (0.5, 1.2), (0.3, 0.8))
            errs_m, errs_d = [], []
            for s in scales:
                gam = [x * s for x in gam0]
                bet = [x * s for x in bet0]
                f = exact_f(g, (a, b), gam, bet)
                errs_m.append(abs(markov_f(g, (a, b), gam, bet, [w]) - f))
                errs_d.append(abs(deletion_f(g, (a, b), gam, bet, [w]) - f))
            slopes_m.append(slope(errs_m, scales))
            slopes_d.append(slope(errs_d, scales))
        print(f"{label}: bac Markov trung vi={median(slopes_m):.2f} "
              f"(bai bao: 6 neu c=1, 4 neu c=2) | bac xoa lien ket "
              f"trung vi={median(slopes_d):.2f} (bai bao: 4) "
              f"[{len(slopes_m)} truong hop]")

    # ---------------------------------------------------------- Bang 5
    head(5, "Do long cua can p=2 (kieu Hinh 2): BA + 3-regular n=14")
    for fam, gen in (("3-regular", lambda: g_regular(14, 3, RNG)),
                     ("BA m=2", lambda: g_ba(14, 2, RNG))):
        for label, use_tree in (("goc cay", True), ("goc ngau nhien", False)):
            ratios_m, ratios_d, errs_m, errs_d = [], [], [], []
            del_wins = 0
            total = 0
            for _ in range(8):
                g = gen()
                for a, b, _ in RNG.sample(g.edges, min(14, len(g.edges))):
                    dist = g.distances_from_edge((a, b))
                    n1 = [w for w in range(g.n) if dist[w] == 1]
                    if not n1:
                        continue
                    trunc = RNG.sample(n1, RNG.randint(1, min(3, len(n1))))
                    if use_tree:
                        gam, bet = tgam, tbet
                    else:
                        gam, bet = random_angles(2, RNG)
                    f = exact_f(g, (a, b), gam, bet)
                    em = abs(markov_f(g, (a, b), gam, bet, trunc) - f)
                    ed = abs(deletion_f(g, (a, b), gam, bet, trunc) - f)
                    bm = min(1.0, markov_bound_thm8(g, (a, b), gam, bet,
                                                    trunc, last_mixer=True))
                    bd = min(1.0, deletion_bound_thm8(g, (a, b), gam, bet,
                                                      trunc, last_mixer=True))
                    errs_m.append(em)
                    errs_d.append(ed)
                    if em > 1e-9:
                        ratios_m.append(bm / em)
                    if ed > 1e-9:
                        ratios_d.append(bd / ed)
                    del_wins += ed < em
                    total += 1
            print(f"{fam} {label}: sai so TB Markov={mean(errs_m):.4f} "
                  f"xoa={mean(errs_d):.4f} | can/sai so trung vi "
                  f"Markov={median(ratios_m):.1f} xoa={median(ratios_d):.1f} "
                  f"| xoa thang {del_wins/total:.0%} [{total} truong hop]")

    # ---------------------------------------------------------- Bang 6
    head(6, "Co che hang xom rieng: moi la nhan sai so Markov |cos gamma1|?")
    base_g = g_regular(10, 3, RNG)
    a, b, _ = base_g.edges[0]
    dist = base_g.distances_from_edge((a, b))
    w = [x for x in range(base_g.n) if dist[x] == 1][0]
    for gam1 in (0.4, 0.8, 1.2):
        gam = [gam1, 0.9]
        bet = [0.5, 0.35]
        errs = []
        for ell in range(6):
            g = attach_leaves(base_g, w, ell)
            f = exact_f(g, (a, b), gam, bet)
            errs.append(abs(markov_f(g, (a, b), gam, bet, [w]) - f))
        ratios = [errs[i + 1] / errs[i] if errs[i] > 0 else float("nan")
                  for i in range(len(errs) - 1)]
        print(f"gamma1={gam1} |cos|={abs(math.cos(gam1)):.3f}: "
              f"sai so ell=0..5: {[round(e,4) for e in errs]} "
              f"ti le/la: {[round(r,3) for r in ratios]}")
    # hang xom chung (khong rieng): la noi ca w va mot nut khac trong L1
    gam, bet = [0.8, 0.9], [0.5, 0.35]
    n1 = [x for x in range(base_g.n) if dist[x] == 1]
    other = [x for x in n1 if x != w][0]
    errs_priv, errs_shared = [], []
    for ell in range(5):
        g = attach_leaves(base_g, w, ell)
        f = exact_f(g, (a, b), gam, bet)
        errs_priv.append(abs(markov_f(g, (a, b), gam, bet, [w]) - f))
        edges = list(base_g.edges)
        nxt = base_g.n
        for _ in range(ell):
            edges += [(w, nxt, 1.0), (other, nxt, 1.0)]
            nxt += 1
        g2 = Graph(nxt, edges)
        f2 = exact_f(g2, (a, b), gam, bet)
        errs_shared.append(abs(markov_f(g2, (a, b), gam, bet, [w]) - f2))
    print(f"la rieng : {[round(e,4) for e in errs_priv]}")
    print(f"la chung : {[round(e,4) for e in errs_shared]} "
          f"(noi ca nut L1 khac -> khong con la 'private')")

    # ---------------------------------------------------------- Bang 7
    head(7, "Can co xep hang dung nut rui ro khong? (kieu Bang 7 bai bao)")
    concord = discord = tied = 0
    found = {"bound": 0, "norm": 0, "degree": 0, "private": 0, "guess": 0}
    chosen_err = {"bound": [], "norm": [], "degree": [], "private": []}
    taus = {"bound": [], "norm": [], "degree": [], "private": []}
    edges_seen = 0
    for _ in range(30):
        g = g_ba(11, 2, RNG)
        for a, b, _ in g.edges:
            dist = g.distances_from_edge((a, b))
            n1 = [x for x in range(g.n) if dist[x] == 1]
            if len(n1) < 3:
                continue
            edges_seen += 1
            f = exact_f(g, (a, b), tgam, tbet)
            errs, bounds, norms, degs, privs = [], [], [], [], []
            for w in n1:
                errs.append(abs(markov_f(g, (a, b), tgam, tbet, [w]) - f))
                bounds.append(markov_bound_thm8(g, (a, b), tgam, tbet, [w],
                                                last_mixer=True))
                prm = node_params(g, (a, b), w, 2)
                norms.append(abs(math.sin(2 * tbet[0])) / 2
                             * abs(math.sin(2 * tbet[1])
                                   * math.sin(tgam[1]))
                             if prm["c"] == 1 else 1.0)
                degs.append(g.degree(w))
                privs.append(prm["ell"])
            for i in range(len(n1)):
                for j in range(i + 1, len(n1)):
                    sb = bounds[i] - bounds[j]
                    se = errs[i] - errs[j]
                    if abs(sb) < 1e-12 or abs(se) < 1e-12:
                        tied += 1
                    elif sb * se > 0:
                        concord += 1
                    else:
                        discord += 1
            safest = min(range(len(n1)), key=lambda i: errs[i])
            preds = {"bound": bounds, "norm": norms,
                     "degree": [-d for d in degs],
                     "private": [-p for p in privs]}
            for name, scores in preds.items():
                pick = min(range(len(n1)), key=lambda i: scores[i])
                found[name] += pick == safest
                chosen_err[name].append(errs[pick])
                taus[name].append(kendall_tau(scores, errs))
            found["guess"] += 1.0 / len(n1)
    print(f"cap nut: can lon hon -> sai so lon hon "
          f"{concord/(concord+discord):.0%} (hoa {tied} cap) "
          f"[bai bao 69%]")
    for name in ("bound", "norm", "degree", "private"):
        print(f"chon nut an toan nhat bang {name}: dung "
              f"{found[name]/edges_seen:.0%}, sai so TB cua nut chon "
              f"{mean(chosen_err[name]):.4f}, Kendall tau TB "
              f"{mean(taus[name]):.2f}")
    print(f"doan bua: {found['guess']/edges_seen:.0%} [{edges_seen} canh]")

    # ---------------------------------------------------------- Bang 8
    head(8, "Register p=2 theo ho do thi (kieu Bang 2 bai bao)")
    fams = [("3-regular n=300", g_regular(300, 3, RNG), None),
            ("BA n=300", g_ba(300, 2, RNG), None),
            ("BA n=1000", g_ba(1000, 2, RNG), 250),
            ("luoi 30x30", g_grid(30, 30), 250),
            ("cum clique", g_clique_community([12, 10, 14, 9, 11, 13, 8],
                                              RNG), None)]
    for name, g, sample in fams:
        edges = [(a, b) for a, b, _ in g.edges]
        if sample and len(edges) > sample:
            edges = RNG.sample(edges, sample)
        regs = [register_p2(g, e) for e in edges]
        print(f"{name}: |L1| TB={mean([r['inner_ball'] for r in regs]):.1f} "
              f"max={max(r['inner_ball'] for r in regs)} | 3+pw TB="
              f"{mean([r['both_early'] for r in regs]):.1f} "
              f"max={max(r['both_early'] for r in regs)} | mot dau muon "
              f"TB={mean([r['late_end'] for r in regs]):.1f} "
              f"max={max(r['late_end'] for r in regs)} "
              f"[{len(edges)} canh]")

    # ---------------------------------------------------------- Bang 9
    head(9, "Vung lang gieng clique: register khong tiet kiem duoc")
    for m in (2, 4, 6, 8, 10, 14):
        edges = [(0, 1, 1.0)]
        for i in range(m):
            w = 2 + i
            edges += [(0, w, 1.0), (1, w, 1.0)]
            for j in range(i):
                edges.append((2 + j, w, 1.0))
        g = Graph(2 + m, edges)
        reg = register_p2(g, (0, 1))
        print(f"m={m}: |L1|={reg['inner_ball']} pw={reg['pw']} "
              f"lich tuan tu={reg['late_end']} (=m+2={m+2})")
    print("doi chieu: hang xom khong noi nhau (cay D=8):")
    g, e = g_regular_tree_ball(8, 2)
    reg = register_p2(g, e)
    print(f"  |L1|={reg['inner_ball']} pw={reg['pw']} "
          f"lich tuan tu={reg['late_end']}")

    # --------------------------------------------------------- Bang 10
    head(10, "Cay D-regular Bang 4: D=3 chinh xac + can theo D (giai tich)")
    dist = tg.distances_from_edge(te)
    n1 = [w for w in range(tg.n) if dist[w] == 1]
    em = abs(markov_f(tg, te, tgam, tbet, n1) - tf)
    ed = abs(deletion_f(tg, te, tgam, tbet, n1) - tf)
    bm = markov_bound_thm8(tg, te, tgam, tbet, n1, last_mixer=True)
    bd = deletion_bound_thm8(tg, te, tgam, tbet, n1, last_mixer=True)
    print(f"D=3 cat ca {len(n1)} hang xom: f={tf:.4f} Markov sai so={em:.4f} "
          f"can={bm:.4f} | xoa sai so={ed:.4f} can={bd:.4f}")
    print("  (bai bao: f=0.7559 Markov 0.1082/0.28, xoa 0.0143/0.96)")
    g1s = tgam[0] * math.sqrt(3)
    g2s = tgam[1] * math.sqrt(3)
    for D in (3, 10, 100, 1000):
        gam1, gam2 = g1s / math.sqrt(D), g2s / math.sqrt(D)
        per_m = (abs(math.sin(2 * tbet[0])) / 2
                 * abs(math.sin(2 * tbet[1]) * math.sin(gam2))
                 * abs(math.cos(gam1)) ** (D - 1)
                 * math.sqrt(1 - math.cos(gam1) ** 2))
        per_norm = (abs(math.sin(2 * tbet[0])) / 2
                    * abs(math.sin(2 * tbet[1]) * math.sin(gam2)))
        per_d = abs(math.sin(2 * tbet[1]) * math.sin(gam2 / 2))
        print(f"D={D}: can Markov tong={2*(D-1)*per_m:.3f} | norm-only "
              f"tong={2*(D-1)*per_norm:.2f} | can xoa tong="
              f"{2*(D-1)*per_d:.2f}")

    # --------------------------------------------------------- Bang 11
    head(11, "Thm 14/15 p=3: nut khoang cach 1 va 2, sai so vs can")
    for r_want in (1, 2):
        ratios_m, ratios_d, errs_m, bounds_m = [], [], [], []
        for _ in range(40):
            g = g_regular(12, 3, RNG)
            a, b, _ = RNG.choice(g.edges)
            dist = g.distances_from_edge((a, b))
            cand = [w for w in range(g.n) if dist[w] == r_want]
            if not cand:
                continue
            w = RNG.choice(cand)
            gam = [0.422, 0.798, 0.937]
            bet = [-0.609, -0.460, -0.236]
            f = exact_f(g, (a, b), gam, bet)
            em = abs(markov_f(g, (a, b), gam, bet, [w]) - f)
            ed = abs(deletion_f(g, (a, b), gam, bet, [w]) - f)
            bm = markov_bound_thm14(g, (a, b), gam, bet, [w])
            bd = deletion_bound_thm15(g, (a, b), gam, bet, [w])
            errs_m.append(em)
            bounds_m.append(min(1.0, bm))
            if em > 1e-9:
                ratios_m.append(min(1.0, bm) / em)
            if ed > 1e-9:
                ratios_d.append(min(1.0, bd) / ed)
        print(f"r={r_want}: sai so Markov trung vi={median(errs_m):.4f} "
              f"can trung vi={median(bounds_m):.3f} can/sai so trung vi "
              f"Markov={median(ratios_m):.1f} xoa={median(ratios_d):.1f}")
    g3, e3 = g_regular_tree_ball(3, 3)
    print(f"vi du muc 7: epsilon_w={markov_epsilon_thm14(g3, e3, [0.422,0.798,0.937], [-0.609,-0.460,-0.236], 2):.3f} "
          f"(bai bao 0.696; sai so that 0.042+0.008)")

    # --------------------------------------------------------- Bang 12
    head(12, "Do thi co trong so: can con dung? trong so lon/nho")
    for label, wrange in (("J~U[0.3,1.7]", (0.3, 1.7)),
                          ("J~U[0.05,0.3]", (0.05, 0.3)),
                          ("J~U[1.5,3]", (1.5, 3.0))):
        viol = 0
        ratios = []
        for _ in range(40):
            g = g_random(9, 0.35, RNG, weighted=True)
            g = Graph(g.n, [(a, b, RNG.uniform(*wrange))
                            for a, b, _ in g.edges])
            if not g.edges:
                continue
            a, b, _ = RNG.choice(g.edges)
            gam, bet = random_angles(3, RNG, (-1.5, 1.5), (-1, 1))
            dist = g.distances_from_edge((a, b))
            cand = [w for w in range(g.n)
                    if dist[w] is not None and 1 <= dist[w] <= 2]
            if not cand:
                continue
            w = RNG.choice(cand)
            f = exact_f(g, (a, b), gam, bet)
            em = abs(markov_f(g, (a, b), gam, bet, [w]) - f)
            bm = markov_bound_thm14(g, (a, b), gam, bet, [w])
            viol += em > bm + 1e-9
            if em > 1e-9:
                ratios.append(min(1.0, bm) / em)
        print(f"{label}: vi pham can={viol} can/sai so trung vi="
              f"{median(ratios):.1f}")

    # --------------------------------------------------------- Bang 13
    head(13, "Loi doc ket qua do (eq. 3): q vs can q*sum kappa")
    g = g_regular(14, 3, RNG)
    a, b, _ = g.edges[0]
    dist = g.distances_from_edge((a, b))
    n1 = [w for w in range(g.n) if dist[w] == 1]
    f = exact_f(g, (a, b), tgam, tbet)
    for q in (0.001, 0.01, 0.05, 0.1, 0.3):
        fq = simulate(g, (a, b), tgam, tbet,
                      measure_after_mixer={1: n1},
                      flip_after_mixer={1: (n1, q)})
        print(f"q={q}: |f_q-f|={abs(fq-f):.4f} can="
              f"{readout_bound(g, (a, b), tgam, tbet, q):.4f} "
              f"(|N1|={len(n1)})")

    # --------------------------------------------------------- Bang 14
    head(14, "Can co chung nhan duoc cat cut huu ich khong?")
    for label, use_tree in (("goc cay", True), ("goc ngau nhien", False)):
        cert01 = cert001 = useful = total = 0
        for _ in range(10):
            g = g_ba(14, 2, RNG)
            for a, b, _ in g.edges:
                dist = g.distances_from_edge((a, b))
                n1 = [w for w in range(g.n) if dist[w] == 1]
                if not n1:
                    continue
                gam, bet = (tgam, tbet) if use_tree else random_angles(2, RNG)
                f = exact_f(g, (a, b), gam, bet)
                for w in n1:
                    bm = markov_bound_thm8(g, (a, b), gam, bet, [w],
                                           last_mixer=True)
                    em = abs(markov_f(g, (a, b), gam, bet, [w]) - f)
                    cert01 += bm < 0.1
                    cert001 += bm < 0.01
                    useful += em < 0.01
                    total += 1
        print(f"{label}: can<0.1: {cert01/total:.1%} | can<0.01: "
              f"{cert001/total:.1%} | sai so that<0.01: {useful/total:.1%} "
              f"[{total} nut]")

    # --------------------------------------------------------- Bang 15
    head(15, "Cat nhieu nut: tong can vs sai so that (huy nhau?)")
    for k in (1, 2, 3, 4, 6):
        ratios, errs, bounds = [], [], []
        for _ in range(25 if k <= 3 else 10):
            g = g_ba(14, 3, RNG)
            a, b, _ = RNG.choice(g.edges)
            dist = g.distances_from_edge((a, b))
            n1 = [w for w in range(g.n) if dist[w] == 1]
            if len(n1) < k:
                continue
            trunc = RNG.sample(n1, k)
            f = exact_f(g, (a, b), tgam, tbet)
            em = abs(markov_f(g, (a, b), tgam, tbet, trunc) - f)
            bm = markov_bound_thm8(g, (a, b), tgam, tbet, trunc,
                                   last_mixer=True)
            errs.append(em)
            bounds.append(bm)
            if em > 1e-9:
                ratios.append(bm / em)
        print(f"k={k}: sai so TB={mean(errs):.4f} tong can TB="
              f"{mean(bounds):.3f} ti le trung vi={median(ratios):.1f}")

    print(f"\nTong thoi gian: {time.time()-t0:.1f} giay")


if __name__ == "__main__":
    main()
