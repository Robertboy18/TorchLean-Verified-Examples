"""Exhaustive check that R_3(1,2) = 3: three one-bit fields need three split terms modulo 4.

Model: k fields of n = 1 bit, x, y in {0,1}^k, score F(x,y) = (-1)^{sum_i x_i y_i}.
A split s in {+-1}^k with s_1 = +1; z_s takes x_i where s_i = +1 and y_i otherwise,
z_{-s} takes the other field. A term is f(z_s) g(z_{-s}) with integer tables f, g.
R_k(1,2) = least number of terms whose sum is congruent to F modulo 4.

Lower bound method (two terms). Reduce the tables mod 4 and write f = p + 2a, g = q + 2b with
p, a, q, b in {0,1}. Then f g = p q + 2(a q + p b) (mod 4). For a target G = g0 + 2 g1 (mod 4),
two terms T1 (split s) and T2 (split s') satisfy T1 + T2 = G (mod 4) iff
  (i)  p1 q1 XOR p2 q2 = g0                      (as 0/1 tables on the 2^{2k} pairs), and
  (ii) a1 q1 + p1 b1 + a2 q2 + p2 b2 = g1 + [p1 q1 AND p2 q2]   (mod 2, at every pair),
since p1 q1 + p2 q2 = (p1 q1 XOR p2 q2) + 2 (p1 q1 AND p2 q2) as integers.
For fixed (p1, q1, p2, q2), (ii) is linear over GF(2) in (a1, b1, a2, b2).
We enumerate all (p2, q2); (i) forces p1 q1 = g0 XOR p2 q2, which must be a rectangle in split s
coordinates (this fixes p1, q1 when nonempty; when empty we enumerate p1 = 0 or q1 = 0).
"""
import itertools
import random
import sys


def splits(k):
    return [(1,) + t for t in itertools.product((1, -1), repeat=k - 1)]


def coords(k, s, x, y):
    zs = zr = 0
    for i in range(k):
        xi, yi = (x >> i) & 1, (y >> i) & 1
        if s[i] == 1:
            zs |= xi << i
            zr |= yi << i
        else:
            zs |= yi << i
            zr |= xi << i
    return zs, zr


def walsh_mod4(k):
    N = 1 << k
    G = {}
    for x in range(N):
        for y in range(N):
            t = bin(x & y).count("1")
            G[(x, y)] = (-1) ** t % 4
    return G


def solve_gf2(rows, nvars):
    """rows: list of ints, bit nvars is the right-hand side. Returns True if consistent."""
    pivots = {}
    for r in rows:
        for c in range(nvars):
            if not (r >> c) & 1:
                continue
            if c in pivots:
                r ^= pivots[c]
            else:
                pivots[c] = r
                break
        else:
            if (r >> nvars) & 1:
                return False
    return True


_CACHE = {}


def precompute(k):
    """Split coordinates of every pair, and the 0/1 product table of every (p, q) in every split."""
    if k in _CACHE:
        return _CACHE[k]
    N = 1 << k
    pts = [(x, y) for x in range(N) for y in range(N)]
    S = splits(k)
    co = {s: [coords(k, s, x, y) for (x, y) in pts] for s in S}
    tables = {s: {} for s in S}
    rect = {s: {} for s in S}
    for s in S:
        rowbits = {}
        for zs in range(N):
            for zr in range(N):
                rowbits[(zs, zr)] = 0
        for j, (zs, zr) in enumerate(co[s]):
            rowbits[(zs, zr)] |= 1 << j
        for p in range(1 << N):
            for q in range(1 << N):
                m = 0
                for zs in range(N):
                    if (p >> zs) & 1:
                        for zr in range(N):
                            if (q >> zr) & 1:
                                m |= rowbits[(zs, zr)]
                tables[s][(p, q)] = m
                if p and q:
                    rect[s][m] = (p, q)
    _CACHE[k] = (co, tables, rect)
    return _CACHE[k]


def two_term_search(k, G, split_pairs=None, stop_at_first=False):
    """Count consistent systems over all (s, s', p1, q1, p2, q2); returns (#systems, #solvable)."""
    N = 1 << k
    pts = [(x, y) for x in range(N) for y in range(N)]
    idx = {pt: j for j, pt in enumerate(pts)}
    g0 = 0
    g1 = 0
    for pt, v in G.items():
        if v & 1:
            g0 |= 1 << idx[pt]
        if (v >> 1) & 1:
            g1 |= 1 << idx[pt]
    S = splits(k)
    co, tables, rect = precompute(k)
    nv = 4 * N
    systems = solvable = 0
    pairs = split_pairs if split_pairs is not None else [(s, t) for s in S for t in S]
    for (s, t) in pairs:
        for (p2, q2), R2 in tables[t].items():
            P1 = g0 ^ R2
            if P1 == 0:
                cands = [(0, q) for q in range(1 << N)] + [(p, 0) for p in range(1, 1 << N)]
            elif P1 in rect[s]:
                cands = [rect[s][P1]]
            else:
                continue
            for (p1, q1) in cands:
                R1 = tables[s][(p1, q1)]
                carry = R1 & R2
                rows = []
                for j in range(len(pts)):
                    zs, zr = co[s][j]
                    ws, wr = co[t][j]
                    r = 0
                    if (q1 >> zr) & 1:
                        r ^= 1 << (0 * N + zs)       # a1[zs]
                    if (p1 >> zs) & 1:
                        r ^= 1 << (1 * N + zr)       # b1[zr]
                    if (q2 >> wr) & 1:
                        r ^= 1 << (2 * N + ws)       # a2[ws]
                    if (p2 >> ws) & 1:
                        r ^= 1 << (3 * N + wr)       # b2[wr]
                    rhs = ((g1 >> j) & 1) ^ ((carry >> j) & 1)
                    r |= rhs << nv
                    rows.append(r)
                systems += 1
                if solve_gf2(rows, nv):
                    solvable += 1
                    if stop_at_first:
                        return systems, solvable
    return systems, solvable


def check_formula_k3():
    """F = (-1)^{x1 y2 + x2 y1} - 2 (x1 - x2)(y1 - y2) - 2 x3 y3 (mod 4): three split terms."""
    ok = True
    for x in range(8):
        for y in range(8):
            x1, x2, x3 = x & 1, (x >> 1) & 1, (x >> 2) & 1
            y1, y2, y3 = y & 1, (y >> 1) & 1, (y >> 2) & 1
            F = (-1) ** (x1 * y1 + x2 * y2 + x3 * y3)
            Z = (-1) ** (x1 * y2) * (-1) ** (x2 * y1) - 2 * (x1 - x2) * (y1 - y2) - 2 * x3 * y3
            ok &= (Z - F) % 4 == 0
    return ok


def check_exact_four_k3():
    """F = [(-1)^{x1 y2}(-1)^{x2 y1} - 2(x1-x2)(y1-y2)] (1 - 2 x3 y3) exactly over Z."""
    ok = True
    for x in range(8):
        for y in range(8):
            x1, x2, x3 = x & 1, (x >> 1) & 1, (x >> 2) & 1
            y1, y2, y3 = y & 1, (y >> 1) & 1, (y >> 2) & 1
            F = (-1) ** (x1 * y1 + x2 * y2 + x3 * y3)
            Z = ((-1) ** (x1 * y2 + x2 * y1) - 2 * (x1 - x2) * (y1 - y2)) * (1 - 2 * x3 * y3)
            ok &= Z == F
    return ok


def planted(k, rng):
    N = 1 << k
    S = splits(k)
    s, t = rng.choice(S), rng.choice(S)
    f1 = [rng.randrange(4) for _ in range(N)]
    g1 = [rng.randrange(4) for _ in range(N)]
    f2 = [rng.randrange(4) for _ in range(N)]
    g2 = [rng.randrange(4) for _ in range(N)]
    G = {}
    for x in range(N):
        for y in range(N):
            zs, zr = coords(k, s, x, y)
            ws, wr = coords(k, t, x, y)
            G[(x, y)] = (f1[zs] * g1[zr] + f2[ws] * g2[wr]) % 4
    return G, s, t


if __name__ == "__main__":
    nplant = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rng = random.Random(20261216)
    print("k=3 three-term formula mod 4 on all 64 pairs:", check_formula_k3())
    print("k=3 four split terms exact over Z on all 64 pairs:", check_exact_four_k3())
    sysn, sol = two_term_search(2, walsh_mod4(2))
    print(f"control k=2 Walsh mod 4: {sysn} systems, {sol} solvable (expect > 0)")
    hits = 0
    for _ in range(nplant):
        G, s, t = planted(3, rng)
        _, sol = two_term_search(3, G, split_pairs=[(s, t)], stop_at_first=True)
        hits += sol > 0
    print(f"planted k=3 two-term targets recovered: {hits}/{nplant}")
    sysn, sol = two_term_search(3, walsh_mod4(3))
    print(f"k=3 Walsh mod 4: {sysn} systems over all 16 ordered split pairs, {sol} solvable")
    print("conclusion: R_3(1,2) =", 3 if sol == 0 else "<= 2 (!)")
