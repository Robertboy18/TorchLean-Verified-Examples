#!/usr/bin/env python3
"""Exact integer check of the shifted crossing construction.

Source: OpenAI, "Euclidean geometry in the asymptotic spectrum of tensors"
(Nov 24 2026), Theorem 4.1 and its proof ("The pairing", "The factorizations",
"To turn C into an identity").  Everything here is recomputed from the
definitions in that proof; nothing is imported from the drafts.

Fock space: finite subsets I of {0,1,2,...}, energy h(I) = sum (i + 1/2).
We store doubled energies e2(I) = sum (2i+1) so all energies are integers.

psi(z)   = sum_{r>=0} c_r z^r + a_r z^{-r-1}
psi_j(z) = d^{(j)} psi(z)      (divided derivative, C(b,j) z^{b-j})
Y_I(z)   = :psi_{i_1}(z) ... psi_{i_m}(z):, i_1 < ... < i_m

For |I| = |J| = m, h = h(I), h' = h(J), L = h + h' - 1, the proof takes the
coefficient [z^{-s-1} w^s] of
  (z-w)^L (Y_I(z) Y_J(w) - (-1)^{m^2} Y_J(w) Y_I(z)) = C_IJ sum_s z^{-s-1} w^s Id
and reads it as a sum of two integer matrix products, factored on the cuts
(I, alpha) | (J, beta) and (I, beta) | (J, alpha).

Usage:
  crossing.py check H2 E2 s     (doubled energy cutoffs 2H, 2E; integer shift s)
  crossing.py count Hmax        (factorization sizes vs wire sizes, s = 0, E = H)
"""
import sys
import itertools
from math import comb
from fractions import Fraction


def e2(S):
    return sum(2 * i + 1 for i in S)


def states_upto(e2max):
    """All finite subsets of Z>=0 with doubled energy <= e2max, sorted by energy."""
    out = []

    def rec(start, cur, e):
        out.append(tuple(cur))
        i = start
        while e + 2 * i + 1 <= e2max:
            cur.append(i)
            rec(i + 1, cur, e + 2 * i + 1)
            cur.pop()
            i += 1

    if e2max >= 0:
        rec(0, [], 0)
    out.sort(key=lambda S: (e2(S), len(S), S))
    return out


def gbinom(b, j):
    """Generalized binomial C(b, j) for any integer b and j >= 0."""
    if j < 0:
        return 0
    num = 1
    for t in range(j):
        num *= (b - t)
    den = 1
    for t in range(1, j + 1):
        den *= t
    assert num % den == 0
    return num // den


def apply_mode(kind, r, S):
    """Exterior algebra over Z. c_r wedges e_r on the left, a_r is signed deletion."""
    if kind == 'c':
        if r in S:
            return None
        pos = sum(1 for i in S if i < r)
        return (-1 if pos & 1 else 1, tuple(sorted(S + (r,))))
    if r not in S:
        return None
    pos = S.index(r)
    return (-1 if pos & 1 else 1, S[:pos] + S[pos + 1:])


def mode_coeff(kind, r, j):
    """Coefficient of the mode in psi_j(z): c_r z^{r-j} with C(r,j); a_r z^{-r-1-j} with C(-r-1,j)."""
    if kind == 'c':
        return comb(r, j) if r >= j else 0
    return gbinom(-r - 1, j)


def Y_elem(I, alpha, beta):
    """<alpha| Y_I |beta>; only the coefficient [z^b], b = E(alpha) - E(beta) - h(I), can be nonzero."""
    m = len(I)
    common = sorted(set(alpha) & set(beta))
    twoK = len(alpha) + len(beta) - m
    if twoK < 0 or twoK % 2:
        return 0
    kK = twoK // 2
    if kK > len(common):
        return 0
    total = 0
    for K in itertools.combinations(common, kK):
        Ks = set(K)
        A = [r for r in beta if r not in Ks]    # deleted from beta
        C = [r for r in alpha if r not in Ks]   # created in alpha
        modes = [('a', r) for r in A] + [('c', r) for r in C]
        if len(modes) != m:
            continue
        for perm in itertools.permutations(range(m)):
            coef = 1
            seq = []
            for t in range(m):
                kind, r = modes[perm[t]]
                cf = mode_coeff(kind, r, I[t])
                if cf == 0:
                    coef = 0
                    break
                coef *= cf
                seq.append((kind, r))
            if coef == 0:
                continue
            # normal order: creations to the left of deletions, permutation sign only
            inv = 0
            for t in range(m):
                if seq[t][0] == 'a':
                    inv += sum(1 for t2 in range(t + 1, m) if seq[t2][0] == 'c')
            ordered = [x for x in seq if x[0] == 'c'] + [x for x in seq if x[0] == 'a']
            sign = -1 if inv & 1 else 1
            S = beta
            ok = True
            for kind, r in reversed(ordered):
                res = apply_mode(kind, r, S)
                if res is None:
                    ok = False
                    break
                sg, S = res
                sign *= sg
            if ok and S == alpha:
                total += sign * coef
    return total


def int_det(M):
    """Exact determinant by fraction elimination."""
    n = len(M)
    A = [[Fraction(x) for x in row] for row in M]
    det = Fraction(1)
    for c in range(n):
        p = next((r for r in range(c, n) if A[r][c] != 0), None)
        if p is None:
            return 0
        if p != c:
            A[c], A[p] = A[p], A[c]
            det = -det
        det *= A[c][c]
        for r in range(c + 1, n):
            f = A[r][c] / A[c][c]
            if f:
                for cc in range(c, n):
                    A[r][cc] -= f * A[c][cc]
    assert det.denominator == 1
    return int(det)


def int_inverse(M):
    """Exact inverse; asserts that it is integral."""
    n = len(M)
    A = [[Fraction(x) for x in row] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(M)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        piv = A[c][c]
        A[c] = [x / piv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    inv = [[A[i][n + j] for j in range(n)] for i in range(n)]
    for row in inv:
        for x in row:
            assert x.denominator == 1, "inverse not integral"
    return [[int(x) for x in row] for row in inv]


def C_formula(I, J):
    m = len(I)
    if len(J) != m:
        return 0
    M = [[comb(i + j, i) for j in J] for i in I]
    sign = (-1) ** (comb(m, 2) + sum(I))
    return sign * int_det(M)


def build(H2, E2, s, verbose=True, check_blocks=True):
    """Build the crossing for doubled cutoffs H2 = 2H, E2 = 2E and shift s.

    Returns a dict with
      X: list of nonempty states of energy <= H (the X wire, d_X = D(H) - 1)
      Y: list of states of energy <= E (the Y wire, d_Y = D(E))
      plus: (P, Q) with T_+[(I,a),(J,b)] = sum_l P[(I,a)][l] Q[l][(J,b)]   (cut X+Y+ | X-Y-)
      minus: (P, Q) with T_-[(I,b),(J,a)] = sum_l P[(I,b)][l] Q[l][(J,a)]  (cut X+Y- | X-Y+)
    after the integral change of basis C^{-1} at the I index, so that T_+ + T_- = Id_X (x) Id_Y.
    """
    X = [S for S in states_upto(H2) if len(S) > 0]
    Y = states_upto(E2)
    big = states_upto(E2 + H2 + 2 * abs(s) + 2)
    by_e2 = {}
    for S in big:
        by_e2.setdefault(e2(S), []).append(S)
    # Y_I matrices on the big space, sparse dict: (alpha, gamma) -> value
    Ymat = {}
    for I in X:
        d = {}
        for al in big:
            for ga in big:
                v = Y_elem(I, al, ga)
                if v:
                    d[(al, ga)] = v
        Ymat[I] = d
    # factor columns: (m, h2, h2p, a, gamma)
    Pp, Qp, Pm, Qm = {}, {}, {}, {}   # sparse: Pp[(I,alpha)][col] etc.
    colsp, colsm = {}, {}
    blocks = sorted({(len(I), e2(I)) for I in X})
    nblock = 0
    for (m, h2) in blocks:
        for (mp, h2p) in blocks:
            if mp != m:
                continue
            nblock += 1
            L = (h2 + h2p) // 2 - 1
            assert (h2 + h2p) % 2 == 0 and L >= 0
            Is = [I for I in X if len(I) == m and e2(I) == h2]
            Js = [J for J in X if len(J) == m and e2(J) == h2p]
            sgn_rev = -((-1) ** (m * m))
            for a in range(L + 1):
                cf = comb(L, a) * (-1) ** a
                # first product: <alpha| Y_I[b1] |gamma><gamma| Y_J[b2] |beta>,
                # e2(gamma) = e2(beta) + 2(s-a) + h2p, e2(alpha) = e2(beta)
                for be in Y:
                    g2 = e2(be) + 2 * (s - a) + h2p
                    for ga in by_e2.get(g2, []):
                        col = (m, h2, h2p, a, ga)
                        for J in Js:
                            v = Ymat[J].get((ga, be), 0)
                            if v:
                                Qp.setdefault(col, {})[(J, be)] = v
                for al in Y:
                    g2 = e2(al) + 2 * (s - a) + h2p   # same gamma level, since e2(alpha) = e2(beta)
                    for ga in by_e2.get(g2, []):
                        col = (m, h2, h2p, a, ga)
                        for I in Is:
                            v = Ymat[I].get((al, ga), 0)
                            if v:
                                Pp.setdefault((I, al), {})[col] = cf * v
                # reversed product: <alpha| Y_J[b2] |gamma'><gamma'| Y_I[b1] |beta>,
                # e2(gamma') = e2(beta) + 2 b1 + h2, b1 = -s-1-L+a
                b1 = -s - 1 - L + a
                for be in Y:
                    g2 = e2(be) + 2 * b1 + h2
                    for ga in by_e2.get(g2, []):
                        col = (m, h2, h2p, a, ga)
                        for I in Is:
                            v = Ymat[I].get((ga, be), 0)
                            if v:
                                Pm.setdefault((I, be), {})[col] = sgn_rev * cf * v
                for al in Y:
                    g2 = e2(al) + 2 * b1 + h2
                    for ga in by_e2.get(g2, []):
                        col = (m, h2, h2p, a, ga)
                        for J in Js:
                            v = Ymat[J].get((al, ga), 0)
                            if v:
                                Qm.setdefault(col, {})[(J, al)] = v
    # assemble T_+ + T_- on (I, J, alpha, beta) and compare with C (x) Id
    def product(P, Q):
        out = {}
        for row, d in P.items():
            for col, v in d.items():
                q = Q.get(col)
                if not q:
                    continue
                for key, w in q.items():
                    out[(row, key)] = out.get((row, key), 0) + v * w
        return out

    Tp = product(Pp, Qp)   # ((I,alpha),(J,beta))
    Tm = product(Pm, Qm)   # ((I,beta),(J,alpha))
    total = {}
    for ((I, al), (J, be)), v in Tp.items():
        total[(I, J, al, be)] = total.get((I, J, al, be), 0) + v
    for ((I, be), (J, al)), v in Tm.items():
        total[(I, J, al, be)] = total.get((I, J, al, be), 0) + v
    Cm = {(I, J): C_formula(I, J) for I in X for J in X}
    bad = 0
    for I in X:
        for J in X:
            for al in Y:
                for be in Y:
                    want = Cm[(I, J)] if al == be else 0
                    if total.get((I, J, al, be), 0) != want:
                        bad += 1
    # C^{-1} at the I index
    Clist = [[Cm[(I, J)] for J in X] for I in X]
    detC = int_det(Clist)
    Cinv = int_inverse(Clist)
    idx = {I: t for t, I in enumerate(X)}

    def transform(P):
        out = {}
        for (I, st), d in P.items():
            pass
        # out[(I', st)][col] = sum_I Cinv[I', I] P[(I, st)][col]
        for (I, st), d in P.items():
            ci = idx[I]
            for Ip in X:
                f = Cinv[idx[Ip]][ci]
                if f == 0:
                    continue
                row = out.setdefault((Ip, st), {})
                for col, v in d.items():
                    row[col] = row.get(col, 0) + f * v
        return {r: {c: v for c, v in d.items() if v} for r, d in out.items()}

    Pp2 = transform(Pp)
    Pm2 = transform(Pm)
    Tp2 = product(Pp2, Qp)
    Tm2 = product(Pm2, Qm)
    total2 = {}
    for ((I, al), (J, be)), v in Tp2.items():
        total2[(I, J, al, be)] = total2.get((I, J, al, be), 0) + v
    for ((I, be), (J, al)), v in Tm2.items():
        total2[(I, J, al, be)] = total2.get((I, J, al, be), 0) + v
    bad2 = 0
    for I in X:
        for J in X:
            for al in Y:
                for be in Y:
                    want = 1 if (I == J and al == be) else 0
                    if total2.get((I, J, al, be), 0) != want:
                        bad2 += 1
    colsp = sorted({c for d in Pp2.values() for c in d} & set(Qp.keys()))
    colsm = sorted({c for d in Pm2.values() for c in d} & set(Qm.keys()))
    res = dict(X=X, Y=Y, plus=(Pp2, Qp, colsp), minus=(Pm2, Qm, colsm),
               dX=len(X), dY=len(Y), r_plus=len(colsp), r_minus=len(colsm),
               bad_before=bad, bad_after=bad2, detC=detC, nblock=nblock,
               H2=H2, E2=E2, s=s, D_EHs=len(states_upto(E2 + H2 + 2 * s)) if E2 + H2 + 2 * s >= 0 else 0,
               D_EHms=len(states_upto(E2 + H2 - 2 * s)) if E2 + H2 - 2 * s >= 0 else 0)
    if verbose:
        print(f"H={H2/2} E={E2/2} s={s}: d_X=D(H)-1={len(X)} d_Y=D(E)={len(Y)} blocks={nblock} "
              f"detC={detC} mismatches(T+ + T- vs C(x)Id)={bad} mismatches(after C^-1 vs Id(x)Id)={bad2} "
              f"r+={len(colsp)} r-={len(colsm)} dXdY={len(X)*len(Y)} "
              f"D(E+H+s)={res['D_EHs']} D(E+H-s)={res['D_EHms']}")
    return res


def rank_Q(rows):
    """Exact rank over Q of a dense integer matrix (list of lists)."""
    A = [[Fraction(x) for x in r] for r in rows]
    if not A:
        return 0
    n, m = len(A), len(A[0])
    rk = 0
    for c in range(m):
        p = next((r for r in range(rk, n) if A[r][c] != 0), None)
        if p is None:
            continue
        A[rk], A[p] = A[p], A[rk]
        for r in range(n):
            if r != rk and A[r][c] != 0:
                f = A[r][c] / A[rk][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[rk])]
        rk += 1
        if rk == n:
            break
    return rk


def cut_ranks(res):
    """Exact ranks of T_+ and T_- across their own cuts."""
    X, Y = res['X'], res['Y']
    out = []
    for key in ('plus', 'minus'):
        P, Q, cols = res[key]
        rows_idx = [(I, st) for I in X for st in Y]
        cols_idx = [(J, st) for J in X for st in Y]
        M = []
        for r in rows_idx:
            d = P.get(r, {})
            row = []
            for c in cols_idx:
                v = 0
                for col, pv in d.items():
                    q = Q.get(col)
                    if q:
                        v += pv * q.get(c, 0)
                row.append(v)
            M.append(row)
        out.append(rank_Q(M))
    return out


# ---------------------------------------------------------------- counting
def count_tables(e2max):
    """N[m][e] = number of m-element subsets with doubled energy e; Dcum[e] = # states with e2 <= e."""
    N = [[0] * (e2max + 1) for _ in range(e2max + 2)]
    N[0][0] = 1
    i = 0
    while 2 * i + 1 <= e2max:
        w = 2 * i + 1
        for m in range(e2max, -1, -1):
            for e in range(e2max, w - 1, -1):
                if N[m][e - w]:
                    N[m + 1][e] += N[m][e - w]
        i += 1
    tot = [sum(N[m][e] for m in range(e2max + 2)) for e in range(e2max + 1)]
    cum, run = [], 0
    for e in range(e2max + 1):
        run += tot[e]
        cum.append(run)
    return N, cum


def construction_sizes(H2, E2, s, N, cum):
    """Upper bounds on r_+ and r_- read off from the factorization (number of inner columns)."""
    def D(e):
        return cum[min(e, len(cum) - 1)] if e >= 0 else 0
    rp = rm = 0
    for m in range(1, len(N)):
        hs = [h for h in range(1, H2 + 1) if N[m][h]]
        for h2 in hs:
            for h2p in hs:
                L = (h2 + h2p) // 2 - 1
                for a in range(L + 1):
                    # gamma levels for the first product: e2(beta) + 2(s-a) + h2p, e2(beta) in [0, E2]
                    lo, hi = 2 * (s - a) + h2p, E2 + 2 * (s - a) + h2p
                    rp += D(hi) - D(lo - 1)
                    b1 = -s - 1 - L + a
                    lo, hi = 2 * b1 + h2, E2 + 2 * b1 + h2
                    rm += D(hi) - D(lo - 1)
    return rp, rm


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == 'check':
        H2, E2, s = map(int, sys.argv[2:5])
        res = build(H2, E2, s)
        if len(sys.argv) > 5 and sys.argv[5] == 'ranks':
            rp, rm = cut_ranks(res)
            print(f"  exact rank of T+ on X+Y+|X-Y-: {rp}, of T- on X+Y-|X-Y+: {rm}")
        ok = res['bad_before'] == 0 and res['bad_after'] == 0 and abs(res['detC']) == 1
        print("  OK" if ok else "  FAILED")
    elif len(sys.argv) >= 2 and sys.argv[1] == 'count':
        import math
        Hmax2 = int(sys.argv[2])
        N, cum = count_tables(2 * Hmax2 + 2)
        print("H  log2 d_X  log2 d_Y  log2 r+  log2 r-  sqrt(lX^2+lY^2)  log2(dX*dY)  ratio=log2 r+/sqrt")
        for H2 in list(range(4, Hmax2 + 1, max(2, Hmax2 // 20))):
            E2 = H2
            dX = cum[H2] - 1
            dY = cum[E2]
            rp, rm = construction_sizes(H2, E2, 0, N, cum)
            lX, lY = math.log2(dX), math.log2(dY)
            print(f"{H2/2:7.1f} {lX:8.2f} {lY:8.2f} {math.log2(rp):8.2f} {math.log2(rm):8.2f} "
                  f"{math.hypot(lX, lY):10.2f} {lX+lY:10.2f} {math.log2(rp)/math.hypot(lX, lY):8.4f}")
    else:
        print(__doc__)


if __name__ == '__main__':
    main()
