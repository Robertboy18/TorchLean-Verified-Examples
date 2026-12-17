#!/usr/bin/env python3
"""End-to-end exact test of the modular Walsh upper-bound construction.

Target: F(x,y) = (-1)^{sum_i x_i . y_i}, k fields of n bits.  We build
  Z = (Lf^{-1})^{(x) k} Z' (Rf^{-1})^{(x) k},   Z' = sum_{|h| <= q-1} 2^{|h|} Y_h,
where every Hamming layer Y_h = (x)_i I_{C(n,h_i)} is written as a sum of split
terms by one of several integer methods, the split factor matrices are moved
through the change of basis field by field, and then we check, with Python
integers only:
  * Z is an integer matrix and Z = F (mod 2^q) entrywise,
  * the split-s part of Z has exactly the factorization width we built
    (inner dimension) and we also report its exact rank over Q.

Methods for a layer (x)_i I_{d_i}, composed wire by wire as in the drafts
(and Sra, Lemma 4.2 with one wire added at a time):
  ordinary : one split, width prod d_i (gives the single-split count)
  swap     : two wires D x D as SWAP + (I - SWAP): width 1 + D(D-1)/2
  crossing : the integral shifted crossing (Euclidean paper, Thm 4.1, s = 0)
  best     : per step, the smallest of the three
Usage: pipeline.py k n q method [exact]
"""
import os
import sys
import itertools
from math import comb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crossing as cr  # noqa: E402  (our own file in this directory)

OBJ = object


def ident(d):
    M = np.zeros((d, d), dtype=OBJ)
    for i in range(d):
        M[i, i] = 1
    return M


def zeros(*shape):
    return np.zeros(shape, dtype=OBJ) if shape else np.zeros((0,), dtype=OBJ)


# --------------------------------------------------------------- integer rank factorization
def int_rank_factor(M):
    """M (rows x cols, integer) = B @ C with B (rows x r), C (r x cols) integral, r = rank M."""
    A = [list(map(int, row)) for row in M]
    n = len(A)
    m = len(A[0]) if n else 0
    U = [[int(i == j) for j in range(n)] for i in range(n)]  # invariant: M = U A
    r = 0
    for c in range(m):
        if r == n:
            break
        while True:
            nz = [i for i in range(r, n) if A[i][c] != 0]
            if not nz:
                break
            p = min(nz, key=lambda i: abs(A[i][c]))
            if p != r:
                A[r], A[p] = A[p], A[r]
                for t in range(n):
                    U[t][r], U[t][p] = U[t][p], U[t][r]
            clean = True
            for i in range(r + 1, n):
                if A[i][c] != 0:
                    qq = A[i][c] // A[r][c]
                    if qq:
                        A[i] = [x - qq * y for x, y in zip(A[i], A[r])]
                        for t in range(n):
                            U[t][r] += qq * U[t][i]
                    if A[i][c] != 0:
                        clean = False
            if clean:
                break
        if any(A[i][c] != 0 for i in range(r, n)):
            r += 1
    B = np.array([[U[t][j] for j in range(r)] for t in range(n)], dtype=OBJ).reshape(n, r)
    C = np.array([A[j] for j in range(r)], dtype=OBJ).reshape(r, m)
    return B, C


def matmul(A, B):
    if A.shape[1] == 0:
        return zeros(A.shape[0], B.shape[1])
    return A.dot(B)


# --------------------------------------------------------------- two-wire decompositions
# Format: (Pp, Qp, Pm, Qm) for I_dX (x) I_dY with wires X=(X+,X-), Y=(Y+,Y-):
#   T_+[X+,Y+ | X-,Y-] = Pp.reshape(dX*dY, l+) @ Qp.reshape(l+, dX*dY)   (aligned)
#   T_-[X+,Y- | X-,Y+] = Pm.reshape(dX*dY, l-) @ Qm.reshape(l-, dX*dY)   (reversed)
# with Pp[X+,Y+,l], Qp[l,X-,Y-], Pm[X+,Y-,l], Qm[l,X-,Y+].

def two_ordinary(dX, dY):
    Pp = ident(dX * dY).reshape(dX, dY, dX * dY)
    Qp = ident(dX * dY).reshape(dX * dY, dX, dY)
    return Pp, Qp, zeros(dX, dY, 0), zeros(0, dX, dY)


def two_swap(dX, dY):
    D = max(dX, dY)
    # SWAP on reversed cut: rank one, u[X+,Y-] = delta(X+,Y-), v[X-,Y+] = delta(X-,Y+)
    u = zeros(D, D, 1)
    v = zeros(1, D, D)
    for i in range(D):
        u[i, i, 0] = 1
        v[0, i, i] = 1
    # I - SWAP on aligned cut: sum_{i<j} (e_ij - e_ji)(e_ij - e_ji)^T
    pairs = [(i, j) for i in range(D) for j in range(i + 1, D)]
    P = zeros(D, D, len(pairs))
    Q = zeros(len(pairs), D, D)
    for t, (i, j) in enumerate(pairs):
        P[i, j, t] = 1
        P[j, i, t] = -1
        Q[t, i, j] = 1
        Q[t, j, i] = -1
    return restrict_compress(P, Q, u, v, dX, dY)


_cross_cache = {}


def two_crossing(dX, dY):
    # smallest doubled cutoffs with D(H) - 1 >= dX and D(E) >= dY
    H2 = 1
    while len(cr.states_upto(H2)) - 1 < dX:
        H2 += 1
    E2 = 0
    while len(cr.states_upto(E2)) < dY:
        E2 += 1
    key = (H2, E2)
    if key not in _cross_cache:
        res = cr.build(H2, E2, 0, verbose=False)
        assert res['bad_before'] == 0 and res['bad_after'] == 0
        _cross_cache[key] = res
    res = _cross_cache[key]
    X, Y = res['X'], res['Y']
    DX, DY = len(X), len(Y)
    out = []
    for name in ('plus', 'minus'):
        P, Q, cols = res[name]
        ci = {c: t for t, c in enumerate(cols)}
        Pd = zeros(DX, DY, len(cols))
        Qd = zeros(len(cols), DX, DY)
        xi = {S: t for t, S in enumerate(X)}
        yi = {S: t for t, S in enumerate(Y)}
        for (I, st), d in P.items():
            for c, v in d.items():
                if c in ci:
                    Pd[xi[I], yi[st], ci[c]] += v
        for c, d in Q.items():
            if c in ci:
                for (J, st), v in d.items():
                    Qd[ci[c], xi[J], yi[st]] += v
        out += [Pd, Qd]
    return restrict_compress(out[0], out[1], out[2], out[3], dX, dY)


def restrict_compress(Pp, Qp, Pm, Qm, dX, dY):
    """Restrict both wires to the first dX, dY labels on both ends and compress each term."""
    res = []
    for P, Q in ((Pp, Qp), (Pm, Qm)):
        P = P[:dX, :dY, :]
        Q = Q[:, :dX, :dY]
        l = P.shape[2]
        if l == 0:
            res += [zeros(dX, dY, 0), zeros(0, dX, dY)]
            continue
        M = matmul(P.reshape(dX * dY, l), Q.reshape(l, dX * dY))
        B, C = int_rank_factor(M)
        r = B.shape[1]
        res += [B.reshape(dX, dY, r), C.reshape(r, dX, dY)]
    return tuple(res)


def two_wire(dX, dY, method):
    if method == 'ordinary' or dX == 1 or dY == 1:
        return two_ordinary(dX, dY)
    if method == 'swap':
        return two_swap(dX, dY)
    if method == 'crossing':
        return two_crossing(dX, dY)
    if method == 'best':
        cands = [two_ordinary(dX, dY), two_swap(dX, dY), two_crossing(dX, dY)]
        return min(cands, key=lambda t: t[0].shape[2] + t[2].shape[2])
    raise ValueError(method)


# --------------------------------------------------------------- k-wire composition
def compose(dims, method):
    """PT decomposition of (x)_i I_{d_i}: dict s -> (A_s, B_s), A_s rows = z_s (mixed radix), B_s cols = z_{-s}."""
    d1 = dims[0]
    dec = {(1,): (ident(d1), ident(d1))}
    for d in dims[1:]:
        new = {}
        for s, (A, B) in dec.items():
            r = A.shape[1]
            Zr = A.shape[0]
            if r == 0:
                continue
            Pp, Qp, Pm, Qm = two_wire(r, d, method)
            for sign, P, Q in ((1, Pp, Qp), (-1, Pm, Qm)):
                l = P.shape[2]
                if l == 0:
                    continue
                An = matmul(A, P.reshape(r, d * l)).reshape(Zr * d, l)
                # B_new[l, (z, y)] = sum_w Q[l, w, y] B[w, z]
                Bn = np.zeros((l, Zr, d), dtype=OBJ)
                Qm2 = Q.reshape(l, r, d)
                for yy in range(d):
                    Bn[:, :, yy] = matmul(Qm2[:, :, yy], B)
                new[s + (sign,)] = (An, Bn.reshape(l, Zr * d))
        dec = new
    return dec


def check_decomposition(dims, dec):
    k = len(dims)
    N = int(np.prod(dims))
    total = np.zeros([*dims, *dims], dtype=OBJ)
    for s, (A, B) in dec.items():
        M = matmul(A, B).reshape([*dims, *dims])
        # axes of M: z_s fields 0..k-1, then z_{-s} fields 0..k-1
        # field i of z_s is x_i if s_i=+ else y_i
        perm = [0] * (2 * k)
        for i in range(k):
            if s[i] == 1:
                perm[i], perm[k + i] = i, k + i      # x_i <- z_s[i], y_i <- z_-s[i]
            else:
                perm[i], perm[k + i] = k + i, i      # x_i <- z_-s[i], y_i <- z_s[i]
        total += np.transpose(M, perm)
    want = ident(N).reshape([*dims, *dims])
    return bool(np.all(total == want))


# --------------------------------------------------------------- Walsh pipeline
def kron_list(mats):
    out = np.array([[1]], dtype=OBJ)
    for M in mats:
        out = np.kron(out, M)
    return out


def apply_fields(A, ops, side):
    """Apply per-field operators to the field axes of a factor matrix.
    side='rows': A has shape (prod dims, r), rows = fields;  side='cols': shape (r, prod dims)."""
    k = len(ops)
    if side == 'rows':
        r = A.shape[1]
        dims = [op.shape[1] for op in ops]
        T = A.reshape([*dims, r])
        for i, op in enumerate(ops):
            T = np.moveaxis(T, i, 0)
            sh = T.shape
            T = matmul(op, T.reshape(sh[0], -1)).reshape((op.shape[0],) + sh[1:])
            T = np.moveaxis(T, 0, i)
        return T.reshape(-1, r)
    r = A.shape[0]
    dims = [op.shape[1] for op in ops]
    T = A.reshape([r, *dims])
    for i, op in enumerate(ops):
        T = np.moveaxis(T, i + 1, 0)
        sh = T.shape
        T = matmul(op, T.reshape(sh[0], -1)).reshape((op.shape[0],) + sh[1:])
        T = np.moveaxis(T, 0, i + 1)
    return T.reshape(r, -1)


def walsh(k, n, q, method, verbose=True):
    W = 1 << n
    H1 = np.array([[1, 1], [1, -1]], dtype=OBJ)
    L1 = np.array([[1, 0], [1, -1]], dtype=OBJ)
    R1 = np.array([[1, -1], [0, 1]], dtype=OBJ)
    L1inv = np.array([[1, 0], [1, -1]], dtype=OBJ)
    R1inv = np.array([[1, 1], [0, 1]], dtype=OBJ)
    assert np.all(L1.dot(L1inv) == ident(2)) and np.all(R1.dot(R1inv) == ident(2))
    assert np.all(L1.dot(H1).dot(R1) == np.array([[1, 0], [0, 2]], dtype=OBJ))
    Lf_inv = kron_list([L1inv] * n)
    Rf_inv = kron_list([R1inv] * n)
    Wn = kron_list([H1] * n)
    Df = np.diag(np.array([1 << bin(u).count('1') for u in range(W)], dtype=OBJ))
    assert np.all(Lf_inv.dot(Df).dot(Rf_inv) == Wn)
    xop = Lf_inv              # acts on an x-field index from the left
    yop = Rf_inv.T            # Z(x,y) = sum Z'(x,y') Rf_inv[y',y]: acts on a y-field index as Rf_inv^T
    words = {h: [u for u in range(W) if bin(u).count('1') == h] for h in range(n + 1)}
    acc = {}                  # s -> (list of A blocks, list of B blocks)
    layer_width = 0
    nlayers = 0
    for h in itertools.product(range(n + 1), repeat=k):
        if sum(h) > q - 1:
            continue
        nlayers += 1
        dims = [comb(n, hi) for hi in h]
        dec = compose(dims, method)
        assert check_decomposition(dims, dec), ("layer decomposition failed", h)
        embeds = []
        for hi, di in zip(h, dims):
            E = zeros(W, di)
            for p, u in enumerate(words[hi]):
                E[u, p] = 1
            embeds.append(E)
        for s, (A, B) in dec.items():
            Af = apply_fields(A, embeds, 'rows') * (1 << sum(h))
            Bf = apply_fields(B, embeds, 'cols')
            acc.setdefault(s, ([], []))
            acc[s][0].append(Af)
            acc[s][1].append(Bf)
            layer_width += A.shape[1]
    # change of basis, split by split, field by field
    Z = np.zeros((W ** k, W ** k), dtype=OBJ)
    report = []
    for s in sorted(acc):
        A = np.concatenate(acc[s][0], axis=1)
        B = np.concatenate(acc[s][1], axis=0)
        width = A.shape[1]
        opsA = [xop if si == 1 else yop for si in s]
        opsB = [yop if si == 1 else xop for si in s]
        A2 = apply_fields(A, opsA, 'rows')
        B2 = apply_fields(B, opsB, 'cols')
        assert A2.shape[1] == width and B2.shape[0] == width
        M = matmul(A2, B2).reshape([W] * (2 * k))
        perm = [0] * (2 * k)
        for i in range(k):
            if s[i] == 1:
                perm[i], perm[k + i] = i, k + i
            else:
                perm[i], perm[k + i] = k + i, i
        Ms = np.transpose(M, perm).reshape(W ** k, W ** k)
        Z += Ms
        rk = cr.rank_Q(matmul(A2, B2).tolist()) if W ** k <= 64 else None
        report.append((s, width, rk))
    F = kron_list([Wn] * k)
    mod = 1 << q
    ok = all(((int(z) - int(f)) % mod == 0) for z, f in zip(Z.flat, F.flat))
    # the assembled matrix is always the truncated binomial expansion of (1-2)^(x.y)
    binom = all(int(Z[x, y]) == sum((-2) ** j * comb(bin(x & y).count('1'), j) for j in range(q))
                for x in range(W ** k) for y in range(W ** k))
    ok = ok and binom
    integral = all(isinstance(int(z), int) for z in Z.flat)
    total_w = sum(w for _, w, _ in report)
    total_r = sum(r for _, _, r in report) if all(r is not None for _, _, r in report) else None
    single = sum(comb(k * n, j) for j in range(0, min(q - 1, k * n) + 1))
    lower = sum(comb(n, j) for j in range(0, min(q - 1, n) + 1))
    if verbose:
        sp = ' '.join(f"{''.join('+' if x == 1 else '-' for x in s)}:{w}" + (f"(rk {r})" if r is not None else '')
                      for s, w, r in report)
        print(f"k={k} n={n} q={q} method={method}: layers={nlayers} Z==F mod 2^q: {ok}  integral: {integral}  "
              f"widths [{sp}] total={total_w}" + (f" rank-sum={total_r}" if total_r is not None else '') +
              f" | single split sum_(j<q) C(kn,j)={single}  field-restriction lower bound={lower}  2^(kn)={W**k}")
    return dict(ok=ok, total=total_w, ranks=total_r, single=single, lower=lower)


def walsh_exact(k, n, method, verbose=True):
    """No layers: F = (W_n on every x-field) applied to (x)_i I_{2^n}; Z = F exactly, so valid for every q."""
    W = 1 << n
    H1 = np.array([[1, 1], [1, -1]], dtype=OBJ)
    Wn = kron_list([H1] * n)
    dims = [W] * k
    dec = compose(dims, method)
    assert check_decomposition(dims, dec)
    Z = np.zeros((W ** k, W ** k), dtype=OBJ)
    report = []
    for s, (A, B) in sorted(dec.items()):
        opsA = [Wn if si == 1 else ident(W) for si in s]
        opsB = [ident(W) if si == 1 else Wn for si in s]
        A2 = apply_fields(A, opsA, 'rows')
        B2 = apply_fields(B, opsB, 'cols')
        M = matmul(A2, B2).reshape([W] * (2 * k))
        perm = [0] * (2 * k)
        for i in range(k):
            if s[i] == 1:
                perm[i], perm[k + i] = i, k + i
            else:
                perm[i], perm[k + i] = k + i, i
        Z += np.transpose(M, perm).reshape(W ** k, W ** k)
        report.append((s, A.shape[1]))
    F = kron_list([Wn] * k)
    ok = bool(np.all(Z == F))
    total = sum(w for _, w in report)
    if verbose:
        sp = ' '.join(f"{''.join('+' if x == 1 else '-' for x in s)}:{w}" for s, w in report)
        print(f"k={k} n={n} exact (no wraparound) method={method}: Z==F exactly: {ok}  widths [{sp}] total={total}")
    return dict(ok=ok, total=total)


def main():
    if len(sys.argv) < 5:
        print(__doc__)
        return
    k, n, q = map(int, sys.argv[1:4])
    method = sys.argv[4]
    if len(sys.argv) > 5 and sys.argv[5] == 'exact':
        walsh_exact(k, n, method)
    else:
        walsh(k, n, q, method)


if __name__ == '__main__':
    main()
