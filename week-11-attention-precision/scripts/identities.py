"""The swap identities behind the exact small cases, checked on every input, and the switch points of Phi_3."""
import itertools
# 1. exact identity over Z for one bit per field (k=2): one crossed term + one ordinary term
for x1, x2, y1, y2 in itertools.product((0, 1), repeat=4):
    lhs = (-1) ** (x1 * y1 + x2 * y2)
    rhs = (-1) ** (x1 * y2) * (-1) ** (x2 * y1) - 2 * (x1 - x2) * (y1 - y2)
    assert lhs == rhs
print("identity (-1)^(x1y1+x2y2) = (-1)^(x1y2)(-1)^(x2y1) - 2(x1-x2)(y1-y2): ok (16 cases)")
# 2. k=2, n bits, mod 4 with n+1 terms: one crossed term + n ordinary rank-one terms
for n in (1, 2, 3, 4):
    bad = 0
    for X1, X2, Y1, Y2 in itertools.product(itertools.product((0, 1), repeat=n), repeat=4):
        F = (-1) ** (sum(a * b for a, b in zip(X1, Y1)) + sum(a * b for a, b in zip(X2, Y2)))
        cross = (-1) ** sum(a * b for a, b in zip(X1, Y2)) * (-1) ** sum(a * b for a, b in zip(X2, Y1))
        ords = sum(-2 * (X1[b] - X2[b]) * (Y1[b] - Y2[b]) for b in range(n))
        if (F - (cross + ords)) % 4: bad += 1
    print(f"k=2 n={n}: {n+1} terms congruent to F mod 4 on all {16**n} entries: {'ok' if bad == 0 else 'FAIL %d' % bad}")
# 3. k=3, n=1: three terms mod 4
bad = 0
for x1, x2, x3, y1, y2, y3 in itertools.product((0, 1), repeat=6):
    F = (-1) ** (x1 * y1 + x2 * y2 + x3 * y3)
    Z = (-1) ** (x1 * y2 + x2 * y1) - 2 * (x1 - x2) * (y1 - y2) - 2 * x3 * y3
    if (F - Z) % 4: bad += 1
print("k=3 n=1: 3 terms mod 4:", "ok" if bad == 0 else f"FAIL {bad}")
# 4. switch points of Phi_3 (rough bisection)
from math import log2, sqrt
H = lambda x: 0.0 if x <= 0 or x >= 1 else -x * log2(x) - (1 - x) * log2(1 - x)
val = lambda m, g: sqrt(m) * H(min(g / m, 0.5))
def cross(m):
    lo, hi = 0.05, 3.0
    f = lambda g: val(m + 1, g) - val(m, g)
    # find sign change
    import numpy as np
    gs = np.linspace(lo, hi, 30001); fs = [f(g) for g in gs]
    for a, b, fa, fb in zip(gs, gs[1:], fs, fs[1:]):
        if fa < 0 <= fb: lo, hi = a, b; break
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(mid) < 0: lo = mid
        else: hi = mid
    return lo
print("gamma_1 ~ %.10f, gamma_2 ~ %.10f" % (cross(1), cross(2)))
print("3H2(1/6) = %.8f, sqrt2 H2(1/4) = %.8f" % (3 * H(1 / 6), sqrt(2) * H(1 / 4)))
