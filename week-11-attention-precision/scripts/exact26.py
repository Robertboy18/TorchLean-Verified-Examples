"""Exact (no wraparound) model for two 3-bit fields with 26 split products: expand prod_b (S_b - 2 D_b)."""
import itertools, numpy as np
n = 3
bits = list(itertools.product((0, 1), repeat=n))
Q = [(a, b) for a in bits for b in bits]          # query (x1, x2), key (y1, y2)
def F(x, y): return (-1) ** (sum(p*q for p, q in zip(x[0], y[0])) + sum(p*q for p, q in zip(x[1], y[1])))
def S(b, x, y): return (-1) ** (x[0][b]*y[1][b] + x[1][b]*y[0][b])       # crossed split, bit b
def D(b, x, y): return (x[0][b] - x[1][b]) * (y[0][b] - y[1][b])           # ordinary split, bit b
total, Ftab, Zsum = 0, np.array([[F(x, y) for y in Q] for x in Q]), np.zeros((64, 64), dtype=np.int64)
for choice in itertools.product("SD", repeat=n):
    M = np.array([[np.prod([S(b, x, y) if c == "S" else -2 * D(b, x, y) for b, c in enumerate(choice)]) for y in Q] for x in Q])
    Zsum += M
    maj = "S" if choice.count("S") >= 2 else "D"
    # reshape across the majority split: ordinary rows (x1,x2) cols (y1,y2); crossed rows (x1,y2) cols (y1,x2)
    if maj == "D":
        R = M
    else:
        R = np.zeros((64, 64), dtype=np.int64)
        for i, x in enumerate(Q):
            for j, y in enumerate(Q):
                R[bits.index(x[0]) * 8 + bits.index(y[1]), bits.index(y[0]) * 8 + bits.index(x[1])] = M[i, j]
    r = np.linalg.matrix_rank(R.astype(float)); total += r
    print("".join(choice), "majority", maj, "rank across it", r)
print("sum equals F exactly:", np.array_equal(Zsum, Ftab), " total width:", total)
