#!/usr/bin/env python3
"""Sharp affine hyperplane avoidance over finite fields, version 1.1.0.

Run OMP_NUM_THREADS=1 python3 -I -B verify.py (Python 3.9+). Add --serial for one process.
The integer witnesses are embedded below. No solver, external data, network
access, randomness or floating-point decisions are used.
The analytic and geometric arguments are in the accompanying paper.
"""

import os
import sys
from collections import Counter
from contextlib import redirect_stdout
from fractions import Fraction as F
from functools import lru_cache, reduce
from io import StringIO
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb, factorial, gcd, lcm, prod
from operator import xor
from time import monotonic

if not __debug__:
    raise RuntimeError("Run without -O or -OO. The proofs use assertions.")


# ========================================================================
# The product, finite fields and the four- and five-label cuts
# ========================================================================

SMALL = (7, 8, 9, 11, 13, 16)


def target(q, h):
    return ((q - 1) * (q - 3)) ** (h // 2) * (q - 2) ** (h % 2)


def table(q):
    mod = {4: 7, 8: 11, 16: 19}[q]

    def mul(x, y):
        a = 0
        while y:
            if y & 1:
                a ^= x
            x <<= 1
            if x >= q:
                x ^= mod
            y >>= 1
        return a

    t = [[mul(i, j) for j in range(q)] for i in range(q)]
    assert all(len(set(row)) == q for row in t[1:])
    return t


def grid(q, n):
    Tq = table(q)
    V = range(q)
    tor = list(product(range(1, q), repeat=n))
    pts = [p for p in product(V, repeat=n) if next((i for i in p if i), 0) == 1]
    wt = {p: n - p.count(0) for p in pts}
    full = (1 << len(tor)) - 1
    mm = {}
    for p in pts:
        masks = [full] * q
        for j, x in enumerate(tor):
            y = reduce(xor, (Tq[u][v] for u, v in zip(x, p)))
            masks[y] ^= 1 << j
        mm[p] = tuple(masks)

    def basis(rows):
        piv = {}
        for x in rows:
            for j in range(n):
                if x[j]:
                    if j not in piv:
                        inv = Tq[x[j]].index(1)
                        piv[j] = tuple(Tq[inv][a] for a in x)
                        break
                    mul = Tq[x[j]]
                    x = tuple(a ^ mul[b] for a, b in zip(x, piv[j]))
            else:
                return False
        return True

    def pop(z):
        return bin(z).count("1")

    pop = getattr(int, "bit_count", pop)

    def visit(z, rest):
        if len(rest) == 1:
            return min(pop(z & k) for k in rest[0])
        return min(visit(z & k, rest[1:]) for k in rest[0])

    val = len(tor)
    count = total = 0
    for s in range(1, n + 1):
        e = (1,) * s + (0,) * (n - s)
        mult = comb(n, s) * (q - 1) ** (s - 1)

        # A further quotient by permutations preserving the marked row.
        def normalize(z):
            a = next(x for x in z if x)
            inv = Tq[a].index(1)
            return tuple(Tq[inv][x] for x in z)

        maps = [
            {p: normalize(tuple(p[j] for j in perm)) for p in pts}
            for perm in permutations(range(n))
            if tuple(e[j] for j in perm) == e
        ]
        seen = set()
        for tail in combinations([p for p in pts if wt[p] <= s and p != e], n - 1):
            if tail in seen:
                continue
            orbit = {tuple(sorted(mp[p] for p in tail)) for mp in maps}
            seen.update(orbit)
            rows = (e,) + tail
            if not basis(rows):
                continue
            count += 1
            total += len(orbit) * factorial(n) // (1 + sum(wt[p] == s for p in tail)) * mult
            val = min(val, visit(full, [mm[p] for p in rows]))
    assert total * (q - 1) ** n == prod(q**n - q**i for i in range(n))
    assert val == target(q, n)
    assert count == {(4, 1): 1, (4, 2): 3, (4, 3): 55, (4, 4): 7100, (8, 2): 5, (16, 2): 9}[q, n]
    print(
        "GF",
        q,
        "n",
        n,
        "representatives",
        count,
        "shifts tested",
        count * q**n,
        "minimum",
        val,
        flush=True,
    )


def check_grids():
    for n in range(1, 5):
        grid(4, n)
    for q in (8, 16):
        grid(q, 2)
    for q in (4, 8, 16):
        mul = table(q)
        assert {x for x in range(1, q) if x ^ 1 == 0 or x ^ 2 == 0} == {1, 2}
        assert sum(
            bool((x ^ y) and (x ^ mul[2][y])) for x, y in product(range(1, q), repeat=2)
        ) == target(q, 2)


# Five-label cut. Bit 5 in the optional third-index mask means no third test.
V = range(5)
edges = [sum(1 << i for i in A) for A in combinations(V, 2)]
tri = [31 - e for e in edges]
num = [bin(i).count("1") for i in range(32)]


def ok(E, H, weak=True):
    z = E | H
    while 1:
        new = set()
        for i, j in combinations(z, 2):
            if not i & j or (weak and i | j == 31):
                continue
            for k in (i & j, i | j):
                if num[k] == 2 and k not in E or num[k] == 3 and k not in H:
                    return False
                if num[k] == 4:
                    new.add(k)
        if not new - z:
            return True
        z = z | new


def find(E, H):
    for es in combinations([e for e in edges if e not in E], 6):
        bad = [(s, num[s] - 1) for s in range(1, 32) if sum((e & s) == e for e in es) >= num[s]]
        opts = [
            {e | 1 << i for i in V if not e >> i & 1 and e | 1 << i not in H} or {32} for e in es
        ]
        for pick in product(*opts):
            if all(sum(e & s == e and d & s != d for e, d in zip(es, pick)) <= k for s, k in bad):
                return True
    return False


def find5(E, H):
    if len(E) > 3:
        return True
    for es in combinations([e for e in edges if e not in E], 7):
        bad = [(s, num[s] - 1) for s in range(1, 32) if sum((e & s) == e for e in es) >= num[s]]
        opts = [{e | 1 << i for i in V if not e >> i & 1 and e | 1 << i not in H} for e in es]
        for ix in combinations(range(7), 4):
            for pick in product(*(opts[i] if i in ix else [32] for i in range(7))):
                if all(
                    sum(e & s == e and d & s != d for e, d in zip(es, pick)) <= k for s, k in bad
                ):
                    return True
    return False


def masks():
    F = set()
    for k in range(5):
        for e in combinations(edges, k):
            if all(sum(s & i == i for i in e) < num[s] for s in range(1, 32)):
                F.add(tuple(sorted(e)))
    assert len(F) == 291
    reps = covered = strong = 0
    while F:
        e = min(F)
        for p in permutations(V):
            F.discard(tuple(sorted(sum(1 << p[i] for i in V if u >> i & 1) for u in e)))
        reps += 1
        good = []
        for j in reversed(range(11)):
            for h in combinations(tri, j):
                if any(set(h) <= z for z in good):
                    continue
                if ok(set(e), set(h)):
                    good.append(set(h))
                    assert find(e, h)
        covered += len(good)
        if len(e) <= 3:
            good = []
            for j in reversed(range(11)):
                for h in combinations(tri, j):
                    if any(set(h) <= z for z in good):
                        continue
                    if ok(set(e), set(h), False):
                        good.append(set(h))
                        assert find5(e, h)
            strong += len(good)
    assert (reps, covered) == (10, 59)
    assert strong == 51
    print("291 forests, 10 representatives, 59 weak and 51 strong maximal masks checked")


def cuts():
    for q in (5,) + SMALL:
        a = q - 1
        assert a**4 - a**2 - q >= q * q * (q - 2) ** 2
        for h in range(1, 12):
            for d in range(1, min(3, h + 1) + 1):
                assert (q - d) * F(a) ** (d - 2) * target(q, h + 1 - d) >= target(q, h)
            if h < 3:
                continue
            for s in (2, 3):
                if s == 2 and h == 3:
                    continue
                inner = a * a * target(q, h - 3)
                if s == 2 and h % 2:
                    inner = a * a * (q - 2) ** 2 * target(q, h - 5)
                assert (q - 4) * inner + s * target(q, h - 2) >= target(q, h)
            if h >= 7:
                if q == 5:
                    assert 3 * a * target(q, h - 3) + 4 * target(q, h - 2) >= target(q, h)
                else:
                    assert (q - 5) * a**3 * target(q, h - 4) + 6 * target(q, h - 2) >= target(q, h)
        for h in (6, 8):
            assert (q - 3) * a**3 * target(q, h - 2) + 2 * a * target(q, h - 1) >= a * a * (
                q - 2
            ) ** 2 * target(q, h - 2)


# ========================================================================
# Character sums, split weights, row pairs and affine phases
# ========================================================================


@lru_cache(None)
def K(q, m, u, i):
    return sum(
        (-1) ** j * (q - 1) ** (u - j) * comb(i, j) * comb(m - i, u - j)
        for j in range(min(i, u) + 1)
    )


def parts(n, k, m):
    if k == 0:
        if n == 0:
            yield ()
        return
    for i in range(min(n, m), (n - 1) // k, -1):
        for t in parts(n - i, k - 1, i):
            yield (i,) + t


def ordinary(q, r, h, d, t):
    m = r + h
    a = q - 1
    cols = range(3, m + 1)
    ob = [a ** (m - i + i % 2) for i in cols]
    rows = [
        ("sum", [1] * len(cols), (q**h - 1) // a, True),
        ("t", [int(i == 3) for i in cols], t, False),
    ]
    for v in range(1, m + 1):
        rows.append((v, [-K(q, m, v, i) for i in cols], K(q, m, v, 0) // a, v < d))
    return rows, ob, a**m, q**h


def marked(q, r, h, d, t, b):
    # b disjoint normalized triangle marks
    a = q - 1
    m = r + h
    ab = 3 * b
    prof = [tuple(sorted(3 - i for i in p)) for p in parts(3, q, 3)]

    def conv(P, R):
        return tuple(sorted(i + j for i in P for j in R))

    H = (0,)
    ps = {H}
    for _ in range(b):
        H = conv(H, prof[0])
        ps = {conv(x, y) for x in ps for y in prof}
    ps = sorted(ps)
    assert prof[0] == (0,) + (3,) * a
    g = 3 if t else 4
    cols = [(p, j) for p in range(len(ps)) for j in range(m - ab + 1) if ps[p][0] + j >= g]

    def L(i):
        return a ** (m - i + i % 2) if i else 0

    ob = [sum(L(i + j) for i in ps[p]) for p, j in cols]
    assert sum(map(L, H)) % a == H.count(3) % a == 0
    U = a**m - sum(map(L, H)) // a
    rows = [
        ("total", [1] * len(cols), (q ** (h - b) - 1) // a, True),
        ("cap", [ps[p].count(3 - j) for p, j in cols], t - H.count(3) // a, False),
    ]
    for u in range(ab + 1):
        kp = [sum(K(q, ab, u, i) for i in P) for P in ps]
        kh = sum(K(q, ab, u, i) for i in H)
        for v in range(m - ab + 1):
            if u + v == 0:
                continue
            Lrow = [-kp[p] * K(q, m - ab, v, j) for p, j in cols]
            assert kh * K(q, m - ab, v, 0) % a == 0
            rows.append(((u, v), Lrow, kh * K(q, m - ab, v, 0) // a, u + v < d))
    return rows, ob, U, q**h


def split(q, r, h, d, t, mode="s"):
    # Each row is name, coefficients, upper bound, equality flag.
    a = q - 1
    sym = r == h
    C = [(i, j) for i in range(1, h + 1) for j in range(i if sym else 1, r + 1) if i + j >= 3]
    ob = [a ** (r + h - i - j + (i + j) % 2) for i, j in C]
    rows = []

    def add(name, L, b=0, eq=False):
        assert len(L) == len(ob)
        rows.append((name, L, b, eq))

    for u in range(1, h + 1):
        add(
            ("MC", u),
            [(i == u) + sym * (j == u) for i, j in C],
            (1 + sym) * comb(h, u) * a ** (u - 1),
            True,
        )
    add(("T", t), [int(i + j == 3) for i, j in C], t)
    if not sym:
        for u in range(1, r + 1):
            add(("UB", u), [int(j == u) for i, j in C], comb(r, u) * a ** (u - 1))
    E = {}
    for u in range(int(sym), h + 1):
        for v in range(u if sym else 1, r + 1):
            L = [
                K(q, h, u, i) * K(q, r, v, j) + (K(q, h, u, j) * K(q, r, v, i) if sym else 0)
                for i, j in C
            ]
            b = (1 + sym) * K(q, h, u, 0) * K(q, r, v, 0) // a
            E[u, v] = E[v, u] = (L, b)
            add(("ME", u, v), [-x for x in L], b, u + v < d)

    def extend(k):
        for _, L, _, _ in rows:
            L.extend([0] * k)
        ob.extend([0] * k)

    def types(g):
        for i in range(g - 1, r + 1):
            for j in range(i, r + 1):
                for l in range(max(j, 3), min(r, i + j) + 1):
                    W = [
                        tuple(l - z for z in p)
                        for p in parts(i + j - l, a, min(l - g + 2, i + j - l))
                    ]
                    if W:
                        yield i, j, l, W

    # Short LPs over seven and eight. The local bound on outputs
    # of weight three only needs the largest number among ratio types.
    if mode == "a":
        assert sym and r == 11 and d == 6 and (q, t) in ((7, 4), (8, 7), (8, 8))
        P = [(i, j, l, max(w.count(3) for w in W)) for i, j, l, W in types(3)]
        extend(len(P))
        for k in range(2, r + 1):
            x = [int(c == (1, k)) for c in C]
            add(
                ("row", k),
                [-(r - 1) * z for z in x] + [(i == k) + (j == k) for i, j, l, w in P],
                0,
                True,
            )
            add(
                ("inc", k),
                [(d - 2) * k * z for z in x]
                + [-(i + j - l) * ((i == k) + (j == k)) for i, j, l, w in P],
            )
            if 3 <= k < r:
                add(
                    ("sub", k),
                    [-(k - 2) * z for z in x]
                    + [(1 + (i == j)) * int(j == l == k) for i, j, l, w in P],
                )
        add("pairs", [int(c == (2, 3)) for c in C] + [-w for i, j, l, w in P])
        add(
            "shared",
            [0] * len(C) + [int(i == j == 2 and l == 3) for i, j, l, w in P],
            15 if t == 7 else 6,
        )
    if mode in ("b", "j"):
        assert (
            q == 5
            and sym
            and (
                (r, d, t) in ((11, 6, 1), (11, 7, 2), (10, 6, 2))
                or (mode == "j" and (r, d) == (11, 6) and t in (2, 3))
            )
        )
        for code, g in (("C", 3), ("E", d)):
            P = [(i, j, l, w) for i, j, l, W in types(g) for w in W]
            pre = len(ob)
            extend(len(P))
            for u in (1, 2):
                for j in range(g - u, r + 1):
                    if code == "E":
                        L, b = E[u, j]
                    else:
                        L = [int(c == tuple(sorted((u, j)))) * (1 + (u == j)) for c in C]
                        b = 0
                    factor = r - 1 if u == 1 else 1
                    incid = [(j == i) + (j == v) if u == 1 else w.count(j) for i, v, l, w in P]
                    add(
                        (code, u, j),
                        [-factor * x for x in L] + [0] * (pre - len(L)) + incid,
                        factor * b,
                        True,
                    )
            if code == "C" and r == 10:
                for k, b0 in [(3, 2), (4, 5), (5, 6)]:
                    add(
                        ("m", k, b0),
                        [0] * pre
                        + [b0 * ((i <= k) + (j <= k)) - (r - 1) * (j <= k) for i, j, l, w in P],
                        (r - 1) * b0 * (b0 + 1),
                    )
            if code == "C" and d == 7:
                for k in range(3, r):
                    add(
                        ("inc7", k),
                        [-(k - 2) * int(c == (1, k)) for c in C]
                        + [(1 + (i == j)) * int(j == l == k) for i, j, l, w in P],
                    )
            if code == "C" and (t == 1 or mode == "j"):
                if mode == "j":
                    add("no3", [0] * pre + [int(l == 3) for i, j, l, w in P])
                for k in range(4, r):
                    # Use (r-1) times the inequality, with endpoints for row counts.
                    add(
                        ("sub", k),
                        [0] * pre
                        + [
                            (r - 1) * (1 + (i == j)) * int(j == l == k)
                            - (k - 3) * ((i == k) + (j == k))
                            for i, j, l, w in P
                        ],
                    )
                add(
                    "dis",
                    [0] * pre
                    + [
                        (r - 1) * int((i == j == 2 and l == 3) or (i == 2 and 1 in w))
                        for i, j, l, w in P
                    ],
                )
                add(
                    "dc",
                    [-2 * int(c == (1, 3)) for c in C]
                    + [2 * i - 2 if l == 3 else int(i == j == 3 and l == 4) for i, j, l, w in P],
                )
                for k in range(2, r):
                    add(
                        ("disj", k),
                        [-(r - k - 1) * int(c == (1, k)) for c in C]
                        + [((i == k) + (j == k)) * (i + j == l) for i, j, l, w in P],
                    )
                    add(
                        ("mn", k),
                        [(d - 2) * k * int(c == (1, k)) for c in C]
                        + [-(i + j - l) * ((i == k) + (j == k)) for i, j, l, w in P],
                    )
        if t == 1:
            assert len(ob) == 1412
    return rows, ob, a ** (r + h), q**h


def regression(b, inc, bounds, H):
    # b triples (x,y,-x-y) plus one more form sum(x+2*y), all at five.
    # Check the exact formula by a direct input count for every outside shift.
    # Rank 2b, length 3b+1, relation dimension b+1. No distance assumption.
    m = 3 * b + 1
    alphabet = range(5)
    rhs = [(0, 0, (i + 1) if i < inc else 0) for i in range(b)]
    valid = [
        [(x, y) for x, y in product(range(1, 5), repeat=2) if (-x - y - c) % 5] for _, _, c in rhs
    ]
    freq = [0] * 5
    for choices in product(*valid):
        freq[sum(x + 2 * y for x, y in choices) % 5] += 1
    # Direct enumeration of relation lines, using a first-nonzero-one rule.
    traces = [0] * (m + 1)
    totals = [4**m] * 5
    for v in product(alphabet, repeat=b + 1):
        if next((x for x in v if x), 0) != 1:
            continue
        e = v[-1]
        w = int(e != 0)
        for u in v[:-1]:
            w += int((u - e) % 5 != 0) + int((u - 2 * e) % 5 != 0) + int(u != 0)
        traces[w] += 1
        for c in alphabet:
            phase = (sum((i + 1) * v[i] for i in range(inc)) + c * e) % 5
            totals[c] += (-1) ** w * 4 ** (m - w) * (4 if phase == 0 else -1)
    # The unique quotient line, now using the last coefficient one.
    P = tuple(
        sorted(sum(3 - int(u in (0, 1, 2)) for u in word) for word in product(alphabet, repeat=b))
    )
    for w in range(1, m + 1):
        assert traces[w] == H.count(w) // 4 + P.count(w - 1)
    U0 = 4 * (60 ** (b - inc)) * (65**inc)
    for c in alphabet:
        assert totals[c] == (sum(freq) - freq[c]) * 5 ** (b + 1)
        assert totals[c] >= U0 - bounds[P][1]
    assert sum(freq) == 12 ** (b - inc) * 13**inc


def phase_check(r, t, b, z, inc, connected=None, couple=True, distance=6):
    """Group all phases in a coset. Connected uses the two-triangle mark."""
    h = 9 if r == 8 else r
    m = r + h
    if connected is not None:
        assert (r, t, b, z) == (8, 4, 2, 3)
        width = 5
        points = list(product(range(5), repeat=2))
        sub = [((i + j) % 5, i, i, j, j) for i, j in points]
        H = tuple(sorted(sum(x != 0 for x in p) for p in sub))
        bounds = {}

        def values(T):
            return [sum((x + y) % 5 != 0 for x, y in zip(T, p)) for p in sub]

        def grouped(Y):
            w = [(-1) ** v * 4 ** (5 - v) for v in Y]
            return [
                sum(
                    u * (4 if (connected[0] * i + connected[1] * j + c) % 5 == 0 else -1)
                    for (i, j), u in zip(points, w)
                )
                for c in range(5)
            ]

        for i, j, k in product(range(5), repeat=3):
            Y = values((i, 0, j, 0, k))
            B = bounds.setdefault(tuple(sorted(Y)), [0, 0])
            Z = grouped(Y)
            B[0] = max(B[0], -min(Z))
            B[1] = max(B[1], max(Z))
        u0 = grouped(values((0,) * 5))[0]
        assert u0 % 4 == 0
        U = u0 // 4 * 4 ** (m - 5)
    else:
        width = z * b
        profiles = [tuple(sorted(z - i for i in p)) for p in parts(z, 5, z)]

        def val(i):
            return (-1) ** i * 4 ** (z - i)

        def conv(L, R):
            return tuple(sorted(i + j for i in L for j in R))

        def cyc(L, R):
            return tuple(sum(L[j] * R[(i - j) % 5] for j in range(5)) for i in range(5))

        H = (0,)
        for _ in range(b):
            H = conv(H, profiles[0])
        bounds = {}
        for PP in combinations_with_replacement(profiles, b):
            key = (0,)
            for P in PP:
                key = conv(key, P)
            B = bounds.setdefault(key, [0, 0])
            for J in combinations(range(b), inc):
                f0 = prod(sum(val(u) for u in P) for i, P in enumerate(PP) if i not in J)
                choices = {(f0, 0, 0, 0, 0)}
                for j in J:
                    x = tuple(val(u) for u in PP[j])
                    opts = {p for p in permutations(x) if p[0] == x[0]}
                    choices = {cyc(v, w) for v in choices for w in opts}
                for Z in choices:
                    B[0] = max(B[0], sum(Z) - 5 * min(Z))
                    B[1] = max(B[1], 5 * max(Z) - sum(Z))
        U = (4**z + (-1) ** z * 4) ** (b - inc) * (4**z - (-1) ** z) ** inc * 4 ** (m - width)
    assert sum(1 for w in H if w == 0) == 1 and len(H) == 5**b
    if r == 11:
        regression(b, inc, bounds, H)
    ps = sorted(bounds)
    g = z if connected is None else 3
    cols = [(i, j) for i, P in enumerate(ps) for j in range(m - width + 1) if P[0] + j >= g]
    ob = [bounds[ps[i]][j % 2] * 4 ** (m - width - j) for i, j in cols]
    rows = [
        ("total", [1] * len(cols), (5 ** (h - b) - 1) // 4, True),
        ("cap", [ps[p].count(3 - j) for p, j in cols], t - H.count(3) // 4, False),
    ]
    for u in range(width + 1):
        kp = [sum(K(5, width, u, i) for i in P) for P in ps]
        kh = sum(K(5, width, u, i) for i in H)
        for v in range(m - width + 1):
            if u + v == 0:
                continue
            L = [-kp[p] * K(5, m - width, v, j) for p, j in cols]
            assert kh * K(5, m - width, v, 0) % 4 == 0
            rows.append(((u, v), L, kh * K(5, m - width, v, 0) // 4, u + v < distance))
    if r == 12:
        return (rows, ob, U, 5**h), H, ps, cols
    if couple and r == 11 and b in (2, 3):
        # The exact projective weight totals must agree on every layer.
        base, cost, _, scale = split(5, 11, 11, 6, b, "j")
        assert scale == 5**h and t == b and z == 3 and inc <= b
        assert len(cost) == 1412
        for _, l, _, _ in base:
            l.extend([0] * len(ob))
        for _, l, _, _ in rows:
            l[:0] = [0] * len(cost)
        N = [(i, j) for i in range(1, 12) for j in range(i, 12) if i + j >= 3]
        assert len(N) == 65
        for w in range(3, 23):
            l = [int(i + j == w) for i, j in N] + [0] * (len(cost) - len(N))
            l.extend(-ps[p].count(w - j) for p, j in cols)
            assert H.count(w) % 4 == 0
            base.append((("m", w), l, H.count(w) // 4, True))
        rows = base + rows
        ob = [0] * len(cost) + ob
    return rows, ob, U, 5**h


MARK_ALONE = (
    208894604213923896634763813928,
    {
        115: 1430458896872560052942549352569322,
        73: 3004594299907715032827177857038050,
        88: 1149869233890587994492062336650434,
        2: 16617237165827414095746058736301,
        10: 22662088982968692830470987859485,
        99: 1387170420978839588284385107798740,
        116: 1544932785358378116204800831419248,
        130: 1818875069712082039244137003346400,
        35: 36113994231628960950172424788440,
        132: 172422101235024718215839916002480,
        126: 210150708796769158296487169546700,
        78: 226758881085150599938754370330,
        102: 1159601765072800329383094260793576,
        105: 107303813494774627447300357935,
        117: 2453823371647843061522771969977500,
        104: 248301244428100195905420831716580,
        8: 31226625492886609720579817474562,
        25: 6745568375096625621780581325120,
        113: 1887078395842853207905206095014215,
        32: 169176428621275657243839520886400,
        77: 187510000684536440856334755780,
        101: 1638847303018349858929788783802884,
        76: 819028426914592737443627795031240,
        75: 573564438861605165081030286618450,
        4: 17979773780046699521008140318000,
        86: 102319960045365959514390247589400,
        87: 493747460459811646087870555209096,
        1: 3982296726678065832014691956100,
    },
)
PAIR_ALONE = (
    106291716756925,
    {
        894: 105615497289531250000000,
        55: 13626919014758051775,
        19: 23118985182325900,
        674: 365874325079200,
        9: 77384610686635,
        48: 4402606115836557811,
        12: 3391566166372825,
        59: 95235985508575625810,
        60: 209945094903325830925,
        42: 10001277838139949403,
        956: 363795212583880615234375,
        58: 58023905298377730488,
        103: 1568185202303650,
        64: 14244159984772489706,
        61: 53717868439221330969,
        54: 25504744465548407992,
        46: 3300810762676006062,
        26: 135029075087226845,
        34: 2551941724676321005,
        56: 228743116866178837455,
        45: 20690599155414977208,
        27: 335291925515930775,
        51: 135338908930756907360,
        52: 17441265263168682340,
        40: 8632769452563129741,
        35: 1452892251843707703,
        823: 318875150270775,
        41: 4754216126614253285,
        750: 1545847055989425,
        140: 91468581269800,
        99: 89096631516375,
        97: 2698879708527450,
        1: 784092601151825,
        0: 318875150270775,
        57: 113396155749642186444,
        109: 2296761855889725,
        2: 255195761765525,
        18: 4938202379546100,
        38: 1348237498646112984,
        53: 88369257597111793100,
        63: 44815264217522351100,
        62: 70139476192046153137,
        30: 399276647018952612,
        47: 58491830241415649631,
        21: 82004730345392330,
        146: 2061129407985900,
        49: 12336587620210965104,
        13: 6890285567669175,
        108: 255195761765525,
        6: 45734290634900,
        7: 400775162663925,
        11: 8110440926862225,
        881: 101492065676478271484375,
        94: 400775162663925,
        8: 456360191478765,
    },
)


def obstructions():
    # These are feasible points in two separate LPs, with no claim of
    # realizability by a finite-field code. Their layer totals disagree.
    m = phase_check(11, 3, 3, 3, 0, couple=False)
    b = split(5, 11, 11, 6, 3, "j")
    for (rows, cost, U, Q), (s, x), target in ((m, MARK_ALONE, 53461), (b, PAIR_ALONE, 60651)):
        assert 0 < s and all(0 <= i < len(cost) and value > 0 for i, value in x.items())
        for nm, L, c, eq in rows:
            excess = sum(L[i] * value for i, value in x.items()) - s * c
            assert excess <= 0 and (not eq or excess == 0), nm
        value = F(s * U - sum(cost[i] * v for i, v in x.items()), s * Q)
        assert target <= value < target + 1 < 98304
        print("Separate relaxation", len(x), "positive entries, exact value", value)
    # The coupled matrix starts with all 1412 pair-system columns.
    R = phase_check(11, 3, 3, 3, 0)[0]
    sb, xb = PAIR_ALONE
    sm, xm = MARK_ALONE
    assert any(
        F(sum(L[i] * v for i, v in xb.items()), sb)
        + F(sum(L[1412 + i] * v for i, v in xm.items()), sm)
        != c
        for name, L, c, eq in R
        if type(name) == tuple and name[0] == "m"
    )


def goals():
    for r, t, b, z in [
        (8, 0, 0, 6),
        (8, 0, 1, 4),
        (8, 0, 1, 5),
        (8, 1, 1, 3),
        (8, 4, 2, 3),
        (8, 7, 3, 3),
        (11, 2, 2, 3),
        (11, 3, 3, 3),
        (11, 7, 4, 3),
    ]:
        for inc in range(b + 1):
            yield ("p", r, t, b, z, inc), 2731 if r == 8 else 98304
    for i, j in [(0, 0), (0, 1), (1, 1), (1, 2), (1, 3), (1, 4)]:
        yield ("D", i, j), 2731
    for q in SMALL:
        a = q - 1
        for r in range(4, 11):
            for h in range(4, r + 1):
                d = 3 if h == 4 and r >= 6 else 5 if h <= 6 else 6
                t = {(9, 9): 7, (10, 10): 6 if q == 7 else 8, (10, 9): 6}.get((r, h), h)
                g = a ** (r - h) * (target(q, h) if d > 3 else (q - 2) ** 2 * target(q, h - 2))
                yield ("o" if h <= 6 else "s", q, r, h, d, t), g
        for r, h, t in [(8, 6, 4), (9, 6, 3), (10, 8, 5 if q == 7 else 6)]:
            yield ("s", q, r, h, 4, t), a ** (r - h) * (q - 2) ** 2 * target(q, h - 2)
        if q >= 9:
            yield ("s", q, 11, 11, 6, 8), target(q, 11)
    for q, t in ((7, 4), (8, 7), (8, 8)):
        yield ("a", q, 11, 11, 6, t), target(q, 11)
    for r in range(5, 11):
        for h in range(4, r + 1):
            if r == 5 and h == 4 or r == 10 and h >= 8:
                continue
            d = 3 if h == 4 else 5 if h <= 6 else 6
            t = h if h <= 6 else 5 if r == h == 8 else 3
            yield (
                ("o" if h <= 6 else "s", 5, r, h, d, t),
                4 ** (r - h) * (72 if h == 4 else target(5, h)),
            )
    yield ("s", 5, 8, 6, 4, 4), 4**2 * 9 * 64
    yield ("o", 5, 9, 6, 4, 3), 4**3 * 9 * 64
    yield ("o", 5, 5, 4, 4, 4), 288
    for h, d in ((8, 5), (9, 6)):
        G = 73728 if h == 8 else 49152
        yield ("s", 5, 10, h, d, 4), G
        yield ("m", 5, 10, h, d, 6, 3), G
    for r, t, b in ((9, 7, 3), (10, 3, 3), (10, 6, 4)):
        yield ("m", 5, r, r, 6, t, b), target(5, r)
    yield ("b", 5, 10, 10, 6, 2), 32768
    for t, b in ((0, 0), (3, 1), (5, 2)):
        yield ("m", 5, 8, 9, 7, t, b), 3072
    for t, b in ((4, 3), (7, 4)):
        yield ("m", 5, 11, 11, 7, t, b), 98304
    yield ("b", 5, 11, 11, 7, 2), 98304
    yield ("b", 5, 11, 11, 6, 1), 98304
    yield ("m", 7, 10, 8, 4, 6, 4), 6**2 * 25 * 24**3
    yield ("m", 7, 10, 10, 6, 8, 4), 24**5
    yield ("m", 7, 11, 11, 6, 8, 5), target(7, 11)
    for q, L in [
        (
            7,
            [
                (4, 0, 0),
                (5, 6, 0),
                (6, 7, 0),
                (7, 0, 0),
                (7, 3, 1),
                (7, 6, 3),
                (8, 4, 2),
                (8, 7, 3),
            ],
        ),
        (5, [(5, 0, 0), (6, 0, 0), (6, 2, 1), (7, 0, 0), (7, 3, 1), (7, 6, 3)]),
    ]:
        for u, t, b in L:
            yield ("m", q, u, u + 1, 6, t, b), F(target(q, 11), (q - 1) * target(q, 10 - u))


def certificates():
    expected = dict(goals())
    assert expected.keys() == W.keys()
    total = 0
    tally = Counter()
    floors = {}
    worst = None
    for key, G in expected.items():
        mode = key[0]
        if mode in ("D", "p"):
            r, t = (8, 4) if mode == "D" else key[1:3]
        else:
            _, q, r, h, d, t = key[:6]
        if mode == "D":
            rows, ob, U, Q = phase_check(8, 4, 2, 3, 0, key[1:])
        elif mode == "p":
            rows, ob, U, Q = phase_check(*key[1:])
        elif mode == "m":
            rows, ob, U, Q = marked(*key[1:])
        elif mode == "o":
            rows, ob, U, Q = ordinary(q, r, h, d, t)
        else:
            rows, ob, U, Q = split(q, r, h, d, t, mode)
        V, width = dual(W[key], (rows, ob, U, Q))
        assert width == len(ob)
        assert V >= G, (key, V, G)
        total += len(ob)
        tally[mode] += 1
        floors[key] = V.numerator // V.denominator
        if mode == "p" and r == 11 and key[2] in (2, 3):
            assert len(ob) == {2: 1507, 3: 1545}[key[2]] and not any(ob[:1412])
        if mode == "b" and t == 1:
            assert V == F(21807034032888460539439833, 216846307418945312500)
            print("F5 two-basis lower bound", V)
        if r == 11 and mode in ("a", "s", "m", "p"):
            print(key, "floor", int(V), "goal", G)
        worst = min(worst or (V / G, key), (V / G, key))
    assert len(expected) == 283 and total == 25650
    assert tally == dict(o=126, s=92, m=27, a=3, b=3, p=26, D=6)
    check_tables(floors)
    print(len(expected), "certificates,", total, "columns. Smallest ratio at", worst[1])
    return len(expected), total


def check_tables(floors):
    """Check the rounded-down bounds quoted in the paper against the exact dual values."""

    def group(prefix, expected):
        assert tuple(floors[prefix + (j,)] for j in range(len(expected))) == expected

    for case, values in [
        ((8, 0, 1, 4), (3094, 3150)),
        ((8, 0, 1, 5), (2768, 2831)),
        ((8, 0, 0, 6), (6068,)),
        ((8, 1, 1, 3), (3539, 3887)),
        ((8, 4, 2, 3), (3708, 4007, 4898)),
        ((8, 7, 3, 3), (3932, 4297, 4787, 5418)),
        ((11, 2, 2, 3), (131756, 140570, 152385)),
        ((11, 3, 3, 3), (137095, 147780, 160147, 175264)),
        ((11, 7, 4, 3), (103660, 108433, 117163, 127231, 161224)),
    ]:
        group(("p",) + case, values)
    assert [floors["D", a, b] for a, b in [(0, 0), (0, 1), (1, 1), (1, 2), (1, 3), (1, 4)]] == [
        3674,
        4324,
        4591,
        4703,
        4703,
        4657,
    ]
    for q, u, t, b, g in [
        (5, 5, 0, 0, 143),
        (5, 6, 0, 0, 478),
        (5, 6, 2, 1, 425),
        (5, 7, 0, 0, 1383),
        (5, 7, 3, 1, 1101),
        (5, 7, 6, 3, 1064),
        (7, 4, 0, 0, 528),
        (7, 5, 6, 0, 2639),
        (7, 6, 7, 0, 11965),
        (7, 7, 0, 0, 70779),
        (7, 7, 3, 1, 65733),
        (7, 7, 6, 3, 65124),
        (7, 8, 4, 2, 300633),
        (7, 8, 7, 3, 304269),
    ]:
        assert floors["m", q, u, u + 1, 6, t, b] == g
    for key, goal in {
        ("o", 5, 5, 4, 4, 4): 335,
        ("s", 5, 10, 8, 5, 4): 76460,
        ("m", 5, 10, 8, 5, 6, 3): 95660,
        ("s", 5, 10, 9, 6, 4): 56916,
        ("m", 5, 10, 9, 6, 6, 3): 73766,
        ("b", 5, 10, 10, 6, 2): 33084,
        ("m", 5, 10, 10, 6, 3, 3): 34362,
        ("m", 5, 10, 10, 6, 6, 4): 40379,
        ("m", 7, 10, 8, 4, 6, 4): 14008098,
        ("m", 7, 10, 10, 6, 8, 4): 9068359,
        ("b", 5, 11, 11, 6, 1): 100564,
        ("b", 5, 11, 11, 7, 2): 122716,
        ("m", 5, 8, 9, 7, 0, 0): 4929,
        ("m", 5, 8, 9, 7, 3, 1): 3916,
        ("m", 5, 8, 9, 7, 5, 2): 3762,
        ("m", 5, 11, 11, 7, 4, 3): 113972,
        ("m", 5, 11, 11, 7, 7, 4): 124953,
        ("a", 7, 11, 11, 6, 4): 41156985,
        ("m", 7, 11, 11, 6, 8, 5): 43474225,
        ("a", 8, 11, 11, 6, 7): 318163461,
        ("a", 8, 11, 11, 6, 8): 317226447,
        ("s", 9, 11, 11, 6, 8): 1800858418,
        ("s", 11, 11, 11, 6, 8): 30396721095,
        ("s", 13, 11, 11, 6, 8): 281935763736,
        ("s", 16, 11, 11, 6, 8): 4040891386331,
    }.items():
        assert floors[key] == goal, (key, floors[key], goal)
    assert 36 * 2768 == 99648 > target(5, 11)
    assert [4 * target(5, 10 - u) * g for u, g in [(5, 143), (6, 425), (7, 1064)]] == [
        109824,
        108800,
        102144,
    ]
    assert [4 * target(5, 9 - u) * g for u, g in [(5, 143), (6, 355), (7, 1064)]] == [
        36608,
        34080,
        34048,
    ]


# ========================================================================
# Independent certificate checks using supports of tight rows and columns
# ========================================================================

FIELDS = (5, 7, 9, 11, 13)


def symbol_transform(m, j, w, a):
    # In the support support_certificates the final parameter is the alphabet size minus one.
    return K(a + 1, m, j, w)


def partitions_of_weight(b, q, u=None):
    if u is None:
        u = b
    if q == 0:
        if b == 0:
            yield ()
        return
    for x in range(min(b, u), -1, -1):
        for p in partitions_of_weight(b - x, q - 1, x):
            yield (x,) + p


def plus(q, x, y):
    # These profiles use addition only. F9 is represented in an F3-basis.
    if q == 9:
        return (x % 3 + y % 3) % 3 + 3 * ((x // 3 + y // 3) % 3)
    return (x + y) % q


@lru_cache(None)
def block(q, kind):
    if kind.isdigit():
        b = int(kind)
        return sorted({tuple(sorted(b - x for x in p)) for p in partitions_of_weight(b, q)})
    assert kind in ("D", "S", "P")

    def add(x, y):
        return plus(q, x, y)

    if kind == "D":
        base = [(add(u, v), u, u, v, v) for u, v in product(range(q), repeat=2)]
        free = (0, 2, 4)
    else:
        assert q == 5
        if kind == "S":
            base = [
                (add(add(u, v), w), u, u, v, v, w, w) for u, v, w in product(range(q), repeat=3)
            ]
            free = (0, 2, 4, 6)
        else:
            base = [
                (add(u, v), u, u, add(v, w), v, w, w) for u, v, w in product(range(q), repeat=3)
            ]
            free = (0, 2, 3, 6)
    # All coordinates off 'free' are independent private pivots.
    return sorted(
        {
            tuple(
                sorted(
                    sum(x != 0 for x in word)
                    + sum((add(word[i], s) != 0) - (word[i] != 0) for i, s in zip(free, z))
                    for word in base
                )
            )
            for z in product(range(q), repeat=len(free))
        }
    )


@lru_cache(None)
def profiles(q, mark):
    P = [(0,)]
    for kind in mark:
        P = sorted({tuple(sorted(i + j for i in t for j in s)) for t in P for s in block(q, kind)})
    return P


def profile_system(r, h, dist, t, q, mark, wt):
    # Records of a quotient line. Compress histograms before generating rows.
    a = q - 1
    m = r + h
    b = sum(5 if z == "D" else 7 if z in "SP" else int(z) for z in mark)
    P = profiles(q, mark)
    H = P[0]
    assert H[0] == 0 and H.count(0) == 1
    types = [(tuple(Counter(p).items()), j) for p in P for j in range(m - b + 1) if p[0] + j >= wt]
    rows = []

    def row(n, f, v=0, eq=False):
        values = [[f(i, j) for i in range(b + 1)] for j in range(m - b + 1)]
        z = [a * sum(values[j][i] * l for i, l in p) for p, j in types]
        rhs = v - sum(values[0][i] for i in H)
        if any(z):
            rows.append((n, z, rhs))
            if eq:
                rows.append(("-" + n, [-x for x in z], -rhs))

    row("T", lambda i, j: 1, q**h, True)
    if t:
        row("tri", lambda i, j: int(i + j == 3), a * t)
    for l in range(1, m + 1):
        for x in range(max(0, l - (m - b)), min(l, b) + 1):
            y = l - x
            row(
                "K%d,%d" % (x, y),
                lambda i, j: -symbol_transform(b, x, i, a) * symbol_transform(m - b, y, j, a),
                0,
                l < dist,
            )
    loss = [0] + [a ** (m - 2 * (w // 2)) for w in range(1, m + 1)]
    c = [sum(loss[i + j] * l for i, l in p) for p, j in types]
    assert sum(loss[i] for i in H) % a == 0
    return c, rows, a**m - sum(loss[i] for i in H) // a


def cases():
    # (q,r,h,d,triangle cap,mark,minimum relation weight,target)
    for q in FIELDS:
        a = q - 1

        def case(r, h, d, t, mark="", wt=3, goal=None):
            if goal is None:
                goal = a ** (r - h) * target(q, h)
            return (q, r, h, d, t, mark, wt, goal)

        for r in (6, 7, 8):
            yield case(r, 4, 3, 4, goal=a ** (r - 4) * (q - 2) ** 2 * target(q, 2))
        for r in range(4, 10):
            for h in range(4, min(r, 6) + 1):
                if (r, h) != (8, 6):
                    yield case(r, h, 5, h)
        for t, M in [(3, ""), (4, "3"), (5, "33")]:
            yield case(7, 7, 5, t, M)
        for t, M in [(3, ""), (4, "3")]:
            yield case(8, 6, 4, t, M, goal=a * a * (q - 2) ** 2 * target(q, 4))
        for t, M in [(4, ""), (5, "3")]:
            yield case(8, 7, 5, t, M)
        for r, d in [(8, 5), (9, 6)]:
            for w, M in [(4, "4"), (5, "5"), (6, "")]:
                yield case(r, r, d, 0, M, w)
        for t, M in [(1, "3"), (3, "33"), (6, "333")]:
            yield case(8, 8, 5, t, M)
        if q == 5:
            for t, M in [(3, "D"), (4, "D3"), (4, "S"), (4, "P")]:
                yield case(8, 8, 5, t, M)
        else:
            for M in ["D", "33"]:
                yield case(8, 8, 5, 4, M)
        for t, M in [(2, "3"), (4, "33"), (4, "D"), (7, "333")]:
            yield case(9, 9, 6, t, M)
        yield case(9, 7, 5, 3)
        yield case(9, 8, 6, 3)
    # Quotients by maximal nonspanning dense sets over five, inside guarantee 4 T_(k-1).
    for k, t, M in [
        (3, 0, ""),
        (3, 3, "3"),
        (3, 6, "333"),
        (4, 0, ""),
        (4, 4, "3"),
        (5, 0, ""),
    ]:
        yield (5, 10 - k, 11 - k, 6, t, M, 3 if t else 4, F(32768, 4 * target(5, k - 1)))
    for q, t, M in [(5, 3, "333"), (5, 6, "3333"), (7, 8, "3333")]:
        yield (q, 10, 10, 6, t, M, 3, target(q, 10))


def pairs(g):
    # Weights of two rows in one orientation, then of the four nontrivial sums.
    for h in range(g - 1, 11):
        for i in range(h, 11):
            for L in range(max(3, i), min(h + i, 10) + 1):
                for p in partitions_of_weight(h + i - L, 4):
                    w = tuple(L - x for x in p)
                    if w[0] >= g - 2:
                        yield h, i, w


def two_bases(q, t):
    n = 10
    a = q - 1
    typ = [(i, j) for i in range(1, 11) for j in range(i, 11) if i + j >= 3]
    rows = []

    def row(name, f, b, eq=False):
        v = [f(i, j) + f(j, i) for i, j in typ]
        rows.append((name, v, b))
        if eq:
            rows.append(("-" + name, [-x for x in v], -b))

    for i in range(1, 11):
        row("B%d" % i, lambda x, y: int(x == i), 2 * comb(n, i) * a ** (i - 1), True)
    row("tri", lambda x, y: int(x + y == 3), 2 * t)
    for l in range(2, 21):
        for i in range(max(1, l - n), l // 2 + 1):
            j = l - i
            row(
                "K%d,%d" % (i, j),
                lambda x, y: -a * symbol_transform(n, i, x, a) * symbol_transform(n, j, y, a),
                2 * symbol_transform(n, i, 0, a) * symbol_transform(n, j, 0, a),
                l < 6,
            )
    c = [a ** (20 - 2 * ((i + j) // 2)) for i, j in typ]
    if q != 5:
        return c, rows, a**20
    for side, g in enumerate((3, 6)):
        ps = list(pairs(g))
        old = len(c)
        c.extend([0] * len(ps))
        rows = [(s, r + [0] * len(ps), b) for s, r, b in rows]
        for i in (1, 2):
            for j in range(g - i, 11):
                # The two orientations are added, also on the diagonal.
                if side == 0:
                    v = [int((x, y) == (i, j)) + int((y, x) == (i, j)) for x, y in typ]
                    const = 0
                else:
                    v = [
                        symbol_transform(n, i, x, 4) * symbol_transform(n, j, y, 4)
                        + symbol_transform(n, i, y, 4) * symbol_transform(n, j, x, 4)
                        for x, y in typ
                    ]
                    const = symbol_transform(n, i, 0, 4) * symbol_transform(n, j, 0, 4) // 2
                mul = 9 if i == 1 else 1
                z = [mul * x for x in v] + [0] * (old - len(v))
                z += [-((h == j) + (k == j) if i == 1 else w.count(j)) for h, k, w in ps]
                name = "P%d,%d,%d" % (side, i, j)
                rows.append((name, z, -mul * const))
                rows.append(("-" + name, [-x for x in z], mul * const))
        if side == 0:
            for u, k in [(3, 2), (4, 5), (5, 6)]:
                z = [0] * old + [k * ((h <= u) + (i <= u)) - 9 * (i <= u) for h, i, w in ps]
                rows.append(("J%d" % u, z, 9 * k * (k + 1)))
    return c, rows, a**20


def systems():
    for q, r, h, d, t, M, w, G in cases():
        yield (q, r, h, d, t, M, w), profile_system(r, h, d, t, q, M, w), q**h, G
    for q, t in [(5, 2), (7, 6), (9, 10), (11, 10), (13, 10)]:
        yield ("split", q, t), two_bases(q, t), q**10, target(q, 10)


def linear(A):
    n = len(A)
    for j in range(n):
        k = next(i for i in range(j, n) if A[i][j])
        A[k], A[j] = A[j], A[k]
        a = A[j]
        for i in range(j + 1, n):
            b = A[i]
            if not b[j]:
                continue
            w = [b[t] * a[j] - a[t] * b[j] for t in range(j, n + 1)]
            g = gcd(*w)
            A[i] = [0] * j + [s // g for s in w]
    x = [0] * n
    for i in reversed(range(n)):
        x[i] = F(A[i][-1] - sum(A[i][j] * x[j] for j in range(i + 1, n)), A[i][i])
    return x


def support_certificates():
    seen = set()
    contradictions = cols = 0
    for key, (c, R, U), Q, G in systems():
        assert key not in seen
        seen.add(key)
        cols += len(c)
        assert all(len(row) == len(c) for name, row, b in R)
        I, J = WITNESS[key]
        if I == "X":
            y = J
            scale = 0
            contradictions += 1
        else:
            assert len(I) == len(J)
            rat = linear([[R[j][1][i] for j in J] + [c[i]] for i in I])
            scale = lcm(*(v.denominator for v in rat))
            y = []
            for j, v in zip(J, rat):
                if v < 0:
                    name = R[j][0]
                    opp = name[1:] if name.startswith("-") else "-" + name
                    k = next(k for k, r in enumerate(R) if r[0] == opp)
                    assert R[k][1] == [-s for s in R[j][1]] and R[k][2] == -R[j][2]
                    j, v = k, -v
                y.append((j, int(v * scale)))
        assert all(v >= 0 and type(v) == int for j, v in y)
        for i, u in enumerate(c):
            assert sum(v * R[j][1][i] for j, v in y) >= scale * u, (key, i)
        rhs = sum(v * R[j][2] for j, v in y)
        if not scale:
            assert rhs < 0, key
        else:
            value = F(U * scale - rhs, Q * scale)
            assert value >= G, (key, value, G)
            if key == ("split", 5, 2):
                assert len(c) == 934 and len(R) == 149
                assert value == F(124538594954909756, 3764263671875)
            if key[:3] == (5, 5, 6):
                assert value >= 143
            if key[0] == "split" or key[1] < key[2] or key[1:3] == (10, 10):
                print("  ", key, "integer part", int(value), "goal", G)
    assert seen == set(WITNESS) and len(seen) == 221 and contradictions == 9
    assert cols == 8266
    print("LP systems", len(seen), "contradictions", contradictions, "columns", cols)
    return len(seen), cols


# ========================================================================
# Weighted event packings on five labels
# ========================================================================

# Blocked pair masks / blocked triple masks / events of weight 1 / weight 1/2.
# A three-digit event ijk means i=j and i!=k at the forbidden levels.
PACK = [
    "/012 034/013 14 24/03 234 231 032 041 124 13 134 024 34",
    "01/012 013 014/123 034 341 13 241 023 14 234 042/",
    "01/012 034/124 231 143 04 024 24 032 13/",
    "01/012 234/12 231 13 14/034 341 04 041 032 241 023 024",
    "01 23/012 013 014/123 034 241 341 04 13 14 024/",
    "01 23/012 013 234/123 034 241 341 04 13 14 024/",
    "01 23/014 234/034 341 13 24 14 023 124 042/",
    "01 23/024/12 034 341 04 13 021 14/",
    "01 12/012 013 014/13 341 023 042 24 034 234 14/",
    "01 12/012 013 124/13 341 023 042 24 034 234 14/",
    "01 12/012 034/134 14 023 34 03 24 234/",
    "01 12/012 134/13 14 023 042 031 24 234/",
    "01 12 23/012 014 123/14 134 34 03 24 043 024/",
    "01 12 23/012 123 124/14 134 34 03 24 043 024/",
    "01 02 03/012 013 014 023/14 134 231 124 24 342 04/",
    "01 12 34/012 013 014/134 24 23 02 032 14 042/",
    "01 12 34/012 034 134/14 04 24 234 024 032 130/",
    "01 12 23 34/012 123 234/13 14 04 24 031 024/",
    "01 02 03 34/012 013 023 034/14 124 23 24 132 04/",
    "01 02 03 04/012 013 014 023 024 034/142 134 23 123 24 342/",
    "01/012 013 014 234/12 034 231 13 241 023 14 042/",
    "01/023 124/23 243 04 13 341 14 024/",
    "01 23/012 013 014 234/123 034 241 341 04 13 14 024/",
    "01 23/012 034/12 241 341 03 023 14 13/",
    "01 23/024 134/12 342/034 04 03 13 02 021 14 24",
    "01 12/012 013 014 234/13 341 023 23 04 034 14/",
    "01 12 23/012 014 123 234/14 134 34 03 24 043 024/",
    "01 12 23/012 034 123 124/13 14 04 031 24 024/",
    "01 12 34/012 013 014 234/134 24 23 02 032 14 042/",
    "01 12 34/012 034 134 234/132 14 023 23 042 24 031/",
    "01 12 34/012 013 124/024 24 23 04 032 14 134/",
    "01 12 23 34/012 014 123 234/13 14 04 24 031 024/",
    "01 12 23 34/012 034 123 234/13 14 04 24 031 024/",
]


def partitions(n):
    if not n:
        yield ()
        return
    for p in partitions(n - 1):
        for t in range(max(p, default=-1) + 2):
            yield p + (t,)


def collision(strong):
    V = range(5)

    def mask(s):
        return sum(1 << i for i in s)

    def parse(s):
        return [tuple(map(int, w)) for w in s.split()]

    def masks(s):
        return frozenset(mask(x) for x in parse(s))

    e2 = {mask(x) for x in combinations(V, 2)}
    e3 = {mask(x) for x in combinations(V, 3)}
    patterns = {}
    assert sum(1 for p in partitions(5)) == 52
    for line in PACK:
        a, b, c, d = line.split("/")
        E, H = masks(a), masks(b)
        assert E <= e2 and H <= e3
        ev = [(x, 2) for x in parse(c)] + [(x, 1) for x in parse(d)]
        for x, u in ev:
            assert len(set(x)) == len(x) and len(x) in (2, 3) and set(x) <= set(V)
            assert mask(x[:2]) not in E and mask(x) not in H
        for p in partitions(5):
            assert sum(
                u for x, u in ev if p[x[0]] == p[x[1]] and (len(x) == 2 or p[x[2]] != p[x[0]])
            ) <= 2 * (4 - max(p))
        f = sum(u for x, u in ev if len(x) == 2)
        g = sum(u for x, u in ev if len(x) == 3)
        if not strong and 3 * f + 2 * g < 32:
            assert len(E) == 4 and any(all((1 << i) & x for x in E) for i in V)
        if strong and len(E) < 4 and (4 * f + 3 * g < 48 or 3 * f + 2 * g < 32):
            continue
        for q in (7, 9, 11, 13):
            assert f * F(q - 3, q - 2) + g * F(q - 3, q - 1) >= 8
            assert f * F(q - 2, q - 1) + g * F(q - 3, q - 1) >= 8
        for p in permutations(V):

            def perm(A):
                return frozenset(mask(p[i] for i in V if x >> i & 1) for x in A)

            patterns.setdefault(perm(E), []).append(perm(H))
    # Every forest is represented. Exhaust all triple choices modulo
    # permutations of its vertices, requiring closure under union/intersection.
    all_sets = [set(x) for k in range(11) for x in combinations(e3, k)]
    checked = set()
    for k in range(5):
        for E0 in combinations(e2, k):
            E = frozenset(E0)
            if any(sum(x & s == x for x in E) >= bin(s).count("1") for s in range(1, 32)):
                continue
            assert E in patterns
            if E in checked:
                continue
            for p in permutations(V):
                checked.add(perm(E))
            for H in all_sets:
                U = E | H
                while True:
                    add = {x | y for x in U for y in U if x & y and (strong or (x | y) != 31)}
                    add |= {x & y for x in U for y in U if x & y and (strong or (x | y) != 31)}
                    if any(x in e2 - E or x in e3 - H for x in add):
                        break
                    if add <= U:
                        assert any(H <= T for T in patterns[E]), (E, H)
                        break
                    U = U | add
    assert len(checked) == 291
    print("Five-label event bounds, closure", "full" if strong else "proper")


def lowcuts():
    for q in FIELDS:
        a = q - 1
        assert a**4 - a * a - q >= q * q * (q - 2) ** 2
        for h in range(3, 11):
            T = lambda j: target(q, j)
            assert (q - 4) * a * a * T(h - 3) + 3 * T(h - 2) >= T(h)
            if h % 2 == 0:
                assert (q - 4) * a * a * T(h - 3) + 2 * T(h - 2) >= T(h)
            if h % 2 and h >= 5:
                assert (q - 4) * a * a * (q - 2) ** 2 * T(h - 5) + 2 * T(h - 2) >= T(h)
        assert (q - 3) * a**3 * T(4) + 2 * a * T(5) >= a * a * (q - 2) ** 2 * T(4)
        assert T(9) - (q - 5) * a**3 * T(5) == 4 * a * a * T(5)
        assert F(a * T(6), a * a * T(5)) == F(q - 3, q - 2)
        assert F(T(7), a * a * T(5)) == F(q - 3, a)
        for h in (8, 9, 10):
            scale = a * a * T(h - 4)
            assert T(h) - (q - 5) * a**3 * T(h - 4) == 4 * scale
            assert F(a * T(h - 3), scale) == (F(q - 3, q - 2) if h % 2 else F(q - 2, a))
            assert F(T(h - 2), scale) == F(q - 3, a)


# ========================================================================
# Linear and polynomial field thresholds
# ========================================================================


@lru_cache(None)
def U(n, j):
    return sum(
        (2 - int(2 * i == j)) * comb(n, i) * comb(j - 1, i - 1) for i in range(1, j // 2 + 1)
    )


def finite(n, q):
    a = q - 1
    p = F(a, q)
    R = p ** (2 * n - 2)
    if q >= 2 * n and n <= 8:
        return (
            a ** (2 * n)
            - q**n * target(q, n)
            - (n - 1) * a ** (2 * n - 2)
            - q**2 * a ** (2 * n - 4)
            - sum(U(n, j) * q ** (2 * n - 2 * (j // 2)) for j in range(4, n + 2))
            >= 0
        )
    u = F(3 * n, 2) + F(n, a)
    if R - F(10 * n, q**2) - F(2 * n * n, q**3) < 0:
        for s in range(2 * n - 2):
            if 1 - F(s, q) + F(max(0, comb(s, 2) - 10 * n), q**2) * (1 - F(s - 2, 3 * q)) < 0:
                return False

    def B(t):
        return 2 * n - t + comb(t, 2) + 2 * t * (n - t) + 4 * comb(n - t, 2) + 4 * comb(n, 2)

    L = R * (n // 2 - u * u / (2 * a * a) + 1 - 1 / (p * p))
    short = max(F(B(t), q**2) - (n - t) * R for t in range(n + 1))
    tail = sum(
        F(U(n, j) * (max(1, 2 * n - j + 1 - q) if j % 2 == 0 else 1), q ** (2 * (j // 2) - 2))
        for j in range(6, n + 2)
    )
    return L > short + tail


def ranges():
    # Linear estimates or the stronger downward-closed estimate at q>=2n.
    for q, stop in ((32, 23), (64, 57), (128, 128)):
        for n in range(4, stop + 1):
            assert finite(n, q)
    # Use exact forward differences for small n and the residual tests from rank nine.
    for n in range(4, 151):
        u = max(17, min(3 * n // 2, n + 10, max(n, 89)))
        if n <= 10:

            def polynomial(q):
                a = q - 1
                return (
                    a ** (2 * n)
                    - q**n * target(q, n)
                    - (n - 1) * a ** (2 * n - 2)
                    - q * q * a ** (2 * n - 4)
                    - sum(U(n, j) * q ** (2 * n - 2 * (j // 2)) for j in range(4, n + 2))
                )

            start = 17 if n <= 8 else 32
            z = [polynomial(q) for q in range(start, start + 2 * n + 2)]
            while len(z) > 1:
                assert z[0] >= 0
                z = [v - u0 for u0, v in zip(z, z[1:])]
            assert not z[0]
        qodd = u + int(u % 2 == 0)
        assert finite(n, qodd)
        assert finite(n, 2 ** max(5, (u - 1).bit_length()))
    print("Linear range checks passed, including even thresholds")


def exp_bounds(t):
    # Positive Taylor series with a geometric majorant on omitted terms
    assert 0 <= t <= 10
    scale = F(1)
    val = F(1)
    for j in range(1, 65):
        scale *= t / j
        val += scale
    return val, val + scale * t / (65 - t)


def projection():
    C = 125000
    assert C == 50**3
    assert all(min(3 * n // 2, n + 10, max(n, 89)) ** 3 <= C * n * n for n in range(1, C + 1))
    assert F(1, 24) - F(1, C) > F(1, 25)
    assert F(74**2, C) < F(3, 10) ** 2
    assert exp_bounds(F(3, 10))[1] < F(3, 2)
    assert (1 + F(C, 12)) / (C - 1) < F(9, 100)
    assert exp_bounds(F(50, C - 1))[1] < F(1001, 1000)

    def e(t):
        return exp_bounds(F(t))[1]

    def inv(t):
        return 1 / exp_bounds(F(t))[0]

    small = F(9, 100)
    # Upper bounds at the start of each pair of lengths, followed by
    # a geometric envelope. The adjacent pair grows by at most 8 exp(2)/C.
    ratio = 8 * e(2) / C
    assert ratio < F(1, 2000)
    for t, cap, tail in [(small, F(55, 1000), F(86, 1000)), (1, F(36, 100), F(34, 10))]:
        first = 12 * ((1 + 150 * 3) * e(2 * t) + (F(150, C) + 16) * e(3 * t)) / C
        assert first / (1 - ratio) < cap
        first = 48 * (151 * e(4 * t) + (F(150, C) + 4) * e(5 * t)) / C
        assert first / (1 - ratio) < tail
    A = F(107, 100)
    assert F(1001, 1000) + A * F(55, 1000) < A
    assert A * e(2 * small) + inv(5) < F(129, 100)
    assert A * F(55, 1000) * e(3 * small) + F(36, 100) * inv(4) < 1
    assert A * F(86, 1000) + F(34, 10) * inv(7) < F(96, 1000)
    assert 1 + F(6 * 25 + 2 * 25**2 + 1 + 1800, C) < F(1026, 1000)
    assert F(1250, C) * F(1001, 1000) < F(11, 1000)
    assert F(1001, 1000) * (F(129, 100) * F(1026, 1000) + F(96, 1000)) + F(11, 1000) < F(145, 100)
    assert F(3, 2) - F(9, C) > F(149, 100)
    for L, c in [(21, 1), (24, F(1, 2))]:
        assert exp_bounds(F(L, 3))[0] * c > 50 * L
    print("Projection constants and logarithmic crossovers passed")


# ========================================================================
# Projective orbits and exact finite convolutions over the field of order five
# ========================================================================

# Projective arithmetic. Vectors use base-five digits. hp[x] is the bit
# mask of incident planes, indexed by projective normal.
digits = [tuple((i // 5**k % 5 for k in range(4))) for i in range(625)]
B = (1, 5, 25, 125)


def code(x):
    return sum((y % 5 * p for (y, p) in zip(x, B)))


def times(x, s):
    return code((a * s for a in digits[x]))


mu = [[times(x, s) for s in range(5)] for x in range(625)]
pr = [min(r[1:]) for r in mu]
R = [x for x in range(1, 625) if pr[x] == x]
hp = {
    x: sum(
        (
            1 << i
            for (i, y) in enumerate(R)
            if sum((a * b for (a, b) in zip(digits[x], digits[y]))) % 5 == 0
        )
    )
    for x in R
}
diag = [
    [pr[code((x * y for (x, y) in zip(digits[i], (1,) + a)))] for i in range(625)]
    for a in product(range(1, 5), repeat=3)
]
pc = int.bit_count if hasattr(int, "bit_count") else lambda x: bin(x).count("1")


def desc(A, nw=None):
    # layers[j] marks the planes incident with at least j selected points.
    layers = [(1 << 156) - 1] + [0] * 7
    for x in A:
        p = hp[x]
        for j in range(7, 0, -1):
            layers[j] |= layers[j - 1] & p
    if layers[7]:
        return None
    s3, s4, s5, s6 = layers[3:7]
    ds = {}
    for x in A:
        h = hp[x]
        ds[x] = (pc(h & s6), pc(h & s5), pc(h & s4), pc(h & s3))
    vals = tuple(sorted(ds.values()))
    if nw is not None and ds[nw] != vals[-1]:
        return None
    return (vals, ds)


@lru_cache(None)
def pivot_map(k, pivot):
    """v -> v - (v_k / pivot_k) (pivot - e_k), over the field of order five."""
    u = digits[pivot]
    inv = pow(u[k], -1, 5)
    delta = [[((int(j == k) - u[j]) * inv * t) % 5 for j in range(4)] for t in range(5)]
    return tuple(sum(((x + y) % 5) * b for x, y, b in zip(v, delta[v[k]], B)) for v in digits)


@lru_cache(None)
def read_axes(rows):
    return tuple(pr[sum(v[k] * B[t] for t, k in enumerate(rows))] for v in digits)


def normalize(A, order):
    # Map the first independent basis in the given order to the coordinate rays.
    cols = list(A)
    piv, rows = [], []
    for i in order:
        for k, v in enumerate(digits[cols[i]]):
            if v and k not in rows:
                piv.append(i)
                rows.append(k)
                action = pivot_map(k, cols[i])
                cols = [action[u] for u in cols]
                break
        if len(piv) == 4:
            read = read_axes(tuple(rows))
            return tuple(piv), tuple(read[u] for u in cols)
    return None


def equiv(A, ds, G, gs):
    c = Counter(ds.values())
    I, V = normalize(A, sorted(range(len(A)), key=lambda i: (c[ds[A[i]]], ds[A[i]])))
    pos = [[i for (i, x) in enumerate(G) if gs[x] == ds[A[t]]] for t in I]
    cand = None
    for J in product(*pos):
        if len(set(J)) < 4:
            continue
        T = normalize(G, J)
        if T:
            if cand is None:
                cand = {tuple(sorted((d[v] for v in V))) for d in diag}
            if tuple(sorted(T[1])) in cand:
                return True
    return False


def orbits(stop=9):
    prev = [B]
    for n in range(5, stop + 1):
        D = {}
        count = 0
        for old in prev:
            for x in R:
                if x in old:
                    continue
                A = old + (x,)
                descA = desc(A, x)
                if descA is None:
                    continue
                key, ds = descA
                L = D.setdefault(key, [])
                if not any((equiv(A, ds, G, gs) for (G, gs) in L)):
                    L.append((A, ds))
                    count += 1
        prev = [G for L in D.values() for (G, gs) in L]
        assert count == [3, 12, 58, 438, 4664][n - 5]
    return prev


# For 9 or 10 columns, each intermediate entry is at most 3^(n-4)
# (choose a basis of the prefix; its nullity is at most n-4).
# Tests of a digit threshold use a spare high bit in each base-b digit.
def pack(n):
    bits = 1 + (3 ** (n - 4)).bit_length()
    b = 1 << bits
    u = (b**625 - 1) // (b - 1)

    def lperm(i):
        k = 5**i
        return [
            (
                bits * k * j,
                bits * k * (5 - j),
                sum((b - 1 << bits * t for t in range(625) if t // k % 5 >= 5 - j)),
            )
            for j in range(5)
        ]

    ax = [lperm(i) for i in range(4)]
    tab = {x: [ax[i][t] for (i, t) in enumerate(digits[x]) if t] for x in R}

    def test(A, m):
        if A[:4] != B:
            A = normalize(A, range(n))[1]
        assert set(B) <= set(A)
        X = [1]
        pre = ((1 << bits - 1) - m) * u
        sentinel = u << bits - 1
        for k, v in enumerate(sorted(A, key=lambda i: -len(tab[i]))):
            Y = []
            data = tab[v]
            assert k < n - 1 or len(data) == 1
            if len(data) == 1:
                a, c, h = data[0]
                for x in X:
                    t = x & h
                    y = (x ^ t) << a | t >> c
                    t = y & h
                    z = (y ^ t) << a | t >> c
                    f = x + y + z
                    if k == n - 1:
                        if f + pre & sentinel != sentinel:
                            return False
                    else:
                        Y.append(f)
                    if k:
                        t = z & h
                        l = (z ^ t) << a | t >> c
                        t = l & h
                        r = (l ^ t) << a | t >> c
                        g = x + z + r
                        if k == n - 1:
                            if g + pre & sentinel != sentinel:
                                return False
                        else:
                            Y.append(g)
            else:
                for x in X:
                    y = x
                    for a, c, h in data:
                        t = y & h
                        y = (y ^ t) << a | t >> c
                    z = y
                    for a, c, h in data:
                        t = z & h
                        z = (z ^ t) << a | t >> c
                    Y.append(x + y + z)
                    if k:
                        l = z
                        for a, c, h in data:
                            t = l & h
                            l = (l ^ t) << a | t >> c
                        r = l
                        for a, c, h in data:
                            t = r & h
                            r = (r ^ t) << a | t >> c
                        Y.append(x + z + r)
            X = Y
        return True

    return test


def check4(C, pool):
    # Retain every extension for which signatures alone cannot certify a good deletion.
    blocks = [C[i : i + 64] for i in range(0, len(C), 64)]
    results = map(low_nine_sets, blocks) if pool is None else pool.map(low_nine_sets, blocks)
    F = [G for part in results for G in part]
    assert len(F) == 196
    keys = {desc(A)[0] for A in F}
    u = pack(10)
    cnt = 0
    for G in F:
        for x in R:
            if x in G:
                continue
            A = G + (x,)
            if desc(A) is None:
                continue
            if all((desc(A[:i] + A[i + 1 :])[0] in keys for i in range(9))):
                cnt += 1
                assert u(A, 30), A
    assert cnt == 43
    print("PG(3,5): 4664 representatives, 196 low minima, 43 extensions")


def orbs(M, H, n):
    # Rank three. The fourth axis used in normalize is a dummy coordinate.
    B = (1, 5, 25)
    R3 = R[:31]
    masks = {i: hp[i] & (1 << 31) - 1 for i in R3}

    def make(a):
        if max(Counter(a).values()) > M:
            return
        lays = [(1 << 31) - 1] + [0] * (H + 1)
        for x in a:
            t = masks[x]
            for k in range(H + 1, 0, -1):
                lays[k] |= lays[k - 1] & t
        if lays[-1]:
            return
        ds = {x: tuple((pc(masks[x] & t) for t in lays[2:-1])) for x in a}
        return tuple(sorted((ds[x] for x in a)))

    def equiv(a, b):
        if a == b:
            return True
        st = {tuple(sorted((g[x] for x in a))) for g in diag[::4]}
        for rot in permutations(sorted(set(b)), 3):
            res = normalize(rot + (125,) + b, range(4))
            if res and tuple(sorted(res[1][4:])) in st:
                return True
        return False

    prev = [B]
    for i in range(4, n + 1):
        D = {}
        for a in prev:
            for x in R3:
                b = tuple(sorted(a + (x,)))
                k = make(b)
                if k is None:
                    continue
                l = D.setdefault(k, [])
                if not any((equiv(c, b) for c in l)):
                    l.append(b)
        prev = [b for L in D.values() for b in L]
        yield (i, prev)


def mixed_test(r, n, threshold):
    # Same digit packing, including all four-letter sets up to translation.
    # A prefix has nullity at most n-r and at most 4^(n-r) representations.
    bits = 2 * (n - r) + 2
    m = 5**r
    b = 1 << bits
    unit = (b**m - 1) // (b - 1)
    high = unit << (bits - 1)
    offsets = [high - z * unit for z in threshold]

    def moves(v):
        for i, t in enumerate(digits[v]):
            if t:
                k = 5**i
                mask = sum((b - 1) << (j * bits) for j in range(m) if j // k % 5 >= 5 - t)
                yield bits * k * t, bits * k * (5 - t), mask

    tab = {v: list(moves(v)) for v in R if v < m}

    def check(A):
        assert len(A) == n
        states = [(1, 0)]
        for h, v in enumerate(A):
            more = []
            shifts = tab[v]
            for x, z in states:
                y = x
                for d, e, s in shifts:
                    t = y & s
                    y = ((y ^ t) << d) | (t >> e)
                u = y
                for d, e, s in shifts:
                    t = u & s
                    u = ((u ^ t) << d) | (t >> e)
                w = u
                for d, e, s in shifts:
                    t = w & s
                    w = ((w ^ t) << d) | (t >> e)
                l = w
                for d, e, s in shifts:
                    t = l & s
                    l = ((l ^ t) << d) | (t >> e)
                more.extend(((x + y + l, z), (x + u + w, z), (y + u + w + l, z + 1)))
            states = more
        return all(((x + offsets[z]) & high) == high for x, z in states)

    return check


def fibres():
    line = mixed_test(2, 5, [5 + 3 * z for z in range(6)])
    for A in combinations_with_replacement(R[:6], 5):
        if max(Counter(A).values()) <= 2:
            assert line(A)
    seven = mixed_test(3, 7, [6 + 4 * z for z in range(8)])
    eight = mixed_test(3, 8, [max(23 + 11 * z, 19 + 15 * z) for z in range(9)])
    for i, P in orbs(2, 5, 8):
        assert len(P) == [3, 8, 23, 57, 164][i - 4]
        if i == 7:
            s = [A for A in P if len(set(A)) == 7]
            assert len(s) == 21 and all(seven(A) for A in s)
        if i == 8:
            assert all(eight(A) for A in P)
    print("Mixed fibres in ranks 2 and 3")


def rank_checks():
    T = lambda n: target(5, n)
    assert T(9) == 12288 and T(10) == 32768 and T(11) == 98304
    assert 256 * 143 > T(10)
    assert 625 * 25 + 10 * 3 * 125 * 5 >= T(10)
    assert (24 * 625 + (4 * 7 * 4 + 6 * 3 * 2) * 125) >= T(10)
    # Integer supporting line through z=1 and z=2.
    assert all(90 * 4**z >= (80 + 40 * z) * 3**z for z in range(11))
    assert 625 * 160 >= 3 * T(10)
    assert 625 * 19 + 8 * 125 * 15 + 2 * 125 * 23 + 11 * 25 >= T(10)
    assert 3 * (400 * 23 + 2 * 80 * 11) >= T(10)
    assert 70 * 512 >= T(10)
    assert 20 * 4608 + 6 * 125 * 15 >= T(11)
    assert 20 * (3 * 4608) >= T(12)
    assert 500 * 64 * 9 >= T(12)
    assert 25 * 56 * 3 * 24 >= T(11)
    assert 25 * 56 * 64 + 19 * 7 * 125 >= T(11)
    assert 25 * 16 * 192 + 8 * 6 * 125 * 4 >= T(11)
    assert 25 * 18 * 192 + 6 * 6 * 125 * 4 >= T(11)
    assert min(4 * 56, 16 * 14, 56 * 4) == 224
    assert 224 * (400 * 3 + 2 * 80) >= 3 * T(11)
    assert min(F(T(n), 3**n) for n in range(1, 13)) == F(T(12), 3**12)


@lru_cache(None)
def nine_test():
    return pack(9)


def low_nine_sets(block):
    test = nine_test()
    return [a for a in block if not test(a, 10)]


# ========================================================================
# Numerical bounds, control examples and matrix regressions
# ========================================================================


def large():
    for n in range(9, 151):
        q = max(17, min(3 * n // 2, n + 10, max(n, 89)) | 1)
        a = q - 1
        R = F(a, q) ** (2 * n - 2)
        ub = F(3 * n, 2) + F(n, a)
        gap = (n // 2 - ub**2 / (2 * a * a) + 1 - F(q, a) ** 2) * R
        pos = min(
            1 - F(t, q) + F(max(0, comb(t, 2) - 10 * n), q * q) * (1 - F(t - 2, 3 * q))
            for t in range(2 * n - 2)
        )
        assert max(pos, R - F(10 * n, q * q) - F(2 * n * n, q**3)) >= 0, (n, q)
        short = max(
            F(
                2 * n - t + comb(t, 2) + 2 * t * (n - t) + 4 * comb(n - t, 2) + 4 * comb(n, 2),
                q * q,
            )
            - (n - t) * R
            for t in range(n + 1)
        )
        tail = sum(
            F(U(n, j) * (1 if j % 2 else max(1, 2 * n - j + 1 - q)), q ** (2 * (j // 2) - 2))
            for j in range(6, n + 2)
        )
        assert gap > short + tail, (n, q)
    assert F(128, 6 * 150) / (1 - F(1, 150)) < F(1, 6)
    assert F(75 - 2, 8) > 4 + F(8, 3) + F(1, 3)
    print("Finite large-field comparisons")


def section_regression():
    e = (1, 0, 0)
    f = (0, 1, 0)
    g = (0, 0, 1)
    W = (e, e, e, f, f, g, g)
    U = W + (e, (2, 0, 0))
    V = W + ((0, 1, 1), (1, 1, 1))
    b = (1, 1, 2, 0, 1, 0, 2, 4, 1)
    assert all(any(v) for v in U + V)

    def dot(x, y):
        return sum(u * v for u, v in zip(x, y)) % 5

    C = [
        [int(i == j) + sum(v[i] * u[j] for u, v in zip(U, V)) for j in range(3)] for i in range(3)
    ]
    det = (
        sum(
            C[0][i]
            * (C[1][(i + 1) % 3] * C[2][(i + 2) % 3] - C[1][(i + 2) % 3] * C[2][(i + 1) % 3])
            for i in range(3)
        )
        % 5
    )
    assert det == 4
    assert max(sum(dot(a, v) == 0 for v in V) for a in product(range(5), repeat=3) if any(a)) == 5
    assert {e, f, g} <= set(U) & set(V)
    assert max(Counter(V).values()) == 3
    A = [[int(i == j) + dot(U[i], V[j]) for j in range(9)] for i in range(9)]
    count = 0
    for x in product((1, 2, 3, 4), repeat=9):
        if all(dot(r, x) != c for r, c in zip(A, b)):
            count += 1
    k = 6
    old = (20 * 64 + 6 * 25 * 16) * 3 ** (k - 4)
    fixed = 20 * 64 * 3 ** (k - 4) + 6 * 25 * 16 * 3 ** (k - 6)
    assert (old, count, fixed, 512 * 3 ** (k - 3)) == (33120, 32770, 13920, 13824)
    assert old > count > fixed > 512 * 3 ** (k - 3)
    print(
        "Section regression: 4^9 inputs, det",
        det,
        "invalid estimate",
        old,
        "actual",
        count,
        "proved bound",
        fixed,
    )


def scalar_plane():
    # Unpacked convolution on F5 and F5^2, on all three-letter steps, plus
    # all four-letter cases for one dimension. A direction has two steps.
    def trans(r):
        m = 5**r
        return {
            (x, t): [
                sum(
                    (a + t * b) % 5 * 5**i
                    for i, (a, b) in enumerate(zip(digits[y][:r], digits[x][:r]))
                )
                for y in range(m)
            ]
            for x in R
            if x < m
            for t in range(1, 5)
        }

    tab = trans(1)

    def walk(a, u, t):
        steps = (0, 1, 4) if t == 1 else (0, 2, 3) if t == 2 else (1, 2, 3, 4)
        if t == 4:
            return [sum(a[j] for j in col) for col in zip(*(tab[u, s] for s in steps))]
        return [v + a[j] + a[k] for v, j, k in zip(a, tab[u, steps[1]], tab[u, steps[2]])]

    for n, expected in [
        (2, [1, 2, 3]),
        (3, [4, 6, 9, 12]),
        (4, [14, 20, 28, 38, 51]),
        (5, [45, 62, 85, 114, 153, 204]),
    ]:
        vals = [10**6] * (n + 1)
        for steps in combinations_with_replacement([1, 2, 4], n):
            a = [1, 0, 0, 0, 0]
            for t in steps:
                a = walk(a, 1, t)
            z = steps.count(4)
            vals[z] = min(vals[z], min(a))
        assert vals == expected
    tab = trans(2)
    steps = list(product(R[:6], (1, 2)))
    best = {}

    def visit(a, L, k):
        n = len(L)
        if n >= 4:
            shape = tuple(sorted(Counter(L).values(), reverse=True))
            best[shape] = min(best.get(shape, 10**6), min(a))
        if n < 7:
            for j in range(k, len(steps)):
                u, t = steps[j]
                if L.count(u) < 4:
                    visit(walk(a, u, t), L + (u,), j)

    visit([1] + [0] * 24, (), 0)
    for w, v in [
        ("22", 1),
        ("211", 1),
        ("1111", 1),
        ("221", 5),
        ("2111", 5),
        ("11111", 7),
        ("33", 16),
        ("321", 18),
        ("3111", 18),
        ("222", 23),
        ("2211", 20),
        ("21111", 24),
        ("111111", 27),
    ]:
        assert best[tuple(map(int, w))] == v, (w, v)
    assert min(v for p, v in best.items() if sum(p) == 7) == 56
    print("Scalar and projective line minima")


def rank_small():
    def f(d, n):
        s = min(d, n // 2)
        return 8**s * 3 ** (n - 2 * s)

    assert f(3, 8) == 4608 and target(5, 8) == 4096
    assert 26 >= f(1, 3)
    assert all(225 * f(d - 1, n - 5) >= f(d, n) for d in (2, 3) for n in (2 * d + 2, 2 * d + 3))
    assert 70 * 8 + 6 * 4 * 5 >= f(2, 6)
    assert 70 * 64 + 6 * 4 * 25 >= f(3, 8)
    for c, l in [(16, 8), (18, 6)]:
        assert c * 25 + l * 30 >= f(2, 6)
        assert c * 25 * 24 + 6 * l * 25 * 4 >= f(3, 9)
        assert c * 200 + l * 180 >= f(3, 8)
    assert (25 + 5) * 6 == 180 and 2 * 40 + 4 * 25 == 180
    assert 56 * 25 * 8 + 19 * 7 * 25 >= f(3, 9)
    assert min(56 * 80 + 19 * 15, 56 * 75 + 2 * 19 * 15) >= f(3, 8)
    assert 20 * 192 + 2 * 3 * 25 * 5 == 4590 and min(5 * 5, 4 * 3 * 5) > 18
    assert 125 * 21 + 200 * 10 >= f(3, 8)
    for m, c, l in [(7, 56, 19), (6, 18, 6), (8, 21, 10), (8, 23, 8)]:
        base = 23 if m == 8 else c
        for z in range(m + 1):
            assert base * 4**z > (c + l * z - 1) * 3**z
    # Algebraic inequalities for five disjoint bases. Bounds use
    # 1.618<phi<1.619, 1/phi<0.619, 2.236<sqrt(5)<2.237.
    assert 2236**2 < 5 * 10**6 < 2237**2
    lo = F(5 * 2236, 243000)
    hi = F(461, 10000)
    assert F(5 * 2237, 243000) < hi
    assert (F(1619, 1000) ** 6 + 2 * F(619, 1000) ** 5) / 243 < F(17, 10) * lo
    assert 20 * F(123, 3**10) < lo
    for k in range(1, 5):
        assert F(1, 20) ** (5 - k) <= (F(17 * k, 100)) ** 5
        assert (1 + 2 * hi) ** k - 1 - 3 * k * hi / 10 < 1 - F(8, 9) ** k
    print("Rank 0 to 3, and the five-basis bounds")


def effective():
    # Tiny degrees: initial forward differences after clearing denominators.
    for n in range(4, 9):

        def polynomial(q):
            a = q - 1
            return (
                a ** (2 * n)
                - q**n * target(q, n)
                - (n - 1) * a ** (2 * n - 2)
                - q * q * a ** (2 * n - 4)
                - sum(U(n, j) * q ** (2 * n - 2 * (j // 2)) for j in range(4, n + 2))
            )

        row = [polynomial(q) for q in range(17, 17 + 2 * n + 2)]
        while len(row) > 1:
            assert row[0] >= 0
            row = [b - a for a, b in zip(row, row[1:])]
        assert row == [0]
    # Rational endpoint bounds for L>=40. exp(40)>10^17 follows from
    # exp(1)>8/3. In the residual count we factor out L^3/n.
    n = 10**17
    assert F(8, 3) ** 40 > n and F(8, 3) ** 8 > 2500

    def residual(s, last):
        return sum(
            2 * b * comb(s + b, b - i) * F(40) ** (j - 3) * F(n) ** (i - j + 1)
            for j in range(2, last + 1)
            for b in (j, j + 1)
            for i in range(b // 2 + 1)
        )

    assert residual(66, 11) < 20000 and residual(3, 3) < 200
    assert F(20000 * 40**3, n) < F(1, 100)
    assert F(20000**6 * 40**15, 2500 * n**3) < F(1, 100)
    assert F(2 * 40**2 + 2 * 77 * 40, n) < F(1, 1000)
    short = sum(
        (2**j * F(n) ** (j // 2 - j + 2) + 2 ** (j + 1) * F(n) ** ((j + 1) // 2 - j + 2))
        * F(40) ** (j - 5)
        for j in range(4, 12)
    )
    assert short < 128
    assert 2 * 4**6 + 4 * 4**7 < 10**5
    assert F(10**5 * 40**5, 2500**2 * n) < F(1, 100)
    assert F(256, 2500) + F(1, 100) < F(1, 3)
    assert F(8 * 40**2 + 3, n) < F(1, 6)
    print("Forward differences and effective sublinear constants")


def controls():
    # A concrete extension-field test with i^2=-1 and x+3y encoding x+i*y.
    def mul(x, y):
        r, s = x % 3, x // 3
        t, u = y % 3, y // 3
        return (r * t - s * u) % 3 + 3 * ((r * u + s * t) % 3)

    assert plus(9, 1, 2) == 0 and plus(9, 3, 6) == 0
    for x in range(1, 9):
        assert {mul(x, y) for y in range(9)} == set(range(9))
        assert Counter(mul(x, y) % 3 for y in range(9)) == {0: 3, 1: 3, 2: 3}
    assert (
        sum(
            bool(plus(9, x, y) and plus(9, x, mul(2, y)))
            for x, y in product(range(1, 9), repeat=2)
        )
        == 48
    )
    assert len(list(pairs(3))) == 554 and len(list(pairs(6))) == 326
    assert [target(5, i) for i in range(1, 11)] == [
        3,
        8,
        24,
        64,
        192,
        512,
        1536,
        4096,
        12288,
        32768,
    ]
    assert target(9, 10) == 254803968
    print("F9 arithmetic, pair witnesses and endpoints")


def rank_ten_obstructions():
    # Feasible rational points for two weaker relaxations, with the same
    # constraint generators. Removing the pair rows leaves 54 weights.
    c, R, U = two_bases(5, 2)
    basic = (c[:54], [(name, v[:54], b) for name, v, b in R if name.lstrip("-")[0] in "BtK"], U)
    tests = [
        (
            profile_system(10, 10, 6, 0, 5, "5", 5),
            [
                0,
                1,
                3,
                9,
                11,
                18,
                19,
                20,
                21,
                22,
                23,
                30,
                32,
                33,
                35,
                44,
                49,
                56,
                57,
                58,
                59,
                60,
                61,
                62,
                77,
                84,
                85,
                86,
                87,
                88,
                89,
                90,
                91,
            ],
            [
                0,
                2,
                4,
                6,
                8,
                10,
                12,
                14,
                16,
                18,
                20,
                22,
                24,
                26,
                28,
                30,
                37,
                39,
                41,
                42,
                48,
                52,
                53,
                54,
                57,
                59,
                60,
                63,
                65,
                66,
                67,
                77,
                95,
            ],
            F(-47149598406305081757103282846928, 2278059256040806168310546875),
        ),
        (
            basic,
            [
                0,
                1,
                8,
                10,
                16,
                17,
                19,
                23,
                24,
                27,
                29,
                30,
                31,
                34,
                35,
                36,
                37,
                38,
                40,
                41,
                42,
                43,
                44,
                45,
                46,
                47,
                48,
                49,
                50,
                51,
                52,
                53,
            ],
            [
                0,
                2,
                4,
                6,
                8,
                10,
                12,
                14,
                16,
                18,
                20,
                21,
                23,
                25,
                27,
                29,
                31,
                36,
                37,
                38,
                39,
                40,
                41,
                43,
                44,
                47,
                48,
                52,
                53,
                55,
                56,
                69,
            ],
            F(280314183151956992, 18687470703125),
        ),
    ]
    for (c, R, U), I, J, value in tests:
        assert len(I) == len(J)
        x = linear([[R[j][1][i] for i in I] + [R[j][2]] for j in J])
        assert min(x) >= 0
        assert all(sum(u * r[i] for i, u in zip(I, x)) <= b for name, r, b in R)
        assert (U - sum(u * c[i] for i, u in zip(I, x))) / 5**10 == value < 32768
    print("Rank 10 | two feasible points for weaker inequalities")


# Geometry regressions over F_5. Labels are zero-based, coordinates first.
def reduce5(row, basis):
    # Each pivot row is normalized and vanishes at all preceding pivots.
    for j, pivot in basis:
        a = row[j]
        if a:
            row = tuple((x - a * y) % 5 for x, y in zip(row, pivot))
    return row


def insert5(basis, row):
    if len(basis) == len(row):
        return basis
    row = reduce5(row, basis)
    for j, a in enumerate(row):
        if a:
            inv = pow(a, -1, 5)
            return basis + ((j, tuple(inv * x % 5 for x in row)),)
    return basis


def basis5(rows):
    basis = ()
    for row in rows:
        basis = insert5(basis, row)
    return basis


def extensions5(forms, fixed=frozenset()):
    """All supersets of fixed, with their ranks, sharing elimination prefixes."""
    labels = sorted(forms.keys() - fixed)

    def grow(start, chosen, basis):
        yield chosen, len(basis)
        for pos in range(start, len(labels)):
            i = labels[pos]
            yield from grow(pos + 1, chosen | {i}, insert5(basis, forms[i]))

    yield from grow(0, fixed, basis5(forms[i] for i in sorted(fixed)))


def strict_pair5(raw, word, delta):
    A = [tuple(map(int, row)) for row in raw.split()]
    n = len(A)
    assert len(word) == n and all(len(row) == n and max(row) < 5 for row in A)
    assert len(basis5(A)) == n
    # Tightness in two bases requires j labels from each spanning the same
    # j-space. A proper nonempty group of j rows uses more than j axes.
    for j in range(1, n):
        for group in combinations(A, j):
            assert sum(any(column) for column in zip(*group)) > j

    L = {i: tuple(int(i == j) for j in range(n)) for i in range(n)}
    L.update(enumerate(A, n))
    x = tuple(map(int, word))
    assert max(x) < 5
    outer = frozenset(i for i, row in L.items() if sum(a * b for a, b in zip(row, x)) % 5)
    assert len(outer) == delta
    # With at least delta-1 nonzero inputs, invertibility supplies the
    # remaining output. Enumerate every smaller support up to scaling.
    for k in range(1, delta - 1):
        for support in combinations(range(n), k):
            for tail in product(range(1, 5), repeat=k - 1):
                entries = tuple(zip(support, (1,) + tail))
                weight = sum(sum(row[j] * a for j, a in entries) % 5 != 0 for row in A)
                assert k + weight >= delta
    return L, outer


def spanning_deletions5(L, outside):
    n = len(L) // 2
    for i in sorted(outside):
        S = frozenset(L) - {i}
        rank = len(basis5(L[j] for j in sorted(S)))
        assert rank == n and len(S) == 2 * n - 1 and 2 * rank - len(S) == 1
        yield S


def trace_closure5(seed):
    U = set(seed)
    while True:
        old = U.copy()
        for x, y in combinations(old, 2):
            if x & y:
                U.update((x | y, x & y))
        if U == old:
            return U


def trace_regression5():
    L, O = strict_pair5(
        """
        001203440
        434101330
        410342223
        310041224
        413201023
        201020414
        120224221
        202044033
        413102404
    """,
        "013010000",
        5,
    )
    assert O == {1, 2, 4, 9, 15}
    traces = {S & O for S, rank in extensions5(L) if 2 * rank - len(S) == 1}
    E = {x for x in traces if len(x) == 2}
    H = {x for x in traces if len(x) == 3}
    assert not E and not H
    quads = {S & O for S in spanning_deletions5(L, O)}
    assert quads == {frozenset(t) for t in combinations(O, 4)} <= traces
    # The generated test starts at E|H, exactly as in collision(True).
    generated = trace_closure5(E | H)
    assert {x for x in generated if len(x) in (2, 3)} == E | H
    # Seeding with all four-element traces instead would force an absent triple.
    absent = (O - {1}) & (O - {2})
    assert absent == {4, 9, 15} and absent in trace_closure5(quads) - traces
    print(
        "Strict rank 9, distance 5, outer",
        sorted(O),
        "no pair or triple traces, five deletion traces, E|H test passed",
    )


def contraction_regression5():
    L, O = strict_pair5(
        """
        1100000000
        1010000000
        0001100000
        4134010131
        3414413242
        4242442321
        2100304131
        3141132110
        4130423024
        4433444421
    """,
        "0100000400",
        6,
    )
    assert O == {1, 7, 10, 14, 15, 18}
    triangles = [s for s in combinations(L, 3) if len(basis5(L[i] for i in s)) == 2]
    assert triangles == [(0, 1, 10), (0, 2, 11), (3, 4, 12)]
    seed = frozenset(triangles[0] + triangles[1])
    assert len(seed) == 5 and len(basis5(L[i] for i in seed)) == 3
    deletions = list(spanning_deletions5(L, L.keys() - seed))
    assert len(deletions) == 15 and all(seed < S for S in deletions)

    # Maximize cardinality over all 2^15 extensions, with no assumed rank cap.
    ranks = dict(extensions5(L, seed))
    assert len(ranks) == 2**15
    J = max((S for S, k in ranks.items() if k < 10 and 2 * k - len(S) == 1), key=len)
    k = ranks[J]
    assert seed <= J and 3 <= k <= 5
    assert not any(J < S and t < 10 and 2 * t - len(S) == 1 for S, t in ranks.items())

    # Reduce modulo J and keep the free coordinates. Compute ranks afresh
    # in this representation and compare with contraction in the original.
    basis = basis5(L[i] for i in sorted(J))
    free = sorted(set(range(10)) - {j for j, row in basis})
    u = 10 - k
    Q = {}
    for i in sorted(L.keys() - J):
        image = reduce5(L[i], basis)
        Q[i] = tuple(image[j] for j in free)
        assert any(Q[i])
    assert len(Q) == 2 * u + 1 and len(free) == len(basis5(Q.values())) == u
    largest = checked = 0
    for X, t in extensions5(Q):
        assert ranks[J | X] == k + t
        if X and t < u:
            deficiency = 2 * t - len(X)
            assert 2 * ranks[J | X] - len(J | X) == 1 + deficiency
            assert deficiency >= 1
            largest = max(largest, len(X))
            checked += 1
    # The largest nonspanning set is a largest hyperplane section.
    distance = len(Q) - largest
    assert checked and distance >= 6
    assert J == seed and (k, u, distance, checked) == (3, 7, 6, 11687)
    print(
        "Strict rank 10, distance 6, input 0100000400, outer",
        sorted(O),
        "triangles",
        triangles,
        "spanning dense deletions",
        len(deletions),
    )
    print(
        "Maximal nonspanning dense J",
        sorted(J),
        "rank",
        k,
        "quotient length/rank/distance",
        (len(Q), u, distance),
        "nonempty nonspanning sets checked",
        checked,
    )


# ========================================================================
# Dimension-free field bound and the triangle kernel
# ========================================================================

LIMITS = {5: 11, 7: 13, 8: 14, 9: 16}


def endpoint():
    """Check the projection, conditional probabilities and entropy at the endpoint."""
    q = 2800
    x, L, b = F(9, 100), F(1261, 1000), F(29, 10)
    g = F(q, q - 2)
    K0 = F(27, 10)
    A = g * L / x
    R = A * A * L * L / q
    assert L == 1 + b * x and b * 3 / (3 - b) == 87
    assert (L / (1 + 2 * x)) ** 13 > ((1 + x) ** 2 / (1 + 2 * x)) ** 125
    assert (L - 1) * L / x**2 < 41
    assert 4 * (L / x) ** 2 * L * g**3 * K0 < q
    assert g**87 * L**2 * max(1, A * R) < K0

    def H(i):
        return 1 + L**i * (L**i - 1) * A / q

    def J(i):
        return H(i) if i <= 6 else L**i

    assert H(6) < 2 and A / q < 1 and R * L < 1
    assert all(R * J(i + 1) < J(i) for i in range(1, 8))
    assert H(1) + (L - 1) * A**3 * L * H(2) / q < 2
    err = (L - 1) * (A**4 * (L**2 * H(3) + L**3 * H(4)) / q**2 + A**9 * L**11 / q**4)
    price1 = g * (H(1) + (L - 1) * A * A * L * H(2) / q)
    price2 = g * g * (H(2) + (L * L - 1) * A * A * L * H(3) / q)
    assert err < F(59, 10000) and max(price1, price2) < F(1059, 1000)
    den = 1 - F(1, q) - (42 * F(1059, 1000) + F(59, 10000)) / q**2
    assert den > 0 and F(1059, 1000) / den < F(1061, 1000)
    assert F(59, 10000) / den < F(61, 10000)
    a = q - 1
    for c, e in [(3 + F(2, a), 2), (1, 1)]:
        assert F(q, a) ** 2 * c / (1 - c / F(a * a)) < e * F(151, 100)
    assert q - 6 >= q // 2
    for s in (0, F(13, 125)):
        loss = F(1061, 1000) * (1 + 3 * s + (2 + 82 * s) * 2 / q) + F(122, 10000)
        assert loss + s / 2 < (F(108, 100) if s == 0 else F(3, 2))
    assert F(151, 100) < 2 * F(1061, 1000)
    # Control: the same general conditioning estimate fails at 2700.
    g1 = F(2700, 2698)
    assert g1**87 * L**2 * (g1 * L / x) ** 3 * L**2 / 2700 > K0
    print("All dimensions | q >= 2800 | rational endpoint OK")


def moment_caps(q, d):
    """Upper bounds for scalar zero moments, including the dual constraints."""
    m = 2 * d

    def lines(r):
        return (q**r - 1) // (q - 1)

    dist = [1]
    mom = [lines(d)]
    for j in range(1, m + 1):
        nxt = [0] * (min(d, j) + 1)
        for l, c in enumerate(dist):
            inside = m if l == d else max(0, 2 * l - 1)
            assert c >= 0 and (not c or inside >= j - 1)
            nxt[l] += F((inside - j + 1) * c, j)
            if l < d:
                nxt[l + 1] += F((m - inside) * c, j)
        if j == 3:
            nxt[2], nxt[3] = d, comb(m, 3) - d
        if d >= 5 and j == 4:
            cap = (comb(m, 3) + 2 * comb(m, 2) + (m - 10) * d) // 4
            assert cap <= nxt[3]
            nxt[3], nxt[4] = cap, comb(m, 4) - cap
        if d >= 5 and j == 5:
            cap = min(nxt[3], comb(m, 2) // 4)
            nxt[4] += nxt[3] - cap
            nxt[3] = cap
        assert sum(nxt) == comb(m, j)
        dist = nxt
        mom.append(sum(c * lines(d - l) for l, c in enumerate(dist)))
    return [
        min(v, ((v0 * (q - 1) + comb(m, j)) * F(q) ** (d - j) - comb(m, j)) / (q - 1))
        for j, (v, v0) in enumerate(zip(mom, reversed(mom)))
    ]


def triangle_bounds():
    """The variable d here is kernel dimension e in Section 8, not distance."""
    # For d = 3 the selected triangles need not exhaust the consistent ones.
    starts = {
        5: [4, 5, 12],
        7: [4, 5, 6, 8, 18, 34, 74],
        8: [4, 5, 6, 7, 10, 22, 36, 64],
        9: [4, 5, 6, 7, 8, 14, 26],
    }
    used = set()
    for q in LIMITS:
        a = q - 1

        def loss(i):
            return F(1, a ** (i - 1) * (1 if i % 2 else a - 1))

        p, r, s, t = map(loss, (3, 4, 5, 6))
        assert p > 3 * s - 2 * t and r <= 2 * s - t
        val = 1 - 4 * p - 6 * a * s - (a * a - 3 * a - 1) * t
        assert val * F(a * a, q) ** 3 * (a - 1) > target(q, 4)
        for d, n0 in enumerate(starts[q], 4):
            key = ("k", q, d, n0)
            used.add(key)
            den, y = DATA[key]
            m = 2 * d
            M = moment_caps(q, d)
            assert den > 0 and all(c >= 0 or k == 0 for k, c in y.items())
            assert all(k == "t" or 0 <= k <= m - 3 for k in y)
            for w in range(3, m + 1):
                price = loss(w)
                if w == 3:
                    price *= max(F(4, (a - 1) ** 2), F(1, a))
                assert (
                    sum(c * (int(w == 3) if j == "t" else comb(m - w, j)) for j, c in y.items())
                    >= den * price
                )
            total = sum(c * (d if j == "t" else M[j]) for j, c in y.items()) / F(den)
            assert (1 - total) * F(a * a, q) ** d * (a - 1) ** (n0 - d) > target(q, n0)
            if (q, d) == (5, 6):
                assert total == F(114553045, 176160768)
                assert (
                    1 - F(target(5, 11), 3**5 * F(16, 5) ** 6)
                    < total
                    < 1 - F(target(5, 12), 3**6 * F(16, 5) ** 6)
                )
                print("F5 | kernel dimension 6 | loss <=", total, "| n >= 12")
    assert len(used) == 25 and used == {k for k in DATA if k[0] == "k"}
    print("Triangle kernels |", len(used), "exact dual bounds and four dimension-three comparisons")
    return starts


def strict_cuts():
    for q, n in LIMITS.items():
        a = q - 1
        assert a**4 - a * a - q > q * q * (q - 2) ** 2
        for h in range(2, n + 1):
            T = target(q, h)
            assert (q - 2) * target(q, h - 1) >= T
            assert (q - 3) * a * target(q, h - 2) == T
            if h >= 4:
                H = (q - 2) ** 2 * target(q, h - 2)
                assert (q - 3) * a * a * target(q, h - 2) + 2 * target(q, h - 1) > a * H
                assert (q - 4) * a * a * target(q, h - 3) + 3 * target(q, h - 2) > T
                if h % 2 == 0:
                    assert (q - 4) * a * a * target(q, h - 3) + 3 * target(q, h - 2) >= H
                val = (q - 4) * a * a * target(q, h - 3) + 2 * target(q, h - 2)
                if h % 2:
                    val = (q - 4) * a * a * (q - 2) ** 2 * target(q, h - 5) + 2 * target(q, h - 2)
                assert val >= T and (val > T or q == 5)
            if h >= 7:
                if q == 5:
                    assert 3 * a * target(q, h - 3) + 4 * target(q, h - 2) >= T
                    assert h % 2 or 3 * a * target(q, h - 3) + 4 * target(q, h - 2) > T
                else:
                    assert a * target(q, h - 3) >= target(q, h - 2)
                    assert (q - 5) * a**3 * target(q, h - 4) + 6 * target(q, h - 2) >= T


# ========================================================================
# Strict counts, including the distance-six reduction over five
# ========================================================================


def explicit_pair(q, n, star, fac, d=6, extra=False):
    """Cap consistent triples at star and use fac as the factor f in (9.3)."""
    # Both codes are stored in projective units. Only signed coefficients
    # with proven sign constraints can be used in the certificate.
    a = q - 1
    V = [(i, j) for i in range(1, n + 1) for j in range(i, n + 1) if i + j >= 3]
    index = {t: s for s, t in enumerate(V)}
    m = len(V)
    rows, cost, U, Q = split(q, n, n, d, n)
    bounds = [2 * min(comb(n, i) * a ** (i - 1), comb(n, j) * a ** (j - 1)) for i, j in V]
    bounds *= 2

    def extend(k):
        for _, v, _, _ in rows:
            v.extend([0] * k)
        cost.extend([0] * k)

    extend(m)
    for pos, (name, row, b, eq) in enumerate(rows):
        if name[0] == "ME":
            i, j = name[1:]
            if i + j >= 3:
                row[m + index[i, j]] = Q * (1 + (i == j))
                rows[pos] = (name, row, b, True)

    for z, g in enumerate((3, d)):
        pairs = []
        for i in range(g - 1, n + 1):
            for j in range(i, n + 1):
                for l in range(max(3, j), min(i + j, n) + 1):
                    b = i + j - l
                    for p in parts(b, a, min(b, l - g + 2)):
                        pairs.append((i, j, l, tuple(l - x for x in p)))
        start = len(cost)
        extend(len(pairs))
        bounds.extend([n * (n - 1)] * len(pairs))

        def row(name, f, coeff, b=0, eq=False, side=z):
            v = [0] * start + coeff
            v[side * m : (side + 1) * m] = [f(i, j) for i, j in V]
            assert len(v) == len(cost)
            rows.append((name, v, b, eq))

        for u in (1, 2):
            for k in range(g - u, n + 1):
                mult = n - 1 if u == 1 else 1
                row(
                    (z, "pair", u, k),
                    lambda i, j: -mult * ((i == u and j == k) + (i == k and j == u)),
                    [(i == k) + (j == k) if u == 1 else w.count(k) for i, j, l, w in pairs],
                    eq=True,
                )
        for k in range(g - 1, n + 1):
            row(
                (z, "inc", k),
                lambda i, j: (1 if z else d - 2) * k * (i == 1 and j == k),
                [-(i + j - l) * ((i == k) + (j == k)) for i, j, l, w in pairs],
            )
            if k < n:
                row(
                    (z, "contain", k),
                    lambda i, j: -(k - 2 - int(extra and z == 0 and k >= 4)) * (i == 1 and j == k),
                    [(1 + (i == j)) * int(j == l == k) for i, j, l, w in pairs],
                )
                row(
                    (z, "dis", k),
                    lambda i, j: -(n - k - 1) * (i == 1 and j == k),
                    [((i == k) + (j == k)) * int(i + j == l) for i, j, l, w in pairs],
                )
            if k <= n - 2:
                for h in range(1, n - 1):
                    row(
                        (z, "conv", k, h),
                        lambda i, j: h * (i == 1 and j <= k),
                        [-int(j <= k) for i, j, l, w in pairs],
                        h * (h + 1),
                    )
        for k in (0, 1):
            row(
                (z, "link", k),
                lambda i, j: -int(i == 1) * comb(n - j if k else j, 2),
                [n - l if k else i + j - l for i, j, l, w in pairs],
                eq=True,
                side=1 - z,
            )
        if z == 0:
            row(
                "int",
                lambda i, j: -fac * int((i, j) == (1, 2)),
                [
                    2 * (int(i == j == 2 and l == 3) + w.count(1) * ((i == 2) + (j == 2)))
                    for i, j, l, w in pairs
                ],
            )

            if extra:
                assert (q, n) == (5, 12) and d in (6, 7)
                row("no3", lambda i, j: 0, [int(l == 3) for i, j, l, w in pairs])
                row(
                    "dc",
                    lambda i, j: -(5 if d == 6 else 2) * int(i == 1 and j == 3),
                    [(2 if d == 6 else 1) * int(i == j == 3 and l == 4) for i, j, l, w in pairs],
                )
    extend(1)
    bounds.append(star)
    price = q * a ** (2 * n - 3)
    cost[0] -= price
    cost[-1] = price
    rows.append(("consistent", [-1] + [0] * (len(cost) - 2) + [1], 0, False))
    rows.append(("cap", [0] * (len(cost) - 1) + [1], star, False))
    return (rows, cost, U, Q), bounds


def meeting_nine():
    # Addition alone suffices for a normalized pair of meeting triples.
    def plus(x, y):
        return (x % 3 + y % 3) % 3 + 3 * ((x // 3 + y // 3) % 3)

    def profile(a, b, c):
        counts = [0] * 6
        for x, y in product(range(9), repeat=2):
            w = sum(i != 0 for i in (plus(a, plus(x, y)), plus(b, x), x, plus(c, y), y))
            counts[w] += 1
        return tuple(counts)

    H = profile(0, 0, 0)
    profiles = sorted({profile(*p) for p in product(range(9), repeat=3)})
    V = [(p, j) for p in profiles for j in range(13) if not any(p[: max(0, 3 - j)])]

    def ev(f, p, j):
        return sum(v * f(i, j) for i, v in enumerate(p))

    def loss(i, j):
        return 8 ** (17 - i - j + (i + j) % 2) if i + j else 0

    cost = [ev(loss, p, j) for p, j in V]
    U = 8**17 - ev(loss, H, 0) // 8
    assert H[3] == 16 and ev(loss, H, 0) % 8 == 0
    rows = [
        ("mass", [1] * len(V), (9**7 - 1) // 8, True),
        ("cap", [p[3 - j] if j <= 3 else 0 for p, j in V], 2, False),
    ]
    for i, j in product(range(6), range(13)):
        if not i + j:
            continue

        def f(k, l):
            return K(9, 5, i, k) * K(9, 12, j, l)

        assert ev(f, H, 0) % 8 == 0
        rows.append(((i, j), [-ev(f, p, k) for p, k in V], ev(f, H, 0) // 8, i + j < 6))
    return rows, cost, U, 9**9


def dual(witness, C, bounds=None):
    """Check integer dual multipliers and charge any positive residual to its box."""
    den, y = witness
    rows, cost, U, Q = C
    assert type(den) == int and den > 0
    assert len(set(t[0] for t in rows)) == len(rows)
    assert y.keys() <= {t[0] for t in rows}
    rem = [den * c for c in cost]
    value = den * U
    for name, v, b, eq in rows:
        assert len(v) == len(cost)
        u = y.get(name, 0)
        assert type(u) == int and (eq or u >= 0)
        if u:
            value -= u * b
            rem = [s - u * x for s, x in zip(rem, v)]
    if bounds is None:
        assert max(rem) <= 0
    else:
        assert len(rem) == len(bounds) and all(i >= 0 for i in bounds)
        value -= sum(max(s, 0) * b for s, b in zip(rem, bounds))
    return F(value, den * Q), len(cost)


def strict_certificates(starts):
    """Regenerate the sparse, full and quotient systems of Sections 9 and 10."""
    # Key generation is independent of the data dictionary.
    cases = []
    for q, n in LIMITS.items():
        for h in range(4, n - 2, 2):
            if (q, h) != (5, 4):
                cases.append(("s", q, h + 1, h, 5, 0))
        for r in range(4, {5: 9, 7: 9, 8: 10, 9: 11}[q]):
            if (q, r) == (5, 4):
                continue
            t = {7: 3, 8: 5}.get(r, r) if q == 5 else r
            cases.append(("s", q, r, r, 5 if r <= 6 else 6, t))
    for q, levels in [
        (5, [3]),
        (7, [1, 2, 3, 4, 5]),
        (8, [1, 3, 3, 4, 5]),
        (9, [3, 3, 4, 4, 5, 6]),
    ]:
        for n, cap in enumerate(levels, {5: 9, 7: 9, 8: 10, 9: 11}[q]):
            # Exceeding the consistency cap triggers the triangle theorem.
            deficit = n - (cap + 1)
            assert 4 <= deficit < len(starts[q]) + 4
            assert starts[q][deficit - 4] <= n
            fac = {(7, 13): 3, (9, 16): 5}.get((q, n), n - 6)
            cases.append(("f", q, n, cap, fac))
    for q, specs in [
        (
            5,
            [
                (5, 0, 0),
                (6, 0, 0),
                (6, 2, 1),
                (7, 0, 0),
                (7, 3, 1),
                (7, 6, 3),
                (10, 3, 3),
                (10, 6, 4),
            ],
        ),
        (7, [(4, 5, 0), (5, 6, 0), (6, 7, 0), (7, 6, 0)]),
        (
            9,
            [
                (4, 5, 0),
                (5, 6, 0),
                (6, 7, 0),
                (7, 5, 0),
                (7, 6, 3),
                (8, 0, 0),
                (8, 3, 1),
                (8, 7, 2),
            ],
        ),
    ]:
        for u, t, b in specs:
            cases.append(("m", q, u, u + int(u != 10), 6, t, b))
    cases.extend([("meet", 9, 8, 4), ("b", 5, 10, 10, 6, 2), ("b", 5, 11, 11, 6, 1)])
    for r, t, b, z in [
        (8, 0, 0, 6),
        (8, 0, 1, 4),
        (8, 0, 1, 5),
        (8, 1, 1, 3),
        (8, 4, 2, 3),
        (8, 7, 3, 3),
        (11, 2, 2, 3),
        (11, 3, 3, 3),
        (11, 7, 4, 3),
    ]:
        for i in range(b + 1):
            cases.append(("p", r, t, b, z, i))
    for i, j in [(0, 0), (0, 1), (1, 1), (1, 2), (1, 3), (1, 4)]:
        cases.append(("D", i, j))
    cases.extend(extension_cases())
    assert set(cases) == {k for k in DATA if k[0] != "k"}, set(cases) ^ {
        k for k in DATA if k[0] != "k"
    }
    assert len(cases) == len(set(cases)) == 135
    assert Counter(k[0] for k in extension_cases()) == {"m": 3, "a": 4, "u": 19}
    for t in range(4, 9):
        for c in range(min(5, t) + 1):
            i = min(t - c, 4)
            assert t <= min(8, 5 + i)
            assert ("u", 6, min(8, 5 + i), 4, i) in cases
    answer = {}
    cols = 0
    for key in cases:
        mode = key[0]
        bounds = None
        if mode == "s":
            q, r, h, d, t = key[1:]
            C = split(q, r, h, d, t)
            a = q - 1
            if r == h:
                bounds = [
                    2 * min(comb(r, i) * a ** (i - 1), comb(r, j) * a ** (j - 1))
                    for i in range(1, r + 1)
                    for j in range(i, r + 1)
                    if i + j >= 3
                ]
            else:
                bounds = [
                    comb(h, i) * a ** (i - 1)
                    for i in range(1, h + 1)
                    for j in range(1, r + 1)
                    if i + j >= 3
                ]
        elif mode == "f":
            C, bounds = explicit_pair(*key[1:])
        elif mode == "m":
            C = marked(*key[1:])
            q, r, h, d, t, b = key[1:]
            bounds = [(q ** (h - b) - 1) // (q - 1)] * len(C[1])
        elif mode == "meet":
            C = meeting_nine()
            bounds = [(9**7 - 1) // 8] * len(C[1])
        elif mode == "a":
            C, bounds = quotient_nine(key[1])
        elif mode == "u":
            C, bounds = joint_twelve(*key[1:])
        elif mode == "b":
            C = split(*key[1:], mode="b")
        elif mode == "p":
            C = phase_check(*key[1:])
            if key[1] == 11 and key[2] in (2, 3):
                assert len(C[1]) == {2: 1507, 3: 1545}[key[2]] and not any(C[1][:1412])
        else:
            C = phase_check(8, 4, 2, 3, 0, key[1:])
        ans, ncols = dual(DATA[key], C, bounds)
        cols += ncols
        answer[key] = ans
        if mode == "s" and key[2] != key[3]:
            h = key[3]
            assert ans > (q - 1) * (q - 2) ** 2 * target(q, h - 2)
        elif mode == "u":
            assert ans > target(5, 12)
        elif mode == "a" or (mode == "m" and key[2] == 9):
            assert 36 * ans > target(5, 12)
        elif mode in ("m", "meet") and key[2] < 10:
            q, u = key[1:3]
            parents = {5: {5: [9, 10, 11, 12], 6: [9, 10, 11, 12], 7: [10, 11, 12]}, 7: {}, 9: {}}
            for n in parents[q].get(u, [LIMITS[q]]):
                assert ans * (q - 1) * target(q, n - u - 1) > target(q, n), (key, ans, n)
        elif mode == "D" or (mode == "p" and key[1] == 8):
            assert 36 * ans > target(5, 11) and 96 * ans > target(5, 12)
        else:
            q, n = (5, 11) if mode == "p" else key[1:3]
            assert ans > target(q, n), (key, ans)
    assert int(answer["b", 5, 10, 10, 6, 2]) == 33084
    assert int(answer["p", 11, 3, 3, 3, 0]) == 137095
    assert min(int(v) for k, v in answer.items() if k[0] == "D" or k[:2] == ("p", 8)) == 2768
    assert [
        min(int(v) for k, v in answer.items() if k[:3] == ("p", 11, t)) for t in (2, 3, 7)
    ] == [131756, 137095, 103660]
    assert int(answer["b", 5, 11, 11, 6, 1]) == 100564
    assert [int(answer["m", 5, 10, 10, 6, t, b]) for t, b in [(3, 3), (6, 4)]] == [34362, 40379]
    assert min(int(answer[k]) for k in extension_cases() if k[0] in ("a", "m")) == 8026
    assert [min(int(v) for k, v in answer.items() if k[:2] == ("u", d)) for d in (6, 7)] == [
        267637,
        319518,
    ]
    print(
        "Rank 12 | quotient floor",
        min(int(answer[k]) for k in extension_cases() if k[0] in ("a", "m")),
        "| joint floors",
        [(d, min(int(v) for k, v in answer.items() if k[:2] == ("u", d))) for d in (6, 7)],
    )
    plane12()
    assert [
        int(answer["f", q, n, cap, fac])
        for q, n, cap, fac in [(5, 9, 3, 3), (7, 13, 5, 3), (8, 14, 5, 8), (9, 16, 6, 5)]
    ] == [16009, 964664884, 65348305791, 28493138929065]
    for q in LIMITS:
        cases0 = [(k[2], int(v)) for k, v in answer.items() if k[0] == "f" and k[1] == q]
        print("Full phase/row dual floors |", q, cases0)
    assert cols == 123191
    assert [target(5, j) for j in range(7, 12)] == [1536, 4096, 12288, 32768, 98304]
    assert [target(q, n) for q, n in LIMITS.items()] == [
        98304,
        955514880,
        64339296875,
        28179280429056,
    ]
    print("Strict count systems |", len(cases), "| columns", cols)
    return len(cases), cols


def joint_twelve(d, t, b, inc):
    """Identify split and marked counts at every total weight from 3 to 24."""
    A, a = explicit_pair(5, 12, t, 0, d, True)
    if b == 0:
        return A, a
    (rows, cost, U, Q), H, ps, cols = phase_check(12, t, b, 3, inc, distance=d)
    rows = [("markcap" if k == "cap" else k, v, rhs, e) for k, v, rhs, e in rows]
    base, e, _, _ = A
    p = len(e)
    for _, v, _, _ in base:
        v.extend([0] * len(cost))
    for _, v, _, _ in rows:
        v[:0] = [0] * p
    V = [(i, j) for i in range(1, 13) for j in range(i, 13) if i + j >= 3]
    for w in range(3, 25):
        line = (
            [int(i + j == w) for i, j in V]
            + [0] * (p - len(V))
            + [-ps[k].count(w - j) for k, j in cols]
        )
        assert H.count(w) % 4 == 0
        base.append((("m", w), line, H.count(w) // 4, True))
    return (base + rows, [0] * p + cost, U, Q), a + [(5 ** (12 - b) - 1) // 4] * len(cost)


def quotient_nine(g):
    if g == 6:
        rows, cost, U, Q = marked(5, 9, 10, 7, 0, 0)
        assert len(cost) == 16
        return ([(k, v[2:], rhs, e) for k, v, rhs, e in rows], cost[2:], U, Q), [
            (5**10 - 1) // 4
        ] * 14
    if g in (4, 5):
        m = g
        prof = [tuple(sorted(m - i for i in p)) for p in parts(m, 5, m)]
        b, t = 1, 0
        H = prof[0]
    else:
        assert g == 3

        def profile(A, B, C):
            return tuple(
                sorted(
                    sum(x % 5 != 0 for x in (i + j + A, i, j, i + B, j + C))
                    for i, j in product(range(5), repeat=2)
                )
            )

        m, b, t = 5, 2, 4
        H = profile(0, 0, 0)
        prof = sorted({profile(A, B, C) for A, B, C in product(range(5), repeat=3)})
    V = [(p, j) for p in prof for j in range(20 - m) if p[0] + j >= g]

    def loss(w):
        return 4 ** (19 - w + w % 2) if w else 0

    costs = [sum(loss(i + j) for i in p) for p, j in V]
    assert sum(map(loss, H)) % 4 == 0 and H.count(3) % 4 == 0
    U = 4**19 - sum(map(loss, H)) // 4
    mass = (5 ** (10 - b) - 1) // 4
    rows = [
        ("mass", [1] * len(V), mass, True),
        ("cap", [p.count(3 - j) for p, j in V], t - H.count(3) // 4, False),
    ]
    for u, v in product(range(m + 1), range(20 - m)):
        if u + v:

            def weight(p):
                return sum(K(5, m, u, i) for i in p)

            rhs = weight(H) * K(5, 19 - m, v, 0)
            assert rhs % 4 == 0
            rows.append(
                ((u, v), [-weight(p) * K(5, 19 - m, v, j) for p, j in V], rhs // 4, u + v < 7)
            )
    return (rows, costs, U, 5**10), [mass] * len(V)


def plane12():
    counts = Counter()
    for v in product(range(5), repeat=4):
        n = sum(
            all((x + i * y) % 5 != b for i, b in enumerate(v, 1))
            for x, y in product(range(1, 5), repeat=2)
        )
        assert n >= 4 or v == (0, 0, 0, 0)
        counts[n] += 1
    assert counts == Counter({0: 1, 4: 24, 6: 320, 7: 160, 8: 120})
    assert (
        4 * 9 * 8 * (4 * 3**4 - 5**3) * 4
        < target(5, 12)
        < 4 * 9 * 8 * (4 * 3**4 - 4**3) * 4
        == 299520
    )
    assert 4 * target(5, 3) * 2768 > target(5, 12)
    assert 4**2 * target(5, 9) + 2 * target(5, 10) == target(5, 12)
    assert 3 * 4 * target(5, 9) + 4 * target(5, 10) > target(5, 12)
    assert (4 * 2) * target(5, 10) == target(5, 12)
    print("Rank 12 plane |", sorted(counts.items()))


def extension_cases():
    yield from [("m", 5, 9, 10, 7, t, b) for t, b in [(2, 1), (4, 2), (7, 3)]]
    yield from [("a", g) for g in range(3, 7)]
    for b, t in [(0, 0), (1, 1), (2, 2), (3, 8)]:
        for inc in range(b + 1):
            yield ("u", 7, t, b, inc)
    for inc in range(4):
        yield ("u", 6, 3, 3, inc)
    for inc in range(5):
        yield ("u", 6, min(8, 5 + inc), 4, inc)


# ========================================================================
# Tests of weaker relaxations, small examples and rooted expansions
# ========================================================================


def seven():
    V = [(i, j, z) for i in range(1, 8) for j in range(i, 8) if i + j >= 3 for z in (1, 0)]
    R = {}
    eq = set()

    def add(k, c, f, e=False):
        R[k] = [c] + [f(*v) for v in V]
        if e:
            eq.add(k)

    add("obj", 4**14, lambda i, j, z: (5 * z - 1) * (-1) ** (i + j) * 4 ** (14 - i - j))
    for h in range(1, 8):
        add(
            ("mar", h),
            2 * comb(7, h) * 4 ** (h - 1),
            lambda i, j, z: -int(i == h) - int(j == h),
            True,
        )
    add("tri", 0, lambda i, j, z: -z * int(i + j == 3))
    add("cap", 0, lambda i, j, z: -int(i + j == 3))
    for p in (0, 1):
        for u in range(8):
            for v in range(u, 8):

                def coeff(i, j, z):
                    return (5 * z - 1 if p else 4) * (
                        K(5, 7, u, i) * K(5, 7, v, j) + K(5, 7, u, j) * K(5, 7, v, i)
                    )

                add(
                    ("X", p, u, v),
                    2 * K(5, 7, u, 0) * K(5, 7, v, 0),
                    coeff,
                    p == 0 and 0 < u + v < 3,
                )
        for w in range(15):
            add(
                ("A", p, w),
                K(5, 14, w, 0),
                lambda i, j, z: (5 * z - 1 if p else 4) * K(5, 14, w, i + j),
            )
    add("dualtri", 28 * 5**7 - K(5, 14, 3, 0), lambda i, j, z: -4 * K(5, 14, 3, i + j))
    for (d, C), val, phase, neg in [
        (
            WEAK7,
            F(21540118494421, 16354705325),
            F(35064363589309, 1962564639),
            {
                ("X", 1, 0, 2): F(-10104803406250, 93455459),
                ("X", 1, 0, 5): F(-79833084406250, 93455459),
                ("X", 1, 0, 7): F(-291089517265625, 1962564639),
            },
        ),
        (FULL7, F(88004491, 65760), F(6277241, 411), {}),
    ]:
        assert d > 0 and set(C) <= set(V) and all(x >= 0 for x in C.values())
        assert sum(C.values()) == 19531 * d and any(x % d for x in C.values())
        assert F(sum(x for (i, j, z), x in C.items() if z), d) == phase and phase not in (
            3906,
            19531,
        )
        v = [d] + [C.get(t, 0) for t in V]
        s = {k: F(sum(x * y for x, y in zip(v, r)), d) for k, r in R.items()}
        assert all(s[k] == 0 for k in eq) and {k: y for k, y in s.items() if y < 0} == neg
        assert s["obj"] / 5**7 == val < 1536
        print("rank 7 control", val, "phase", phase, "negative axis rows", len(neg))
    d, Y = DUAL7
    assert d > 0 and "obj" not in Y and all(k in R and (k in eq or y >= 0) for k, y in Y.items())
    rem = [d * x - sum(y * R[k][j] for k, y in Y.items()) for j, x in enumerate(R["obj"])]
    floor = F(rem[0] + 19531 * min(rem[1:]), d * 5**7)
    assert 1338 < floor <= F(88004491, 65760)
    print("rank 7 stronger triangle-free dual", floor)


def traps():
    A = ((0, 0, 1), (0, 1, 0), (1, 1, 1))

    def count_matrix(M):
        return sum(
            all(sum(i * j for i, j in zip(row, x)) % 5 for row in M)
            for x in product(range(1, 5), repeat=3)
        )

    assert (count_matrix(A), count_matrix(tuple(zip(*A)))) == (52, 36)

    # Field elements 0,1,c,c+1 in F4, with c^2=c+1.
    def mul4(x, y):
        w = (x if y & 1 else 0) ^ ((x << 1) if y & 2 else 0)
        return w ^ 7 if w & 4 else w

    for q, want in [(4, 9), (5, 72)]:
        add = (lambda x, y: x ^ y) if q == 4 else (lambda x, y: (x + y) % 5)
        mul = mul4 if q == 4 else (lambda x, y: (x * y) % 5)
        count = 0
        for x, y, u, v in product(range(1, q), repeat=4):
            if add(x, y) * add(x, mul(2, y)) == 0:
                continue
            tag = add(x, mul(3, y))
            if q == 4:
                assert tag == 0
            count += bool(add(u, v) * add(add(u, mul(2, v)), tag))
        assert count == want
    assert (3 % 2) == 1 and comb(3, 3) % 3 == 1 and (1 * 4 + 1) % 5 == 0 and 4**2 < target(5, 3)
    p = F(1, 16)
    assert F(4, 3) * (1 - p) ** 2 * (1 - p * p) ** 80 < 1
    good = [
        m
        for m in product((0, 1), repeat=8)
        if not any(m[:2]) and not any(m[i] * m[i + 1] for i in (2, 4, 6))
    ]
    assert len(good) == 27
    assert (
        sum(p ** sum(m) * (1 - p) ** (8 - sum(m)) for m in good) == (1 - p) ** 2 * (1 - p * p) ** 3
    )
    zcounts = [
        sum(
            z not in (0, 1) and all((x + z) % 5 != b for x, b in zip(xs, (1, 2, 3)))
            for xs in product(range(1, 5), repeat=3)
        )
        for z in range(5)
    ]
    assert zcounts == [0, 0, 36, 36, 27]
    fibres = {
        xs: sum(all((t + x) % 5 for x in xs) for t in range(1, 5))
        for xs in product(range(1, 5), repeat=4)
    }
    assert fibres[1, 2, 3, 4] == 0 and fibres[1, 1, 1, 1] == 3 and sum(fibres.values()) == 4 * 3**4
    assert [F(sum(t == 1 for t in range(k, 5)), 5 - k) for k in (0, 1)] == [F(1, 5), F(1, 4)]
    assert [
        sum((-x - y) % 5 != 1 and (x + y) % 5 != b - 1 for x, y in product(range(1, 5), repeat=2))
        for b in (1, 4)
    ] == [9, 10]
    assert (
        sum(all(x[i] != x[i - 1] for i in range(5)) for x in product(range(1, 5), repeat=5)) == 240
    )
    assert (4**6 * 3**2) % 125
    print("Small examples | coupled planes, cycles, dependent pairs, phases and empty fibres")


def geometry_controls():
    # Independent point-based check of both signed expansions and the rooted weight identity.
    vs = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1)]
    n = len(vs)
    E = (1 << n) - 1

    def bits(s):
        while s:
            yield s & -s
            s -= s & -s

    def subsets(s):
        x = s
        while x:
            yield x
            x = (x - 1) & s
        yield 0

    def card(s):
        return bin(s).count("1")

    points = list(product(range(5), repeat=3))

    def value(v, x):
        return sum(i * j for i, j in zip(v, x)) % 5

    values = [[value(v, x) for v in vs] for x in points]

    def hits(b):
        return [sum(1 << i for i in range(n) if v[i] == b[i]) for v in values]

    zero = hits([0] * n)
    masks = list(range(E + 1))
    ker = [tuple(i for i, z in enumerate(zero) if z & s == s) for s in masks]
    roots = sorted({v: k for k, v in reversed(list(enumerate(ker)))}.values())
    r = [3 - [1, 5, 25, 125].index(len(k)) for k in ker]

    def disjoint(s, t):
        return r[s | t] == r[s] + r[t]

    def rooted(s, u):
        return all(not disjoint(j, u | (s ^ j)) for j in subsets(s) if j)

    def support(B, s):
        return sum(i for i in bits(B) if r[(B ^ i) | s] == r[B | s])

    def compress(s, u):
        b = 0
        for i in bits(s):
            if r[b | i] > r[b]:
                b |= i
        f = support(b, u)
        assert f and rooted(f, u) and r[f] == card(f)
        assert r[f] + r[s | u] == r[s] + r[f | u] and rooted(s ^ f, f)
        assert (
            card(s) + r[s | u] - r[u]
            == 2 * card(f) - (r[s] + r[u] - r[s | u]) + card(s ^ f) + r[s] - r[f]
        )
        parts = [f] + list(bits(b ^ f))
        keep = b
        for i in bits(s ^ b):
            w = support(b, i)
            touched = [c for c in parts if c & w]
            if len(touched) > 1:
                keep |= i
                parts = [c for c in parts if not c & w] + [sum(touched)]
        assert len(parts) == 1 and rooted(keep, u) and card(keep) <= 2 * r[s] - card(f)
        return keep

    count = zeroes = 0
    for u in roots:
        families = {s: compress(s, u) for s in masks if s and rooted(s, u)}
        c = [sum((-1) ** (card(s) - card(j)) for j in subsets(s) if disjoint(j, u)) for s in masks]
        for s in masks:
            assert not c[s] or not s or s in families
            assert abs(c[s]) <= sum(card(j) == r[j] and disjoint(j, u) for j in subsets(s))
            assert (
                sum((not j or j in families) and disjoint(s ^ j, u | j) for j in subsets(s)) == 1
            )
        for levels in ([0] * n, [0, 0, 0, 1, 1, 2, 3], [1, 1, 2, 1, 2, 3, 0]):
            hit = hits(levels)
            true = [next((i for i, v in enumerate(hit) if v & s == s), None) for s in masks]

            def A(e, w):
                return sum(
                    (-1) ** card(j) * len(ker[j])
                    for j in subsets(e)
                    if true[j] is not None and disjoint(j, w)
                )

            base = A(E, u)
            total = hit.count(0)
            assert base == total + sum(c[s] * (-1) ** card(s) * hit.count(s) for s in families)
            classes = Counter()
            for s, k in families.items():
                if true[s] is not None:
                    classes[k] += (-1) ** card(s)
            assert all(v == 0 or v == (-1) ** card(s) for s, v in classes.items())
            zeroes += sum(v == 0 for v in classes.values())
            terms = {s: F(v * A(E ^ s, u | s), 5 ** r[s]) for s, v in classes.items() if v}
            assert base + sum(terms.values()) == total
            actual = Counter()
            for row, h in zip(values, hit):
                if not h:
                    actual[tuple(row[i.bit_length() - 1] for i in bits(u))] += 1
            for pin in {tuple(row[i.bit_length() - 1] for i in bits(u)) for row in values}:
                got = F(base, 5 ** r[u])
                for s, v in terms.items():
                    if any(
                        tuple(values[i][j.bit_length() - 1] for j in bits(u)) == pin
                        for i, h in enumerate(hit)
                        if h & s == s
                    ):
                        got += v / F(5 ** (r[u | s] - r[s]))
                assert got == actual[pin]
                count += 1
    assert (len(roots), count, zeroes) == (15, 993, 457)
    # Compare maximal nonspanning dense sets with spanning deletions.
    rows = [
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (1, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
        (1, 1, 1, 1),
        (1, 2, 1, 2),
        (2, 1, 1, 3),
    ]
    annih = [
        sum(1 << i for i, v in enumerate(rows) if not value(v, x))
        for x in product(range(5), repeat=4)
    ]
    ranks = [4 - [1, 5, 25, 125, 625].index(sum(s & z == s for z in annih)) for s in range(256)]
    assert [
        s for s in range(255) if s & 7 == 7 and 2 * ranks[s] == 1 + card(s) and ranks[s] < 4
    ] == [7]
    assert (
        sum(s & 7 == 7 and 2 * ranks[s] == 1 + card(s) and ranks[s] == 4 for s in range(255)) == 5
    )
    assert all(ranks[7 | 1 << i | 1 << j] == 4 for i, j in combinations(range(3, 8), 2))
    print("Rooted replay |", len(roots), "roots |", count, "pins |", zeroes, "cancelled classes")


# ========================================================================
# Embedded certificate data
# ========================================================================


# fmt: off
# Integer dual multipliers (denominator, mapping from row name to numerator).
W={
('p', 11, 2, 2, 3, 0): (52312902216180000000000, {'dis': 345651055786101885746574804687500, ('m', 5): -2978525486497766090363904000000000, ('E', 2, 9): 2448872798571984155420280, ('MC', 7): 13024457105811298280780798400, ('sub', 4): 364036120781006754215523437500000, ('MC', 10): -7074524782482232588908000600, ('E', 1, 8): 8615118049276952372321532, ('C', 1, 11): 889274702188386125481611914062500, ('m', 4): -1781007742127849323812864000000000, ('m', 6): -112466278088255724601344000000000, ('C', 1, 9): 957433822624731649001374804687500, ('C', 2, 4): 959336948932954559613835937500000, ('MC', 5): 173726769321181841113374639400, ('C', 2, 10): -97829797542252170175034765625000, ('E', 2, 6): 6131460624537234779915440, ('C', 2, 8): 127998171979017688793281347656250, ('m', 7): -164141303808024628829184000000000, ('C', 2, 6): 513883212354208505668569140625000, ('MC', 8): 369218422012647029604270400, ('ME', 1, 4): -80908404008979163754341960, ('C', 2, 7): 308959638843502706421801953125000, ('MC', 3): 10930217863499273551018822860400, ('m', 8): -20125335798462966551424000000000, ('m', 9): -10059144050900303192064000000000, ('E', 2, 11): -1565683479583222286338560, ('C', 2, 3): -1365263673766313999215664453125000, ('m', 13): -37851742582682778624000000000, ('E', 1, 10): 5763458477952499533269620, ('C', 1, 7): 862659423361770665557864257812500, ('m', 10): -4090957728236477695104000000000, ('E', 1, 9): 7696360864548279758395724, ('MC', 2): 61427744571134763258474161113400, ('ME', 6, 6): 26934131682017280000, ('ME', 1, 3): -233056261129614045718138680, ('m', 12): -283447688736326544384000000000, ('ME', 2, 2): -62337676381353904289460000, ('E', 1, 6): 5622422006872631867065060, ('m', 11): -1254082709897510924544000000000, ('m', 16): -982904668856127744000000000, ('m', 14): -657593959851531264000000000, ('m', 15): -964783369471586304000000000, ('E', 2, 8): 4872465774794924269496680, ('m', 17): -237364599057379584000000000, ('m', 18): -160567246652365824000000000, ('ME', 1, 2): -600638403515807853858933920, ('C', 1, 6): 708535012312562488864819824218750, ('ME', 3, 5): 214445343429650764800000, ('m', 19): -156036921806230464000000000, ('C', 1, 10): 943110674497067777299402539062500, ('E', 1, 11): 3270001933001226181628020, ('m', 20): -28544525958837504000000000, ('sub', 5): 143608386318023574569206298828125, ('m', 21): -47743864060090944000000000, ('m', 22): 81905810268825216000000000, ('C', 1, 2): -350770743220996361030073242187500, ('C', 1, 3): -247910791486044726535514257812500, ('C', 2, 11): -151665769850933821992825390625000, ('C', 1, 8): 930986281130729339712528710937500, ('C', 1, 4): 108039776822971376628960742187500, ('C', 2, 2): 775030437727943008428079296875000, ('ME', 4, 5): 3526385351226839040000, ('C', 2, 5): 623056936403464701112580468750000, ('sub', 6): 20406492728506143526039355468750, ('C', 1, 5): 591542728139545377239080273437500, ('ME', 3, 6): 51180906113371453440000, 'dc': 1307675032638808332274685546875000, ('m', 3): -49492819410380829313204224000000000, ('C', 2, 1): -1377388067132652436802538281250000, ('MC', 6): 49731772485120236611210921400, ('E', 1, 7): 8077559667574277595002244, ('MC', 1): 9200250978063816336476709949836400, ('E', 2, 7): 6393534859213132657723600, ('ME', 1, 1): -865903819069722101193773000, ('E', 2, 5): 2958194626791399591566600, ('E', 2, 4): -5792101546094166171348520, ('MC', 4): 661877475467092454002951952400, ('ME', 3, 4): 317735748646049925120000, ('E', 1, 5): 640311911460257278289180, ('MC', 9): -5199569273712541111598662600, ('MC', 11): -5135768932554619525203743600, ('ME', 3, 9): 5142529919762703360000, ('ME', 2, 3): -26395183986919188245175520, ('T', 2): 43945590743661878515432996093750000}),
('p', 11, 2, 2, 3, 1): (37786699731481785000000000, {('C', 1, 3): -384777981547417707826528115039062500, ('C', 2, 1): -1018421025282265952763307920996093750, ('C', 1, 11): 570440172692585079306540778710937500, ('C', 2, 4): 810727244788520010546730480078125000, ('MC', 5): 135818548460545820836860658197600, ('MC', 11): -3803637619785430709399840826900, ('MC', 6): 38304127182477691614174399308100, ('E', 1, 7): 9653855592367005738811687464, ('ME', 3, 6): 41107751412454129662585000, ('m', 4): -2022649832898361153249084313437500000, ('m', 5): -2329027790414274229162085977500000000, ('C', 1, 5): 346863043535234087800498658203125000, ('E', 2, 6): 2921001856274853393540724500, ('C', 2, 8): 196797592043488047333940008984375000, ('E', 2, 10): -1777961431491761683124869500, ('MC', 10): -5431714812496045057507877124900, ('ME', 3, 9): 4670212551662789804227500, ('m', 6): -100205376639134611196489250937500000, ('m', 7): -128356658391994564528174758750000000, ('MC', 3): 8533378364747091637519304543714100, ('MC', 4): 523381856129705693605449686124600, ('C', 1, 10): 610437315115875505847798963378906250, ('sub', 6): 47671429761731037007014964355468750, ('ME', 3, 4): 247202363733562039457655000, ('m', 8): -15991376494688622118369454062500000, ('m', 9): -7961778594150671358490758750000000, ('E', 1, 11): 5876082403500048701902332960, ('MC', 9): -4059333485556718306195275635400, ('m', 12): -210762137263574969340481406250000, ('m', 13): -30335685333274207515352500000000, ('E', 2, 8): 1827969009295360767737123700, ('m', 10): -3210581728432775060675450156250000, ('m', 11): -966758036552701952008899375000000, ('C', 1, 7): 550464294172239519655348220507812500, ('C', 1, 9): 621075645040023466771515366796875000, ('ME', 1, 4): -34888854801161880332362674360, ('E', 1, 8): 10143290120780846390612330292, ('E', 1, 5): 3555922862983523366249739000, ('C', 2, 11): -54152154175398210797010607031250000, ('MC', 8): 195735772551373393538664891600, ('m', 16): -444996625626697797961875000000, ('m', 17): -145796267775445844602500000000, ('m', 14): -1544961857775270752790000000000, ('m', 15): -627625424378181728086875000000, ('ME', 1, 2): -447278094210629182264793378160, ('ME', 2, 3): -21859888756757161356493837800, ('E', 2, 5): 596057397579962606530212000, ('m', 18): -133295497843234676778281250000, ('m', 19): -239411417101476515309531250000, ('E', 2, 11): -2793506671707577427389695000, ('ME', 2, 2): -49593834383258984653436714700, ('MC', 7): 10094361927133118543499539456100, ('m', 20): 22090121045898382850625000000, ('m', 21): -42748925224032783118125000000, ('m', 22): 77127002078896421002968750000, 'dis': 250209277971712249712403893408203125, ('C', 1, 2): -404467028338430623583472938671875000, ('C', 2, 5): 569564060211507370466251042968750000, ('sub', 4): 291670555267680409671218165039062500, ('sub', 5): 173431521767617043900249329101562500, ('C', 2, 3): -1009370308415400997930079500781250000, ('C', 1, 4): -22873335404022995970927348046875000, ('C', 1, 8): 601386598249010551014570543164062500, ('C', 1, 6): 457558179956896516663190406152343750, ('E', 1, 9): 9446988587543004874998309384, ('ME', 6, 6): 62455237260729025095000, ('C', 2, 9): 84925522432732695971355853125000000, ('ME', 4, 5): 3149359112328295133610000, ('ME', 3, 5): 170812765350566255380387500, ('m', 3): -38629799424686535366151177852500000000, ('C', 2, 2): 237150723009727773215325756152343750, ('MC', 2): 131007731044298228802013068107216100, ('C', 2, 7): 332398614476851623851712672656250000, ('E', 2, 4): -6052403167989475360052935500, ('E', 2, 7): 3031897011702626168831041800, ('ME', 1, 1): -657650740011823213841291148600, ('E', 1, 10): 7906181063695230737381807640, ('C', 2, 6): 441304733029034801190741671289062500, ('E', 1, 6): 7618103823846786343309041000, ('MC', 1): 5932581235996443807744841549006005600, ('ME', 1, 3): -156358696561206146593215134580, 'dc': 1166842090348597390419754271484375000, ('T', 2): 33926654143177209423004493427246093750}),
('p', 11, 2, 2, 3, 2): (53988149058365950312500000, {'dis': 387367009968554487184685025488281250, ('m', 5): -3605391838897659128607633258000000000, ('E', 2, 9): 2749922776746445342567118200, ('MC', 7): 16154453171810087325681380395600, ('sub', 4): 451229003142863042862329423828125000, ('MC', 10): -8781622997485460656436705430400, ('E', 1, 8): 10175230246238799653999196632, ('C', 1, 11): 1145641964808528613171453790625000000, ('m', 4): -3130332881561888162027745990500000000, ('m', 6): -155358560162726130057278200500000000, ('C', 1, 9): 1223511833951012432328142303515625000, ('C', 2, 4): 1123241606405538346996901160156250000, ('MC', 5): 212634570093927718412926264279600, ('C', 2, 10): -131286663542473473809030025000000000, ('ME', 3, 6): 62393270667803107668250000, ('E', 2, 6): 7259195361617066984251456800, ('C', 2, 8): 112159796730570124316181243750000000, ('m', 7): -198598601405361093863064443000000000, ('C', 2, 6): 626440002416106151891227137500000000, ('MC', 8): 554411031295294499675973953600, ('ME', 1, 4): -108906228130949465881436232560, ('C', 2, 7): 382699863033880933217160807812500000, ('MC', 3): 13198230833355959199151751732413600, ('m', 8): -24673959245728195561736235500000000, ('m', 9): -12301998666564731331675953000000000, ('E', 2, 11): -1569430902086694108254806200, ('C', 2, 3): -1693004296431413497825502607812500000, ('m', 13): -49291737696608799846573000000000, ('E', 1, 10): 6707268939497357421511777440, ('C', 1, 7): 1113931526430513262731006074218750000, ('m', 10): -4974105343959294938719798625000000, ('E', 1, 9): 9094580501795599661144902464, ('MC', 2): 71272787800036492805544068923855600, ('ME', 6, 6): 118584026159038796850000, ('ME', 1, 3): -297014832164685425169944868680, ('m', 12): -330448060652124471869139875000000, ('ME', 2, 2): -74040111638703881982078827600, ('E', 1, 6): 6277723608346776433019224800, ('m', 11): -1506142406213400851522803625000000, ('m', 16): -725744097139472204125500000000, ('m', 14): -1870020574283406407478000000000, ('m', 15): -198365358099845563683000000000, ('E', 2, 8): 5574978093714914921898509600, ('m', 17): -533515932935597583993000000000, ('m', 18): -133307296336382480035500000000, ('ME', 1, 2): -745347567189612220482407587560, ('C', 1, 6): 844595661546316104488220452343750000, ('ME', 3, 5): 258130272574313447974875000, ('m', 19): -205993221737752148651437500000, ('C', 1, 10): 1207293872780305994718193498242187500, ('E', 1, 11): 3564191420293067691833810960, ('m', 20): 19355037499759232784187500000, ('sub', 5): 163969973328334104475286170654296875, ('m', 21): -149048446722164552322375000000, ('m', 22): 131289716800271804005437500000, ('C', 1, 2): -362859127774625027757247384765625000, ('C', 1, 3): -332199155078788033511325087500000000, ('C', 2, 11): -215163176544096851142723729687500000, ('C', 1, 8): 1192851861255175438082220006250000000, ('C', 1, 4): 226909409681722794229966936328125000, ('C', 2, 2): 383885835587100499742363999218750000, ('ME', 3, 9): 7396404645655730888675000, ('C', 2, 5): 749841014990447259989730060937500000, ('sub', 6): 31709804638427320206579288281250000, ('C', 1, 5): 798886369716399888501618216015625000, 'dc': 1803923690209326368679853070312500000, ('m', 3): -59790408201839540965849167148000000000, ('C', 2, 1): -1707446307956544054461476099804687500, ('MC', 6): 60097601075495338311529081337600, ('E', 1, 7): 9422312869292770747244040544, ('MC', 1): 11804707143413113116794498105128547600, ('E', 2, 7): 7435808461847241495907635400, ('ME', 1, 1): -1075006649905022545016300777600, ('E', 2, 5): 3655107649444962870256635000, ('E', 2, 4): -6604880859436873283429968800, ('MC', 4): 813174549252992270852655116721600, ('ME', 3, 4): 374561703592046864447750000, ('MC', 9): -6307919650479189251809950488400, ('MC', 11): -6678851148825227193369290872400, ('ME', 4, 5): 5030987873511230340500000, ('ME', 2, 3): -31039475051657767674549793400, ('T', 2): 52506570008704160331325025104492187500}),
('p', 11, 3, 3, 3, 0): (480557164984983179296875, {('m', 4): -11618246134520044832784590064000000, ('ME', 3, 5): 1406309749794234129154500, ('MC', 3): 68384965310664542987472550937000, ('m', 6): -227138922147316398354595194000000, ('MC', 7): 124851465894291915901952010500, ('C', 1, 10): 428330166741693586217534960937500, ('MC', 10): -58152910971457023637045662250, ('ME', 3, 9): 212954180223443848319100, ('E', 2, 8): 35163104072884044165197966, ('m', 5): -23647266267858202287022270929000000, ('C', 1, 8): 498544449119930793713080664062500, ('E', 2, 6): 44643317383250754715924212, ('m', 8): -244715199187430472410521955250000, ('MC', 8): -8127324908364615976847448000, ('E', 1, 10): 49833176598418978040016635, ('C', 1, 9): 687994371884471239721035644531250, ('E', 1, 5): 15885953581299380181453825, ('E', 2, 11): -16189322780234608848923628, ('m', 7): -1103621234567228842398291234000000, ('MC', 5): 1961334724442707659048780380250, ('E', 1, 11): 31100240502768014887599697, ('C', 1, 5): -1911912071585017863506102832031250, ('C', 2, 8): 4306908390423424280782630029296875, ('E', 1, 8): 68913300852682292981503211, ('E', 2, 7): 45763619777068641449921304, ('E', 1, 6): 48871337539639055214240687, ('E', 2, 9): 19258473823516814453139398, ('m', 13): -299374515361550203800624000000, ('C', 1, 11): 146700035134503452148401171875000, ('m', 15): -7434633929621739492204000000, ('E', 2, 5): 22166558721530947236193690, ('m', 11): -13061149218054268854371581500000, ('C', 1, 6): -1369561651838654208760737304687500, ('C', 2, 10): 2750472178885560438266731103515625, ('ME', 1, 2): -4758877161221586827557806308, ('m', 12): -311649274286845092603684000000, ('ME', 1, 3): -1622858519166422842891311490, ('MC', 1): 4126332283071030651248405817805750, ('E', 2, 4): -47461997487509621714801862, ('m', 16): -3583300485161703911094000000, ('MC', 2): 3851199981745923091580310721488625, ('m', 14): 2273276314247834074536000000, ('MC', 4): 8319765286090207729113318916500, ('m', 17): -2874993470489877779259000000, ('MC', 6): 365106141818103737021735203250, ('m', 10): -48537029428748559270214066500000, ('MC', 9): -46868054725204987802191422250, ('E', 1, 9): 63454520948895476065880173, ('m', 19): -1987517868619473098007750000, ('m', 18): 705321286441475242738500000, ('ME', 2, 2): -556290496590523520303839956, ('C', 2, 1): -7981556343711307950958728076171875, ('m', 20): 430414068631479537236625000, ('m', 21): -752998919592348625840875000, ('m', 22): 352712317659373320712875000, 'dis': 3249959146616401668614766748046875, ('C', 2, 6): 7044808284595808407486181298828125, ('C', 1, 2): -10563362560997952456511424902343750, ('C', 2, 2): 10778294016145939409815558251953125, ('sub', 5): 1278462687633006819466453613281250, ('C', 2, 11): 2468842047278370304197597314453125, ('C', 1, 4): -5688645857164308704816924414062500, ('E', 1, 7): 64929725325445433373973049, ('ME', 4, 7): 50835191194987167931200, ('sub', 7): 3218126111223402075832470703125, ('C', 2, 3): -8051770626089545158454273779296875, ('sub', 6): 339503427618912994246975683593750, 'dc': 9068702407598919378019097656250000, ('C', 2, 9): 3374381484181523475907803857421875, ('m', 3): -426792236707731478893673714224000000, ('C', 2, 5): 8200784301773451093124140771484375, ('C', 2, 7): 5548759550089684435854846337890625, ('sub', 4): 2925170923682539856748335644531250, ('ME', 1, 4): -455802358207971484705431370, ('m', 9): -121507582649669629862210576500000, ('ME', 1, 1): -6971690160625180250692751230, ('C', 2, 4): 11454184920674045028797613427734375, ('ME', 3, 6): 171304413301532117781000, ('MC', 11): -31341399328252305650719668000, ('ME', 6, 6): 4909697207558765479500, ('ME', 2, 3): -226515382664448733456578644, ('ME', 3, 4): 2533135768179183163470600, ('C', 1, 3): -7936765498383959559352888476562500, ('T', 3): 367931600648897858399377246386718750}),
('p', 11, 3, 3, 3, 1): (1115975238175105143750000, {('m', 4): -30233231131883571828780773121750000, ('ME', 3, 5): 3180294082171966118542500, ('MC', 3): 179338985312828316606989683804200, ('m', 6): -6768044525393432095901269131750000, ('MC', 7): 319623600487426931403555656200, ('C', 1, 10): 1763364557227810138036033300781250, ('MC', 10): -149010929715282808974401495300, ('ME', 3, 9): 526442713659216506101500, ('E', 2, 8): 88338739582519977765639068, ('m', 5): -60057795368268635550965016633000000, ('C', 1, 8): 1361032893006108499640443164062500, ('E', 2, 6): 113919317145272166474571896, ('m', 8): -578082711181597763140179966750000, ('MC', 8): -13901272598122629170605720800, ('E', 1, 10): 119717275925193396449895550, ('C', 1, 9): 1947435283516533256149618164062500, ('E', 1, 5): 29001523521548743252417270, ('E', 2, 11): -37348732655352107215042624, ('m', 7): -2871820595578379546107359243000000, ('MC', 5): 4705925834186299825402821014700, ('E', 1, 11): 65135408134605854876420506, ('C', 1, 5): -5637960602100617320997065820312500, ('C', 2, 8): 11298469307284873531775261718750000, ('E', 1, 8): 175734038298640426467173338, ('E', 2, 7): 116169340170491975190496612, ('E', 1, 6): 120393407099859685607753226, ('E', 2, 9): 47618585773376463412100464, ('m', 13): -739378613805980450319648000000, ('C', 1, 11): 808681998063175659283128125000000, ('m', 15): -17522802841937320512933000000, ('E', 2, 5): 56642594352423148196306720, ('m', 11): -30411370080622376619348391125000, ('C', 1, 6): -2935323541790773559764451562500000, ('C', 2, 10): 6743274812617147741808249023437500, ('ME', 1, 2): -12282392650783148680849190564, ('m', 12): -1086594803495983697342268000000, ('ME', 1, 3): -4413875445781466412596436920, ('MC', 1): 12330682355258923461972164534024700, ('E', 2, 4): -118235377114997179230026116, ('m', 16): -4781859019218753446088000000, ('MC', 2): 9875317245106081125331663634938700, ('m', 14): -20002146050182962076578000000, ('MC', 4): 19827440476946142868942725621200, ('ME', 6, 6): 12793219862076554782500, ('m', 17): -6962718040691386621855500000, ('MC', 6): 887659934594347841832780609700, ('m', 10): -114239296225896608171129001750000, ('MC', 9): -115797796214333501429424146300, ('E', 1, 9): 159323989257098085937037594, ('m', 19): -6973473988637081290728000000, ('m', 18): 2684418348458170309733250000, ('ME', 2, 2): -1361064209403756379556336068, ('C', 2, 1): -19519750516218296094982054003906250, ('m', 20): 1048774862504281466338875000, ('m', 21): -2255789425323191881558312500, ('m', 22): 1358357039988859048088250000, 'dis': 5079860686312472586564879130859375, ('C', 2, 6): 18690789174201870547208866210937500, ('C', 1, 2): -24544373898086280319700141601562500, ('C', 2, 2): 28212919229922014477554875000000000, 'dc': 36923596570312003993926691406250000, ('sub', 5): 3186844589422128629937931933593750, ('C', 2, 11): 5649234653642436765887630859375000, ('C', 1, 4): -14667581154197853266181843750000000, ('E', 1, 7): 165146166946447645998733482, ('C', 2, 3): -19117418851996594456586463867187500, ('sub', 6): 480279031369356781306007031250000, ('ME', 3, 4): 5757861292370647504629000, ('C', 2, 9): 8652147098878655411105863281250000, ('m', 3): -1000242269431398089153210021223000000, ('C', 2, 5): 21647925500006905196399191406250000, ('C', 2, 7): 14689289021303091170256926757812500, ('sub', 4): 7929357460371893797368679687500000, ('ME', 1, 4): -1371236029423628045959901860, ('m', 9): -286764063647818639052617584250000, ('ME', 1, 1): -17909406620091231614203445540, ('C', 2, 4): 23885039600294966528683705078125000, ('MC', 11): -88137615715256638187961517800, ('ME', 4, 7): 124498995193845471430500, ('ME', 3, 6): 360901476055310605702500, ('ME', 2, 3): -557205408450115981107737812, ('C', 1, 3): -23229419033454374069060586914062500, ('T', 3): 875714883069031375835795829785156250}),
('p', 11, 3, 3, 3, 2): (2601163146236382243750000, {('m', 4): -76311751773961297651902274292250000, ('ME', 3, 5): 8011864851789470940442500, ('MC', 3): 453109664196878161255429816257000, ('m', 6): -17099972089986608972567198012250000, ('MC', 7): 801136715968756564628548929000, ('C', 1, 10): 4457415798250550030372022363281250, ('MC', 10): -374772249727785990901425556500, ('ME', 3, 9): 1319921805549109348861500, ('E', 2, 8): 223050601022328537921960972, ('m', 5): -151674821296949611067693332821000000, ('C', 1, 8): 3437384522378336766365511914062500, ('E', 2, 6): 287402558717162379800215704, ('m', 8): -1457047890486983008028378319750000, ('MC', 8): -35364046491544782299555088000, ('E', 1, 10): 302034102419177835038386470, ('C', 1, 9): 4919687307201093312869821289062500, ('E', 1, 5): 73081005078852489832459950, ('E', 2, 11): -94233911361351423950796576, ('m', 7): -7253205435003632083150175241000000, ('MC', 5): 11874183002492372734023947653500, ('E', 1, 11): 164198156104645493552165874, ('C', 1, 5): -14236133441508541286206461914062500, ('C', 2, 8): 28531177142730868814821207031250000, ('E', 1, 8): 443580482123843584005312162, ('E', 2, 7): 293241535771939213714340868, ('E', 1, 6): 303854640366553205970726354, ('E', 2, 9): 120200640996691396920890016, ('m', 13): -1864933090468590591736776000000, ('C', 1, 11): 2050523101857938119626332812500000, ('m', 15): -27601293754847295483921000000, ('E', 2, 5): 142713445205832949652274480, ('m', 11): -76990381004407200132693671625000, ('C', 1, 6): -6815865558354215786176085742187500, ('C', 2, 10): 17027616910721122959242065429687500, ('ME', 1, 2): -31034041956363464204958249636, ('m', 12): -2877405265926153864054291000000, ('ME', 1, 3): -11151716694789606114463771080, ('MC', 1): 31162484120761588054452607044739500, ('E', 2, 4): -298370613150089597247222804, ('m', 16): -10289411120772633591831000000, ('MC', 2): 24937141600603800988437906456841500, ('m', 14): -22988626047806408850486000000, ('MC', 4): 49989555678983971023326542986000, ('m', 17): -22751186918214201649903500000, ('MC', 6): 2239449255444469203812465884500, ('m', 10): -288345383398678907806848527250000, ('MC', 9): -290555477945972221304066791500, ('E', 1, 9): 402077280029278989454209666, ('m', 19): -18629728024779593270848500000, ('m', 18): 1526320378587458155392750000, ('ME', 2, 2): -3437707895283566017945778052, ('C', 2, 1): -49304704614204791372230165722656250, ('m', 20): 3513224339299934856700875000, ('m', 21): -4110347464776718485263812500, ('m', 22): 3828961544118610573077750000, 'dis': 12826792866295149980541606708984375, ('C', 2, 6): 45225294032193537578383629882812500, ('C', 1, 2): -61982041592662830942512235351562500, ('C', 2, 2): 71266413764917289209158046875000000, 'dc': 93261057742643705567946738281250000, ('sub', 5): 8046360515638877855539179199218750, ('C', 2, 11): 14265588571365434407410603515625000, ('C', 1, 4): -37036131302116862966636104687500000, ('E', 1, 7): 416874191129498375547446658, ('C', 2, 3): -48284673338332578108223655273437500, ('sub', 6): 1410749266356179473716587304687500, ('ME', 3, 4): 14520179569157348458809000, ('C', 2, 9): 21847802189562008656731808593750000, ('m', 3): -2525610468435079311428558370801000000, ('C', 2, 5): 54665435183389290013254082031250000, ('C', 2, 7): 37094880976152617383608196289062500, ('sub', 4): 20026222983344874663006309375000000, ('ME', 1, 4): -3463566949364527569676083540, ('m', 9): -723087525775298023801028717250000, ('ME', 1, 1): -45222166131973806127215726660, ('C', 2, 4): 60303422393384279626146462890625000, ('MC', 11): -222866937772899102485180133000, ('ME', 4, 7): 312466141792693670110500, ('ME', 3, 6): 912452906529066680902500, ('ME', 6, 6): 31965082886747750392500, ('ME', 2, 3): -1406427682686423226852160148, ('C', 1, 3): -58649277926373554301896176757812500, ('T', 3): 2210884366562196721483012514941406250}),
('p', 11, 3, 3, 3, 3): (148261622506594156170000000, {('m', 4): -4764861469275053602399733401166775000, ('ME', 3, 5): 647004001909588241455987500, ('MC', 3): 28049953542244916808304453702347840, ('m', 6): -1035342088556750375898692459737275000, ('MC', 7): 44557709026522125457895130870640, ('C', 1, 10): 276671848714825249466694626074218750, ('MC', 10): -22608212691579993848566709199260, ('ME', 3, 9): 68497688619766118981659500, ('E', 2, 8): 13700462274392398238482683884, ('m', 5): -9320112583280334458295016733591400000, ('C', 1, 8): 211869568733273587583491624609375000, ('E', 2, 6): 17493440747899012918985275992, ('m', 8): -93072123000144360582899681839650000, ('MC', 8): -1831332741456413851526596796160, ('E', 1, 10): 18825961228415343919762851874, ('C', 1, 9): 303867992895325795290570704882812500, ('E', 1, 5): 4690650553801643143321546954, ('E', 2, 11): -5906715352249077353571493408, ('m', 7): -444816034545821399002393747191900000, ('MC', 5): 704182017249275743183541391634740, ('E', 1, 11): 10231754063658348880219222498, ('C', 1, 5): -875915730269045757290540922812500000, ('C', 2, 8): 1762121115776563733295363168750000000, ('E', 1, 8): 27610625649462738592030058686, ('E', 2, 7): 17901837460897575245746421500, ('E', 1, 6): 18936210855194666270964426678, ('E', 2, 9): 7362641291255120407276325824, ('m', 13): -46082366750640164995926428400000, ('C', 1, 11): 132151502403730055285006442382812500, ('m', 15): -9303906099780899298134756400000, ('E', 2, 5): 8823953187999625363866165680, ('m', 11): -4951674966540511624107037160400000, ('C', 1, 6): -442766246742575309752554944140625000, ('C', 2, 10): 1046271053091171422617065818164062500, ('ME', 1, 2): -1921131875826016938463053676988, ('m', 12): -407952517044484302057737315025000, ('ME', 1, 3): -692827503545629546411902188840, ('MC', 1): 1933307474926518484118146493593634940, ('E', 2, 4): -18455287486096115153638043116, ('m', 16): -2852794520021003044096130400000, ('MC', 2): 1538929508871833916598996998433857140, ('m', 14): 17376661930148352222724677600000, ('MC', 4): 3050819491634425311695696087857040, ('m', 17): 387405778626349718106405600000, ('MC', 6): 136882654111544770686654199305940, ('m', 10): -18323839996491387035585262658275000, ('MC', 9): -17271409782403301036014123069460, ('E', 1, 9): 25019866412507984552453362250, ('m', 19): 1162584888926023782955435725000, ('m', 18): -2657431402291427199924126525000, ('ME', 2, 2): -216061635948594401630503193380, ('C', 2, 1): -3052005024783400904694745821582031250, ('m', 20): -900456278766093863938948275000, ('m', 21): -561261737084720191318873837500, ('m', 22): -2161774468766415947023842525000, 'dis': 790994755715387197852001487294921875, ('C', 2, 6): 2921125612050131086272473118554687500, ('C', 1, 2): -3828110224448453261881297042382812500, ('ME', 3, 6): 89069521352663955250762500, ('C', 2, 2): 4320657842018841371927699045507812500, 'dc': 5787050012500927984955790759375000000, ('C', 2, 11): 881060557888281866647681584375000000, ('C', 1, 4): -2285024958812398472121555601757812500, ('E', 1, 7): 25943679479184998334133300842, ('C', 2, 3): -2987202744801849242811542820117187500, ('sub', 6): 72691911356327638041660663671875000, ('C', 2, 9): 1345960711940392006255901907812500000, ('m', 3): -156120365161521804197454490843875900000, ('C', 2, 5): 3384589691624434254274398075000000000, ('C', 2, 7): 2293908616769869782383542081445312500, ('sub', 4): 1239217272740728994469170735742187500, ('ME', 1, 4): -213231162021091176059066952700, ('m', 9): -45961717410542789077180116064900000, ('ME', 1, 1): -2771124724010005215911129385920, ('C', 2, 4): 3736001837069711303754572507812500000, ('MC', 11): -13002524224538298460528816435560, ('ME', 4, 7): 19695292465808035426204500, ('ME', 2, 3): -88849878730945369460908416076, ('ME', 6, 6): 739464665712831063648000, ('ME', 3, 4): 1114334728666641822967728000, ('C', 1, 3): -3642324098518326053420925067382812500, ('sub', 5): 491842442969697400571170185468750000, ('T', 3): 136769973130480686637411747570019531250}),
('p', 8, 0, 1, 4, 0): (1151025476562500,{(3, 6): 1220708712238155, (4, 1): -57722917132650000, (3, 7): 253417110525720, (2, 3): -61747236739294800, (0, 8): 2649481230499360, (0, 2): -3194917537769107920, (0, 5): -72693037687131120, (0, 1): -7978866280090828320, (0, 4): -350670104867320560, (0, 11): 414385611467520, (3, 5): 3401180481868330, (4, 0): -358259057786190000, (4, 3): 2223273464685000, (3, 0): -1063054376146155140, (2, 10): 1217796528864, (3, 4): 5998953905830620, (2, 7): 805101585506220, (3, 1): -289848549915295140, 'total': 94118202070500137200, (2, 6): 3651518505253780, (0, 7): 7459881227112240, (3, 2): -54842638008799410, (4, 7): 180971905382500, (0, 3): -1156926098601665280, (2, 5): 7343384894675214, (2, 1): -1033547638362009540, (4, 6): 321710470095000, (2, 0): -2997611322500143536, (2, 2): -301726106728837560}),
('p', 8, 0, 1, 4, 1): (333429844687500000,{(3, 6): 309916816069388925, (4, 1): -57099871360364580000, (3, 7): 47164204287946100, (2, 3): -15997135027388153700, (0, 8): 1017994688266397456, (0, 2): -832387013988518574960, (0, 5): -21424120156049220680, (0, 1): -2078559234343786692960, (0, 13): 380173635394570776, (0, 4): -97948264627207265760, (3, 5): 798758733400590600, (0, 11): 224664727667140860, (4, 0): -404053532677809828000, (4, 3): 1556316136821207000, (3, 0): -606268532904403878300, (2, 7): 227946332964307590, (2, 10): 7116820495339414, (4, 6): 91075442241129000, (3, 1): -124631202040846571400, 'total': 25255689261872895394800, (2, 6): 1070101361487417590, (0, 7): 2551579587237582620, (3, 2): -16955628634385045550, (2, 5): 2076484804860965384, (4, 7): 29073799851051500, (3, 4): 1237931152733704500, (0, 3): -309430566494429785764, (2, 1): -324490169086192776920, (2, 0): -1132214016275492347296, (2, 2): -82518928349268103770}),
('p', 8, 0, 1, 5, 0): (1986131039062500,{(2, 5): 15346791922008465, (4, 0): -2762887229238510000, (0, 3): -2155950273486068820, (0, 1): -15015556368182898000, (4, 5): 869655876726250, (3, 1): -769319017508175090, (5, 5): 598512751629500, 'total': 184657410905797704600, (3, 4): 13527998494597248, (0, 8): 3820103431914680, (5, 0): -1920327006894516000, (2, 2): -570529492020771060, (0, 2): -5948361953258249100, (4, 1): -287558445058912500, (2, 1): -2118870455422496490, (2, 3): -122176066033520190, (2, 7): 1316603526510295, (5, 3): 14786283127851000, (2, 6): 6740849635318830, (5, 4): 876976229312000, (0, 4): -650069367837982400, (3, 6): 1421491116401280, (3, 9): 2086053288858, (3, 5): 7552160532852880, (3, 2): -105808588458386400, (0, 10): 932373776367180, (0, 7): 12792435152654450, (5, 2): 79026824371710000, (2, 0): -7688519458621875720, (3, 0): -4279368373178239440, (0, 5): -132505528486996120}),
('p', 8, 0, 1, 5, 1): (205451400000000,{(5, 2): 9509545346238000, (2, 5): 1604838619016745, (4, 0): -323161099407115200, (0, 3): -202858733491616160, (0, 1): -1439345594969370000, (3, 1): -79723310700337920, (5, 5): 88495504005300, 'total': 18022672471293438000, (4, 5): 101587370002650, (3, 6): 176557681732890, (3, 4): 1448983315021704, (0, 11): 228030662970500, (5, 0): -225333561758936400, (0, 8): 489330297860240, (2, 2): -61773277705143480, (3, 9): 6426238840284, (0, 2): -563939243880124000, (4, 1): -33635268940234500, (2, 1): -233222595780421170, (2, 3): -13104815438218770, (2, 6): 679414406080140, (0, 4): -60699191478470400, (5, 3): 1940199176735400, (3, 5): 861332521091490, (3, 2): -10451246221028700, (5, 4): 191575299157200, (0, 7): 1286937434310750, (2, 7): 126121640545485, (2, 0): -862336605420876960, (3, 0): -464083923278172120, (0, 5): -12303621243146800}),
('p', 8, 1, 1, 3, 0): (3140156250,{'cap': 3096146470177734375, (2, 2): -539352835560, (2, 3): -110024710950, (0, 11): 607489269, (0, 2): -8382691139592, (0, 7): 19717498094, (0, 1): -20353869440124, (2, 5): 13527583020, (2, 1): -1898806763700, (3, 0): -1803709769400, (0, 5): -199239360012, (3, 1): -372020926200, 'total': 232990173630270, (3, 4): 986458200, (0, 8): 6641410542, (3, 2): -47588892120, (2, 7): 1461359445, (2, 6): 6770029700, (0, 4): -956520742980, (3, 7): 17169740, (2, 0): -5787741996960, (0, 3): -3107125373121}),
('p', 8, 1, 1, 3, 1): (760134375000,{'cap': 845964298650023437500, (2, 2): -108506592323976, (2, 8): 62096763148, (2, 3): -21668134620594, (0, 2): -2020567407616296, (0, 7): 6492898255557, (0, 1): -4736489287933260, (2, 5): 2783819244108, (2, 1): -395279743134276, (3, 0): -277471181988000, (0, 5): -56192465411964, (3, 1): -57513780324000, 'total': 52844024961868140, (3, 4): 151478964000, (0, 8): 2407775572212, (3, 2): -7369484522400, (2, 7): 469700983227, (2, 6): 1566704027672, (0, 4): -253762105230720, (3, 7): 2366254800, (2, 0): -1253998539237444, (0, 11): 308249688780, (0, 3): -782437327445466}),
('p', 8, 4, 2, 3, 0): (44378906250,{(2, 6): 27722495780, (2, 3): -1554849214940, (0, 7): 104967848685, (0, 1): -196821963928800, (3, 1): -10118372156550, (0, 10): 25002882954, (4, 0): -9157633066680, (4, 1): -1984130782200, (4, 4): 105293010480, (6, 5): 4914646875, (2, 5): 114885736290, (4, 3): 189142133460, 'cap': 40025748973710937500, (2, 1): -29601004493340, (6, 1): 780713718750, (0, 8): 17018478036, (0, 2): -76440555429210, (2, 2): -8583119291880, (5, 0): -2085595575000, (3, 2): -2277379762560, (3, 5): 49369543305, (3, 0): -40595809819740, (4, 5): 20757200460, (0, 4): -7332532056150, (0, 5): -1383353195406, 'total': 11997998307695400, (2, 0): -89469183235320, (3, 4): 148669028130, (0, 3): -25968111089634}),
('p', 8, 4, 2, 3, 1): (63573103125000,{(2, 6): 45646949821830, (2, 3): -2434522020467110, (0, 7): 246272432828667, (0, 1): -288243340753321800, (3, 1): -20357585999298450, (4, 0): -6770344361306820, (4, 1): -1619868583395300, (4, 3): 214405864828540, (2, 11): 43386004500510, (6, 5): 2067639496875, (2, 5): 174643955120860, 'cap': 57925339832415644531250, (4, 5): 25545859435290, (2, 1): -47745776106403200, (6, 1): 240942060843750, (0, 8): 88362384727848, (0, 2): -108998787895573128, (2, 2): -13313390946626820, (5, 0): -585889718400000, (3, 2): -3939463150048440, (3, 5): 78461092819695, (3, 0): -73557674788564260, (4, 4): 116747374296770, (0, 4): -10822751350297530, (0, 5): -2218855959499970, 'total': 17909268173529883500, (2, 0): -141877363716905880, (3, 4): 281549650419870, (0, 3): -37192087137560782}),
('p', 8, 4, 2, 3, 2): (149971783500000,{(2, 3): -4972902820051768, (0, 7): 550678936452204, (0, 1): -690855362194190760, (3, 1): -80413171365129120, (0, 8): 73960887994812, (4, 0): -17204180512903692, (4, 1): -4148114415066930, (2, 9): 15513681822282, (5, 4): 20019566744100, (4, 4): 166021754683862, (4, 3): 267162383119324, 'cap': 148896525356899851562500, (2, 1): -124990177976777610, (6, 1): 1646490220452000, (0, 2): -264878306972697264, (2, 2): -32088310256302944, (5, 0): -2097905288787000, (4, 5): 25444187036499, (3, 2): -16694879081986224, (3, 5): 367065703673472, (6, 5): 923635746000, (3, 0): -283984662012609096, (2, 5): 155071310854624, (0, 4): -27572372040776808, (0, 5): -5834563383679100, 'total': 43029594682667323500, (2, 0): -400192335277985712, (3, 4): 1281093980283852, (0, 3): -91812560597779672}),
('p', 8, 7, 3, 3, 0): (1247520487500,{(0, 3): -322103265697332, (2, 3): -23112221734504, (0, 1): -3434527814817526, (3, 2): -101126792448326, (3, 4): 5815672935913, (4, 0): -138571217398656, (0, 7): 4769128258832, 'total': 1242879825173364000, (5, 2): 1289479892814, (3, 0): -1760989921580169, (3, 8): 2310079721747, (0, 5): -43800777433494, (0, 2): -1064945810879712, (2, 1): -595975636737768, (3, 1): -521756371968580, (0, 4): -118360570581628, (4, 1): -23151617889498, (5, 3): 289893115938, 'cap': 826037772803753906250, (4, 3): 901798614738, (2, 2): -151341003093336, (5, 0): -21967256925264, (2, 0): -1845799173527960}),
('p', 8, 7, 3, 3, 1): (2495040975000,{(0, 3): -756867420664488, (2, 3): -53647211828966, (0, 1): -7544725760792654, (3, 2): -228009208859884, (4, 0): -271322446441914, (0, 7): 22636195213492, 'total': 2697172550289551250, (5, 2): 3496246739766, (3, 0): -3867602548707576, (0, 5): -111292607203668, (0, 2): -2396361699207864, (2, 1): -1369822529387382, (3, 1): -1159899855804410, (0, 4): -291086179855424, (4, 1): -44570450551662, (5, 3): 878934711147, 'cap': 1794959946068343750000, (3, 8): 2025886399558, (4, 3): 1671420450672, (2, 2): -348890079867924, (5, 0): -53103262619841, (3, 4): 13572165370082, (2, 0): -4240309623354280}),
('p', 8, 7, 3, 3, 2): (999600000,{(0, 3): -297985816680, (2, 3): -23658476800, (0, 1): -3133452961170, (3, 2): -92719401160, (4, 0): -111555486560, 'total': 1101472172136000, (5, 2): 2015137490, (3, 0): -1529648039472, (0, 5): -28443353838, (0, 2): -1002814005780, (2, 1): -645613331440, (3, 5): 339331963, (3, 1): -464483240305, (0, 4): -93608421192, (5, 3): 542462630, (4, 1): -17880452030, 'cap': 784342192605468750, (4, 3): 633569030, (2, 2): -160221957520, (5, 0): -27508690440, (3, 4): 5990739592, (2, 0): -2025797645760}),
('p', 8, 7, 3, 3, 3): (8748337500,{(0, 3): -3232816451595, (2, 3): -154686805980, (0, 1): -24796632951545, (3, 2): -670975691570, (4, 0): -1434325783100, (3, 4): 44676069302, (0, 7): 140139945715, 'total': 8511885581346000, (5, 2): 23863942800, (3, 0): -12176913941892, (0, 5): -449552932263, (0, 2): -8773540545510, (2, 1): -4861593344580, (3, 1): -3519148830050, (0, 4): -1294059908102, (4, 1): -236859332850, 'cap': 8082874951242187500, (3, 5): 7110118298, (5, 3): 6955207900, (2, 2): -1125438938580, (5, 0): -292346162500, (2, 0): -16251827910780, (4, 3): 8930202950}),
('p', 11, 7, 4, 3, 0): (5046333390000000,{(0, 5): -13331990313373543464, 'total': 1680871403633439918127500, (2, 3): -3283877986010222825, (2, 2): -26376369733967482600, (0, 2): -396797711656765099366, (0, 1): -1050851288319125665260, (3, 4): 1056193654643890900, (4, 1): -779204785423379700, (4, 3): 50225214311834975, (9, 4): 73195200864000, (4, 0): -4595064793922998500, (0, 4): -51684035585183140430, 'cap': 3453403455656640877685546875, (2, 1): -119023733872872101700, (0, 7): 1471479146227830474, (0, 3): -147319223517866467305, (3, 2): -19105437032792009200, (4, 4): 12984533129526850, (3, 5): 189516432692118500, (5, 0): -188361819777600000, (6, 5): 260992384000000, (0, 10): 187242687426005526, (3, 0): -385390462028069295000, (2, 0): -402693772868233539000, (3, 1): -106536180817475518200}),
('p', 11, 7, 4, 3, 1): (233926560000000,{(0, 5): -711668954994386136, 'total': 86165730484208671432500, (2, 3): -156026333489095461, (2, 2): -1292294669498286888, (0, 2): -21165016058752783728, (0, 1): -54525226474683643644, (4, 1): -59937291938399484, (4, 3): 4383867206199957, (3, 4): 46151078562879930, (4, 0): -334719434215005420, (0, 4): -2809528746677698398, 'cap': 176263891556936828818359375, (2, 1): -5798233638131135796, (0, 7): 73323139804233564, (0, 3): -7985597643601444755, (3, 2): -910181094107001528, (4, 4): 1239557768150022, (3, 5): 7680443279734252, (5, 0): -14800213412544000, (3, 0): -18569816556462438876, (9, 4): 10442896216320, (6, 5): 17835406880000, (2, 0): -19935978184006015320, (3, 1): -5035115770491250584}),
('p', 11, 7, 4, 3, 2): (38987760000000,{(0, 5): -130232035550230056, 'total': 15532179409857307207500, (2, 3): -27469916549630331, (2, 2): -231128784576229848, (0, 2): -3835018768270547088, (0, 1): -9821921078096136324, (4, 1): -10458107069061764, (4, 3): 778219499995147, (3, 4): 8280395211709830, (4, 4): 225984329880762, (4, 0): -58815741122076820, (0, 4): -512940866897935458, 'cap': 31968698572001793369140625, (2, 1): -1034045984608375116, (0, 7): 13518596111121444, (0, 3): -1451548284808870605, (3, 2): -164721795040982088, (3, 5): 1417127198668692, (5, 0): -3326190229824000, (3, 0): -3340673718392242596, (9, 4): 2510470782720, (6, 5): 3627072480000, (2, 0): -3584187947750199720, (3, 1): -901576951933807464}),
('p', 11, 7, 4, 3, 3): (46785312000000,{(0, 5): -171519583089574824, 'total': 20174456662442426767500, (2, 3): -36961904997437259, (2, 2): -302288678811382872, (0, 2): -5055153225542016912, (0, 1): -12904187249197193796, (4, 3): 1120957354520283, (6, 5): 5969566880000, (4, 1): -15097429432803396, (3, 4): 11178814211779110, (4, 0): -82889847403888980, (0, 4): -677190321043305282, 'cap': 41418253323445340712890625, (2, 1): -1353739806389738124, (0, 7): 17768849049785316, (0, 3): -1921531262818539645, (3, 2): -211593932421552072, (4, 4): 319753071841818, (3, 5): 1950220512131668, (5, 0): -3096578767296000, (3, 0): -4264527451787005284, (9, 4): 2253920666880, (2, 0): -4634832644113591080, (3, 1): -1165179656372870376}),
('p', 11, 7, 4, 3, 4): (30232047571156500865950000,{(0, 5): -56739844229053199798308332748, 'total': 11664701900551082223764449797285000, (2, 3): -12683091350016819379507969690, (2, 2): -188199904361488760773129353620, (0, 2): -2058083504733912702542390842080, (0, 1): -5767910636780364528627518706072, (4, 1): -9064854459130012555126905000, (3, 4): 3581545277332180592286327523, (9, 4): 4270031134250783234704125, (4, 0): -55588904632108957078992302000, (0, 4): -229025834521259792799544187124, 'cap': 31544923032757650987802653892226562500, (2, 1): -817699438113293391892193043240, (0, 7): 5790105676794117668984933596, (0, 3): -647441716655032202699507144580, (3, 2): -156044651187995327083402096888, (6, 5): 3618558209555909603613000, (10, 4): 3200407622396217516642750, (3, 5): 656713253711958324640503426, (5, 0): -4261992299359598885137231000, (3, 0): -3274208617970745854903642675628, (11, 4): 2366436876751023266952250, (2, 0): -3403630221807493873796778792300, (3, 1): -747252957285641483273489747736}),
('p', 8, 0, 0, 6, 0): (5263671875,{(0, 13): 55590192, (0, 5): -97824711600, (0, 11): 34974300, (0, 2): -6616503751200, (0, 8): 1825673892, 'total': 49897315271300, (0, 1): -18739795166400, (0, 7): 6765330600, (0, 4): -552031583400, (0, 3): -2099110690908}),
('D', 0, 0): (2368399687500,{(2, 6): 5430345704736, (0, 4): -331420736940944, (0, 3): -1223763672497436, (2, 5): 13025849568690, (0, 1): -9935556335286120, (2, 1): -1761714621108288, 'cap': 2049682373634843750000, (3, 2): -49308186774000, (3, 0): -1794687338699640, (3, 5): 1025550939980, (2, 3): -113742433805742, (4, 0): -762839636383440, (5, 2): 13005356364000, (5, 6): 300556687200, (3, 4): 3184897585100, (2, 7): 803300977617, (2, 9): 91592575296, (2, 2): -530837514988776, (4, 5): 237852782580, (4, 1): -79173517361400, (3, 1): -356848486163400, (5, 0): -466638855753840, (5, 5): 841889438880, (0, 2): -3687509048650896, (0, 7): 2759299211362, 'total': 629916716652141600, (2, 0): -5177415644714280, (0, 5): -58486073078272}),
('D', 0, 1): (1777617187500,{(2, 6): 3997195248000, (0, 4): -249293661865465, (0, 3): -912277739305338, (2, 5): 11648517911625, (0, 1): -7119034332964050, (2, 1): -1695852518658375, (5, 5): 336232951250, 'cap': 1570969784663330078125, (3, 5): 828277388750, (0, 10): 56496736737, (3, 2): -22294163718750, (3, 0): -789174657810000, (2, 9): 362309009125, (2, 3): -110409109083000, (4, 0): -415909747522500, (4, 5): 127374782500, (5, 2): 6144867093750, (0, 12): 163694262081, (5, 6): 98415659375, (3, 4): 2036627862500, (3, 6): 64298953125, (2, 2): -518853046320000, (4, 1): -43071806662500, (3, 1): -153855753975000, (5, 0): -229063125060000, (0, 8): 686112167762, (0, 2): -2705780416683309, (0, 7): 2835876699761, 'total': 438846012227861700, (2, 0): -4789624676490500, (0, 5): -44549451682253}),
('D', 1, 1): (3607152018750000,{(2, 6): 5630985559804100, (0, 4): -559237851381689900, (0, 12): 5363921942763804, (0, 3): -2111633323461900504, (0, 8): 4569619433352176, (0, 1): -17946941562256127400, (2, 1): -4348996115020416300, (5, 5): 574596112685000, 'cap': 3361363377375614296875000, (3, 5): 3411200334705625, (3, 2): -64544574609558750, (3, 0): -1886111697699600000, (2, 3): -246104568779542200, (5, 2): 56955031875000, (4, 0): -620071203957450000, (3, 4): 6733038226929000, (2, 5): 20054862619851850, (2, 2): -1261927089073161000, (4, 1): -86355472462350000, (3, 1): -413381905794884250, (5, 0): -299026776524280000, (3, 6): 762639778480375, (5, 6): 139157114387500, (0, 2): -6618066299384045856, (0, 7): 10350807565957124, 'total': 1144572235519634817000, (2, 0): -12478761240508726800, (0, 5): -100397671631261340}),
('D', 1, 2): (1464684375000,{(2, 6): 2156008345250, (0, 4): -201170949759360, (0, 3): -789957051047220, (0, 1): -6896707384228200, (2, 1): -1809705458772750, (5, 6): 13145891000, 'cap': 1378685065836914062500, (0, 10): 1247886182424, (3, 2): -25398798810000, (3, 0): -680556009949200, (3, 6): 117375621000, (2, 3): -101881274029500, (4, 0): -219949566883200, (5, 2): 2685645270000, (3, 4): 2351150417000, (3, 5): 951598159400, (4, 5): 63569787400, (2, 5): 7980925778525, (2, 2): -524983581412500, (4, 1): -22524736542000, (3, 1): -152969292630000, (5, 0): -105337663015200, (5, 5): 104659066400, (0, 2): -2500115785840680, (0, 7): 1916731147310, 'total': 434510281598408400, (2, 0): -5157960776707200, (0, 5): -33880038088456}),
('D', 1, 3): (1464684375000,{(2, 6): 2156008345250, (0, 4): -201170949759360, (0, 3): -789957051047220, (0, 1): -6896707384228200, (2, 1): -1809705458772750, (5, 6): 13145891000, 'cap': 1378685065836914062500, (0, 10): 1247886182424, (3, 2): -25398798810000, (3, 0): -680556009949200, (3, 6): 117375621000, (2, 3): -101881274029500, (4, 0): -219949566883200, (5, 2): 2685645270000, (3, 4): 2351150417000, (3, 5): 951598159400, (4, 5): 63569787400, (2, 5): 7980925778525, (2, 2): -524983581412500, (4, 1): -22524736542000, (3, 1): -152969292630000, (5, 0): -105337663015200, (5, 5): 104659066400, (0, 2): -2500115785840680, (0, 7): 1916731147310, 'total': 434510281598408400, (2, 0): -5157960776707200, (0, 5): -33880038088456}),
('D', 1, 4): (330740566406250,{(2, 6): 526245727256865, (0, 4): -46871117773307100, (0, 3): -179220092548057680, (0, 1): -1531099371768674400, (2, 1): -391339067946639120, (5, 6): 14195569258750, 'cap': 314130310003538847656250, (0, 10): 277472349178794, (3, 2): -4303266527175000, (3, 0): -158362089818740500, (3, 6): 39072997535000, (2, 3): -22526097277430040, (4, 0): -72561719715408000, (5, 2): 1053664137487500, (3, 4): 441413483568750, (3, 5): 221968106433500, (4, 5): 21782069806000, (2, 5): 1867797868935880, (2, 2): -114147036532585350, (4, 1): -7484426583480000, (3, 1): -30248163649935000, (5, 0): -39421386328863000, (2, 9): 6905219930280, (5, 5): 54258283191000, (0, 2): -558314664551395290, (0, 7): 490776293319480, 'total': 96730080438132926400, (2, 0): -1124732462686172340, (0, 5): -8186335135977656}),
('o', 5, 5, 5, 5, 5): (43750, {6: 16509, 4: -196185, 2: -2714040, 'sum': 17414950, 1: -7106736, 3: -884730}),
('o', 5, 6, 4, 3, 4): (5, {'t': 276600, 'sum': 2800, 2: -136, 1: -544}),
('o', 5, 6, 5, 5, 5): (30625, {6: 9369, 4: -252609, 2: -5361342, 'sum': 39390190, 1: -15559152, 3: -1466808}),
('o', 5, 6, 6, 5, 6): (65625, {8: 203, 4: -353395, 't': 51100546875, 3: -2039772, 2: -7620900, 'sum': 63296625, 1: -23212560, 6: 14870}),
('o', 5, 7, 4, 3, 4): (25, {'sum': 42100, 2: -1608, 1: -8340, 't': 5698800}),
('o', 5, 7, 5, 5, 5): (4375, {4: -106872, 3: -410688, 2: -2095440, 'sum': 18448240, 1: -4106880}),
('o', 5, 7, 6, 5, 6): (100625, {'t': 343760381250, 6: 69693, 4: -1314648, 2: -21433770, 'sum': 228231140, 1: -68235624, 3: -6409020}),
('s', 5, 7, 7, 6, 3): (1437500, {('T', 3): 17472176250000, ('MC', 2): 143492107903, ('ME', 3, 4): 485952, ('MC', 3): 35441189893, ('ME', 1, 6): 488124, ('ME', 1, 3): -51163986, ('MC', 5): 1148163973, ('ME', 1, 2): -168529860, ('MC', 7): -1947215147, ('MC', 6): -1126896437, ('MC', 1): 473003097613, ('MC', 4): 7905596083, ('ME', 2, 5): 485952, ('ME', 1, 1): -245023296, ('ME', 2, 3): -10138122, ('ME', 2, 2): -25584165, ('ME', 1, 4): -10139208}),
('o', 5, 8, 4, 3, 4): (25, {'sum': 137872, 2: -6432, 1: -7632, 't': 22795200}),
('o', 5, 8, 5, 5, 5): (5625, {'sum': 66941560, 4: -421608, 2: -5948030, 1: -7143800, 3: -1033770}),
('o', 5, 8, 6, 5, 6): (4375, {'t': 58348368750, 3: -568218, 2: -2900148, 4: -144348, 1: -6621948, 'sum': 31415308}),
('s', 5, 8, 7, 6, 3): (50546875, {('T', 3): 2671828407187500, ('ME', 7, 1): 11130696, ('ME', 3, 1): -3535022520, ('MC', 7): 5738163484, ('ME', 3, 4): 13555284, ('ME', 2, 5): 19459530, ('ME', 6, 1): 48072390, ('ME', 5, 2): 2473488, ('ME', 4, 1): -521089884, ('MC', 5): 195752451784, ('MC', 1): 37811510833384, ('MC', 3): 3877386731584, ('ME', 0, 5): -488110044, ('ME', 4, 3): 21108522, ('ME', 1, 3): -3568002360, ('ME', 1, 2): -14795360760, ('MC', 4): 942957303184, ('MC', 2): 13860141487984, ('ME', 0, 4): -3466383228, ('MC', 6): 39206573884, ('ME', 2, 2): -3610257780, ('ME', 0, 2): -47863179108, ('ME', 3, 2): -548504376, ('ME', 0, 8): 45759528, ('ME', 1, 4): -534281820, ('ME', 2, 1): -14747127744, ('ME', 0, 3): -14517711732, ('ME', 0, 7): 63737814, ('ME', 2, 3): -553863600, ('ME', 1, 1): -48483200100, ('ME', 0, 1): -137797451940}),
('s', 5, 8, 8, 6, 5): (19375000, {('MC', 6): -28458041836, ('ME', 5, 5): 462303, ('MC', 2): 31643311239284, ('ME', 1, 6): 323347332, ('T', 5): 4228535291250000, ('ME', 2, 5): 83449668, ('ME', 1, 1): -13604597103, ('MC', 8): -93830036596, ('ME', 3, 4): 6565800, ('ME', 2, 7): 58960962, ('ME', 1, 7): 287881818, ('ME', 2, 3): -336217890, ('MC', 3): 4172721357554, ('MC', 4): 910773535124, ('MC', 1): 124641684326564, ('MC', 5): 191089528244, ('ME', 1, 4): -884220240, ('MC', 7): -86471945116, ('ME', 2, 2): -981833508, ('ME', 1, 3): -3012233670, ('ME', 2, 6): 93645240, ('ME', 1, 2): -9029784132}),
('o', 5, 9, 4, 3, 4): (25, {'sum': 403456, 2: -17472, 't': 92625600, 1: -34944}),
('o', 5, 9, 5, 5, 5): (7875, {3: -4757088, 2: -24069568, 'sum': 256776928, 4: -1326768, 1: -48551168}),
('o', 5, 9, 6, 5, 6): (9625, {'sum': 987938170, 2: -89209554, 3: -18098226, 1: -227679882, 4: -4029528}),
('s', 5, 9, 7, 6, 3): (649143906250, {('ME', 1, 6): 265495389414, ('T', 3): 142723860796039687500, ('ME', 1, 1): -1455328734060306, ('ME', 7, 1): 4389954821742, ('ME', 0, 9): 2498540166402, ('MC', 5): 6502404280355158, ('MC', 3): 124403158488343798, ('MC', 1): 1083513445704014038, ('ME', 1, 4): -15316495762470, ('ME', 2, 2): -113002783280415, ('ME', 1, 3): -108729004981695, ('ME', 6, 2): 119638680756, ('ME', 3, 4): 466225810752, ('ME', 2, 1): -433466102254038, ('MC', 4): 30594480252210028, ('ME', 3, 1): -99035992814682, ('MC', 7): 123144298521118, ('ME', 5, 2): 605274371436, ('ME', 4, 3): 435956324556, ('ME', 4, 1): -11444128558296, ('ME', 2, 3): -17341726712415, ('ME', 3, 2): -17297947267797, ('ME', 0, 2): -1433318494396782, ('ME', 0, 7): 14347308612, ('ME', 0, 5): -13957247431932, ('ME', 0, 8): 1766016510762, ('ME', 1, 2): -455553575299704, ('ME', 2, 5): 471567100884, ('MC', 6): 2060331344656438, ('MC', 2): 372184497904146718, ('ME', 0, 3): -424651571640198, ('ME', 0, 4): -98009257336368, ('ME', 0, 1): -4197602305863960}),
('s', 5, 9, 8, 6, 3): (29845312500, {('MC', 1): 797202985215394255, ('ME', 6, 2): 476011416782, ('ME', 0, 9): 1067624826956, ('T', 3): 27171367388739843750, ('MC', 2): 155634703885552630, ('ME', 2, 1): -29436209397242, ('ME', 6, 1): 2004265569658, ('ME', 8, 1): 394854468110, ('ME', 0, 7): 5629657837476, ('ME', 7, 2): 305860288074, ('ME', 5, 3): 4286331645, ('ME', 3, 4): 7345410600, ('ME', 1, 2): -23470285255077, ('ME', 2, 5): 75147970160, ('ME', 5, 2): 434543447164, ('ME', 1, 8): 834430882527, ('ME', 7, 1): 2072757666073, ('ME', 0, 8): 5733113967768, ('ME', 2, 2): -4729878776946, ('MC', 5): 973157872636255, ('ME', 0, 3): -71987095505612, ('MC', 7): 134274730022005, ('MC', 6): 353696734221130, ('ME', 2, 6): 37156318840, ('ME', 1, 3): -8176253097583, ('ME', 1, 4): -2788486809345, ('ME', 1, 6): 1219500536047, ('ME', 0, 4): -34859502703224, ('ME', 1, 1): -78126393391730, ('MC', 3): 10585885795552005, ('ME', 0, 5): -12575158800340, ('ME', 2, 3): -523835284300, ('MC', 4): 2514153074717380, ('ME', 1, 7): 1372319718316, ('ME', 3, 2): -1008266076390, ('ME', 3, 1): -12192468338305, ('ME', 4, 1): -4454753559606, ('MC', 8): 182772226788880, ('ME', 0, 2): -142678218018160, ('ME', 0, 1): -304716674951550}),
('s', 5, 9, 9, 6, 3): (35988281250, {('MC', 7): -281129736691914, ('ME', 1, 9): 4337770683618, ('ME', 2, 8): 327690806374, ('MC', 1): 7078605860658190596, ('T', 3): 136430151632066406250, ('MC', 6): 546812700281046, ('MC', 8): -568562507245224, ('MC', 2): 846517292726494386, ('ME', 1, 6): 4432279801704, ('MC', 9): -484090628616384, ('ME', 6, 6): 7636044, ('MC', 3): 65768699758967826, ('ME', 1, 1): -76808544708955, ('MC', 4): 7609811687435916, ('ME', 3, 9): 24961164090, ('ME', 2, 7): 757435958106, ('MC', 5): 3810642846411156, ('ME', 2, 5): 742718153854, ('ME', 1, 4): -7597942350952, ('ME', 2, 6): 940518920481, ('ME', 3, 4): 10189194090, ('ME', 3, 7): 1699092375, ('ME', 1, 8): 5893987693200, ('ME', 4, 6): 271046430, ('ME', 1, 3): -20560772599380, ('ME', 2, 2): -5259033492839, ('ME', 2, 3): -1833461538486, ('ME', 1, 7): 6280758090626, ('ME', 1, 2): -53051796791508}),
('o', 5, 10, 4, 3, 4): (35, {'sum': 1821872, 2: -69792, 't': 524313600, 1: -211056}),
('o', 5, 10, 5, 5, 5): (9625, {'sum': 987938170, 2: -89209554, 3: -18098226, 1: -227679882, 4: -4029528}),
('o', 5, 10, 6, 5, 6): (12375, {4: -13403688, 2: -372181768, 'sum': 4426221560, 1: -1135370740, 3: -73898484}),
('s', 5, 10, 7, 6, 3): (1097015390625, {('MC', 1): 5735832074704404000, ('ME', 2, 1): -1815454040150084, ('T', 3): 973318103263161250000, ('MC', 3): 714930431614622000, ('ME', 2, 3): -45284546782600, ('ME', 7, 1): 33471960069516, ('ME', 1, 6): 1027009381800, ('ME', 2, 5): 1039126177100, ('ME', 6, 1): 48020752892, ('ME', 0, 2): -7785600421929288, ('ME', 2, 2): -445503807793660, ('MC', 6): 13473234789849000, ('MC', 2): 1918156450340053000, ('ME', 5, 2): 8562951808492, ('ME', 3, 1): -424240960616188, ('ME', 0, 3): -2240449546637300, ('MC', 4): 146610149700861000, ('ME', 3, 2): -73337371183284, ('ME', 0, 4): -549381094577700, ('ME', 4, 1): -59592056144060, ('ME', 6, 2): 803889965792, ('ME', 0, 5): -92899784245600, ('ME', 1, 2): -2045039132871928, ('ME', 1, 3): -414418743238200, ('ME', 1, 4): -70466803206100, ('ME', 1, 1): -6859860150302348, ('MC', 7): 16018660088848000, ('MC', 5): 40670791900207500, ('ME', 0, 1): -22227567140785980}),
('s', 5, 8, 6, 4, 4): (3557500, {('ME', 2, 3): 2874312, ('MC', 1): 1513260959448, ('MC', 2): 1068063565648, ('ME', 1, 1): -1642342352, ('ME', 5, 1): 300811136, ('ME', 4, 2): 3035524, ('ME', 6, 1): 159422423, ('MC', 3): 40433793048, ('ME', 0, 7): 483959010, ('ME', 1, 4): 5191104, ('ME', 0, 6): 524196054, ('MC', 4): 12269647648, ('T', 4): 51525405637500, ('ME', 0, 2): -2040853070, ('ME', 4, 1): 260745801, ('ME', 0, 3): -702219342, ('ME', 0, 8): 255503088, ('ME', 1, 2): -95864860, ('ME', 2, 1): -542122393, ('MC', 5): 7365420448, ('ME', 3, 2): 2905138, ('MC', 6): 7292549948, ('ME', 0, 5): 379633632, ('ME', 0, 1): -7006473915}),
('m', 5, 9, 9, 6, 7, 3): (10631250000, {(2, 3): -506799548430, 'total': 45954896897043000, (0, 1): -151696503441560, (0, 2): -62957111461986, (2, 2): -3868260743760, (5, 2): 631935675, (4, 0): -2002222404000, (3, 4): 96720675030, (2, 1): -16966294641240, (4, 3): 9878864100, (3, 2): -2193333325680, (3, 1): -12189762836160, (0, 7): 423721227964, (5, 0): -88387305300, (4, 1): -310398219600, 'cap': 35235632553234375000, (3, 0): -43107774820740, (0, 5): -2856806649264, (2, 0): -56318355691920, (0, 4): -10136143649360, (0, 3): -26160819978150}),
('m', 5, 10, 10, 6, 3, 3): (179149238793719606671875000, {'cap': 12790554409721346038761631745937500000, (2, 3): -26526990336710597413607382000, (0, 7): 10138858191715810948350388128, (0, 1): -14465680766487000458058039354000, (3, 1): -614660172056282570526199143000, (4, 5): 512220707955491607298280460, (2, 1): -857203553509109496846214380000, (4, 4): 1020326938518999840658239765, (4, 1): -19919250510111949962585017790, (3, 5): 767333023886806905331695000, (0, 2): -6158833270297763275046316766752, (2, 2): -195155105064946698845435094000, (3, 0): -2695765499988438336020996049000, (3, 4): 5400549654097416476503465200, (3, 2): -109171888586314275612483520200, (7, 5): 44979993704500111779258000, (8, 4): 53908352758101133177300800, (5, 0): -44988115228476021071698536000, (4, 6): 202995364593449395534442705, (6, 5): 67702811181078299473827000, (7, 4): 59499225341270707018118400, (4, 0): -121181876148666687741255764280, (8, 5): 19188418268867849669625000, (4, 3): 385438666477994166372432370, (0, 4): -741657777480466134751294609680, (0, 5): -155678668198203793123721015280, 'total': 4315449464122596956228301795720000, (2, 0): -3313553184688317571701354654000, (0, 3): -2323197509905246323313142433360}),
('m', 5, 10, 10, 6, 6, 4): (10965137826562500000, {(0, 3): -108315575116457608366335, (0, 1): -606037836400690262727165, (0, 4): -47891905482928864970052, 'total': 935458364749497402581670000, (4, 1): -1841466202833011344275, (0, 5): -16565133808828030752417, (2, 2): -18187783264577208458700, (11, 3): 498031321468612500, (4, 3): 65654410890205859075, (2, 3): -2820354548462533644600, (5, 0): -1105531329659965635000, (2, 1): -70328137547413332071100, 'cap': 652220048841620506576875000000, (2, 6): 24116603981715937200, (3, 0): -187876647004609136007000, (4, 0): -11647792324809503601200, (5, 2): 29155080815942480400, (3, 4): 665162172589311990780, (9, 2): 978503387063149350, (0, 7): 4001976542396113590939, (10, 2): 199637631819275400, (3, 1): -55928704797909870961650, (0, 2): -249341590418676270463086, (2, 0): -216983303615992403372400, (3, 2): -11057512744612755327600}),
('b', 5, 10, 10, 6, 2): (3387837304687500, {('C', 1, 3): -2215825224189599531250000, ('C', 2, 1): 3307738465835730527343750, ('C', 1, 5): 314443048369355390625000, ('C', 2, 9): -86449402068544511718750, ('ME', 4, 7): 93544093849500, ('C', 1, 10): -199177178944629375000000, ('MC', 10): -114595684489098107100, ('MC', 7): 68340993307431308280, ('T', 2): 211886457874833661523437500, ('C', 1, 7): 768518819002744687500000, ('MC', 5): 1793769783259804018200, ('C', 2, 4): 9139393807514815253906250, ('E', 1, 8): 500082515856166296, ('E', 2, 10): -96984356049421254, ('MC', 3): 68836349552297917124520, ('E', 1, 10): 363878177533685438, ('C', 2, 3): 657702564094892285156250, ('E', 2, 6): 123577648435863162, ('E', 1, 7): 480945828223536760, ('ME', 3, 5): 3044375270291250, ('E', 1, 9): 456851945943356672, ('E', 1, 5): 193968712098842508, ('MC', 8): -108137718743553179280, ('E', 2, 8): 87818493916612104, ('MC', 6): 646706856563895738690, ('MC', 2): 1223506660716796311482580, ('E', 2, 7): 140033279922742008, ('ME', 1, 1): -22957079058574016544, ('ME', 1, 2): -16216845367601659698, ('MC', 4): 6568292087026237240560, ('E', 2, 5): 4649382541121766, ('C', 1, 8): 643653811801811015625000, ('MC', 1): 4402979868881970122502240, ('ME', 2, 2): -1998961358075751972, ('ME', 1, 3): -5633439166826799606, ('MC', 9): -191051412497037255240, ('E', 1, 6): 384003203458470264, ('ME', 2, 3): -932131243916943876, ('E', 2, 4): -297194685117601230, ('ME', 1, 4): -1094086879326515772, ('C', 1, 2): -2016648045244970156250000, ('C', 2, 5): 1320211539530101845703125, ('C', 2, 8): 657702564094892285156250, ('C', 2, 2): 3108561286891101152343750, ('C', 2, 6): 1370005834266259189453125, ('m', 3, 2): 360840826508302929687500, ('C', 1, 4): -1693320750117623046875000, ('m', 4, 5): 242211016541692187500000, ('m', 5, 6): 171206742437994921875000, ('C', 1, 6): 597531536833888125000000, ('C', 2, 7): 607908269358734941406250, ('ME', 3, 4): 5633875489803750, ('C', 2, 10): -285626581013173886718750}),
('m', 5, 8, 9, 7, 0, 0): (3037109375, {(0, 9): 529320840, (0, 13): 17780364, (0, 3): -2697188999616, (0, 4): -872173935720, 'total': 44002099303700, (0, 2): -7337151864000, (0, 8): 2321019924, (0, 6): -39360549600, (0, 1): -18403540690800, (0, 5): -228552057900}),
('m', 5, 8, 9, 7, 3, 1): (604837148437500, {(3, 6): 265290512055810, (0, 8): 266814821148600, (2, 0): -1553389242830229000, (2, 6): 323064166422640, (2, 3): -41628023183425875, (2, 7): 51392951856560, (0, 6): -6506497611979332, (0, 1): -3406126273181772732, 'cap': 512208092625237421875000, (0, 3): -471414209549766525, (3, 1): -207315808128030105, (3, 2): -58002582266705250, (2, 4): -6890389229853300, (3, 0): -648690203354508720, (0, 11): 2538576397368, (3, 5): 947992507848315, 'total': 42529192499149410000, (3, 3): -11335983825559050, (2, 1): -532464668452596570, (0, 5): -38796059842255350, (0, 2): -1312721555310802800, (2, 2): -164297681117353980, (0, 4): -150104149791677100}),
('m', 5, 8, 9, 7, 5, 2): (131808569921875, {(6, 0): -12089036491042980, (2, 6): 8451654644493, (2, 4): -847638100095633, 'total': 39065353720190646100, (0, 6): -2670993610279576, (0, 1): -604159935812768412, (6, 5): 21799985211210, (0, 8): 334008365826940, (4, 2): -1823826936212610, (4, 1): -9429274029138600, (4, 4): 37375693189170, (3, 6): 19933085156871, (0, 3): -88302858055854554, (0, 5): -10723318430597617, (4, 0): -37802381533636650, (2, 2): -24973689978900474, (5, 3): 116467429592535, (3, 1): -50288400944881638, (3, 5): 178293358966263, (2, 1): -85793507083487469, (3, 0): -165337964169925554, (3, 3): -2611469497572768, (2, 0): -268977410391994080, (5, 1): -876124443788475, 'cap': 103196512287844335937500, (0, 4): -32217389149037253, (2, 3): -5769046719196131, (5, 0): -12408783388636950, (0, 2): -233166177223411530, (3, 2): -13960064526232356}),
('m', 5, 11, 11, 7, 4, 3): (23977851089038356607195312500, {(0, 5): -93337290884393379258037670192184, (5, 1): -1191019996752163884303564358440, (4, 1): -10816112158243597254085569893448, (3, 1): -403868937239244068342195374558200, (0, 1): -5775522223167958553352762357504024, (0, 3): -957231947684454176957401102492368, (7, 6): 1091875240276382714195131000, (5, 6): 9624687336417072881478526680, (0, 8): 837924622922197455074184960696, (6, 0): -7505558330278940307263446812000, 'total': 1808905071947156640522802688368296000, (2, 2): -175903782272090299509025707570048, (3, 3): -19078494442559751955511804320800, (4, 7): 4834586017601142482517950916, (2, 7): 33177000322103023097360316216, (0, 4): -332110012825369014451105689475920, (4, 5): 146564884812860785259596989248, (3, 2): -112916578573592745757304518813200, 'cap': 24904386288246565518012244995734296875000, (3, 0): -1583462634756465411071828735615640, (0, 2): -2496255976603146334292202598808400, (4, 6): 41528107124330320814624670361, (5, 0): 6576096059865344678406124883400, (2, 3): -39775370415033420053637445026720, (0, 6): -18048427416011849273122744459272, (4, 0): -69102277608786049395908247113424, (4, 2): -6548064567117804238755058312743, (4, 10): 893414831684956896404117385, (2, 0): -1924142414065654900668934258541160, (2, 4): -6122137711944688598521670524416, (2, 1): -545063504464032695366506447997160, (3, 5): 1006088309837231196880909185680}),
('m', 5, 11, 11, 7, 7, 4): (411950764128107285156250, {(0, 6): -725368855828529386818953524, (0, 4): -5895754194806496783799270035, (3, 2): -1955591246198308027184202320, (4, 2): -98534559775655247815715900, (0, 1): -59613884259328578957707013084, (4, 1): -246543255593026086861876150, (0, 5): -2392046085273399134557122100, (4, 0): -1741512472137620392528032750, (12, 4): 111195632158025087440650, (2, 4): -93913013649234494511696105, (2, 2): -2644271506090828022996139140, (3, 6): 7300845628681166187750338, (5, 0): -285307221042746439463032750, (0, 8): 121930743425473960322303315, (3, 0): -17984625694545230807028039300, (11, 4): 39377093308208617856200, (5, 4): 2486275049460289365766425, (6, 0): -214601205336145318315170000, (5, 1): -130112538522518560031127300, (0, 2): -29235749191816455284525330270, (0, 3): -12879225236648881678952781320, (2, 1): -7406566803135875343312723120, 'cap': 371045814776928990320428355322265625, (2, 0): -23831187510239374757882849550, (5, 3): 1179692104900496574847775, 'total': 97780507903095640855573580203125, (2, 3): -574457604479847766065588935, (3, 5): 31131020043101720517963325, (3, 1): -6604122041270214464282302422, (3, 3): -410134975405653798723226895}),
('b', 5, 11, 11, 7, 2): (3844883300781250, {('C', 1, 3): -25763510263058015234375000, ('C', 2, 1): -79423361211166368359375000, ('C', 1, 5): 42288812202899711035156250, ('C', 2, 4): 107075343115429195703125000, ('MC', 1): 504350848934545357379950260, ('E', 1, 9): 800551908674142830, ('MC', 2): 7689780371940019065733560, ('MC', 3): 910634508611402631341860, ('C', 2, 3): -76726076973334158203125000, ('C', 1, 6): 46731940692182180468750000, ('ME', 3, 6): 14727152747509800, ('MC', 8): -59730167601282616640, ('ME', 4, 9): 80858153317500, ('T', 2): 4526138179161586713085937500, ('E', 2, 5): -492129068098892400, ('E', 1, 7): 723171832977290260, ('MC', 5): 16427763791794182220960, ('E', 1, 6): 456180290324799256, ('C', 2, 8): 12207434072070955078125000, ('MC', 11): -402850433984494154240, ('E', 1, 10): 685443176533965296, ('MC', 10): -581504877754773175040, ('ME', 3, 3): -90414724601653725, ('ME', 2, 2): -7454220258195781936, ('ME', 2, 4): -1640346665493000184, ('MC', 7): 1493899550831142962560, ('ME', 3, 5): 21786608867302500, ('C', 1, 10): 45383298573266075390625000, ('E', 2, 11): -163909001150922004, ('MC', 9): -501669957873101995840, ('E', 2, 9): 187959059541883856, ('ME', 1, 1): -77229460012851127540, ('ME', 1, 3): -22607665913204895120, ('E', 1, 8): 823737249428073328, ('MC', 6): 3584350169936692741760, ('E', 1, 11): 527675781226859156, ('C', 1, 8): 51854233504404385449218750, ('E', 2, 6): 74709062710859336, ('C', 1, 9): 51394117806419728906250000, ('E', 2, 8): 305687775574699504, ('ME', 1, 4): -8601871206068328900, ('ME', 4, 5): 301333254826500, ('ME', 1, 5): -379792174951526940, ('MC', 4): 47110248468735211900160, ('C', 2, 7): 29731039128334437578125000, ('ME', 1, 2): -56755397479360166224, ('ME', 2, 3): -4069855468461280876, ('C', 1, 2): 79025475745457955937500000, ('inc7', 3): 308148717279914017187500000, ('C', 2, 2): 72127279429086562734375000, ('C', 2, 5): 67789104943955257763671875, ('inc7', 4): 177867022090810226562500000, ('C', 1, 4): -24414868144141910156250000, ('C', 2, 6): 29994136281151977734375000, ('C', 2, 11): -4230626018093962500000000, ('C', 1, 7): 50931345394252263769531250, ('C', 2, 10): -5579268137010067578125000, ('ME', 6, 6): 9273310082400, ('C', 1, 11): 46731940692182180468750000, ('E', 2, 7): 297035080994587684, ('ME', 3, 7): 5204277629500950}),
('o', 5, 9, 6, 4, 3): (175, {'t': 10235613000, 3: -83553, 2: -532459, 'sum': 10971790, 1: -1924178}),
('s', 5, 10, 8, 5, 4): (14068359375, {('ME', 1, 6): 40893594000, ('MC', 1): 1997952583567675840, ('MC', 8): 566864607225840, ('ME', 8, 1): 10553124030800, ('ME', 5, 1): 11886645407900, ('ME', 2, 1): -50317227999400, ('MC', 2): 918846931950825840, ('ME', 0, 8): 35890047424224, ('ME', 0, 6): 22606932874848, ('ME', 6, 2): 210555067800, ('ME', 5, 2): 440772813600, ('MC', 7): 404243491575840, ('ME', 1, 3): -949919523000, ('ME', 0, 2): -192929838034584, ('MC', 6): 520034102175840, ('ME', 0, 3): -94580087030016, ('MC', 3): 17441002466475840, ('ME', 6, 1): 16993937816200, ('ME', 2, 2): -1857811767000, ('ME', 2, 7): 4312444500, ('ME', 3, 6): 315000000, ('ME', 0, 9): 30925294438752, ('ME', 1, 5): 111651015000, ('ME', 0, 10): 20606937099840, ('MC', 5): 796040957775840, ('ME', 0, 4): -37437952728288, ('ME', 0, 1): -459119773785392, ('MC', 4): 1896176958375840, ('ME', 6, 3): 2528284500, ('ME', 3, 1): -19797846436700, ('T', 4): 53974906557687500000, ('ME', 7, 1): 16254469736100, ('ME', 1, 1): -101746329279300, ('ME', 0, 7): 33808966937256, ('ME', 4, 2): 454296078600, ('ME', 1, 2): -7954960759200}),
('s', 5, 10, 9, 6, 4): (2474609375, {('ME', 2, 7): 3355699200, ('ME', 7, 3): 720221145, ('MC', 1): 1968497909555580584, ('ME', 6, 2): 191681350178, ('MC', 3): 12469924042173584, ('MC', 8): 51256767768584, ('ME', 8, 2): 85791382532, ('ME', 5, 3): 81366705, ('T', 4): 38276611464992187500, ('ME', 2, 2): -1240026907532, ('ME', 0, 10): 6741365357076, ('MC', 4): 1050689283822584, ('ME', 2, 10): 13494702900, ('MC', 2): 196596407529384584, ('ME', 4, 6): 16894920, ('ME', 1, 9): 346804429272, ('ME', 2, 5): 12139421000, ('MC', 7): 99939436929584, ('ME', 5, 2): 151767380522, ('ME', 8, 1): 1512474811731, ('ME', 4, 1): -1774674619305, ('MC', 5): 487397921706584, ('ME', 1, 6): 459375014532, ('ME', 7, 2): 162559401028, ('ME', 0, 8): 6973360661176, ('ME', 6, 1): 1026918403131, ('ME', 1, 7): 633451373688, ('ME', 2, 6): 8526947100, ('ME', 2, 3): -102214328580, ('ME', 0, 7): 4505593867320, ('ME', 3, 2): -317761659148, ('ME', 7, 1): 1493842921698, ('ME', 1, 1): -23168906223027, ('ME', 0, 5): -6794784482304, ('ME', 2, 1): -9661303166577, ('ME', 1, 8): 578512752888, ('ME', 3, 4): 1538693100, ('ME', 0, 3): -29949276516264, ('ME', 0, 2): -52224642157468, ('ME', 1, 4): -832536090708, ('ME', 1, 3): -2295393080022, ('MC', 9): 66686101842584, ('ME', 3, 1): -4550748169599, ('ME', 9, 1): 1226262983835, ('ME', 1, 2): -6384697445964, ('ME', 0, 4): -16378479362952, ('MC', 6): 196624660856834, ('ME', 0, 9): 7617687560448, ('ME', 0, 1): -100837150964325}),
('o', 5, 5, 4, 4, 4): (75, {'sum': 35598, 3: -822, 2: -2954, 1: -8066}),
('m', 5, 10, 8, 5, 6, 3): (18984375, {(0, 2): -218136524692, (2, 1): -32207039100, (0, 3): -72277426092, (2, 2): -6323300100, 'total': 266260413474000, (4, 0): -730944000, (0, 4): -20309916912, 'cap': 60815779200000000, (0, 1): -539020841432, (3, 0): -109822732200, (2, 0): -155590534800, (3, 1): -26975272050}),
('m', 5, 10, 9, 6, 6, 3): (1402734375, {(0, 5): -914213128000, (2, 3): -100426877736, (0, 2): -25290629719520, (0, 7): 84575981248, (0, 1): -59106651457200, (5, 0): -21131838000, (4, 1): -143673516000, (2, 2): -1010601836688, (4, 0): -756681156000, (0, 3): -10281853749024, (3, 4): 17145195528, 'total': 18232194385980000, (2, 1): -4882155810696, (3, 2): -688092583584, (0, 4): -3743309559328, 'cap': 17352007442562500000, (3, 0): -16571937266640, (2, 0): -18619738888320, (3, 1): -4005405388404}),
('o', 7, 4, 4, 5, 4): (343,{3: -6135, 2: -22045, 'sum': 147483, 1: -61075, 4: -968}),
('o', 7, 5, 4, 5, 4): (49,{'sum': 51702, 2: -7938, 3: -2268, 1: -21728, 4: -388}),
('o', 7, 5, 5, 5, 5): (134456,{6: 252615, 'sum': 283833606, 2: -51032310, 3: -16695210, 1: -127455160, 4: -3575585}),
('o', 7, 6, 4, 3, 4): (7,{'sum': 26892, 't': 10941210, 2: -1110, 1: -2220}),
('o', 7, 6, 5, 5, 5): (33614,{6: 136029, 4: -2971269, 2: -55320342, 'sum': 353398374, 1: -150464832, 3: -16111368}),
('o', 7, 6, 6, 5, 6): (235298,{'t': 13067066191270, 6: 252615, 4: -6699350, 2: -151038930, 'sum': 1180717608, 1: -453332040, 3: -39962860}),
('o', 7, 7, 4, 3, 4): (7,{'sum': 108450, 2: -3984, 1: -12162, 't': 66434004}),
('o', 7, 7, 5, 5, 5): (18522,{4: -5185344, 2: -94096781, 'sum': 1377773748, 1: -323991526, 3: -28486317}),
('o', 7, 7, 6, 5, 6): (100842,{'t': 34335393583470, 6: 226715, 4: -8505720, 'sum': 2190160212, 2: -242440650, 1: -790945200, 3: -57727920}),
('s', 7, 7, 7, 6, 7): (3529470,{('ME', 2, 6): 36752110, ('MC', 1): 1469608513357915, ('MC', 6): -20729130765, ('ME', 2, 3): -103247990, ('ME', 1, 7): 3388516870, ('MC', 7): -87104142265, ('ME', 2, 5): 31608650, ('MC', 3): 905927324715, ('ME', 3, 4): 1649466, ('MC', 4): 429642311945, ('ME', 2, 2): -298636675, ('ME', 1, 6): 1816353620, ('ME', 1, 2): -7888060320, ('MC', 2): 15194292292725, ('ME', 1, 1): -10951919405, ('ME', 1, 3): -4364461240, ('MC', 5): 81579709785, ('ME', 1, 4): -2003824250}),
('o', 7, 8, 4, 3, 4): (7,{'sum': 496128, 2: -15996, 1: -63984, 't': 401316468}),
('o', 7, 8, 5, 5, 5): (21609,{'sum': 7295485644, 4: -20709030, 2: -512860160, 1: -1810854000, 3: -134840220}),
('o', 7, 8, 6, 5, 6): (655473,{6: 4345645, 't': 1360021782342090, 4: -194512530, 'sum': 65112063198, 2: -6413772900, 1: -22263733830, 3: -1425081150}),
('s', 7, 8, 7, 6, 7): (40706554,{('ME', 6, 2): 1538590388, ('ME', 7, 1): 202307948264, ('MC', 5): 5528955027131, ('ME', 0, 7): 606698730032, ('MC', 4): 9786249356251, ('ME', 5, 2): 1578819808, ('MC', 3): 26386746672591, ('ME', 6, 1): 106458581650, ('ME', 2, 5): 4150020, ('ME', 3, 4): 37476810, ('ME', 0, 5): -634068317207, ('MC', 2): 791757889324259, ('ME', 2, 2): -13595882540, ('ME', 3, 1): -250058276288, ('ME', 0, 8): 1186710264529, ('ME', 0, 4): -1298772514549, ('ME', 1, 1): -676100406650, ('ME', 1, 7): 3827144705, ('ME', 1, 6): 3859074085, ('ME', 2, 1): -408238484916, ('ME', 4, 1): -117837338746, ('ME', 3, 2): -3805433686, ('ME', 0, 1): -4396164290685, ('ME', 1, 3): -25204654925, ('MC', 1): 99784735088935523, ('MC', 7): 3678923391091, ('ME', 1, 4): -8432342560, ('MC', 6): 4273320644751, ('ME', 0, 2): -2806498248090, ('ME', 2, 3): -903144690, ('ME', 0, 3): -2005862565156, ('ME', 1, 2): -74977809987}),
('s', 7, 8, 8, 6, 8): (23529800,{('MC', 1): 372997494843874942, ('MC', 2): 2816278550548784, ('MC', 6): 2234159533416, ('ME', 1, 8): 164765754126, ('MC', 5): 7494216476102, ('ME', 2, 2): -8132031304, ('ME', 2, 6): 1683022828, ('ME', 1, 2): -255112816350, ('ME', 2, 5): 1370832616, ('ME', 5, 5): 1030805, ('MC', 4): 18344652924324, ('ME', 2, 3): -3048250760, ('ME', 1, 3): -146767843674, ('ME', 1, 7): 114834500262, ('ME', 1, 6): 60388675530, ('ME', 2, 7): 1159220976, ('ME', 3, 4): 15827400, ('MC', 3): 137946183726882, ('ME', 1, 1): -349699844325, ('MC', 7): -999078838374, ('MC', 8): -3129538375468, ('ME', 1, 4): -68032235058}),
('o', 7, 9, 4, 3, 4): (49,{2: -479820, 't': 16930560360, 1: -2400570, 'sum': 17282634}),
('o', 7, 9, 5, 5, 5): (52822,{'sum': 87755410267, 4: -186587140, 2: -6001402135, 1: -22236294355, 3: -1399309225}),
('o', 7, 9, 6, 5, 6): (21609,{'t': 262522650351780, 4: -20709030, 2: -844667690, 'sum': 13098680154, 1: -3323931100, 3: -176258280}),
('s', 7, 9, 7, 6, 7): (7411887,{('MC', 1): 105995099924727552, ('ME', 6, 1): 100268924846, ('ME', 1, 6): 924771132, ('ME', 2, 1): -322414138020, ('ME', 6, 2): 151233224, ('ME', 2, 5): 2756250, ('ME', 5, 2): 328550014, ('MC', 3): 35308278170214, ('ME', 0, 9): 186663990240, ('ME', 3, 2): -1389720343, ('ME', 7, 1): 198026428750, ('ME', 1, 3): -19156649220, ('MC', 2): 224972289550512, ('ME', 0, 5): -150505004832, ('ME', 1, 9): 3719756403, ('MC', 7): 1535336485074, ('ME', 0, 8): 149066419404, ('ME', 0, 3): -703655550171, ('MC', 5): 3553599317184, ('MC', 4): 5057583856164, ('ME', 2, 2): -4763900375, ('ME', 4, 1): -103230058478, ('MC', 6): 2466719475444, ('ME', 0, 4): -378017297490, ('ME', 1, 2): -54077844861, ('ME', 0, 7): 93361693488, ('ME', 3, 1): -210046011613, ('ME', 2, 3): -64696905, ('ME', 1, 1): -524120185997, ('ME', 1, 4): -5633995572, ('ME', 0, 2): -1168878667663, ('ME', 0, 1): -2309388654010}),
('s', 7, 9, 8, 6, 8): (28939301020,{('MC', 1): 2687677779974246055360, ('ME', 8, 1): 1058261661098802, ('ME', 6, 1): 384138059339414, ('MC', 6): 21435286945915332, ('ME', 0, 1): -17684712838898010, ('ME', 3, 7): 1692760125, ('ME', 7, 1): 734081978090808, ('ME', 2, 2): -40149028836210, ('ME', 7, 2): 5939615710140, ('ME', 1, 4): -38142770956290, ('ME', 1, 8): 17127144388074, ('ME', 7, 3): 4656383025, ('ME', 6, 2): 8618264813830, ('MC', 2): 17716816215015087492, ('ME', 0, 9): 7147025914442148, ('MC', 4): 47265874101831672, ('ME', 0, 5): -2593507296728572, ('ME', 0, 7): 2473475944844044, ('MC', 3): 756313905720976722, ('ME', 1, 3): -101011350560421, ('ME', 0, 2): -11516455342094976, ('ME', 1, 6): 19764311474124, ('ME', 1, 2): -268543033310538, ('ME', 2, 5): 10578458100, ('ME', 0, 8): 4848962127904160, ('ME', 2, 3): -731716358100, ('MC', 7): 17769410215630962, ('ME', 0, 3): -8251554259991700, ('ME', 1, 1): -2444256714579912, ('ME', 3, 2): -14152313865200, ('ME', 0, 4): -5332327617920072, ('ME', 1, 7): 24556797432657, ('MC', 5): 27331914878185302, ('ME', 3, 4): 22412266800, ('ME', 4, 1): -427916506532454, ('ME', 5, 2): 7041826262730, ('ME', 3, 1): -911642053427368, ('MC', 8): 14781008151129192, ('ME', 2, 1): -1473109412603562}),
('s', 7, 9, 9, 6, 7): (2075328360,{('ME', 2, 6): 135622857090, ('MC', 7): 619559810120130, ('ME', 1, 9): 10660873359498, ('ME', 1, 7): 14240288476119, ('ME', 2, 7): 66802198330, ('ME', 3, 5): 2210165580, ('ME', 1, 6): 9621263638857, ('ME', 3, 4): 5173444500, ('MC', 2): 33147178833763110765, ('MC', 3): 325735147729792890, ('MC', 1): 61981638281589975198, ('ME', 1, 3): -37552893217419, ('MC', 6): 1991591893875960, ('MC', 4): 14627285384576100, ('MC', 5): 4759473462453750, ('ME', 1, 2): -71044908226301, ('ME', 2, 5): 145024927600, ('ME', 2, 2): -1463373996070, ('T', 7): 5507277423850788821872, ('ME', 2, 3): -487992452850, ('ME', 1, 8): 14412109287466, ('MC', 9): -1238195379537090, ('ME', 1, 1): -108052062864478, ('MC', 8): -420353050661700, ('ME', 1, 4): -15346741256612}),
('o', 7, 10, 4, 3, 4): (49,{'t': 101900624175, 'sum': 90700974, 2: -2159505, 1: -12957030}),
('o', 7, 10, 5, 5, 5): (22638,{'sum': 195953893128, 4: -310951470, 2: -12647979320, 1: -49715011465, 3: -2643330045}),
('o', 7, 10, 6, 5, 6): (2401,{4: -10366800, 3: -62183160, 2: -435343860, 'sum': 7184957976, 1: -1160711160, 't': 175832599389300}),
('s', 7, 10, 7, 6, 7): (1114371328,{('ME', 7, 1): 154339190665650, ('ME', 6, 1): 77281785971217, ('ME', 0, 10): 31666583321688, ('ME', 2, 1): -236459394660915, ('MC', 3): 13544353356652272, ('MC', 5): 6508762713605040, ('MC', 2): 42186808938366960, ('ME', 0, 9): 18684990674832, ('ME', 5, 2): 34092951144, ('ME', 4, 1): -77737573367281, ('ME', 2, 3): -30628967040, ('ME', 4, 3): 2112594624, ('ME', 3, 2): -246083239024, ('MC', 6): 6479838442296240, ('ME', 3, 1): -156319716308018, ('ME', 2, 5): 550654720, ('ME', 0, 2): -1887693501850136, ('ME', 0, 3): -833765262146040, ('MC', 4): 6806917733222320, ('ME', 1, 4): -17762841600, ('ME', 0, 4): -290222636317128, ('ME', 1, 3): -200280514560, ('ME', 1, 2): -2607362769480, ('MC', 1): 90958793191812595490, ('ME', 0, 5): -61767873073272, ('ME', 1, 1): -319733097868388, ('ME', 2, 2): -938475394080, ('MC', 7): 6473942085923760, ('ME', 0, 1): -4078657450629205}),
('s', 7, 10, 8, 6, 8): (909191472,{('ME', 6, 1): 63645199722383, ('ME', 7, 1): 122054611346534, ('ME', 3, 4): 379377180, ('ME', 2, 1): -236879091886981, ('ME', 0, 7): 81476251338256, ('MC', 3): 111686139882269304, ('MC', 4): 1979178148996624, ('ME', 1, 10): 337390436040, ('ME', 6, 2): 1166046157576, ('MC', 6): 938374048953504, ('ME', 0, 5): -96490429422672, ('ME', 0, 10): 241860036607048, ('ME', 3, 2): -1832014382160, ('MC', 5): 1254349651612584, ('ME', 0, 2): -506657967328504, ('ME', 0, 4): -208930942323680, ('ME', 5, 2): 948392699080, ('MC', 2): 2984809112639353064, ('ME', 1, 6): 29738023840, ('MC', 1): 496756902253262720554, ('ME', 0, 8): 148537587011376, ('ME', 1, 3): -1159867960160, ('ME', 7, 2): 803217944824, ('ME', 4, 1): -70207284280999, ('ME', 1, 9): 82689414640, ('MC', 7): 827065352174224, ('ME', 8, 1): 176502231951157, ('ME', 1, 4): -269269562940, ('MC', 8): 870131650463504, ('ME', 2, 5): 2341337040, ('ME', 0, 9): 201790089035760, ('ME', 2, 2): -5043054716536, ('ME', 3, 1): -148327667733898, ('ME', 1, 2): -11993496940264, ('ME', 1, 1): -341290326925072, ('ME', 0, 3): -339488436382824, ('ME', 2, 3): -67966573080, ('ME', 0, 1): -1120638306658995}),
('s', 7, 10, 9, 6, 6): (117186874728,{('ME', 6, 2): 145276030817136, ('ME', 6, 1): 2370222717013177, ('ME', 7, 1): 3731578698526683, ('MC', 1): 50164525203739887993668, ('ME', 1, 7): 727309367307831, ('ME', 9, 1): 4008161994961402, ('ME', 1, 9): 419987920244354, ('MC', 3): 88047179504064127578, ('ME', 2, 3): -9459695957558, ('ME', 7, 2): 127910243233376, ('MC', 4): 3656323738062463853, ('ME', 2, 5): 1347426607065, ('MC', 2): 5745553487469876146913, ('ME', 5, 2): 111030671886280, ('ME', 0, 5): -13426875250345095, ('MC', 5): 470200225014173808, ('ME', 2, 2): -638953590327024, ('ME', 8, 2): 76020175007384, ('ME', 1, 6): 521385153182894, ('MC', 6): 286248471415528083, ('ME', 1, 4): -907137601152321, ('ME', 8, 1): 4231781745518030, ('ME', 2, 6): 713720525980, ('ME', 0, 8): 18846742480531581, ('ME', 1, 8): 676805832898041, ('MC', 7): 196027684545256718, ('ME', 3, 2): -222859737968856, ('ME', 3, 4): 77683428900, ('ME', 0, 4): -30248598425694033, ('ME', 0, 3): -51131864015006544, ('ME', 0, 10): 30177138163734870, ('ME', 0, 9): 25231816311262407, ('ME', 1, 3): -2296363150420339, ('ME', 2, 9): 404150686555, ('T', 6): 1900089981907614078535296, ('ME', 0, 2): -78974687186677518, ('ME', 1, 2): -5493156229981988, ('MC', 8): 121846172248060953, ('ME', 7, 3): 13089608532, ('MC', 9): 57021826958043948, ('ME', 0, 7): 10590223119639702, ('ME', 1, 1): -30474566644345484, ('ME', 3, 1): -8459986051831895, ('ME', 2, 1): -15075326571946622, ('ME', 4, 1): -3544809430009768, ('ME', 0, 1): -142650378303492755}),
('s', 7, 10, 10, 6, 6): (87163791120,{('ME', 3, 4): 104601396375, ('ME', 1, 10): 4492530359083620, ('MC', 1): 118312764233742405029295, ('MC', 9): -130346955304331985, ('ME', 2, 6): 45551036543838, ('ME', 2, 8): 13504353790886, ('MC', 2): 50194132937144517018780, ('MC', 10): -321696126194066640, ('ME', 5, 5): 2739411150, ('ME', 2, 5): 40627167221690, ('ME', 1, 8): 5317959887365437, ('ME', 1, 7): 4513983399089721, ('ME', 3, 7): 12465416250, ('ME', 1, 3): -9395648392615443, ('MC', 3): 399285517517079151320, ('ME', 3, 8): 39212562375, ('T', 6): 8381136288091917581168301, ('ME', 1, 6): 2782086425580348, ('MC', 5): 1758465951665153085, ('ME', 2, 7): 32009174566236, ('ME', 1, 2): -17104853183133816, ('MC', 6): 787607393864782860, ('ME', 1, 4): -3988945645504551, ('MC', 4): 18200616347668524390, ('MC', 8): 109944684026669700, ('ME', 1, 9): 5286625026728904, ('ME', 2, 3): -101729250569814, ('MC', 7): 417077262907494390, ('ME', 1, 1): -25600876965845352, ('ME', 2, 2): -294785053533124}),
('s', 7, 8, 6, 4, 4): (78118936,{('ME', 6, 1): 77831926905, ('ME', 5, 1): 107373025880, ('ME', 1, 7): 552280400, ('MC', 1): 1393216481539316, ('ME', 1, 1): -374498819360, ('ME', 4, 1): 82248736455, ('ME', 3, 2): 306963790, ('ME', 4, 2): 225330000, ('ME', 0, 7): 124342502550, ('ME', 0, 2): -437522770390, ('MC', 2): 1081384105983076, ('T', 4): 158694596765878040, ('ME', 0, 6): 121320648950, ('ME', 0, 5): 84156765060, ('ME', 2, 1): -141258307075, ('MC', 3): 6156902687236, ('ME', 1, 2): -8293841640, ('ME', 0, 8): 97141070900, ('MC', 5): 1780193524396, ('ME', 1, 4): 699749820, ('MC', 6): 1158059407036, ('ME', 0, 3): -157651624390, ('MC', 4): 2344910223796, ('ME', 0, 1): -1513544216925}),
('s', 7, 9, 6, 4, 3): (293822495050,{('MC', 1): 25912898022181938408, ('ME', 5, 1): 1945092952260012, ('ME', 1, 1): -6163618094160312, ('MC', 3): 137008677809260800, ('T', 3): 3591301970858375098640, ('ME', 0, 2): -14030363798629260, ('ME', 5, 3): 82022092495, ('ME', 4, 1): 1484670678635656, ('ME', 5, 2): 34277497485, ('MC', 2): 22221373084106066280, ('ME', 0, 9): 101030736142800, ('MC', 5): 118146619431104940, ('ME', 2, 1): -2517024434827736, ('ME', 1, 2): -19073153419040, ('MC', 4): 120915563560618320, ('ME', 0, 7): 254662505413760, ('ME', 6, 1): 1386755388232798, ('MC', 6): 117701929399218630, ('ME', 0, 3): -2554816333624740, ('ME', 0, 8): 233083091874400, ('ME', 0, 1): -56902165225744368}),
('s', 7, 10, 8, 4, 5): (76966509356097648,{('ME', 7, 2): 773991844371891530, ('ME', 5, 4): 13575399236388276, ('MC', 2): 1188884394935059075003867560, ('ME', 5, 1): 6319923136207279859641, ('ME', 6, 1): 7439935081201651630099, ('ME', 6, 3): 248218229168824656, ('ME', 1, 7): 2267875693813459716, ('MC', 4): 441407192918028995171160, ('ME', 1, 4): 2478267374500082760, ('MC', 3): 39930383973227755255623700, ('ME', 2, 1): -5757280473265532113425, ('ME', 0, 5): 4959048286092948022568, ('ME', 0, 9): 10649750595166498123224, ('ME', 0, 8): 10823879931827929826032, ('ME', 0, 10): 9664864284308396549508, ('ME', 7, 1): 7527318330245556551610, ('MC', 1): 1476946319958234088299053000, ('ME', 8, 1): 6792707404905085644635, ('ME', 5, 3): 385147295380545348, ('ME', 0, 6): 8189971684619886873492, ('T', 5): 203931610949275898297945272776, ('MC', 6): 60644393857271300056200, ('ME', 0, 7): 10061816807791834128684, ('ME', 0, 2): -17666457677543754174956, ('ME', 1, 8): 2570990203235761804, ('MC', 7): 51153326473609001198700, ('ME', 4, 1): 3925214298125464796135, ('ME', 0, 3): -7253196797180694124020, ('MC', 5): 61422847416807659719380, ('ME', 1, 1): -13909561003932231891641, ('ME', 1, 2): -65389213569145253004, ('MC', 8): 52351597078654288572720, ('ME', 3, 2): 1816341968195755070, ('ME', 0, 1): -56469656356841295272197}),
('o', 8, 4, 4, 5, 4): (320,{'sum': 195650, 4: -1467, 3: -8835, 2: -30765, 1: -83085}),
('o', 8, 5, 4, 5, 4): (320,{3: -25578, 2: -89733, 'sum': 573398, 1: -244328, 4: -4333}),
('o', 8, 5, 5, 5, 5): (12544,{6: 46329, 'sum': 51474514, 2: -9580914, 3: -3149538, 1: -23629704, 4: -673179}),
('o', 8, 6, 4, 3, 4): (20,{'t': 110358144, 2: -3669, 'sum': 166325, 1: -33141}),
('o', 8, 6, 5, 5, 5): (512,{6: 5463, 'sum': 13380794, 2: -2140278, 3: -628656, 1: -5765424, 4: -116907}),
('o', 8, 6, 6, 5, 6): (23296,{'sum': 218611456, 6: 46329, 4: -1256808, 't': 6277926617088, 2: -28443618, 1: -84902916, 3: -7528836}),
('o', 8, 7, 4, 3, 4): (20,{2: -25683, 'sum': 798833, 1: -52206, 't': 772507008}),
('o', 8, 7, 5, 5, 5): (2880,{4: -2207271, 2: -34566899, 'sum': 706278009, 1: -137809759, 3: -11029875}),
('o', 8, 7, 6, 5, 6): (1024,{'sum': 50037772, 6: 5463, 4: -201036, 2: -5639202, 't': 1960944599040, 1: -18243552, 3: -1353456}),
('s', 8, 7, 7, 6, 7): (61440,{('ME', 2, 6): 1221905, ('MC', 1): 148180797868354, ('ME', 1, 7): 156234676, ('MC', 5): 4630644610, ('ME', 1, 6): 82098068, ('MC', 7): -3599412190, ('MC', 2): 955178323570, ('ME', 1, 3): -188984236, ('ME', 2, 5): 1093470, ('ME', 3, 4): 48945, ('ME', 1, 4): -88724513, ('MC', 4): 19478118290, ('ME', 2, 2): -9595245, ('ME', 2, 3): -3384190, ('MC', 3): 40244270050, ('ME', 1, 1): -445383152, ('MC', 6): -223841870, ('ME', 1, 2): -325332024}),
('o', 8, 8, 4, 3, 4): (20,{'sum': 4084346, 2: -120099, 1: -360297, 't': 5434286592}),
('o', 8, 8, 5, 5, 5): (2880,{4: -8823549, 2: -191559935, 'sum': 3559841607, 1: -742780836, 3: -52986654}),
('o', 8, 8, 6, 5, 6): (2816,{'t': 38185150316544, 6: 52673, 4: -2365401, 2: -78053349, 'sum': 790848179, 1: -270782820, 3: -17341566}),
('s', 8, 8, 7, 6, 7): (737280,{('ME', 6, 2): 62843480, ('MC', 1): 12088498253137047, ('ME', 1, 7): 156956835, ('ME', 7, 1): 11182855558, ('ME', 6, 1): 5806130183, ('ME', 5, 2): 64734376, ('MC', 2): 60881822414007, ('ME', 2, 5): 1832880, ('ME', 0, 8): 65698832577, ('ME', 3, 1): -13084137094, ('ME', 4, 1): -6273731807, ('ME', 2, 1): -20808695397, ('MC', 6): 229223818551, ('ME', 1, 6): 154203315, ('MC', 4): 449399880951, ('ME', 0, 4): -70283124597, ('ME', 2, 3): -30500400, ('ME', 1, 1): -32772052502, ('MC', 7): 201674698071, ('MC', 5): 295278646551, ('ME', 1, 4): -348079830, ('MC', 3): 1355074002135, ('ME', 0, 2): -148761167758, ('ME', 3, 4): 547344, ('ME', 0, 7): 33409770891, ('ME', 2, 2): -493965080, ('ME', 3, 2): -143730496, ('ME', 1, 3): -1018273935, ('ME', 1, 2): -2905658595, ('ME', 0, 3): -107754378543, ('ME', 0, 5): -34509634656, ('ME', 0, 1): -228382887565}),
('s', 8, 8, 8, 6, 8): (245760,{('ME', 1, 8): 274409802, ('MC', 1): 1017201382526880, ('ME', 2, 3): -20227735, ('ME', 2, 6): 3251585, ('MC', 2): 634094391288304, ('ME', 3, 4): 146835, ('MC', 3): 5186360581440, ('MC', 6): 58816326960, ('ME', 1, 6): 392963981, ('ME', 1, 7): 472398865, ('MC', 4): 363154539920, ('MC', 7): -7637633920, ('MC', 8): -60371191600, ('ME', 2, 2): -66381015, ('ME', 1, 2): -3636685575, ('ME', 2, 5): 4516545, ('MC', 5): 188586548960, ('T', 8): 158008150769795072, ('ME', 1, 1): -5672548784, ('ME', 1, 3): -1872753583, ('ME', 1, 4): -736549013}),
('o', 8, 9, 4, 3, 4): (4,{'sum': 4564402, 2: -120093, 1: -480540, 't': 7632600576}),
('o', 8, 9, 5, 5, 5): (3520,{'sum': 23901168829, 4: -46344021, 2: -1328496042, 1: -5221641966, 3: -324400227}),
('o', 8, 9, 6, 5, 6): (2880,{'t': 264723792592896, 4: -8823549, 'sum': 5876147445, 2: -324003890, 1: -1320154864, 3: -70633752}),
('s', 8, 9, 7, 6, 7): (9748480,{('ME', 7, 1): 897368322392, ('ME', 1, 9): 504708960, ('ME', 0, 7): 438969717095, ('MC', 3): 144876738069406, ('ME', 6, 2): 3860394020, ('MC', 2): 4882503495278878, ('ME', 2, 1): -1636537203708, ('MC', 4): 6738164925982, ('ME', 2, 2): -26441852500, ('ME', 1, 4): -884572920, ('ME', 0, 9): 1121288050869, ('MC', 1): 1088643840375561886, ('ME', 0, 5): -507546818807, ('MC', 5): 4899829213342, ('ME', 0, 1): -6359062004215, ('ME', 6, 1): 462910746324, ('ME', 5, 2): 4161353588, ('ME', 4, 1): -498625445092, ('ME', 1, 3): -3903762240, ('MC', 6): 4221781388062, ('ME', 1, 6): 106123500, ('ME', 2, 5): 9651600, ('ME', 3, 1): -1040518200984, ('ME', 0, 2): -2573687635932, ('ME', 3, 2): -9565044328, ('MC', 7): 4048923594142, ('ME', 1, 2): -60768378720, ('ME', 0, 8): 811809803098, ('ME', 0, 4): -1087063890346, ('ME', 1, 1): -2316064259536, ('ME', 2, 3): -183272880, ('ME', 0, 3): -1744891868517}),
('s', 8, 9, 8, 6, 8): (186777600,{('MC', 1): 140059882034875204224, ('ME', 6, 1): 8921721133432, ('ME', 7, 1): 16444401172784, ('ME', 1, 7): 421253364756, ('ME', 2, 8): 238344400, ('MC', 2): 3229709429092416648, ('ME', 1, 2): -3566343253599, ('ME', 1, 8): 296986445217, ('ME', 5, 2): 16143197280, ('ME', 7, 3): 146714400, ('ME', 0, 4): -120979369445200, ('ME', 8, 1): 22690997785896, ('ME', 3, 4): 237812400, ('ME', 0, 7): 57275796334064, ('ME', 0, 3): -185523457207536, ('MC', 4): 959959519046808, ('ME', 2, 5): 91630000, ('ME', 1, 3): -1654073603868, ('MC', 3): 21118662497094288, ('ME', 0, 9): 167102503233120, ('ME', 3, 2): -61288850000, ('ME', 6, 2): 9961913920, ('ME', 0, 2): -254270103619616, ('MC', 6): 463898954050728, ('ME', 0, 1): -397101453102840, ('ME', 2, 2): -220449714800, ('MC', 7): 398469365811888, ('ME', 1, 1): -58171824981376, ('ME', 2, 3): -7242303600, ('ME', 4, 1): -10465315287352, ('ME', 0, 8): 112873123940304, ('MC', 5): 549644820996768, ('MC', 8): 342394667531448, ('ME', 1, 4): -637624453095, ('ME', 3, 1): -22644200556464, ('ME', 0, 5): -59294077788288, ('ME', 1, 6): 336574985817, ('ME', 2, 1): -36801831237576}),
('s', 8, 9, 9, 6, 7): (221184000,{('ME', 1, 7): 5026011516460, ('ME', 1, 8): 5271415558460, ('MC', 1): 50923579901507975436, ('MC', 2): 27728944819794333804, ('ME', 2, 6): 34293011682, ('ME', 1, 9): 4168579272744, ('ME', 2, 5): 36277231082, ('MC', 3): 168135689143094220, ('ME', 1, 2): -22409646656308, ('MC', 7): 304169446334796, ('ME', 2, 2): -324401012174, ('MC', 4): 7183342586178348, ('ME', 2, 7): 16190823941, ('MC', 6): 796210110207468, ('T', 7): 7025679903910468255744, ('ME', 2, 3): -108004353705, ('ME', 1, 3): -12246398911260, ('ME', 1, 6): 3317349815616, ('ME', 5, 5): 6573120, ('ME', 3, 4): 204318000, ('MC', 5): 1512831851556492, ('ME', 1, 1): -33876513472744, ('MC', 8): -83339359645524, ('MC', 9): -397118491106292, ('ME', 1, 4): -5106788959116}),
('o', 8, 10, 4, 3, 4): (4,{'sum': 27112771, 2: -630525, 1: -3152625, 't': 53549236608}),
('o', 8, 10, 5, 5, 5): (6336,{'sum': 251698848807, 4: -378466431, 2: -13878144742, 1: -56523164432, 3: -3027831240}),
('o', 8, 10, 6, 5, 6): (3520,{'t': 2276298372710400, 'sum': 39859261900, 4: -46344021, 2: -2116328559, 1: -9037210815, 3: -417088269}),
('s', 8, 10, 7, 6, 7): (6717440,{('ME', 6, 1): 1866111591834, ('ME', 5, 2): 526798832, ('MC', 1): 4889788503646560080, ('ME', 2, 1): -5641417121550, ('ME', 0, 10): 568858742760, ('ME', 0, 2): -42546300913704, ('ME', 6, 2): 546314832, ('ME', 4, 3): 18769800, ('ME', 7, 1): 3726772392420, ('MC', 7): 145681675994960, ('MC', 4): 151006481314640, ('ME', 4, 1): -1871163981162, ('ME', 3, 2): -1562391264, ('MC', 3): 167941382035280, ('ME', 2, 2): -5659433360, ('MC', 5): 146031670153040, ('ME', 3, 1): -3749589471012, ('ME', 0, 3): -18898823531175, ('ME', 0, 7): 17050171929, ('ME', 2, 5): 4155760, ('ME', 2, 3): -261192960, ('ME', 1, 2): -16375848048, ('MC', 6): 145735955639120, ('ME', 0, 4): -6627694208184, ('ME', 1, 3): -1647609600, ('MC', 2): 1070879691897680, ('ME', 0, 9): 366211842801, ('ME', 0, 5): -1432775685495, ('ME', 1, 1): -7561015163016, ('ME', 1, 4): -135831360, ('ME', 0, 1): -92236609349745}),
('s', 8, 10, 8, 6, 8): (5160960,{('ME', 8, 1): 4154034041208, ('ME', 7, 2): 14250966057, ('ME', 6, 1): 1469449683930, ('ME', 0, 10): 5242798734458, ('ME', 2, 1): -5187451115466, ('MC', 1): 29462651503579848057, ('MC', 3): 3509972037544697, ('ME', 6, 2): 20378392924, ('MC', 2): 113820819979801657, ('ME', 1, 4): -698619852, ('ME', 7, 3): 20385120, ('ME', 2, 3): -297317160, ('ME', 1, 9): 64974308, ('ME', 4, 3): 18023376, ('MC', 5): 18440599074937, ('MC', 6): 17435242868537, ('ME', 0, 2): -9815045675210, ('ME', 2, 2): -83020735668, ('ME', 1, 6): 54019532, ('MC', 7): 16682466625017, ('ME', 0, 3): -6629936324727, ('MC', 4): 49250677334457, ('ME', 1, 3): -4136353900, ('ME', 5, 2): 16440705357, ('ME', 2, 5): 6137880, ('ME', 0, 9): 4217064543876, ('ME', 0, 8): 3022152106203, ('ME', 0, 7): 1627272102263, ('ME', 0, 4): -4089304267159, ('ME', 7, 1): 2847573043854, ('MC', 8): 16471645371577, ('ME', 3, 2): -31803866615, ('ME', 4, 1): -1582640688396, ('ME', 3, 1): -3302287151622, ('ME', 1, 1): -7290861856248, ('ME', 0, 5): -1893477996882, ('ME', 1, 2): -166975655931, ('ME', 0, 1): -22504501957960}),
('s', 8, 10, 9, 6, 6): (1946419200,{('ME', 1, 8): 4388996726997, ('MC', 1): 2949598085080422219080, ('ME', 8, 1): 281994677634384, ('MC', 2): 1650571564634627404240, ('ME', 6, 2): 1418801771520, ('MC', 3): 8426916944299745880, ('MC', 4): 285676666773229280, ('ME', 2, 9): 43239864150, ('ME', 0, 5): -1616699928571485, ('ME', 4, 1): -270377341574544, ('ME', 9, 1): 222188213776896, ('ME', 7, 2): 671934236400, ('MC', 6): 22953470910340080, ('ME', 5, 2): 1504688965920, ('ME', 0, 8): 1640000957096685, ('ME', 1, 6): 6244452008014, ('ME', 2, 8): 24022177200, ('MC', 5): 30191643797010280, ('ME', 1, 9): 1395029509870, ('T', 6): 434607336731939637821440, ('ME', 7, 3): 594306720, ('ME', 2, 3): -216644050980, ('ME', 1, 3): -42597860105633, ('ME', 2, 1): -1137478742755506, ('ME', 0, 9): 1709988364303821, ('ME', 2, 2): -13578889262400, ('ME', 6, 1): 176897498818176, ('ME', 1, 2): -114513228985236, ('ME', 3, 1): -644559728311296, ('ME', 0, 7): 1077556608284934, ('ME', 1, 7): 6806031370629, ('MC', 7): 20455533327580280, ('MC', 8): 18429254448666880, ('ME', 1, 4): -15000176233365, ('ME', 7, 1): 268665780420864, ('ME', 0, 4): -3798362749930089, ('ME', 1, 1): -1912682186744670, ('ME', 2, 5): 15329812050, ('MC', 9): 16729403775398280, ('ME', 0, 10): 1309172372628510, ('ME', 3, 2): -4262562284400, ('ME', 0, 3): -6574011382909980, ('ME', 3, 4): 2305648800, ('ME', 0, 2): -10026142274939406, ('ME', 0, 1): -16574658929115495}),
('s', 8, 10, 10, 6, 8): (38535168000,{('ME', 3, 8): 57777594000, ('ME', 3, 7): 54880929600, ('ME', 1, 9): 9193440793482960, ('MC', 8): 292614830158026030, ('MC', 1): 450721334026132175771382, ('MC', 10): -507595839941967810, ('ME', 2, 6): 48753317430042, ('ME', 1, 6): 4645538134533285, ('ME', 1, 7): 7636137127252260, ('MC', 2): 241770648007871375719422, ('MC', 3): 1167802511783714033670, ('ME', 2, 7): 33090132348162, ('MC', 7): 809018796181763622, ('ME', 2, 3): -111082743448482, ('MC', 4): 42589676232738403086, ('T', 8): 60150359361019482929627136, ('MC', 6): 1470925415965189662, ('ME', 2, 5): 44244108772748, ('ME', 2, 8): 12643900893788, ('ME', 1, 3): -15017702365785180, ('ME', 2, 10): 5307750118278, ('ME', 1, 10): 7960742149260525, ('ME', 1, 2): -26564210004052683, ('MC', 5): 2690919560128464150, ('ME', 2, 2): -320395348684978, ('MC', 9): -143425021940391114, ('ME', 1, 1): -39457582729886640, ('ME', 3, 4): 94773882000, ('ME', 1, 8): 9114232267261845, ('ME', 1, 4): -6478172016868515}),
('s', 8, 8, 6, 4, 4): (97714176,{('MC', 1): 7594202309840708, ('ME', 1, 4): 1119572096, ('ME', 5, 1): 350909379368, ('ME', 3, 2): 1346918592, ('MC', 3): 26343392214852, ('ME', 6, 1): 273867010908, ('ME', 4, 2): 926191232, ('ME', 1, 1): -1138210962600, ('ME', 0, 8): 308099396292, ('T', 4): 1287842090725670912, ('ME', 4, 1): 262904413300, ('ME', 0, 5): 240334817613, ('ME', 0, 6): 354054191538, ('ME', 0, 7): 371118098223, ('MC', 5): 4155407740740, ('ME', 0, 3): -419000024373, ('ME', 0, 2): -1114380537810, ('ME', 1, 2): -16390384384, ('MC', 4): 5254055892804, ('MC', 2): 5601287893116740, ('ME', 2, 1): -446927697268, ('MC', 6): 2982887671620, ('ME', 1, 7): 844750976, ('ME', 0, 1): -4108437652659}),
('s', 8, 9, 6, 4, 3): (80561648640,{('ME', 6, 1): 1244500393302999, ('MC', 1): 35319734361484292676, ('T', 3): 7437212277410402140160, ('MC', 2): 29131875756802200900, ('ME', 0, 7): 175111135348305, ('ME', 1, 9): 2463249960, ('ME', 0, 8): 155869746302580, ('MC', 4): 83424308302650180, ('ME', 1, 1): -4817122864965706, ('ME', 4, 2): 261507141220, ('ME', 5, 2): 420487318710, ('ME', 0, 9): 97281691135290, ('ME', 4, 1): 1204789685116253, ('ME', 0, 2): -9850543454937600, ('MC', 5): 82666936080236100, ('ME', 2, 1): -2002367445835133, ('MC', 3): 114070527236995140, ('MC', 6): 82667487848227140, ('ME', 1, 2): -1225079607230, ('ME', 5, 1): 1618147882460386, ('ME', 0, 3): -1791378599140305, ('ME', 0, 1): -40862919460165809}),
('s', 8, 10, 8, 4, 6): (133291072942899200,{('ME', 2, 7): 160851998692833072, ('ME', 7, 1): 46813817211295506170216, ('MC', 1): 19931467710238859078818897828, ('ME', 0, 10): 54696489451902019372662, ('ME', 1, 7): 1949430985351519296, ('ME', 0, 8): 59678065399865206383332, ('MC', 4): 2966085741056132371791908, ('MC', 3): 461469004577416466990165668, ('ME', 1, 4): 3104983462658154720, ('ME', 1, 8): 2256521369846633760, ('T', 6): 4228450644237075705586048303104, ('ME', 0, 7): 54809081425378845913971, ('ME', 8, 1): 43083596060570600256210, ('ME', 1, 1): -81463758350920423382196, ('MC', 2): 15137964966908228301099514148, ('MC', 5): 267184592193275447979428, ('ME', 0, 5): 26084165298560837334017, ('ME', 0, 6): 43949679099592961507730, ('ME', 6, 1): 45688105962250407564574, ('ME', 6, 3): 395202885826628880, ('MC', 6): 223300637609543631157028, ('ME', 1, 2): -99761211194841697536, ('ME', 2, 8): 271368734015736720, ('ME', 0, 9): 59411282091139184884005, ('ME', 7, 2): 18927216118731864768, ('ME', 3, 2): 6119967445736667840, ('ME', 2, 1): -34387298723236988340554, ('ME', 5, 1): 38448844701862537592756, ('MC', 7): 226193844149180209880228, ('MC', 8): 217950164250545153941028, ('ME', 4, 1): 23727497713550555202538, ('ME', 6, 4): 60814432683731760, ('ME', 0, 2): -83425249730722875105874, ('ME', 0, 3): -35794639446350421974193, ('ME', 6, 2): 11587063335855512448, ('ME', 0, 1): -287350086129569861760289}),
('o', 9, 4, 4, 5, 4): (1215,{'sum': 999275, 4: -8204, 3: -47845, 2: -163065, 1: -432355}),
('o', 9, 5, 4, 5, 4): (10935,{3: -1391376, 4: -234416, 'sum': 30803256, 2: -4884936, 1: -13248256}),
('o', 9, 5, 5, 5, 5): (32805,{6: 31367, 'sum': 43462380, 't': 481872375999, 2: -6333495, 3: -1954400, 1: -17336088, 4: -409710}),
('o', 9, 6, 4, 3, 4): (45,{'t': 730212084, 2: -14546, 'sum': 657765, 1: -131229}),
('o', 9, 6, 5, 5, 5): (3645,{'sum': 352078440, 2: -38337336, 3: -8519408, 1: -127866720, 4: -1065556}),
('o', 9, 6, 6, 5, 6): (78732,{'sum': 1278814764, 4: -7436464, 't': 82616721320070, 2: -168398874, 6: 270799, 1: -500563560, 3: -44623320}),
('o', 9, 7, 4, 3, 4): (45,{'sum': 4311016, 2: -116368, 1: -118888, 't': 5841696672}),
('o', 9, 7, 5, 5, 5): (6561,{4: -8519044, 'sum': 4225255767, 2: -383720427, 1: -1407659079, 3: -76708251}),
('o', 9, 7, 6, 5, 6): (15309,{'sum': 1554752952, 't': 130098195312372, 4: -6359568, 2: -176917308, 6: 174466, 1: -569788512, 3: -42638592}),
('s', 9, 7, 7, 6, 7): (47829690,{('MC', 1): 522525561350712993, ('ME', 2, 6): 1605082360, ('MC', 4): 26682306421095, ('MC', 7): -5918422900275, ('ME', 1, 3): -319363142028, ('MC', 5): 10428213899925, ('MC', 6): 642696216165, ('MC', 2): 2187551977174665, ('ME', 1, 4): -152386063704, ('ME', 2, 5): 1716402100, ('ME', 2, 2): -11350814195, ('ME', 2, 3): -4106748590, ('ME', 1, 6): 141310823304, ('ME', 1, 1): -717568140051, ('ME', 1, 7): 273778826958, ('MC', 3): 108582741343485, ('ME', 1, 2): -528352311942}),
('o', 9, 8, 4, 3, 4): (45,{'sum': 24236544, 2: -621376, 1: -1242752, 't': 46909098432}),
('o', 9, 8, 5, 5, 5): (32805,{'sum': 131184087056, 4: -272643176, 2: -5186003744, 1: -23196919040, 3: -1500251888}),
('o', 9, 8, 6, 5, 6): (531441,{'t': 36520355160492462, 6: 25565849, 4: -1150527654, 'sum': 384607667634, 2: -37962451332, 1: -131678462520, 3: -8435702388}),
('s', 9, 8, 7, 6, 7): (87687765,{('MC', 1): 7374846360734620905, ('ME', 0, 7): 10130815223886, ('ME', 6, 1): 1749634201847, ('ME', 0, 8): 19997618743767, ('ME', 4, 1): -1857292917599, ('MC', 3): 370072247043657, ('ME', 6, 2): 14698130328, ('MC', 6): 68190619573101, ('ME', 3, 1): -3833516971354, ('MC', 5): 86194420163121, ('ME', 2, 5): 469173600, ('ME', 1, 7): 36852707955, ('ME', 5, 2): 15024711492, ('ME', 7, 1): 3398273297986, ('ME', 0, 4): -21068535316227, ('ME', 2, 3): -6468449400, ('MC', 4): 125695971570621, ('ME', 1, 1): -9132021229478, ('MC', 2): 25111706493346869, ('ME', 3, 4): 78852312, ('ME', 1, 4): -81112212510, ('ME', 0, 5): -10387539518811, ('ME', 1, 6): 36045781275, ('ME', 0, 2): -43989994402242, ('ME', 0, 3): -32136489358848, ('MC', 7): 61041483562161, ('ME', 3, 2): -32343937920, ('ME', 1, 3): -234564455895, ('ME', 1, 2): -656921037087, ('ME', 2, 1): -6006567210189, ('ME', 2, 2): -108927836640, ('ME', 0, 1): -66697571385340}),
('s', 9, 8, 8, 6, 8): (988480260,{('ME', 1, 8): 3114154760829, ('T', 8): 4174547221724093336682, ('MC', 1): 18310753848662808315, ('MC', 5): 1865540400752895, ('MC', 6): 671895150921420, ('MC', 2): 11598419475582330768, ('ME', 3, 4): 907430580, ('ME', 2, 6): 22434945610, ('MC', 4): 3452606859234210, ('ME', 2, 3): -137936000720, ('MC', 3): 62766322320043005, ('ME', 1, 6): 3769588798409, ('ME', 1, 4): -6798739233895, ('ME', 1, 7): 4725323328992, ('ME', 1, 3): -17000318811616, ('ME', 1, 2): -32108214594813, ('MC', 7): 9749336424225, ('ME', 2, 5): 31672532850, ('ME', 1, 1): -49698699510376, ('MC', 8): -534866706549750, ('ME', 2, 2): -448104841800}),
('o', 9, 9, 4, 3, 4): (9,{'sum': 29827464, 2: -710128, 1: -2130888, 't': 75238637184}),
('o', 9, 9, 5, 5, 5): (80190,{4: -3272366452, 2: -83444668851, 'sum': 1935710127503, 1: -361605297511, 3: -21270163643}),
('o', 9, 9, 6, 5, 6): (32805,{'t': 17326266486196464, 4: -272643176, 2: -9004437048, 'sum': 200500159800, 1: -39160254896, 3: -2045538240}),
('s', 9, 9, 7, 6, 7): (358722675,{('ME', 6, 1): 49204383493680, ('MC', 1): 234099275214793914744, ('MC', 4): 536551368681408, ('ME', 7, 1): 96028973620605, ('ME', 2, 1): -167360095406160, ('ME', 5, 2): 341218488492, ('ME', 6, 2): 319402465326, ('ME', 1, 9): 32268529755, ('ME', 2, 3): -9229073175, ('MC', 2): 711162045936643668, ('ME', 0, 8): 76760066404112, ('ME', 0, 7): 41084530348750, ('ME', 2, 5): 500938830, ('ME', 0, 5): -46657176421408, ('MC', 5): 418590930482448, ('MC', 3): 16325848718395296, ('ME', 0, 1): -597033983732210, ('ME', 0, 2): -229483147744963, ('MC', 7): 361781876492088, ('MC', 6): 374372925397908, ('ME', 1, 3): -238865709600, ('ME', 4, 1): -52109476407144, ('ME', 2, 2): -2088313603425, ('ME', 1, 4): -57005694270, ('ME', 3, 1): -107662400406936, ('ME', 0, 9): 107200817955966, ('ME', 1, 2): -4576624975629, ('ME', 0, 4): -99104031403034, ('ME', 3, 2): -771416060373, ('ME', 1, 1): -233015725471635, ('ME', 1, 6): 7253106840, ('ME', 0, 3): -157708293158703}),
('s', 9, 9, 8, 6, 8): (6815730825,{('ME', 1, 6): 27634582146906, ('ME', 7, 3): 9749961900, ('ME', 1, 7): 34840175632983, ('MC', 6): 47097361654486410, ('MC', 5): 53875475160355920, ('ME', 1, 8): 24732061093656, ('MC', 4): 90343782989656680, ('MC', 2): 607567375806763551600, ('ME', 3, 1): -2309681660061182, ('ME', 7, 1): 1747716504151262, ('ME', 3, 4): 13232447550, ('ME', 0, 9): 17893244461529598, ('ME', 5, 2): 1181344174920, ('ME', 8, 1): 2436042846133398, ('ME', 6, 2): 736955481780, ('ME', 2, 8): 15553550250, ('ME', 1, 3): -131929135003449, ('MC', 1): 33824317916670298809186, ('ME', 0, 8): 12052550052173764, ('ME', 0, 7): 6095753643285698, ('MC', 3): 2707207517194201470, ('ME', 0, 4): -12708878699735092, ('ME', 2, 1): -3709184872825668, ('ME', 1, 1): -5684091616328428, ('ME', 6, 1): 938730828719716, ('MC', 7): 41453021591888250, ('ME', 2, 5): 5803588350, ('ME', 1, 4): -51525878047560, ('ME', 0, 5): -6259375643417330, ('ME', 0, 2): -26363001097595792, ('ME', 2, 3): -396475572150, ('MC', 8): 36455003416751340, ('ME', 2, 2): -15078182272650, ('ME', 3, 2): -4365394371450, ('ME', 1, 2): -276477384807162, ('ME', 0, 3): -19380010151816286, ('ME', 4, 1): -1078883831293846, ('ME', 0, 1): -40588491097774500}),
('s', 9, 9, 9, 6, 7): (6457008150,{('ME', 1, 9): 353582769464036, ('ME', 2, 6): 2005260185250, ('T', 7): 1755367477307804243864988, ('MC', 8): -2487624415571520, ('ME', 3, 4): 7404509700, ('MC', 1): 8623444238448044582646, ('MC', 2): 4764218294879614447155, ('MC', 9): -29442591342819810, ('MC', 3): 19339435557063699930, ('ME', 2, 3): -6108311255130, ('MC', 4): 648770847555094200, ('MC', 7): 29901839264413290, ('ME', 2, 7): 968780529990, ('ME', 1, 6): 259217804458109, ('MC', 6): 68651188450784820, ('ME', 1, 8): 428381066569722, ('MC', 5): 127823965777283670, ('ME', 1, 7): 399240143057623, ('ME', 2, 2): -18225120442410, ('ME', 1, 2): -1650236872131897, ('ME', 2, 5): 2108369469780, ('ME', 3, 7): 3500706195, ('ME', 1, 1): -2481035558176511, ('ME', 1, 3): -920531779158523, ('ME', 1, 4): -388773582129884}),
('o', 9, 10, 4, 3, 4): (9,{'sum': 196001056, 2: -4260880, 1: -17043520, 't': 602944382448}),
('o', 9, 10, 5, 5, 5): (72171,{'sum': 11224353130908, 4: -15270907204, 2: -503955804660, 1: -2191454293882, 3: -114533375754}),
('o', 9, 10, 6, 5, 6): (80190,{'t': 340119435060963000, 4: -3272366452, 'sum': 3010697215910, 2: -135802095493, 1: -605394591950, 3: -27814896547}),
('s', 9, 10, 7, 6, 7): (28913047605,{('ME', 6, 1): 26891116128482046, ('MC', 1): 142367407839238793682024, ('ME', 7, 1): 53163028727203080, ('MC', 3): 1933824698855898444, ('ME', 0, 10): 6159810231567216, ('ME', 6, 2): 68870115162800, ('ME', 3, 1): -55658473925262222, ('ME', 2, 2): -362392483890010, ('MC', 5): 1720475941039120224, ('ME', 2, 3): -2208353398524, ('ME', 1, 3): -18631079015094, ('ME', 5, 2): 68954282439812, ('MC', 4): 1756696402650661704, ('ME', 0, 4): -75845749007891772, ('ME', 1, 1): -114162926327912364, ('ME', 0, 2): -496593632089110892, ('MC', 6): 1717621059976190874, ('ME', 2, 1): -84479083504893756, ('ME', 1, 4): -2208353398524, ('ME', 0, 9): 4442899077559656, ('ME', 3, 2): -139317329146534, ('ME', 0, 5): -16054620993150264, ('MC', 2): 185282058453830889174, ('ME', 1, 2): -717541279531272, ('MC', 7): 1711906004581251984, ('ME', 4, 1): -27512528011641582, ('ME', 0, 3): -218689478347111254, ('ME', 0, 1): -1113593710373588514}),
('s', 9, 10, 8, 6, 8): (860934420,{('MC', 1): 33419467418928395369880, ('ME', 0, 9): 2094853232596938, ('MC', 3): 2330002674306632640, ('ME', 2, 1): -3259151543948781, ('ME', 8, 1): 2165326127064705, ('ME', 0, 10): 2627819782962540, ('ME', 6, 1): 832317702793663, ('ME', 7, 1): 1551619556779274, ('ME', 0, 2): -4460033415243040, ('ME', 6, 2): 526716743574, ('ME', 1, 9): 19015783164, ('MC', 2): 588245801105252264250, ('ME', 3, 1): -2036473785724490, ('ME', 1, 3): -1155617654940, ('ME', 1, 6): 16511398596, ('ME', 5, 2): 825393429126, ('MC', 6): 7807846464803280, ('MC', 4): 22230273904935600, ('ME', 3, 2): -2973637959180, ('ME', 4, 3): 5401373544, ('ME', 0, 1): -12081716336690285, ('ME', 0, 7): 792869101246974, ('ME', 7, 3): 5832495396, ('MC', 5): 8131880225758800, ('ME', 0, 5): -904090641424750, ('ME', 4, 1): -953384262093427, ('ME', 2, 5): 1480901940, ('MC', 7): 7581126343944720, ('ME', 0, 8): 1487099215691648, ('ME', 2, 3): -81240549264, ('ME', 2, 2): -9431903661390, ('ME', 1, 2): -23277979635246, ('ME', 0, 4): -1932630570208512, ('ME', 1, 4): -199890139176, ('ME', 1, 1): -4637868580516336, ('MC', 8): 7513373609051520, ('ME', 0, 3): -3100540089330042}),
('s', 9, 10, 9, 6, 6): (53270317237500,{('ME', 1, 7): 294925996654884000, ('ME', 5, 2): 88563524430639462, ('MC', 1): 492719892649329607830756720, ('ME', 0, 7): 93953803816087141500, ('ME', 7, 3): 29986580295000, ('T', 6): 116137419551168124429630268992, ('MC', 2): 306378817474402802375115300, ('MC', 7): 1691038857662123922000, ('ME', 2, 9): 2100460574362500, ('ME', 9, 2): 7616072793234230, ('ME', 6, 1): 14824651106014227995, ('MC', 3): 1043664073163493725322000, ('ME', 2, 1): -91036475633895013221, ('MC', 5): 2315481616495044747000, ('ME', 6, 2): 82360040325277616, ('ME', 2, 8): 1167936176925000, ('ME', 4, 1): -22144270812220664951, ('ME', 7, 1): 22834537334073849034, ('ME', 7, 2): 37580514862764462, ('MC', 6): 1839591759846320397000, ('MC', 4): 27074920288106727072000, ('ME', 8, 1): 24444967045195923117, ('ME', 2, 2): -786701213963032848, ('ME', 1, 8): 144525806759817000, ('ME', 3, 4): 98473228875000, ('ME', 2, 5): 744413417212500, ('ME', 0, 9): 151999465773801712500, ('ME', 1, 2): -6323673860907252234, ('ME', 0, 4): -325108192359857760000, ('ME', 9, 1): 19994534711050240244, ('MC', 8): 1565030275464321072000, ('MC', 9): 1457621677362503997000, ('ME', 0, 5): -139171263913469749500, ('ME', 2, 3): -9886499997255000, ('ME', 3, 2): -251616500363840770, ('ME', 0, 1): -1379146531198193831815, ('ME', 1, 4): -791515543045185000, ('ME', 0, 8): 144154440621258228000, ('ME', 1, 6): 301540515338034000, ('ME', 3, 1): -52214956178643466858, ('ME', 1, 3): -2288489778695988000, ('ME', 0, 2): -847075105737745596928, ('ME', 0, 3): -559499483320957084500, ('ME', 0, 10): 118837309550097348000, ('ME', 1, 1): -147586568243289347540}),
('s', 9, 10, 10, 6, 8): (244074908070,{('T', 8): 4255024465184470572388987296, ('ME', 2, 10): 64893495081945, ('ME', 1, 10): 163187721287348130, ('MC', 1): 21356758229253535569839715, ('ME', 2, 7): 494838971582685, ('ME', 1, 7): 148858409776257549, ('ME', 3, 7): 568584031869, ('ME', 1, 8): 179829416509556859, ('MC', 2): 11672357638528272279746475, ('ME', 1, 6): 89593596984359520, ('MC', 4): 1074573092259339011820, ('MC', 3): 38082290931817346405610, ('MC', 10): -9371060060612834340, ('ME', 2, 5): 645347963514190, ('MC', 5): 53601150313126357245, ('ME', 1, 9): 184167162693569286, ('ME', 1, 3): -280647806006695041, ('ME', 3, 8): 627419590875, ('MC', 6): 30545525194130522520, ('ME', 2, 2): -4479415952995130, ('MC', 7): 17898702135510232620, ('MC', 8): 7465342560648486120, ('ME', 2, 3): -1572724280442093, ('ME', 1, 2): -487590542769562422, ('ME', 2, 8): 193836359685478, ('ME', 3, 4): 917010299205, ('ME', 1, 1): -719895591689664870, ('MC', 9): -1585730441477164725, ('ME', 2, 6): 719246161719969, ('ME', 1, 4): -122394980405291319}),
('s', 9, 8, 6, 4, 4): (2657205,{('MC', 1): 638353235303068, ('ME', 0, 5): 12447351532, ('MC', 2): 502340457686800, ('T', 4): 175615301351996100, ('ME', 4, 2): 5713470, ('ME', 4, 1): 15110479503, ('ME', 0, 3): -28833524587, ('ME', 5, 1): 20684174742, ('ME', 0, 6): 18135739244, ('ME', 6, 1): 16723821492, ('MC', 4): 487831698688, ('ME', 0, 7): 20518023036, ('ME', 3, 2): 16046100, ('MC', 3): 650763242428, ('ME', 0, 8): 16887639748, ('MC', 5): 406725535228, ('ME', 2, 1): -24874250877, ('ME', 0, 2): -90341935859, ('ME', 1, 2): -118252575, ('MC', 6): 402945513493, ('ME', 1, 1): -60065928783, ('ME', 0, 1): -311691142749}),
('s', 9, 9, 6, 4, 3): (42523589172446685,{('MC', 1): 74716343470488329970573656, ('ME', 5, 1): 2196027281585191907391, ('ME', 6, 1): 1773827156176998527682, ('MC', 3): 131138669623917410030648, ('ME', 4, 1): 1610204646281618747451, ('ME', 1, 1): -6364293639159434014995, ('ME', 4, 3): 79259591666619756, ('ME', 0, 9): 125197292715491116792, ('MC', 4): 92489133492594134245280, ('MC', 5): 94506481091441750075264, ('ME', 0, 7): 191753921559752061832, ('MC', 2): 59972083352819048659886255, ('ME', 2, 1): -2628964350537705687738, ('ME', 0, 2): -10986665360763834366520, ('ME', 4, 2): 1011579754216654350, ('MC', 6): 94983611344383498905450, ('ME', 1, 2): -22008491552062127952, ('T', 3): 22532761460150833766102874576, ('ME', 0, 3): -2003923814560698618154, ('ME', 0, 8): 173110795161172284136, ('ME', 0, 1): -47329112501721482101579}),
('s', 9, 10, 8, 4, 6): (550473048209372400,{('ME', 7, 1): 574250140093631427886140, ('ME', 0, 10): 607560303044551154494584, ('MC', 1): 492896775384447536028059071976, ('ME', 6, 4): 267535758011356800, ('ME', 2, 7): 969979812849721800, ('T', 6): 149569877143179845951840039280096, ('MC', 7): 2276996791318882115928896, ('ME', 1, 8): 35359940926426374720, ('ME', 2, 8): 1643504578283610000, ('ME', 6, 2): 136758693607045497936, ('MC', 2): 361246636006464260895953852396, ('ME', 0, 9): 652731463803950798350300, ('ME', 8, 1): 534552278481039997126845, ('ME', 0, 8): 648510505274163203421104, ('ME', 5, 1): 461754184203668625287886, ('ME', 1, 1): -938946419176377470786766, ('ME', 0, 7): 589366861749033295883316, ('MC', 5): 2555783639826576387767696, ('ME', 5, 2): 29968031796888217554, ('ME', 7, 2): 194228058253456211490, ('ME', 6, 1): 554412195906028408304379, ('ME', 0, 6): 467947282683430467166456, ('ME', 0, 5): 275172487500861455964044, ('ME', 1, 2): -547904117958286306014, ('ME', 4, 1): 282063216475315767272265, ('MC', 3): 8576744276855338933113529616, ('ME', 3, 2): 30250802510301637170, ('ME', 2, 1): -400777787670976744548345, ('MC', 4): 35952377147922768591830096, ('ME', 6, 3): 1734922758180953880, ('ME', 0, 2): -856952651573383070968120, ('ME', 1, 6): 26388262341220142160, ('ME', 1, 7): 47437816962087533520, ('MC', 6): 2263833352577796063180896, ('ME', 0, 3): -371176864938303263163356, ('MC', 8): 2225124266244868787939696, ('ME', 0, 1): -3105195776293870087367343}),
('s', 9, 11, 11, 6, 8): (2518853051282400,{('T', 8): 2811853481738099036583669410120625, ('MC', 4): 618361505261135261312276460, ('MC', 3): 21471991137548472460382404635, ('MC', 1): 13530540201685300486926438860775, ('ME', 2, 8): 28885810065039524152, ('MC', 2): 7901760726924571308755966019699, ('MC', 7): 2169610163432459101744455, ('MC', 11): -807087267702881904685965, ('ME', 1, 7): 13675410148358539697159, ('ME', 4, 8): 104257546530480, ('ME', 1, 9): 19319949636119937636874, ('ME', 1, 10): 19406159556224863610990, ('ME', 3, 8): 75937931879686380, ('MC', 8): 1289110648350858727403280, ('ME', 1, 11): 17771112923610184057665, ('MC', 6): 3321002233297337109959910, ('ME', 3, 4): 42276631222392084, ('ME', 2, 7): 50618074932620063343, ('ME', 2, 11): 9815021662800901015, ('ME', 2, 9): 8894565254532910835, ('ME', 2, 3): -112553304042236406937, ('ME', 3, 9): 57464250317241264, ('MC', 5): 7866458894148949115996745, ('ME', 3, 7): 41974059998217816, ('MC', 10): -194328467172383700039630, ('ME', 2, 6): 62736512173041504080, ('ME', 1, 3): -22946240111958150762323, ('ME', 1, 2): -39038448611844677973051, ('ME', 2, 2): -309890228092771285952, ('ME', 1, 6): 7908572524943116079080, ('MC', 9): 502495713856560603366885, ('ME', 2, 5): 51450291811466850835, ('ME', 1, 1): -56906159578525038703930, ('ME', 1, 8): 17440697070826400173977, ('ME', 1, 4): -10217934895488707335021}),
('o', 11, 4, 4, 5, 4): (6655,{3: -459315, 4: -81864, 'sum': 8863555, 2: -1522485, 1: -3936915}),
('o', 11, 5, 4, 5, 4): (1331,{3: -362556, 4: -60756, 'sum': 7894286, 2: -1272906, 1: -3434016}),
('o', 11, 5, 5, 5, 5): (6655,{'t': 621230221260, 'sum': 23551420, 4: -81864, 3: -623043, 2: -2686707, 1: -8687286}),
('o', 11, 6, 4, 3, 4): (55,{'sum': 2049445, 't': 5384519118, 2: -45432, 1: -409383}),
('o', 11, 6, 5, 5, 5): (847,{'sum': 272931670, 4: -826515, 3: -6610860, 2: -29750130, 1: -99194400}),
('o', 11, 6, 6, 5, 6): (18634,{'t': 187520166892674, 6: 166437, 'sum': 781987360, 2: -104533254, 3: -27760068, 1: -309017016, 4: -4622310}),
('o', 11, 7, 4, 3, 4): (11,{'sum': 3333440, 't': 10794666762, 2: -60606, 1: -606060}),
('o', 11, 7, 5, 5, 5): (9317,{'sum': 25013817785, 2: -2273229297, 3: -454577391, 1: -8336485245, 4: -50500822}),
('o', 11, 7, 6, 5, 6): (102487,{'t': 10289697294533580, 6: 3030375, 'sum': 49861590625, 2: -4832936295, 3: -1060538190, 1: -16935042300, 4: -142433565}),
('s', 11, 7, 7, 6, 7): (17715610,{('MC', 1): 2224605798226590569, ('ME', 1, 7): 356154520404, ('MC', 4): 41062564980095, ('MC', 7): -9393633545935, ('ME', 1, 3): -455455352034, ('MC', 5): 20801965084625, ('MC', 6): 5005898040065, ('ME', 1, 4): -214224570852, ('ME', 2, 2): -2307082855, ('ME', 2, 5): 87394340, ('ME', 2, 3): -639810930, ('ME', 1, 6): 189563516082, ('ME', 1, 1): -1031741481003, ('MC', 2): 26779211403425315, ('MC', 3): 160770441610085, ('ME', 1, 2): -732275276256}),
('o', 11, 8, 4, 3, 4): (77,{2: -3030282, 'sum': 200007005, 1: -33333795, 't': 756800022924}),
('o', 11, 8, 5, 5, 5): (9317,{'sum': 216669160070, 2: -16666622610, 3: -3030295020, 1: -66666795360, 4: -303030888}),
('o', 11, 8, 6, 5, 6): (9317,{'t': 9072988432545180, 4: -50500822, 'sum': 50577289840, 2: -3333886545, 1: -14448679300, 3: -555579035}),
('s', 11, 8, 7, 6, 7): (7086244,{('MC', 1): 8475898724104234959, ('ME', 3, 4): 8715960, ('ME', 6, 1): 631812668865, ('MC', 2): 99597288954640683, ('ME', 0, 5): -3824085835699, ('ME', 5, 2): 193673260, ('ME', 2, 2): -5036632040, ('MC', 4): 33682591738419, ('ME', 7, 1): 1187965837902, ('ME', 1, 4): -19648801850, ('ME', 1, 3): -51919682365, ('MC', 6): 25138901616419, ('ME', 0, 7): 3758369351044, ('MC', 5): 28057882739719, ('ME', 2, 1): -2394062485563, ('ME', 1, 7): 8617412065, ('ME', 0, 1): -24428808747890, ('ME', 0, 8): 7459057547153, ('ME', 4, 1): -711521708913, ('ME', 0, 4): -7722459768773, ('ME', 0, 2): -15804656995966, ('ME', 2, 3): -200300760, ('ME', 3, 1): -1507338281094, ('ME', 1, 6): 9000884825, ('MC', 3): 281154094893119, ('ME', 1, 2): -108831768885, ('ME', 3, 2): -1275180720, ('ME', 1, 1): -3535084853090, ('MC', 7): 22633816505319, ('ME', 0, 3): -11705720357742}),
('s', 11, 8, 8, 6, 8): (350769078,{('MC', 1): 4220742068795399962627, ('MC', 8): -1753448636332933, ('ME', 1, 7): 60189103023890, ('ME', 1, 3): -75707256413948, ('MC', 3): 143224627583917351, ('MC', 4): 11436196321471965, ('ME', 1, 8): 85004213546694, ('MC', 7): 601837192741575, ('ME', 1, 6): 31915926948562, ('MC', 5): 5922860945577971, ('MC', 6): 3133576054801609, ('ME', 2, 5): 29122046514, ('ME', 1, 4): -35781987517900, ('ME', 2, 2): -343512534321, ('ME', 2, 3): -108011336862, ('MC', 2): 50692368018661217969, ('ME', 1, 1): -169458608733094, ('ME', 2, 6): 18549493710, ('ME', 1, 2): -120888443654112}),
('o', 11, 9, 4, 3, 4): (77,{2: -30302820, 'sum': 1696972550, 1: -30309750, 't': 7568000229240}),
('o', 11, 9, 5, 5, 5): (14641,{4: -3030298044, 'sum': 3033369147358, 2: -200000978793, 1: -866673795768, 3: -33333388473}),
('o', 11, 9, 6, 5, 6): (27951,{'t': 272482410838018788, 4: -1212058662, 'sum': 1187897809770, 2: -32331245530, 1: -176800443260, 3: -7879410408}),
('s', 11, 9, 7, 6, 7): (141866604880,{('ME', 7, 1): 216411997340015334, ('MC', 1): 1742943846556345711597981, ('ME', 6, 1): 109990396473027807, ('MC', 2): 2787119842836683133430, ('ME', 1, 3): -61073399799720, ('ME', 4, 3): 166551763455, ('ME', 5, 2): 495769600194561, ('ME', 6, 2): 470959796215293, ('MC', 5): 672155465221806370, ('MC', 4): 840469107763989970, ('MC', 7): 641188935966051970, ('ME', 4, 1): -114160215306626379, ('ME', 0, 7): 73999479206981244, ('ME', 0, 2): -394729763306253270, ('ME', 0, 5): -82146464692948110, ('ME', 0, 1): -1135163131470768585, ('MC', 6): 644642674618034050, ('ME', 2, 3): -6223856970870, ('ME', 2, 1): -357598515235971141, ('ME', 1, 2): -5647074816376917, ('ME', 0, 4): -173227973516374686, ('ME', 3, 1): -233117033590575222, ('ME', 0, 9): 200553177800773854, ('ME', 1, 4): -8192195993520, ('ME', 2, 5): 242257110480, ('ME', 3, 2): -1096366348362054, ('MC', 3): 41023538177896433194, ('ME', 0, 8): 140602400057928102, ('ME', 1, 1): -488663356403357388, ('ME', 2, 2): -2902075354654245, ('ME', 0, 3): -274137782892167943}),
('s', 11, 9, 8, 6, 8): (3273844728,{('ME', 1, 7): 2689519295540, ('MC', 1): 380973962561425182536259, ('ME', 0, 9): 46744480479487869, ('ME', 7, 1): 4820340280746520, ('ME', 0, 8): 32804547441340573, ('MC', 3): 9629320471443428835, ('MC', 2): 4471079327644184267223, ('ME', 6, 2): 1070678655002, ('ME', 0, 7): 17233971665853430, ('MC', 4): 214656360812511807, ('ME', 2, 2): -20170940016150, ('ME', 3, 2): -5628920108680, ('ME', 0, 2): -86379580787143902, ('MC', 5): 155510662784834667, ('ME', 8, 1): 6815239797622512, ('ME', 2, 5): 35646810540, ('MC', 6): 146200318499942247, ('ME', 6, 1): 2552826257132504, ('ME', 2, 1): -9518005300033200, ('ME', 1, 4): -14184088480870, ('MC', 7): 140950807211842707, ('ME', 0, 1): -130074456833199255, ('MC', 8): 138196764685319727, ('ME', 5, 2): 1627336850898, ('ME', 4, 1): -2851510290833216, ('ME', 1, 6): 3976930491765, ('ME', 0, 5): -18929275539104957, ('ME', 0, 4): -39590241908089001, ('ME', 3, 1): -6016084079359048, ('ME', 2, 3): -647374976820, ('ME', 1, 2): -144877535684343, ('ME', 3, 4): 3355644600, ('ME', 1, 3): -46297410302220, ('ME', 1, 1): -13564327304740656, ('ME', 0, 3): -62030166567238332}),
('s', 11, 9, 9, 6, 7): (32153832150,{('MC', 7): 1003746166856147180, ('T', 7): 314311940376699162157095836, ('MC', 1): 783353911023591491136788, ('ME', 2, 5): 31506697939200, ('MC', 2): 452429902646836741838380, ('ME', 2, 6): 30169832231880, ('ME', 2, 7): 14538987529440, ('MC', 3): 938395687620998186100, ('MC', 9): -674173834002435840, ('MC', 4): 20611806021478366160, ('ME', 1, 6): 6338705746682932, ('ME', 3, 7): 24061456815, ('ME', 1, 3): -21458637776496704, ('MC', 6): 2028211320004914840, ('ME', 1, 8): 10989514107372756, ('ME', 3, 4): 52516879800, ('ME', 1, 4): -9205382670586032, ('ME', 2, 2): -258100221562260, ('ME', 1, 7): 9960142346387544, ('ME', 2, 3): -87774989736060, ('MC', 5): 3404137744439074900, ('ME', 1, 1): -55987332560440353, ('MC', 8): 107478733634924920, ('ME', 1, 9): 9532565007805978, ('ME', 1, 2): -37512444480886836}),
('o', 11, 10, 4, 3, 4): (77,{'sum': 13181825750, 2: -227272725, 1: -454545450, 't': 75762500004675}),
('o', 11, 10, 5, 5, 5): (87846,{'sum': 148484956524060, 4: -151515004170, 2: -4040430537860, 1: -22096069757335, 3: -984850761435}),
('o', 11, 10, 6, 5, 6): (204974,{4: -54545483988, 'sum': 63273357993590, 2: -1863635049657, 't': 20030218957019454480, 1: -9818233404696, 3: -409090375233}),
('s', 11, 10, 7, 6, 7): (178431623920,{('MC', 1): 21202918666973681245087340, ('ME', 0, 9): 133219325275983312, ('ME', 6, 1): 1205297671950181015, ('ME', 0, 2): -15073693582365648140, ('MC', 2): 29977743683634356834590, ('ME', 1, 2): -38201490111432990, ('ME', 1, 6): 36577978800, ('ME', 0, 10): 180059277242057280, ('MC', 3): 59284979459099986540, ('ME', 7, 1): 2373460140644271320, ('ME', 5, 2): 4119807443669230, ('ME', 0, 4): -2297012831467119888, ('ME', 4, 3): 2131414695630, ('ME', 1, 3): -128564407851000, ('MC', 4): 53444001072289649440, ('MC', 5): 51945800142889107040, ('ME', 3, 2): -8297986067454500, ('ME', 0, 1): -35958175595055626105, ('ME', 6, 2): 4122909606097210, ('ME', 2, 3): -26906389775100, ('MC', 6): 51947033354179981240, ('ME', 3, 1): -2522302408820757560, ('ME', 2, 2): -20930254917069050, ('ME', 0, 3): -6624881216488369590, ('MC', 7): 51915591923182774240, ('ME', 1, 4): -6140912500800, ('ME', 4, 1): -1242425404626075745, ('ME', 1, 1): -5197874216102974360, ('ME', 0, 5): -486038186243434080, ('ME', 2, 1): -3840299289646738905}),
('s', 11, 10, 8, 6, 8): (584615130,{('MC', 1): 661002901182125926744712, ('ME', 8, 1): 10636136426174835, ('ME', 7, 1): 7517003884579562, ('ME', 2, 5): 1541501280, ('MC', 3): 14285696963766036222, ('ME', 6, 2): 1268612963288, ('ME', 5, 2): 1980304991544, ('MC', 2): 7637826487553982949962, ('ME', 2, 1): -14761387293294063, ('ME', 7, 3): 89545203, ('MC', 4): 232332653469860412, ('ME', 1, 9): 31360955208, ('ME', 1, 6): 28869612882, ('ME', 0, 7): 3064486385916672, ('ME', 2, 2): -22327919273550, ('ME', 1, 3): -1425452428785, ('ME', 0, 10): 10545393832803258, ('MC', 5): 27812923609647942, ('ME', 0, 5): -3401965865058042, ('MC', 8): 26546066982495342, ('ME', 0, 2): -16055651184375124, ('ME', 0, 1): -48281000182828655, ('ME', 0, 9): 8306690104195254, ('MC', 7): 26677351909827582, ('ME', 0, 8): 5823090200030586, ('ME', 4, 1): -4433523757362727, ('ME', 6, 1): 3977104345775995, ('ME', 0, 4): -7173961939897266, ('ME', 3, 1): -9345475304898380, ('MC', 6): 27050744649093942, ('ME', 2, 3): -35643937032, ('ME', 1, 4): -313431197112, ('ME', 1, 2): -52510242646422, ('ME', 3, 2): -7117148155810, ('ME', 1, 1): -20718108076799098, ('ME', 0, 3): -11350107414588924}),
('s', 11, 10, 9, 6, 6): (660225353480,{('ME', 6, 2): 3781750078687454, ('MC', 1): 133304430000637196005811040, ('ME', 0, 9): 12451786573739397192, ('ME', 5, 2): 4052216426049870, ('ME', 7, 1): 1761414239258529854, ('ME', 1, 8): 5919051774098694, ('ME', 9, 2): 486639241509830, ('ME', 3, 4): 2079755647200, ('ME', 1, 7): 12238620473923998, ('MC', 3): 160972642981412195373440, ('MC', 5): 153738940934467348460, ('ME', 0, 10): 10367204174735035320, ('MC', 2): 89952353198903267144590100, ('ME', 7, 3): 846160623000, ('MC', 6): 129726813169998646910, ('ME', 1, 6): 12658329846468768, ('ME', 4, 3): 365741630100, ('MC', 9): 109934231695248251060, ('ME', 1, 3): -98358171411951066, ('T', 6): 64643537482787295212775716484, ('ME', 2, 8): 1298410411760, ('MC', 7): 122804337943664891360, ('ME', 2, 3): -94336669336140, ('ME', 3, 1): -3784519664898013250, ('ME', 7, 2): 1713860666188056, ('ME', 0, 7): 7321369536737421858, ('ME', 0, 8): 11453016529591936530, ('ME', 0, 5): -10575707227327038720, ('ME', 0, 4): -24478546619407450878, ('ME', 1, 1): -10181541910596822856, ('MC', 4): 2641117873745328549110, ('MC', 8): 116216441960408938610, ('ME', 9, 1): 1669020578994611320, ('ME', 1, 4): -33860924683617570, ('ME', 4, 1): -1626684802525978225, ('ME', 6, 1): 1121794866072503581, ('ME', 0, 2): -62729366693081227432, ('ME', 3, 2): -11315403904915240, ('ME', 2, 5): 1496366102000, ('ME', 2, 1): -6504628129529629251, ('ME', 8, 1): 1938314551782716535, ('ME', 1, 2): -273869453004616938, ('ME', 0, 3): -41790748663335914550, ('ME', 2, 2): -33648720837457114, ('ME', 0, 1): -100789159834098661025}),
('s', 11, 10, 10, 6, 8): (23107887371800,{('ME', 3, 7): 110229184605540, ('ME', 1, 10): 101818570956605282040, ('MC', 1): 58447575443759451418727525180, ('ME', 1, 9): 111544093324207158216, ('ME', 2, 8): 77025371326118762, ('ME', 1, 6): 51665575945128034704, ('ME', 2, 5): 235345321464196490, ('MC', 6): 20597658212777534586710, ('MC', 2): 32355028557368403243280049765, ('ME', 2, 6): 267366684613830891, ('ME', 3, 8): 126913539660600, ('T', 8): 22620239795413658072476917215991, ('MC', 3): 55324282159832974548889850, ('MC', 10): -5128840940414547727150, ('ME', 2, 10): 14280713339990085, ('MC', 7): 12964072433895122315150, ('ME', 2, 7): 188455260026303667, ('MC', 5): 33756617765790319863200, ('ME', 1, 1): -388621763173176472776, ('MC', 4): 1002975737153276825238620, ('ME', 1, 8): 106778944470306326256, ('ME', 3, 4): 165701058507600, ('ME', 1, 3): -155743006623136150944, ('ME', 2, 2): -1541207156106901003, ('ME', 1, 7): 87020827164004239384, ('ME', 2, 3): -550445899662462123, ('MC', 8): 6264763559339639587520, ('ME', 1, 4): -68809698275253743064, ('MC', 9): 246410501623622638820, ('ME', 1, 2): -265036990478234889060}),
('s', 11, 8, 6, 4, 4): (1771561,{('MC', 1): 3199766793481252, ('ME', 5, 1): 50527004418, ('ME', 3, 2): 9080082, ('ME', 4, 1): 36156918402, ('ME', 6, 1): 43096637925, ('ME', 0, 3): -59440542759, ('MC', 2): 2555875042381072, ('ME', 0, 5): 26043928398, ('MC', 4): 953001398332, ('MC', 3): 1439752921876, ('ME', 0, 7): 43398459666, ('MC', 5): 813093817816, ('ME', 0, 8): 37908409500, ('ME', 2, 1): -58197681630, ('ME', 0, 6): 38009593872, ('ME', 0, 2): -183867854013, ('MC', 6): 808946915617, ('ME', 1, 2): -104109489, ('T', 4): 1727595006577353144, ('ME', 1, 1): -139049319519, ('ME', 0, 1): -658574048034}),
('s', 11, 9, 6, 4, 3): (27004219660858,{('ME', 5, 3): 77612779507131, ('ME', 0, 5): 64392527913364710, ('T', 3): 263742578538752343296826120, ('ME', 0, 9): 300636429725648088, ('ME', 5, 1): 6395293649218511895, ('MC', 4): 208912870839876282868, ('ME', 0, 7): 383593361127767658, ('MC', 2): 362566482285401416730551, ('ME', 0, 3): -4791396665575368333, ('ME', 4, 1): 4689720052215749265, ('ME', 0, 2): -25535675464541807355, ('ME', 0, 8): 371583439308376164, ('MC', 5): 208682839544996707888, ('MC', 1): 448676837358042829430848, ('ME', 2, 1): -8042216571959497356, ('ME', 1, 2): -1178770811378655, ('ME', 4, 2): 63040386297075, ('MC', 3): 4617911304013197724168, ('ME', 6, 1): 5485871692496057346, ('MC', 6): 208432760363596828408, ('ME', 1, 1): -19811775847283550339, ('ME', 4, 3): 65225621764809, ('ME', 0, 1): -118349884114608072393}),
('s', 11, 10, 8, 4, 6): (12733765990302883915400,{('ME', 1, 8): 31473000902246546281702866, ('MC', 1): 227640549920424861476009893745024160, ('ME', 0, 7): 63119795423671178341471756314, ('MC', 2): 153992617475032918079402998946827760, ('ME', 0, 8): 70031930048990103489349706932, ('MC', 5): 264259452408107209232492726660, ('ME', 1, 6): 8431041939661584516923958, ('ME', 0, 9): 71597042188250326768474587780, ('ME', 0, 6): 49839349460010485683005007494, ('ME', 6, 4): 29783222474425823876748, ('ME', 6, 3): 823976392705862409595824, ('ME', 0, 10): 68815200003796878747145806690, ('ME', 5, 3): 71839698624259374807273, ('MC', 3): 2515195082639886042207939823661960, ('ME', 7, 1): 77706631855674807088594623770, ('ME', 7, 3): 1114060363289608128422820, ('ME', 5, 2): 1672495382743542615428676, ('ME', 0, 3): -38800430595609448723012084770, ('ME', 6, 1): 73947315276769840618902581502, ('ME', 1, 9): 28143119770953383607636192, ('MC', 4): 1700181656343831617787073806260, ('ME', 0, 2): -88661283292846148596746106190, ('ME', 6, 2): 7971805547426001031060596, ('MC', 6): 224948702093478331728892952660, ('ME', 0, 5): 29155473935493625271134238440, ('ME', 2, 8): 73161157060274515143780, ('ME', 1, 2): -38004148443147515717917510, ('MC', 7): 234037272101774682230216075510, ('ME', 2, 1): -50786308632309981890121345350, ('ME', 8, 1): 73577277261993756038627143150, ('ME', 7, 2): 11125134383736980572355830, ('ME', 1, 7): 21454326688089373818867039, ('ME', 5, 1): 60778959076203677479549152466, ('ME', 4, 1): 36658676104697810438390764550, ('ME', 1, 1): -117489989496428691092653076440, ('T', 6): 124676220146460584833793833439327447640, ('MC', 8): 223977579573918086846908107860, ('ME', 0, 1): -352516253158989669121534138230}),
('s', 11, 11, 11, 6, 8): (50837352217960,{('ME', 2, 6): 427689503565797550, ('ME', 3, 7): 2063082275988426, ('ME', 4, 8): 2465982900612, ('ME', 3, 9): 2872816377495372, ('MC', 1): 7452524867562034645712129584859, ('MC', 3): 78061394170432127107103130218, ('ME', 1, 10): 2976315725066750399325, ('ME', 3, 8): 3744011866091805, ('ME', 2, 10): 78305896242916188, ('ME', 2, 7): 166873045653471234, ('MC', 6): 602285687109316502146580, ('MC', 9): 139726240528561512813977, ('MC', 8): 284243808907875974186546, ('ME', 2, 5): 526779009077315148, ('MC', 2): 6268543863134338084427663793401, ('ME', 1, 7): 2100923029385852075139, ('MC', 5): 1345234967124605143621595, ('MC', 7): 432621303415675672160522, ('ME', 3, 4): 2027783543262939, ('ME', 1, 6): 1225894325845155708879, ('MC', 4): 189589300640862732924514442, ('ME', 1, 11): 2794569177594120578319, ('ME', 1, 9): 2942382745573471142490, ('ME', 1, 3): -3660360678096870465453, ('ME', 1, 4): -1615193168226437365395, ('ME', 2, 2): -6037332137115957216, ('ME', 1, 8): 2661546218397103950477, ('ME', 2, 3): -1880987085623794764, ('MC', 11): -139553475700736057757940, ('ME', 1, 1): -9214439043672259053666, ('MC', 10): -1394514071094379660810, ('T', 8): 4957172328373749986887526491018317, ('ME', 1, 2): -6192010286941566979071}),
('o', 13, 4, 4, 5, 4): (10985,{3: -1172655, 4: -213796, 'sum': 21488925, 2: -3819695, 1: -9715805}),
('o', 13, 5, 4, 5, 4): (10985,{'sum': 118608684, 4: -919864, 3: -5502024, 2: -19308564, 1: -51924224}),
('o', 13, 5, 5, 5, 5): (10985,{'t': 4501680857960, 'sum': 58139220, 4: -213796, 3: -1600247, 2: -6806393, 1: -21728344}),
('o', 13, 6, 4, 3, 4): (65,{'sum': 5174025, 't': 27541256028, 2: -114818, 1: -1034077}),
('o', 13, 6, 5, 5, 5): (76895,{'sum': 65515395060, 4: -198458634, 3: -1587548952, 2: -7144210524, 1: -23817438480}),
('o', 13, 6, 6, 5, 6): (11995620,{'t': 749435849653629138, 6: 165266365, 'sum': 1637572856160, 4: -6341013492, 3: -43299959868, 2: -182349778050, 1: -594395883180}),
('o', 13, 7, 4, 3, 4): (65,{'sum': 50532800, 't': 331038130852, 2: -918764, 1: -9187640}),
('o', 13, 7, 5, 5, 5): (138411,{'sum': 1179076336821, 4: -2381370244, 3: -21433638501, 2: -107174606913, 1: -392998171269}),
('o', 13, 7, 6, 5, 6): (76895,{'t': 55943337214144380, 'sum': 141925392570, 4: -198458634, 3: -1984466220, 2: -10914684330, 1: -43662340920}),
('s', 13, 7, 7, 6, 7): (144804270,{('ME', 2, 5): 1221857780, ('ME', 1, 7): 8184587299878, ('ME', 1, 6): 4312966653204, ('MC', 1): 137793086615404052187, ('MC', 2): 1171638504146113215, ('MC', 7): -201760481485065, ('MC', 3): 4070182669150095, ('MC', 4): 1034438109715365, ('ME', 1, 3): -10049678034528, ('ME', 1, 4): -4777510787544, ('MC', 6): 167434171233255, ('ME', 2, 3): -8535834450, ('ME', 2, 2): -30303629785, ('ME', 1, 1): -22235490065481, ('MC', 5): 561581942627775, ('ME', 1, 2): -15926065247862}),
('o', 13, 8, 4, 3, 4): (91,{'t': 5567403038912, 'sum': 727671739, 2: -11025146, 1: -121277607}),
('o', 13, 8, 5, 5, 5): (76895,{'sum': 6810940601140, 4: -9525752632, 3: -95257406200, 2: -523915854220, 1: -2095667020480}),
('o', 13, 8, 6, 5, 6): (138411,{'t': 1211641182344379072, 'sum': 2384237905322, 2: -157185994647, 3: -26196378989, 1: -681173781574, 4: -2381370244}),
('s', 13, 8, 7, 6, 7): (579217080,{('ME', 4, 3): 285469470, ('ME', 6, 1): 172317425698011, ('MC', 1): 6298244933824580323369, ('ME', 0, 8): 2045028560158903, ('ME', 0, 1): -6507419532997240, ('MC', 3): 88180416572869689, ('ME', 2, 2): -758751364800, ('ME', 5, 2): 32369594400, ('MC', 4): 8418420255446269, ('ME', 1, 7): 1658828968775, ('MC', 5): 7435186079851169, ('ME', 1, 2): -19871695467855, ('ME', 1, 6): 1723060656295, ('ME', 7, 1): 327372347218818, ('ME', 1, 4): -3701495425870, ('ME', 3, 2): -199516196880, ('MC', 2): 52015100585957262965, ('ME', 0, 2): -4255813733989466, ('MC', 6): 6734623918726629, ('ME', 2, 3): -16146470340, ('ME', 3, 1): -399177405393954, ('ME', 1, 3): -9667300513475, ('ME', 0, 3): -3165081824380872, ('ME', 0, 7): 1028097654319604, ('MC', 7): 6183833105385289, ('ME', 4, 1): -190264133579685, ('ME', 0, 4): -2095079052497563, ('ME', 1, 1): -906408113101414, ('ME', 0, 5): -1040611715601029, ('ME', 2, 1): -627774504614037}),
('s', 13, 8, 8, 6, 8): (1303238430,{('ME', 2, 5): 212788262610, ('MC', 1): 170707170521692516701951, ('MC', 6): 47153182433641245, ('MC', 4): 153100551158395945, ('ME', 1, 3): -909621396740276, ('MC', 3): 2344614875933438355, ('MC', 8): -20604074282246065, ('MC', 7): 12420344927515915, ('ME', 1, 7): 751120242244922, ('MC', 5): 84238770443573135, ('ME', 1, 6): 394527526591594, ('ME', 1, 8): 1071148140516234, ('ME', 1, 4): -434074104396460, ('ME', 2, 2): -2438949284145, ('ME', 2, 6): 136360481730, ('ME', 2, 3): -775119998730, ('MC', 2): 1443184519125291595757, ('ME', 1, 1): -1994870947787806, ('ME', 1, 2): -1434337955526828}),
('o', 13, 9, 4, 3, 4): (91,{'sum': 7739671602, 't': 66859143856791, 2: -99226545, 1: -1190718540}),
('o', 13, 9, 5, 5, 5): (10985,{'sum': 10402151800014, 2: -685854852749, 3: -114309039999, 1: -2972040431074, 4: -10391721484}),
('o', 13, 9, 6, 5, 6): (76895,{'t': 8092570391616136140, 'sum': 13002680592720, 2: -743007924516, 3: -114308911464, 1: -3467373958048, 4: -9525752632}),
('s', 13, 9, 7, 6, 7): (17569584760,{('ME', 7, 1): 102471494558005859, ('ME', 6, 1): 53872988765456003, ('MC', 1): 2217849447238601319684862, ('MC', 7): 250933706442598214, ('ME', 1, 8): 27797264495, ('MC', 3): 22767671276455272202, ('ME', 0, 8): 59084223381184771, ('MC', 4): 331113814500723289, ('ME', 0, 5): -33599053542038369, ('ME', 5, 2): 7228948863136, ('ME', 1, 3): -11055816171400, ('MC', 2): 17834352619461669081826, ('MC', 5): 274326468473126104, ('ME', 1, 4): -285155105235, ('ME', 0, 1): -555775457264965575, ('ME', 0, 7): 30821457358186880, ('MC', 6): 251323742892466279, ('ME', 0, 2): -154131351071953794, ('ME', 0, 4): -70196517700166627, ('ME', 2, 1): -195052356491374811, ('ME', 3, 1): -124265121475792583, ('ME', 0, 9): 85006278425467553, ('ME', 2, 3): -1591626536500, ('ME', 4, 1): -59321112679860174, ('ME', 1, 2): -399029546325410, ('ME', 3, 2): -43519861961576, ('ME', 1, 1): -272006010554468762, ('ME', 2, 2): -156413116839980, ('ME', 0, 3): -110049424927662374}),
('s', 13, 9, 8, 6, 8): (474378788520,{('ME', 8, 1): 4014240502152516504, ('MC', 1): 720472776961515874334110797, ('ME', 7, 1): 2811769327266407420, ('MC', 4): 105443613400708364649, ('ME', 5, 2): 550632353817546, ('ME', 2, 2): -6630542845636710, ('MC', 3): 7447333995747367291437, ('ME', 1, 3): -15711465439569900, ('ME', 3, 4): 623465322480, ('ME', 6, 1): 1475139030831417908, ('ME', 0, 9): 27637764100943103723, ('ME', 2, 5): 12406743328980, ('MC', 5): 84403747409528548869, ('MC', 2): 5935395930317896879950981, ('ME', 2, 3): -207274292004780, ('ME', 6, 2): 364622120256394, ('ME', 0, 5): -10845495308328721579, ('MC', 7): 78260068934949743709, ('ME', 0, 7): 10021731820217949370, ('MC', 6): 80510934755254465329, ('ME', 1, 4): -4835738277900530, ('ME', 2, 1): -5304917298509420460, ('ME', 0, 1): -72392660232370830825, ('ME', 1, 7): 919489425514660, ('MC', 8): 77152741791680336649, ('ME', 4, 1): -1618114480015709632, ('ME', 0, 2): -48489187684084947954, ('ME', 0, 4): -22527121252354568927, ('ME', 1, 2): -48542383341432981, ('ME', 1, 6): 1358457535429995, ('ME', 0, 8): 19230585244958701691, ('ME', 3, 1): -3383852070917882476, ('ME', 3, 2): -1871923497844400, ('ME', 1, 1): -7450721285977177032, ('ME', 0, 3): -35060734479770067684}),
('s', 13, 9, 9, 6, 7): (1101236473350,{('MC', 6): 287584088168347406580, ('MC', 1): 283921512246041575803731978, ('MC', 2): 169996886586784601174171485, ('MC', 8): 30886475362929585400, ('T', 7): 200345906365086677434791305468, ('MC', 3): 205626273009482616794790, ('ME', 2, 6): 2457957403031130, ('ME', 1, 9): 1216216624815438488, ('MC', 4): 3131188976646162722720, ('ME', 1, 3): -2514136156787091529, ('ME', 1, 7): 1214000468269308269, ('ME', 1, 6): 763381707506275847, ('ME', 1, 8): 1362022941485216406, ('MC', 9): -78209948018139591510, ('ME', 2, 7): 1188017077640250, ('ME', 3, 7): 1065866396595, ('MC', 7): 152452880986661655830, ('ME', 1, 4): -1087924034061161572, ('ME', 2, 5): 2550786446285220, ('ME', 2, 2): -20241870592364850, ('ME', 3, 4): 2378864330700, ('ME', 2, 3): -6947635735613430, ('MC', 5): 455999666386245516250, ('ME', 1, 1): -6446066677069340563, ('ME', 1, 2): -4336369761671305611}),
('o', 13, 10, 4, 3, 4): (117,{'sum': 108355403273, 2: -1190718518, 1: -15479342021, 't': 1032116023636984}),
('o', 13, 10, 5, 5, 5): (10985,{'sum': 113477646785100, 2: -6484436616996, 3: -997605633384, 1: -30260704733168, 4: -83133804212}),
('o', 13, 10, 6, 5, 6): (10985,{'t': 13891633728555274120, 'sum': 18912991987825, 2: -945648097199, 3: -135092482967, 1: -4728244142505, 4: -10391721484}),
('s', 13, 10, 7, 6, 7): (17453186260965,{('MC', 1): 25676617101545450082740736834, ('ME', 5, 2): 724958427134942, ('MC', 3): 25618782297906161663094, ('ME', 0, 3): -2988946687873281314652, ('ME', 4, 1): -616375427613349360242, ('MC', 4): 22758149955431661799824, ('ME', 1, 2): -481826559029229414, ('ME', 1, 4): -15049751068540188, ('MC', 5): 22693510636734879730584, ('ME', 2, 2): -18816287891701300, ('ME', 2, 3): -549611902099260, ('ME', 7, 1): 1068131145894309849066, ('ME', 0, 1): -16523242363846184805894, ('MC', 2): 203741092691586614566247784, ('ME', 6, 1): 561495682138253620758, ('ME', 0, 5): -237330107004037288164, ('ME', 3, 1): -1287649860880287829782, ('ME', 0, 2): -6664352537852284453992, ('ME', 0, 4): -1064632650454177320120, ('ME', 1, 3): -108800076196067256, ('ME', 0, 9): 44401432184330328756, ('ME', 0, 7): 7772190800182796724, ('MC', 7): 22598541586080648056664, ('ME', 0, 10): 62398915134808026456, ('ME', 1, 1): -2796367987289557547724, ('ME', 3, 2): -4302965928513252, ('MC', 6): 22639874964970247293104, ('ME', 2, 1): -2013863439154963635954}),
('s', 13, 10, 8, 6, 8): (3083462125380,{('ME', 0, 10): 229117971286690154460, ('ME', 1, 9): 325418131932894, ('ME', 1, 6): 308506276214136, ('ME', 7, 1): 191524920327736560422, ('MC', 2): 442003113825849529857263040, ('MC', 3): 482876790924173963654160, ('ME', 0, 5): -70802006101373108760, ('ME', 6, 2): 18902571926302064, ('ME', 0, 9): 179041438077048449496, ('MC', 5): 544211125072227709920, ('ME', 5, 2): 29302766459606640, ('ME', 1, 3): -14382937821822570, ('ME', 1, 2): -738723636974399076, ('MC', 1): 54612217847215786694606056210, ('MC', 6): 534664514131611440400, ('ME', 8, 1): 273643443338112685695, ('ME', 6, 1): 100392650862011629693, ('ME', 0, 1): -1074336758593462457225, ('MC', 4): 5446854137728693486620, ('MC', 7): 530305386921166793760, ('ME', 0, 7): 64933844717935987992, ('ME', 4, 1): -109933853560383124129, ('ME', 2, 1): -359726540802686311683, ('ME', 3, 2): -104027597954420140, ('ME', 0, 2): -324500689515900394288, ('ME', 3, 1): -229724141671150656530, ('ME', 0, 8): 124462537361028543072, ('ME', 2, 3): -298844136831240, ('MC', 8): 528680526742577786400, ('ME', 1, 4): -3247121003902776, ('ME', 0, 4): -147944929557629993184, ('ME', 2, 5): 13009119783660, ('ME', 1, 1): -500415643956888883366, ('ME', 2, 2): -323304395004530940, ('ME', 0, 3): -231916448469607235928}),
('s', 13, 10, 9, 6, 6): (1053516226171500,{('ME', 7, 3): 2415724848537000, ('MC', 1): 2722935087898816384088268262580, ('ME', 8, 1): 13399405729947661949943, ('ME', 6, 1): 7528326182886946048601, ('ME', 9, 2): 1832570282033897890, ('ME', 2, 8): 3512611181679600, ('ME', 1, 8): 27098294642991141570, ('ME', 0, 8): 78876250158712673576910, ('ME', 4, 3): 3144976159825500, ('MC', 3): 1975329409045452932327965200, ('ME', 6, 2): 17447899457937953818, ('ME', 1, 7): 55728381149150599890, ('MC', 4): 22536894377887728864684750, ('ME', 7, 2): 8050891292598100056, ('ME', 3, 1): -24742509781669305960862, ('MC', 2): 1877745345011896341331346359740, ('ME', 2, 5): 5887191992682000, ('MC', 5): 950048255126839527067500, ('ME', 7, 1): 11965521523620378013762, ('ME', 5, 2): 18462783445078208346, ('MC', 6): 831019766525288799117750, ('ME', 1, 6): 57308616819121908240, ('ME', 0, 10): 75824920745524620469800, ('ME', 1, 3): -436826116572285670230, ('ME', 2, 2): -148235462312382379374, ('ME', 0, 9): 87473187239565122475480, ('ME', 2, 1): -42198369106642250979543, ('ME', 3, 2): -50540644794179583560, ('ME', 0, 1): -659119619894619377506705, ('MC', 7): 795974625678222819738000, ('T', 6): 2303029426022163732840884163518292, ('MC', 8): 762340780373901237668250, ('ME', 4, 1): -10719353291021658578801, ('ME', 2, 3): -242072280054504900, ('ME', 3, 4): 3667670170164000, ('ME', 0, 2): -413288009566128122584664, ('ME', 1, 4): -151496991554443885350, ('ME', 9, 1): 11906550338231997895304, ('MC', 9): 729698537437503701476500, ('ME', 0, 7): 49804394007626659911510, ('ME', 1, 2): -1205674540113454784142, ('ME', 0, 4): -162983115342320190887970, ('ME', 1, 1): -64808374321754458538264, ('ME', 0, 5): -70823578487600470131600, ('ME', 0, 3): -276828607353059859587490}),
('s', 13, 10, 10, 6, 8): (93531684469860,{('MC', 4): 25879856570283315157423200, ('ME', 2, 7): 79733334102712290, ('ME', 1, 8): 1794735117829484757058, ('ME', 1, 10): 1743645831567933121620, ('ME', 1, 9): 1877635815354672959190, ('ME', 2, 6): 217461464053982148, ('ME', 3, 8): 884085832159530, ('MC', 2): 1892073461113040965151673824020, ('ME', 1, 7): 1470978433960867212755, ('MC', 7): 286709881791185806107060, ('ME', 2, 5): 278764972926940500, ('T', 8): 2445437239653228879649940799284406, ('MC', 10): -97118435416313170357020, ('MC', 6): 422815935023253762161220, ('ME', 1, 6): 881403944059609092452, ('MC', 5): 638776156937575974235110, ('ME', 1, 3): -2748135783586977934667, ('MC', 1): 2265526212143341426669271568450, ('ME', 3, 7): 752763640490862, ('MC', 3): 15452853242937635168499938560, ('ME', 3, 4): 1090754345070390, ('ME', 1, 4): -1200371661402364545710, ('ME', 2, 2): -3411838755620745450, ('ME', 2, 3): -1046333617570579338, ('MC', 8): 156081183626091718511280, ('ME', 1, 1): -7005900317712016863318, ('MC', 9): 28273201051099078023570, ('ME', 1, 2): -4680775169837338961092}),
('s', 13, 8, 6, 4, 4): (1890564549120,{('ME', 5, 3): 1706617424226, ('MC', 1): 18493995980465757048720, ('T', 4): 16573633500557268688924800, ('ME', 0, 8): 103613639459425128, ('ME', 4, 1): 109404541598233596, ('ME', 5, 2): 18858800859470, ('ME', 5, 1): 151693469120085035, ('ME', 1, 1): -453166341128402187, ('MC', 3): 140110994791180882320, ('ME', 0, 2): -222057885978116562, ('MC', 6): 585733454672153496, ('MC', 4): 852097227039625704, ('MC', 2): 14101246962246778650024, ('MC', 5): 593114732275241456, ('ME', 0, 5): 64766657877656064, ('ME', 2, 1): -184652472061598970, ('ME', 0, 6): 102172327379089770, ('ME', 1, 2): -80154228760320, ('ME', 0, 7): 114447552914852718, ('ME', 6, 1): 134596565490001758, ('ME', 0, 3): -94575033298061646, ('ME', 0, 1): -1199009079321318540}),
('s', 13, 9, 6, 4, 3): (42868079842189065685,{('MC', 2): 3630227946088987967081203785897, ('T', 3): 4512209338356196657026161915522208, ('ME', 6, 1): 30487372264401933613701408, ('ME', 4, 1): 24842351027406139076454561, ('ME', 4, 3): 161161138967557768182, ('MC', 1): 4484897621936091375846858556200, ('ME', 0, 8): 1364392938906040924353792, ('MC', 3): 32500356061477017925505103624, ('ME', 1, 1): -101612080704933792507799197, ('ME', 0, 2): -138213839522354086907677008, ('ME', 5, 1): 34480232726446917903445293, ('ME', 0, 9): 1124919941735826778474944, ('MC', 6): 1416305169074584375606430940, ('ME', 5, 3): 225245236769999992260, ('MC', 5): 1416854797134289183634944080, ('MC', 4): 1418742876610674519724070208, ('ME', 2, 1): -41621661854736234317665146, ('ME', 1, 2): -3191916831689144885040, ('ME', 4, 2): 13881408791630203824, ('ME', 0, 3): -22365445644154379487437046, ('ME', 0, 7): 1275354475985495873049984, ('ME', 0, 1): -686861706327576145748884953}),
('s', 13, 10, 8, 4, 6): (261506056983153824801282035440,{('ME', 6, 4): 202766638635152032809420032838, ('ME', 1, 9): 1655568137856011461827479736443442, ('ME', 0, 2): -6017686533431021066943722749478250740, ('MC', 1): 55543740222437106341098453073824649906030640, ('MC', 2): 34383411437276683155273159309403056448745100, ('ME', 5, 2): 247326556479241196054176538118660, ('ME', 0, 10): 4996773691806638348167174275747670860, ('ME', 0, 9): 5146566209995951988426979574021360080, ('ME', 1, 7): 1321430727229261592610005863782544, ('ME', 0, 8): 4985138734279769037068357421399019440, ('ME', 7, 2): 596101792782303083242310386591120, ('ME', 1, 6): 535904809255362182867994379741124, ('MC', 7): 15394263222093934861239481414958667300, ('ME', 6, 3): 64569888027287465964712630196995, ('ME', 0, 6): 3484904674356645188392597852437306340, ('ME', 6, 2): 533086134070307314738909480811856, ('MC', 4): 89376994331907477344283416777413766520, ('ME', 6, 1): 6189982244088196613726005345315124816, ('MC', 5): 15885242505954151812322112107523695680, ('ME', 0, 3): -2651579668566460391831400303599176860, ('MC', 3): 395268648977945761106488141179996790685840, ('ME', 5, 3): 29795426381178321893992054362270, ('ME', 1, 8): 1876433234962771692756442674191840, ('MC', 6): 17159097197282918174027236353724518600, ('ME', 5, 1): 5038119990171737845054405113455078010, ('ME', 0, 7): 4451832893126502178194656282465588000, ('T', 6): 47690283598256869613707409195389273347890276400, ('ME', 0, 5): 2022206123980754346357704193912609360, ('ME', 8, 1): 6287932643515625761275441140375722520, ('ME', 2, 8): 1743932118539312313714404882580, ('ME', 2, 1): -4100537549784282255024305687965673180, ('ME', 4, 1): 3010153760471337046959722266427342280, ('ME', 3, 8): 340641252533343662583955292020, ('ME', 7, 1): 6571584475097198735111595089951425760, ('ME', 1, 2): -2686151456525451716264503609428860, ('ME', 1, 1): -9413687104175342733760534995887917220, ('ME', 7, 3): 71495224876969133160448319995775, ('MC', 8): 15047585779466049721151312817178098480, ('ME', 0, 1): -26214949900932410159785995021774306440}),
('s', 13, 11, 11, 6, 8): (32424317282884800,{('MC', 1): 110490092913893286848033882157216094, ('ME', 1, 10): 9907735871414073114963475, ('ME', 1, 9): 9696663865513026383225706, ('MC', 11): -432868280676814089942580670, ('ME', 3, 7): 2244990198872781360, ('T', 8): 122159599158659101643737300792270832186, ('MC', 7): 1642506826712363016233741274, ('MC', 2): 89125509427121905678966469023974613, ('ME', 4, 8): 35856783610039392, ('MC', 10): 76393488602105666388449700, ('ME', 1, 8): 8693469833465250170971194, ('ME', 2, 5): 493524217706569101624, ('MC', 5): 4434618636793250059784635510, ('MC', 4): 1103936711467646018026673717184, ('ME', 1, 7): 6806633538899881444294339, ('ME', 3, 8): 4272376026334055640, ('ME', 2, 9): 257874070163080565480, ('ME', 3, 9): 3453783413141565504, ('ME', 2, 6): 269910145652559698000, ('MC', 8): 1113335314846973979755676472, ('MC', 6): 2231443046516339027533448220, ('ME', 1, 6): 3941467845687621936069141, ('ME', 1, 3): -11521197270922532218963311, ('ME', 2, 10): 457830809959901773824, ('MC', 3): 830024998848887748343451984278242, ('ME', 3, 4): 2235593013464186376, ('ME', 1, 4): -5119172399450378707220684, ('MC', 9): 591475930168149320911812414, ('ME', 2, 2): -7842008612887550106720, ('ME', 4, 9): 56833914560142720, ('ME', 2, 3): -2300779830224963676160, ('ME', 1, 1): -28613147304532203358992794, ('ME', 1, 11): 9415124613067676455847301, ('ME', 1, 2): -19333399269672405465182481}),
('o', 16, 4, 4, 5, 4): (2560,{3: -456855, 4: -85043, 'sum': 7951410, 2: -1463245, 1: -3661105}),
('o', 16, 5, 4, 5, 4): (512,{3: -533358, 4: -89033, 'sum': 11397198, 2: -1870533, 1: -5016088}),
('o', 16, 5, 5, 5, 5): (2560,{'t': 6361403883520, 'sum': 21915990, 4: -85043, 3: -626941, 2: -2632084, 1: -8298332}),
('o', 16, 6, 4, 3, 4): (40,{'sum': 8013885, 't': 101558843904, 2: -177961, 1: -1602209}),
('o', 16, 6, 5, 5, 5): (512,{'sum': 1416131730, 4: -4290585, 3: -34323840, 2: -154460220, 1: -514899600}),
('o', 16, 6, 6, 5, 6): (512,{'t': 290522165936128, 'sum': 284430225, 4: -571679, 3: -5151439, 2: -25788387, 1: -94677315}),
('o', 16, 7, 4, 3, 4): (8,{'sum': 19577755, 't': 304995375104, 2: -355957, 1: -3559570}),
('o', 16, 7, 5, 5, 5): (4608,{'sum': 159298667865, 4: -321789143, 3: -2896159239, 2: -14481076923, 1: -53098361115}),
('o', 16, 7, 6, 5, 6): (512,{'t': 4369625901957120, 'sum': 3068059875, 4: -4290585, 3: -42905010, 2: -235979655, 1: -943953900}),
('s', 16, 7, 7, 6, 7): (3932160,{('ME', 1, 6): 398471889837, ('MC', 2): 245014390112077065, ('MC', 5): 64014920043225, ('ME', 2, 2): -1423093280, ('ME', 2, 5): 60466840, ('MC', 3): 436423146088185, ('MC', 7): -17614755729735, ('MC', 6): 22335663934665, ('ME', 1, 7): 763966359114, ('ME', 1, 4): -432581373357, ('MC', 4): 111117021325545, ('ME', 2, 3): -406460880, ('ME', 1, 3): -900657166794, ('ME', 1, 1): -1950222464148, ('ME', 1, 2): -1409235182271, ('MC', 1): 44388586407744045849}),
('o', 16, 8, 4, 3, 4): (8,{'sum': 251713670, 't': 4578054916096, 2: -3813823, 1: -41952165}),
('o', 16, 8, 5, 5, 5): (512,{'sum': 230081240555, 4: -321791537, 3: -3217914530, 2: -17698532015, 1: -70794163340}),
('o', 16, 8, 6, 5, 6): (4608,{'sum': 322132203535, 't': 590911791374008320, 4: -321789143, 3: -3539737525, 2: -21238762830, 1: -92036149250}),
('s', 16, 8, 7, 6, 7): (9437184,{('ME', 6, 1): 11959274209855, ('MC', 1): 1524935161119060053336, ('ME', 0, 8): 136649853632712, ('ME', 7, 1): 22958748885758, ('MC', 2): 8117973708331261272, ('ME', 0, 1): -502173539277935, ('MC', 4): 565229666778456, ('MC', 5): 543505949658456, ('ME', 2, 2): -26219477760, ('ME', 1, 3): -48986972160, ('ME', 3, 2): -6936168960, ('ME', 1, 4): -13766417280, ('ME', 1, 2): -174372609600, ('MC', 3): 6977767839788376, ('ME', 0, 2): -331732066145424, ('MC', 6): 530238775156056, ('ME', 0, 5): -75535857162276, ('ME', 0, 7): 70712486664036, ('ME', 3, 1): -26895245713406, ('ME', 1, 6): 2298959040, ('ME', 0, 3): -241281657265068, ('ME', 0, 4): -155943254582472, ('MC', 7): 525011963456856, ('ME', 4, 1): -12943418677567, ('ME', 2, 3): -505693440, ('ME', 1, 1): -58183520808700, ('ME', 5, 2): 1160584320, ('ME', 2, 1): -41891040242877}),
('s', 16, 8, 8, 6, 8): (113246208,{('ME', 1, 6): 144951060000677, ('ME', 2, 5): 14502414864, ('MC', 5): 37479962906298856, ('MC', 4): 63764521110145400, ('MC', 1): 271322400399903760320552, ('ME', 1, 7): 277956754224730, ('MC', 2): 1599128076832955451544, ('MC', 7): 7208250806684360, ('ME', 2, 8): 52785324480, ('ME', 1, 3): -327006273190618, ('MC', 3): 1243607743041718536, ('MC', 8): -7290428799218888, ('ME', 1, 4): -157201847764325, ('ME', 2, 3): -93496227552, ('ME', 2, 2): -323583562176, ('ME', 1, 1): -706116434492084, ('ME', 1, 8): 399284676910959, ('MC', 6): 22084592055405144, ('ME', 1, 2): -510576921443967}),
('o', 16, 9, 4, 3, 4): (8,{'sum': 3346631850, 't': 68703775111680, 2: -42905535, 1: -514866420}),
('o', 16, 9, 5, 5, 5): (5632,{'sum': 33821920758021, 4: -33788106653, 3: -371669242791, 2: -2230015869466, 1: -9663403946966}),
('o', 16, 9, 6, 5, 6): (512,{'sum': 439245779085, 't': 986012855209820160, 4: -321791537, 3: -3861497604, 2: -25099735686, 1: -117132137108}),
('s', 16, 9, 7, 6, 7): (94371840,{('ME', 7, 1): 2949489228788114, ('ME', 6, 1): 1535537729494061, ('ME', 5, 2): 52019826544, ('ME', 0, 2): -3514218129448292, ('MC', 1): 220401450188975401826880, ('MC', 3): 379549008392444544, ('ME', 2, 2): -1174653663680, ('MC', 4): 8598476000348832, ('ME', 3, 2): -313166795424, ('MC', 5): 7142366044961472, ('MC', 2): 1151254141420494285408, ('ME', 1, 4): -504045083010, ('ME', 1, 3): -2531229467760, ('ME', 0, 1): -14207476925770445, ('ME', 1, 8): 100599449370, ('ME', 0, 8): 1357110227657590, ('ME', 0, 7): 700558765897004, ('MC', 6): 6235174721694432, ('ME', 0, 4): -1580438754714862, ('ME', 2, 1): -5349182995590711, ('ME', 0, 9): 1977955143185868, ('ME', 3, 1): -3440840408919730, ('MC', 7): 5725653037554432, ('ME', 4, 1): -1658373483367285, ('ME', 1, 2): -10194323487180, ('ME', 0, 5): -755684660356052, ('ME', 1, 1): -7402382092666564, ('ME', 2, 3): -18462286080, ('ME', 0, 3): -2491425236674500}),
('s', 16, 9, 8, 6, 8): (150994944,{('ME', 2, 2): -3808233166080, ('MC', 1): 5247651111846741639375600, ('ME', 8, 2): 639359148288, ('ME', 8, 1): 6852305627084325, ('ME', 1, 6): 1217016529680, ('ME', 1, 2): -36825108299280, ('MC', 4): 261714008998934256, ('ME', 6, 1): 2481186003911303, ('MC', 2): 29877280849479866740464, ('ME', 7, 1): 4764045174721342, ('MC', 3): 18381061118876693232, ('ME', 3, 4): 266515200, ('MC', 5): 129781183697926896, ('ME', 2, 3): -9157155840, ('ME', 0, 5): -18109906604251616, ('ME', 0, 8): 32870600747550160, ('ME', 0, 2): -79291031884858976, ('ME', 2, 1): -8677631824145013, ('ME', 0, 9): 47650769916114624, ('ME', 0, 1): -117528047929688915, ('ME', 0, 7): 16990110737088272, ('MC', 7): 126538664111817456, ('ME', 1, 7): 793100744800, ('ME', 4, 1): -2683679071582295, ('ME', 1, 4): -4244317276640, ('ME', 1, 3): -13054368462240, ('MC', 6): 127924635779759856, ('MC', 8): 125211070333257456, ('ME', 3, 2): -1101247308672, ('ME', 3, 1): -5574483680940670, ('ME', 0, 4): -37350687587631376, ('ME', 1, 1): -12049705910010172, ('ME', 5, 2): 173544702912, ('ME', 0, 3): -57734444123961360}),
('s', 16, 9, 9, 6, 7): (5662310400,{('ME', 1, 6): 17426086301051827, ('ME', 1, 9): 28458759851068288, ('MC', 6): 8539319284016399115, ('ME', 2, 5): 2068744009920, ('MC', 2): 15426162258044659491299915, ('ME', 1, 8): 31107744128238771, ('T', 7): 36743312731582232135200669696, ('MC', 5): 12478244816761965275, ('MC', 9): -1942140425916765285, ('MC', 4): 97496910966541587115, ('ME', 3, 7): 7442111040, ('ME', 1, 3): -58895649928477964, ('MC', 7): 4986751884821855035, ('ME', 2, 6): 996105356400, ('MC', 8): 1498134712669533035, ('MC', 1): 18705883760644778975259163, ('ME', 1, 7): 27610000913089924, ('ME', 3, 4): 16996408800, ('ME', 1, 4): -25242330980154197, ('ME', 2, 2): -40181560515600, ('ME', 2, 3): -11304990953760, ('MC', 3): 82590793785204905974395, ('ME', 1, 1): -153916742085000608, ('ME', 1, 2): -101672595904677861}),
('o', 16, 10, 4, 3, 4): (72,{'sum': 409962399835, 't': 9278304785200640, 2: -4505081161, 1: -58566056101}),
('o', 16, 10, 5, 5, 5): (5632,{'sum': 461207689410255, 4: -337881088475, 3: -4054573052460, 2: -26354724854850, 1: -122988716398940}),
('o', 16, 10, 6, 5, 6): (5632,{'t': 162831308082847416320, 'sum': 61494393764780, 4: -33788106653, 3: -439245456097, 2: -3074718675007, 1: -15373595840883}),
('s', 16, 10, 7, 6, 7): (50855936,{('ME', 5, 2): 179527600, ('ME', 6, 1): 10848144015883825, ('MC', 1): 1732068463076207070304824, ('MC', 2): 8795647858089742228024, ('ME', 0, 4): -21088374429915588, ('ME', 1, 4): -437233413120, ('MC', 7): 732195426897975864, ('ME', 4, 1): -11686894926572705, ('ME', 0, 2): -174717655698186804, ('ME', 2, 3): -2725125760, ('MC', 6): 733665719287863864, ('ME', 0, 10): 756824599670244, ('MC', 3): 740137905020820024, ('ME', 7, 1): 20857541821008130, ('ME', 0, 1): -444831475817136044, ('ME', 0, 9): 484288257962061, ('MC', 5): 735226533209594424, ('ME', 2, 1): -37577056026074355, ('ME', 3, 2): -929849760, ('ME', 3, 1): -24212544732399170, ('MC', 4): 736874723477805624, ('ME', 1, 3): -3077579124480, ('ME', 0, 5): -3872369691607965, ('ME', 1, 2): -12387449865840, ('ME', 1, 1): -51817490352095300, ('ME', 2, 2): -25249456960, ('ME', 0, 3): -68932111997258034}),
('s', 16, 10, 8, 6, 8): (72477573120,{('ME', 8, 1): 43152397579305787824, ('ME', 1, 9): 50916200219136, ('MC', 1): 36763513596068699674360873074, ('ME', 1, 8): 25541689469184, ('ME', 7, 1): 29974985184767124000, ('ME', 0, 8): 15730103760041463846, ('MC', 2): 204289056177784195724513394, ('ME', 5, 2): 828298405200896, ('MC', 3): 109434029051508227973234, ('ME', 0, 5): -8716564917221386899, ('MC', 8): 62342014016702115954, ('MC', 4): 783397268882057441394, ('MC', 6): 62930786920749650034, ('ME', 0, 9): 22819953325417095609, ('ME', 1, 3): -468153862073856, ('ME', 6, 1): 15597577853825672592, ('ME', 8, 2): 3070057694498816, ('ME', 0, 2): -38820437713895005260, ('ME', 0, 1): -147334520372031622575, ('MC', 5): 64024204180514488434, ('ME', 0, 10): 29443198384491330636, ('ME', 0, 7): 8136102678315493779, ('ME', 0, 4): -18052377040071697446, ('ME', 2, 1): -54348900269702209200, ('MC', 7): 62418436588411576434, ('ME', 3, 1): -34947321837785019936, ('ME', 2, 3): -14179035709440, ('ME', 1, 4): -78432878893824, ('ME', 4, 1): -16840112991266241168, ('ME', 1, 2): -42794038158842880, ('ME', 3, 2): -5213731095681024, ('ME', 1, 1): -75078282753746369088, ('ME', 2, 2): -17899740987412480, ('ME', 0, 3): -28047062261527366329}),
('s', 16, 10, 9, 6, 6): (24808469299200,{('T', 6): 2420100422260636448735498782900224, ('ME', 7, 3): 107174598720000, ('ME', 9, 1): 1649448682101664306088, ('MC', 1): 1278834754721295128822626497155, ('ME', 7, 2): 602227722411977181, ('MC', 2): 1026535408674303434811442300275, ('ME', 9, 2): 251782473837667765, ('ME', 1, 10): 1099953547499647575, ('ME', 1, 4): -11126671647955943625, ('ME', 6, 1): 991436231967085075463, ('ME', 1, 7): 3696601146647833620, ('MC', 3): 560565837247858344238012515, ('ME', 0, 1): -85396880065126928131750, ('ME', 0, 10): 10617120398294280430560, ('ME', 1, 8): 1577882049938766495, ('MC', 5): 116042691268318234869315, ('ME', 2, 2): -11490107355220463124, ('ME', 3, 4): 95721810912000, ('ME', 0, 8): 10621460778618756756900, ('MC', 6): 105112915673770800632115, ('ME', 1, 6): 4019410700864278335, ('ME', 5, 2): 1438090509972420621, ('ME', 0, 5): -9349212888665309893065, ('ME', 3, 2): -3941353840525829435, ('ME', 0, 9): 11937678592938692453055, ('ME', 7, 1): 1592184215754928884592, ('ME', 6, 2): 1345727594522255068, ('ME', 2, 8): 150170967609600, ('ME', 2, 5): 307540420320000, ('MC', 4): 4073830369858685254642515, ('ME', 0, 3): -36248949470897713845225, ('MC', 8): 98851603023322984445715, ('MC', 7): 101931653044013679354915, ('ME', 2, 3): -9873636728054400, ('ME', 4, 3): 200049498096000, ('ME', 3, 1): -3187416267291829859368, ('ME', 4, 1): -1390042029737723102357, ('ME', 0, 2): -53897242745008618285664, ('MC', 9): 95827498578478267648515, ('ME', 0, 7): 6649250282564773069935, ('ME', 8, 1): 1809387375186292152747, ('ME', 1, 3): -32378768207042392380, ('ME', 0, 4): -21423233261539223121420, ('ME', 1, 1): -8161818422626586805032, ('ME', 1, 2): -90708623045172417012, ('ME', 2, 1): -5401785203321803437993}),
('s', 16, 10, 10, 6, 8): (7102802165760,{('ME', 1, 7): 628871276981360170514, ('ME', 1, 6): 373339068003886887961, ('MC', 1): 4914142918781337503794041976430, ('ME', 1, 9): 821591791747655675044, ('ME', 1, 10): 775827678255839988605, ('MC', 2): 4129403031359833763076060042910, ('MC', 8): 87151909478153148798910, ('ME', 2, 9): 8882647694835040, ('MC', 3): 23067805932997276058446902990, ('ME', 1, 8): 775417167876729719499, ('ME', 4, 8): 669558951936, ('MC', 5): 405684383942804516730670, ('MC', 7): 151444372151261866768270, ('MC', 6): 216767903839866771658590, ('T', 8): 10375603129541664258604181428895744, ('MC', 10): -39491029859709835519970, ('ME', 2, 6): 15220944098864896, ('ME', 3, 4): 12330882256896, ('ME', 1, 3): -1136557377331138291346, ('ME', 1, 4): -500196175256001181081, ('ME', 2, 2): -502754856834531840, ('ME', 2, 5): 29199228781017120, ('ME', 2, 3): -143219019036941120, ('MC', 4): 16387283040226224254752510, ('ME', 1, 1): -2856458732106201044644, ('MC', 9): 23518123534617804208110, ('ME', 1, 2): -1919891867793933695595}),
('s', 16, 8, 6, 4, 4): (218679541760,{('ME', 6, 1): 55462669123892555, ('MC', 1): 16277338171183352629290, ('ME', 5, 2): 3893953371448, ('T', 4): 28069796918944695456890880, ('ME', 5, 3): 374170306692, ('MC', 3): 78671168937299417130, ('ME', 4, 1): 43126676771040681, ('ME', 0, 1): -425775526614404820, ('MC', 4): 251701451222384682, ('ME', 0, 6): 32924481788525467, ('ME', 0, 8): 34698694634887738, ('ME', 0, 7): 37422568981495642, ('ME', 0, 5): 20638342534614693, ('MC', 5): 179855176527800362, ('ME', 0, 3): -29625418476068940, ('ME', 1, 2): -4904955309240, ('ME', 5, 1): 60829117200735478, ('MC', 6): 182229721109155882, ('ME', 0, 2): -69071767204836375, ('MC', 2): 12396875512859683074090, ('ME', 1, 7): 1007074134780, ('ME', 1, 1): -172293161936562030, ('ME', 2, 1): -70986564078294585}),
('s', 16, 9, 6, 4, 3): (566813497847830183936,{('ME', 1, 8): 1154407970032653661800, ('MC', 1): 563549590607217145254221808827700, ('ME', 0, 9): 43574615718073565337769950, ('ME', 6, 1): 1792220925833692761526566780, ('ME', 5, 1): 1970081291828079330374553648, ('ME', 0, 8): 50922306163024525974124500, ('ME', 0, 7): 44003692940859844474164975, ('ME', 4, 1): 1396606662286737116011790940, ('ME', 1, 1): -5558775354019937951567698320, ('MC', 3): 2726994615512568351405895359540, ('ME', 0, 2): -7983952272687160221579327780, ('ME', 5, 3): 8164253027242164787056, ('T', 3): 1091685632153867080626908302241955840, ('ME', 5, 2): 4295741904149431809312, ('MC', 6): 87676701539918748866417969844, ('ME', 2, 1): -2290757869715284888864450020, ('ME', 1, 2): -1487215636641732459683880, ('MC', 5): 88630601204903710578479643444, ('MC', 4): 88338108260991616763435723700, ('MC', 2): 453870261111445242158924366515380, ('ME', 0, 3): -1226564132104875898378574055, ('ME', 0, 1): -40235742901001918415105052290}),
('s', 16, 10, 8, 4, 6): (369640207906095190612377600,{('MC', 4): 6752771544280059264442040584494155820, ('ME', 0, 10): 31021125379615256214678829442573250, ('ME', 0, 8): 29032004465291570678035754523368492, ('ME', 7, 3): 1347269934199072986638160347520, ('ME', 0, 9): 30601587507627602800255468459916631, ('MC', 1): 3321598376568189693440310048094774491375660, ('ME', 3, 8): 1062991192409692171481882880, ('ME', 8, 1): 48151324521355917048670772629147920, ('ME', 1, 7): 20538935120641164214989538033984, ('ME', 6, 4): 1211693881080062318013089280, ('ME', 2, 7): 2540879694811670450260216320, ('ME', 1, 6): 8742325228080186841019544409600, ('ME', 5, 2): 3312878522113543135789309529088, ('ME', 7, 1): 48834078661909394541410318963615040, ('ME', 5, 1): 36649033199844328042516889144156832, ('T', 6): 2416023896067209982876552034776757388055674880, ('ME', 6, 3): 1290085588246143927943033459200, ('MC', 5): 128509809697576666783871842710317100, ('ME', 0, 3): -15886239875802666287041161296349675, ('ME', 4, 1): 21862607705029240139688366647889360, ('MC', 7): 101230066363140993649739784675567660, ('ME', 0, 7): 25750821007024386587582109939874625, ('MC', 2): 763870878799326507240108376577125807015980, ('MC', 6): 152630457341823731832414192834267180, ('ME', 1, 8): 27535640271577997193132975587584, ('ME', 6, 2): 5657438407417165869747429353472, ('ME', 0, 5): 11799932273037032049310048628659755, ('ME', 7, 2): 5055008365322090747150018872320, ('ME', 5, 3): 635501079344597466137508342720, ('ME', 2, 1): -29939435749294715998433143315458000, ('MC', 3): 10030613572388300641659428598240947808300, ('ME', 0, 2): -36799441180206958487134060728038550, ('ME', 1, 9): 23099928458829764194013137126272, ('ME', 6, 1): 45318773414078339701053766167186288, ('MC', 8): 94358206958199739596226528301418540, ('ME', 1, 2): -44770615893811241095330583424000, ('ME', 0, 6): 20192330591466157818607821468415382, ('ME', 1, 1): -69209228122916608265413240220297760, ('ME', 0, 1): -182266926282223765169426810169774705}),
('s', 16, 11, 11, 6, 8): (4989792782837983635885260800,{('ME', 2, 5): 55616291315599563903368028191360, ('MC', 10): 202029034674985562331748497800506281275, ('ME', 1, 8): 9415859108444584819776824443257549177, ('ME', 5, 9): 9054177495614902331618323680, ('MC', 8): 1522193528713279202571486719030363139355, ('MC', 2): 602133372766411051834201596697166489652255329467, ('MC', 1): 936686302310429211523365626029571771673998081195, ('ME', 1, 10): 10936201803987060619835962147325133335, ('ME', 3, 7): 2613323709987338778033518471424, ('ME', 1, 11): 10529914624998252765234252999049197930, ('MC', 6): 2966735965260545816950477603501442059515, ('MC', 9): 854343474978865647469217629921055128875, ('MC', 3): 4129081569901022294607013586485286854340746443, ('ME', 2, 9): 280234793641925041524714366141312, ('MC', 4): 538246717262088928686714606285003472956635, ('ME', 2, 10): 329196701083720497551108184023040, ('MC', 5): 33590692305240407336796804052972263767275, ('ME', 2, 8): 114439610621971954702310135300096, ('ME', 3, 8): 12042796012872897894955206094144, ('MC', 7): 2255054691899907509652079030658656591115, ('ME', 3, 9): 24087219977118095886517323842304, ('ME', 3, 4): 1995780018130904963786538241728, ('ME', 4, 8): 260492524402418176742409754848, ('ME', 1, 6): 4206948400276967659791499848338351675, ('ME', 4, 9): 331250133747291723397129983552, ('ME', 3, 10): 27075323953721247783103292261760, ('ME', 1, 3): -12068048371232139210700220055385303438, ('ME', 1, 4): -5394297533088553230672032309689987555, ('ME', 1, 9): 10593634788879186139377323961529259420, ('ME', 2, 2): -2761431480654615299401882818106880, ('MC', 11): -447400815289622200991429466181023752885, ('ME', 2, 3): -637385669310321113257154165797248, ('ME', 1, 1): -29646068002034729362092373411291724380, ('T', 8): 1643084389112939502962937912945650664803638118973440, ('ME', 1, 7): 7316111115869907180193745981658904238, ('ME', 1, 2): -20125627824096190004709703344000119457}),
('m', 7, 10, 8, 4, 6, 4): (141907988502,{(2, 3): 2437428294105, (0, 2): -97206753497239410, (2, 1): -56915495991270, (5, 0): 1185373898920, 'total': 1597087388457687144312, (0, 3): -24267366815524545, (0, 1): -243782189183380110, (10, 0): 325895029130, 'cap': 384615332864566694572080, (9, 0): 414900931020, (3, 0): -43748835330405210, (2, 0): -44060668307325960}),
('m', 7, 10, 10, 6, 8, 4): (79789810490848505514096,{(4, 3): 3012876069177023778419340, (0, 3): -54606736035734968754544100590, (4, 1): -69008362122243660493068300, (2, 1): -15086186790367637863974508950, (0, 1): -243098731664758513787901665490, (2, 6): 25358444052526795155918180, (3, 2): -2675069818414803283433385660, (5, 0): -1112799837265675472609275580, (4, 0): -2606160562913240894679929440, (0, 4): -21382344810761682988039324320, (9, 3): 9141580122345198842400, (2, 2): -3999615564539068219000597080, 'total': 1222233758309779298905577542236576, (0, 2): -119749206855117714887981734560, (3, 0): -48073513720252936963100825940, (11, 3): 31000058088750821442285, (0, 7): 134447409427782342621336570, (10, 3): 31581294968213898250140, 'cap': 7708550621483954329421961483032164380, (3, 1): -12584392617296050532969541540, (3, 4): 175841319213552462434969580, (0, 5): -5656113692035148861869535370, (2, 0): -55908151406106376391519037960, (2, 3): -591778654462385526498817710}),
('m', 7, 11, 11, 6, 8, 5): (6357232178704257619562192847,{(2, 6): 35835477024101015346462297936992, (0, 3): -42208268408066649789622181608333824, (2, 1): -9013862220087794066010992699234928, (0, 1): -149939907746380713690805972162524240, (4, 0): -857648193461058227011216053679296, 'total': 4789756955050854382065046598838868086672, (3, 1): -6833035493637992751459749286489480, 'cap': 24549402182961482404839031263658920887176800, (12, 3): 5344089727373191760710332672, (0, 4): -19287069406022023297453003836183312, (5, 0): -398441425217990985771001696533192, (2, 3): -543669534305885125890029849803984, (3, 0): -22818708961633171833825554582943672, (12, 2): 9808711807699754176628421664, (3, 4): 170122627446202793186583506180520, (4, 1): -8529972914094028672054887461760, (13, 2): 1643895924522267991354576496, (0, 2): -82146166143797768763444227259022880, (3, 2): -1702468900233766707730634813213888, (2, 0): -28076795042048747357192431845065872, (0, 5): -6390016542373797473997103883184224, (2, 2): -2890079008565885617892819599180304}),
('m', 7, 4, 5, 6, 0, 0): (2401,{(0, 5): 4440, (0, 4): 14010, 'total': 610386, (0, 2): -6300, (0, 1): -147840, (0, 3): 20400}),
('m', 7, 5, 6, 6, 6, 0): (235298,{(0, 5): -3587205, 'total': 604121148, (0, 3): -50262030, (0, 7): 268155, (0, 2): -125909700, (0, 4): -16527630, (0, 1): -283620750}),
('m', 7, 6, 7, 6, 7, 0): (235298,{(0, 7): 160893, 'total': 1668094416, (0, 5): -4069884, (0, 3): -89520270, 'cap': 74888050926570, (0, 2): -267518664, (0, 4): -23916564, (0, 1): -697602780}),
('m', 7, 7, 8, 6, 0, 0): (17294403,{(0, 8): 48696284, (0, 7): 180188750, (0, 5): -2689564710, 'total': 968668336398, (0, 2): -161859559830, (0, 9): 2174316, (0, 1): -415751431830, (0, 4): -14978300358, (0, 3): -54842198922}),
('m', 7, 7, 8, 6, 3, 1): (3424291794,{(2, 6): 17272740262, (3, 5): 5568435096, (2, 5): 21080749984, (2, 3): -87885017178, (0, 2): -17280057196332, (0, 4): -1737538728156, (0, 5): -327860934660, (3, 0): -41404104913248, (0, 3): -5945456870766, (3, 6): 7375245351, (2, 2): -1247456746032, (0, 1): -47782286687520, (2, 7): 2913996469, (0, 7): 13330899579, 'total': 909934714898748, (2, 1): -9218743642416, 'cap': 49709247384649903890, (2, 0): -44594137587252, (3, 1): -8058727877508, (3, 2): -874257010830}),
('m', 7, 7, 8, 6, 6, 3): (3209347071,{(0, 2): -21729663735412, (0, 3): -10581103684200, (0, 1): -46530628659515, (0, 4): -5220543071540, (2, 3): -435729452265, (3, 1): -4639685657660, (4, 0): -991595184720, (5, 0): -231640105200, (3, 2): -1062974665386, (3, 0): -13797375543135, (3, 4): 113519214931, (4, 1): -152748079120, (2, 1): -6845794147170, (5, 2): 13420688680, (9, 2): 179564616, (2, 2): -2097139605940, 'cap': 32238510381056380149, 'total': 34821677441404392, (2, 0): -18758623313820, (0, 5): -2161235645773}),
('m', 7, 8, 9, 6, 4, 2): (114493896611081751456,{(0, 5): -179075858597696914757100, (0, 3): -2746118999132437357759680, (5, 2): 545061254817931664610, (4, 5): 702219959815098224010, (0, 2): -7015324470703227323903160, (4, 1): -14609149473880865872500, (2, 6): 1464650532416656585770, (3, 5): 1429875061048022256990, (2, 5): 4380426477554121173035, (5, 5): 97666394116089495640, (2, 1): -932026801278782505825900, (5, 6): 59950470406986803695, (6, 5): 1386987187021723980, (0, 7): 11292662737936640045160, (0, 4): -870157127561196268342080, (4, 3): 1780879896859315045640, (2, 2): -263805816721886710286820, (3, 1): -393007633511332402822140, (2, 9): 223898112896842525890, (5, 0): -12982674852008406625080, (3, 2): -73447913890026182474100, (4, 4): 1333547672255003285500, (4, 6): 210900139871345525620, (3, 0): -1390009766890014942736680, (4, 0): -80544321055870552335840, 'cap': 67192635268183463482175353073760, 'total': 1597220115677077496230428264, (3, 4): 5351897825260808497830, (2, 0): -2702088632015356151900640, (2, 3): -50402724524449848225500, (0, 1): -15769495640552541274835280}),
('m', 7, 8, 9, 6, 7, 3): (252363548871028,{(0, 5): -521855364988324050, (5, 2): 1611896550526675, (2, 1): -2523959816295886500, (0, 1): -25843503992017789070, (2, 6): 3939664766312100, (0, 7): 13897523990882200, (4, 1): -21341293565066300, (9, 3): 221275831355880, (0, 4): -1998866421979579100, (3, 1): -1904688692668052900, 'total': 18996098836921179384684, (3, 0): -6738516088878333900, (3, 2): -395456886109121550, (0, 2): -12074042415808811100, (2, 3): -102231751284652150, (8, 3): 90904492899150, (4, 0): -408108444183527500, (6, 2): 76153274860950, (0, 3): -5272529021376585000, (3, 4): 26558594953533860, (5, 0): -160798210099066750, (2, 2): -666050855732506300, (2, 0): -8345610239196340600, 'cap': 110502360420411083087698350}),
('a', 7, 11, 11, 6, 4): (97623446054400,{('ME', 3, 8): 818903986084800, ('sub', 4): 4127923222905463450097359115, ('ME', 3, 7): 484469359839360, ('ME', 2, 7): 291213017939882880, ('MC', 2): 1082422772682894689885659040, ('ME', 3, 9): 645628217754240, ('MC', 4): 682305422741911638478000, ('ME', 2, 8): 182505678569819520, ('ME', 3, 4): 548448210152640, ('MC', 5): 17652335296864361217400, ('MC', 11): -1561048205443222079000, ('MC', 9): 290435768260095903000, ('ME', 1, 11): 44233136868344068080, ('ME', 4, 7): 2937315225600, ('MC', 3): 13608763211546815928226600, ('ME', 1, 8): 34019760085731994680, ('ME', 1, 9): 39478999845936935200, ('ME', 1, 6): 14902845663020653480, 'shared': 24450786520366736143812486400, 'pairs': 4890157304073347228762497280, ('MC', 7): 3525046261065838025800, ('ME', 1, 1): -119398731846058681120, ('ME', 2, 6): 345362501500182400, ('ME', 2, 9): 71981087668624000, ('sub', 3): 19560629216293388915049989120, ('MC', 8): 1646580330283404830800, ('ME', 1, 7): 26009260070430476240, ('ME', 1, 4): -19585173972257194600, ('MC', 10): -774688661694049229600, ('MC', 6): 5743209994310291640000, ('T', 4): 271790597986812912150401726440, ('ME', 2, 5): 277674829412793600, ('ME', 1, 3): -45006966511217024720, ('ME', 1, 10): 42788683003323408200, ('MC', 1): 39229856439706911244113839120, ('ME', 2, 2): -1710586320854296320, ('ME', 2, 3): -613877475105009920, ('ME', 1, 2): -81165529444921635960, ('row', 3): 4890157304073347228762497280, ('row', 4): 5652391385241231007427635445, ('row', 5): 4890157304073347228762497280, ('row', 6): 4890157304073347228762497280, ('row', 7): 5907677357097682867179330096, ('row', 8): 5185772259688726990382992852, ('row', 9): 4367239582897202193037426648, ('row', 10): 3452713090524546856101992604, ('row', 11): 2445078652036673614381248640}),
('a', 8, 11, 11, 6, 7): (3303014400,{('ME', 2, 9): 7810987832780, ('sub', 3): 13495953047865981235363840, ('sub', 4): 1997284908668197168742400, 'pairs': 2699190609573196247072768, ('ME', 3, 4): 33225668532, ('MC', 8): 292819544504681105, ('MC', 6): 900346045998509025, ('MC', 5): 2552152486272809225, ('MC', 7): 548119099852857785, ('sub', 6): 5929031969383100343910400, ('ME', 3, 7): 31118711328, ('MC', 11): -212295192538630375, ('T', 7): 213344060111936849245634560, ('ME', 3, 8): 55326807540, ('ME', 2, 6): 36922318902920, ('MC', 9): 86128346216609385, ('ME', 1, 2): -10861988332831455, ('ME', 1, 9): 5843275538497940, ('MC', 3): 4179122409170943917145, ('ME', 2, 5): 29409184197780, ('ME', 1, 10): 6338800540594925, ('ME', 1, 3): -6216518368197010, ('ME', 1, 6): 2156578508598665, ('ME', 3, 9): 42484841712, ('ME', 2, 8): 19778063544696, 'shared': 16195143657439177482436608, ('ME', 1, 8): 5013221906997615, ('MC', 2): 533569227815606151144065, ('ME', 1, 4): -2754507319850485, ('ME', 1, 11): 6533111066599590, ('MC', 4): 156237801240393031985, ('ME', 2, 7): 31365810952344, ('ME', 2, 3): -62922365637616, ('MC', 10): -81358679793949375, ('ME', 1, 1): -15810434083859860, ('MC', 1): 20956962729096471308659625, ('ME', 1, 7): 3803616492916130, ('ME', 2, 2): -172670255595216, ('row', 3): 2699190609573196247072768, ('row', 4): 3401096310478195325403136, ('row', 5): 2699190609573196247072768, ('row', 6): 1349595304786598123536384, ('row', 7): 3352859105917470496522240, ('row', 8): 2924162769447852596789248, ('row', 9): 1349595304786598123536384, ('row', 10): 1349595304786598123536384, ('row', 11): 1349595304786598123536384}),
('a', 8, 11, 11, 6, 8): (3349942029936230400,{('ME', 1, 10): 5608421087644622052636705, ('sub', 3): 20855020413321553411061822206771200, ('sub', 4): 2737712979121279419890474302832640, ('ME', 2, 7): 50768309229517681254432, ('inc', 7): 773039113314611935572458777608192, ('ME', 3, 8): 904158319960822268160, ('ME', 3, 7): 317465129570277657024, ('MC', 8): 209053089310181808525633597, ('MC', 6): 704366639450987315514062925, 'shared': 25026024495985864093274186648125440, ('ME', 3, 9): 1371602397386018697984, ('MC', 5): 2075460132948068130923340885, ('MC', 7): 415070898485224444978848837, ('ME', 1, 11): 6623881062321930845946102, 'pairs': 4171004082664310682212364441354240, ('ME', 2, 9): 13874833973868198513000, ('ME', 2, 8): 33449463632934251191296, ('MC', 11): -133997886707760981270264795, ('ME', 2, 5): 44226417818750973714720, ('ME', 1, 6): 1512702462390294405604437, ('ME', 3, 4): 32499153390204230688, ('ME', 2, 6): 57494570568912564823680, ('ME', 5, 6): 1909673256266262900, ('MC', 9): 49679133528744888091755573, ('ME', 1, 2): -7800506978637572091584559, ('T', 8): 195051018981023031917401315209117696, ('ME', 4, 5): 12454530640382397798, ('MC', 3): 9129898979986519361016828937317, ('MC', 1): 32938139472020664373334598054184053, ('ME', 1, 3): -4327676621412965480714418, ('ME', 4, 10): 106113907436752934208, ('ME', 1, 9): 4684618492946763085397340, ('ME', 4, 9): 108740847248826026850, ('ME', 1, 8): 3757454180755928575499367, ('MC', 2): 67620027971355114405838828992621, ('ME', 1, 4): -1910210083041862438595955, ('MC', 4): 10728728479277678162058700893, ('ME', 2, 3): -86950566717635348157360, ('MC', 10): -65307650468207240423147475, ('ME', 1, 1): -11141267054212723394330028, ('ME', 3, 10): 1211002718126526324720, ('ME', 1, 7): 2732157536292249339510306, ('ME', 2, 2): -228015930958219482599808, ('ME', 5, 9): 1073710570862968920, ('sub', 9): 2541014679168173371251620755537920, ('row', 3): 4171004082664310682212364441354240, ('ME', 4, 8): 50148081072179536824, ('row', 4): 5604295186207341944534254579875840, ('row', 5): 4171004082664310682212364441354240, ('sub', 6): 2085502041332155341106182220677120, ('row', 6): 2085502041332155341106182220677120, ('row', 7): 7496775834534438890113393663934464, ('row', 8): 2085502041332155341106182220677120, ('sub', 8): 4260732431135276224292510981160960, ('row', 9): 2085502041332155341106182220677120, ('row', 10): 2085502041332155341106182220677120, ('row', 11): 2085502041332155341106182220677120}),
('b', 5, 11, 11, 6, 1): (6505389222568359375000, {('C', 1, 3): -88582374387050380706307275390625, ('C', 2, 1): -182566303573509432162296191406250, ('C', 2, 8): 40882437673874217686599218750000, ('C', 2, 5): 110365930345501229050746093750000, ('ME', 7, 7): 8289579585774349425, ('T', 1): 6340523343852755330667417480468750, ('sub', 5): 18237933286052315891728027343750, ('MC', 3): 1692681444827858747338508746200, ('MC', 8): 216865837127108182535923200, ('C', 1, 9): 132126343369535353490737841796875, ('ME', 1, 2): -107763152684498946335274312, ('C', 2, 11): -13241621037829536404981250000000, ('MC', 11): -921822553051897075451788800, ('C', 2, 9): 9739921250036170222265917968750, ('E', 1, 6): -296037578666051004615264, ('E', 1, 7): 89280162005128813288632, ('E', 2, 11): 355786905545980954095408, ('E', 2, 6): 1568520993430357629224688, ('C', 2, 3): -176038568015421457041787500000000, ('E', 2, 9): 891799792919939212104600, ('ME', 5, 6): 49001786666824170000, ('E', 2, 4): -325481945366085206664720, ('E', 1, 5): -1127110043517872811766368, ('MC', 5): 21442589425813907117472652800, ('sub', 6): 10889028826933251050746972656250, ('ME', 1, 3): -50522834802626830397484000, ('E', 2, 5): 1078560991645928406404664, ('ME', 3, 5): 4630790511721883512500, ('E', 2, 7): 1546358027286181866855552, ('MC', 6): 7102987930960776809161213200, ('MC', 4): 167415956202316563460685788800, ('ME', 2, 2): -8858392916014257873873168, ('C', 2, 7): 66876795791409032536408593750000, ('MC', 7): 2695821967420898198690220000, ('C', 2, 4): 155517214516326394709547656250000, ('ME', 3, 4): 10198068779126967795000, ('MC', 2): 26528851802593794632678655900000, ('MC', 9): -879808354447222811287927200, ('E', 1, 8): 156873150543564022851120, ('ME', 1, 1): -150829590640443629449238640, ('MC', 10): -1280429426418141911792581200, ('E', 1, 11): -771467018698802996849364, ('ME', 2, 3): -3358787856025970662046064, ('E', 1, 10): -321675776436025693358928, ('ME', 1, 4): -25996537886954979992584800, 'dis': 44242624798017958048474365234375, ('C', 1, 2): -79576777517937168644966162109375, 'dc': 218207455772290886077094238281250, ('disj', 9): 416918299719960774153320312500, ('C', 1, 10): 120031884334294371651055908203125, ('C', 2, 2): 51402771788508474733537500000000, ('ME', 4, 7): 13146562418651655000, ('disj', 6): 28869752524276075102970703125000, ('C', 1, 8): 106201711747520458619087255859375, ('C', 1, 11): 109561719381389607637643994140625, ('C', 1, 4): -13711077378929828751516943359375, ('sub', 4): 52765771255102020652626562500000, ('MC', 1): 1124071870405035848655493320531450, ('disj', 7): 58324943184142753095314941406250, ('mn', 10): 730243702868593791145996093750, ('C', 1, 5): 63993030205991800298535888671875, ('mn', 5): 3018593130134505511533447265625, ('C', 2, 6): 74684677468656551488483837890625, ('C', 1, 6): 70274182590555527453413720703125, ('C', 1, 7): 61118389601207241928753564453125, ('disj', 8): 35347146790848067707145019531250, ('E', 2, 8): 1259471550500380661287056, ('mn', 9): 3819105868996363569486816406250, ('E', 2, 10): 563555021758936405883184}),
('m', 5, 5, 6, 6, 0, 0): (15625, {(0, 5): -55380, 'total': 9633160, (0, 2): -1761108, (0, 4): -239340, (0, 1): -4140600, (0, 7): 5052, (0, 3): -702720}),
('m', 5, 6, 7, 6, 0, 0): (6015625, {(0, 7): 359760, (0, 9): 205908, (0, 2): -1282319280, 'total': 9184422280, (0, 5): -16632840, (0, 1): -3547767300, (0, 3): -409575600, (0, 4): -104503812}),
('m', 5, 7, 8, 6, 0, 0): (75000000, {(0, 7): 111255262, (0, 11): 4561011, (0, 4): -4799457780, (0, 3): -15707403207, 'total': 282862416810, (0, 2): -43849734576, (0, 1): -113231568396, (0, 8): 40409354, (0, 5): -1017256620}),
('m', 5, 7, 8, 6, 3, 1): (2843203125, {(2, 2): -183390923580, (0, 3): -519497387064, (0, 4): -159763469948, (0, 2): -1538021688684, (0, 1): -4434428694540, (0, 7): 2617346858, (2, 3): -39309510564, (3, 1): -325065196860, (3, 5): 582351992, (0, 5): -34845784916, (2, 6): 1187060424, (3, 2): -54211213020, (3, 4): 2840123068, 'total': 62321288765460, (2, 1): -575578855872, (3, 0): -1264750968996, (2, 0): -1513134484380, 'cap': 168729807356250000, (2, 5): 3837173230}),
('m', 5, 7, 8, 6, 6, 3): (37968750, {(0, 5): -2141607544, (0, 1): -63109794480, (4, 3): 17630487, (3, 4): 142841416, (0, 3): -10385651300, (2, 1): -7526939560, (0, 4): -4548883444, (5, 0): -249604740, 'cap': 1462512845312500, (3, 0): -12876179760, (0, 2): -25203771204, (4, 1): -402704730, 'total': 20112232890500, (5, 2): 11228706, (4, 0): -2248808940, (3, 1): -4205154320, (2, 2): -2394144856, (3, 2): -994489620, (2, 0): -22134163640, (2, 3): -583480096}),
('m', 5, 6, 7, 6, 2, 1): (8078125, {(2, 5): 821912, (0, 5): -21340824, (3, 0): -699207120, (2, 3): -20818140, 'total': 59838248240, (0, 2): -1489832736, (2, 2): -124705748, (0, 1): -4379338608, (2, 1): -483439104, (0, 7): 1715304, 'cap': 22656917875000, (3, 4): 1641624, (3, 2): -35418672, (0, 3): -454238040, (2, 0): -1525319856, (0, 4): -116888568, (3, 1): -195606132}),
}


# Each regular entry contains two lists of indices. The checker recovers
# the proposed dual and checks it on ALL columns. X entries are Farkas rays.
WITNESS={
    (5, 6, 4, 3, 4, '', 3): ([0, 2, 5, 6], [0, 2, 3, 5]),
    (5, 7, 4, 3, 4, '', 3): ([0, 2, 6, 7], [0, 2, 3, 5]),
    (5, 8, 4, 3, 4, '', 3): ([0, 2, 6, 7], [0, 2, 3, 5]),
    (5, 4, 4, 5, 4, '', 3): ([0, 1, 2, 3, 4, 5], [0, 3, 5, 7, 9, 12]),
    (5, 5, 4, 5, 4, '', 3): ('X', [(8, 84000000), (6, 184000000), (4, 464000000), (0, 1584000000), (10, 24000000)]),
    (5, 5, 5, 5, 5, '', 3): ([0, 3, 4, 5, 6, 7], [0, 3, 5, 7, 9, 12]),
    (5, 6, 4, 5, 4, '', 3): ('X', [(8, 108000000), (6, 292000000), (4, 756000000), (0, 2340000000), (10, 24000000)]),
    (5, 6, 5, 5, 5, '', 3): ([0, 4, 5, 6, 7, 8], [0, 3, 5, 7, 9, 12]),
    (5, 6, 6, 5, 6, '', 3): ([0, 4, 5, 6, 7, 8, 9], [0, 2, 3, 5, 7, 9, 12]),
    (5, 7, 4, 5, 4, '', 3): ('X', [(6, 424000000), (4, 1180000000), (8, 132000000), (0, 3520000000), (10, 24000000)]),
    (5, 7, 5, 5, 5, '', 3): ([0, 5, 6, 7, 8], [0, 3, 5, 7, 9]),
    (5, 7, 6, 5, 6, '', 3): ([0, 2, 5, 6, 8, 9, 10], [0, 2, 3, 5, 7, 9, 12]),
    (5, 8, 4, 5, 4, '', 3): ('X', [(8, 36000000), (6, 280000000), (4, 60000000), (0, 3280000000), (10, 24000000)]),
    (5, 8, 5, 5, 5, '', 3): ([0, 5, 6, 8, 9], [0, 3, 5, 7, 9]),
    (5, 9, 4, 5, 4, '', 3): ('X', [(8, 60000000), (0, 3680000000), (4, 400000000), (6, 340000000), (10, 24000000)]),
    (5, 9, 5, 5, 5, '', 3): ([0, 6, 7, 9, 10], [0, 3, 5, 7, 9]),
    (5, 9, 6, 5, 6, '', 3): ([0, 7, 8, 10, 11], [0, 3, 5, 7, 9]),
    (5, 7, 7, 5, 3, '', 3): ([0, 2, 6, 7, 8, 9, 10, 11], [0, 2, 3, 5, 7, 9, 12, 13]),
    (5, 7, 7, 5, 4, '3', 3): ([2, 6, 7, 8, 9, 14, 15, 16, 17, 19, 21, 25, 27, 28, 29], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 24, 25, 28, 29]),
    (5, 7, 7, 5, 5, '33', 3): ([0, 2, 4, 8, 15, 19, 20, 25, 26, 27, 29, 34, 35, 36, 37, 43, 45, 46], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 27, 28, 29, 30, 32, 37]),
    (5, 8, 6, 4, 3, '', 3): ([0, 2, 7, 8, 10, 11], [0, 2, 3, 5, 7, 10]),
    (5, 8, 6, 4, 4, '3', 3): ([2, 8, 9, 15, 16, 18, 20, 26, 27, 29], [0, 2, 3, 5, 7, 9, 11, 13, 19, 26]),
    (5, 8, 7, 5, 4, '', 3): ([0, 2, 7, 8, 9, 10, 11, 12], [0, 2, 3, 5, 7, 9, 12, 13]),
    (5, 8, 7, 5, 5, '3', 3): ([2, 6, 7, 8, 10, 16, 17, 18, 19, 21, 23, 28, 29, 31, 32], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 24, 28, 33, 35]),
    (5, 8, 8, 5, 0, '4', 4): ([0, 1, 3, 7, 16, 17, 19, 20, 24, 25, 26, 27, 28, 41, 42, 47, 48, 49, 50, 51, 52], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 26, 27, 30, 31, 35, 36, 38, 40, 41, 50]),
    (5, 8, 8, 5, 0, '5', 5): ([0, 2, 3, 7, 9, 13, 15, 19, 20, 21, 22, 23, 33, 38, 39, 40, 41, 42, 53, 58, 60, 61, 62, 63], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 27, 28, 32, 33, 34, 38, 39, 40, 41, 42, 45, 46, 51]),
    (5, 8, 8, 5, 0, '', 6): ([1, 3, 4, 5, 6, 7, 8, 9, 10], [0, 2, 4, 6, 8, 11, 12, 13, 15]),
    (5, 9, 9, 6, 0, '4', 4): ([0, 1, 7, 8, 9, 10, 17, 18, 19, 20, 22, 23, 24, 29, 30, 32, 33, 34, 35, 49, 50, 56, 57, 58, 59, 60, 61, 62], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 34, 35, 37, 38, 39, 40, 43, 44, 46, 48, 49, 53, 62]),
    (5, 9, 9, 6, 0, '5', 5): ([0, 6, 8, 9, 15, 16, 17, 18, 24, 25, 27, 28, 29, 37, 40, 41, 46, 47, 48, 49, 50, 51, 52, 65, 70, 71, 73, 74, 75, 76], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 37, 38, 39, 40, 41, 42, 43, 48, 49, 52, 55, 56, 57, 61]),
    (5, 9, 9, 6, 0, '', 6): ([1, 3, 5, 7, 8, 9, 10, 11, 12], [0, 2, 4, 6, 8, 10, 13, 14, 15]),
    (5, 8, 8, 5, 1, '3', 3): ([2, 6, 8, 9, 11, 12, 17, 18, 19, 20, 21, 24, 25, 30, 31, 32, 33, 34, 35], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 24, 25, 27, 28, 31, 33, 34, 35]),
    (5, 8, 8, 5, 3, '33', 3): ([1, 2, 4, 18, 19, 25, 26, 27, 33, 34, 35, 38, 43, 44, 46, 47, 48, 54, 56, 57, 58], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 28, 29, 35, 37, 43, 50, 53, 57, 63]),
    (5, 8, 8, 5, 6, '333', 3): ([2, 5, 13, 25, 31, 32, 37, 38, 41, 47, 48, 54, 55, 61, 63, 64, 69, 72], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 28, 30, 35, 39, 40, 46]),
    (5, 8, 8, 5, 3, 'D', 3): ([2, 4, 17, 25, 30, 36, 37, 38, 40, 41, 46, 47, 49, 50, 62, 63, 64, 69, 70, 71, 72, 73], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 28, 29, 30, 34, 35, 36, 40, 43, 47, 53]),
    (5, 8, 8, 5, 4, 'D3', 3): ([2, 4, 22, 37, 49, 50, 84, 90, 91, 119, 134, 135, 136, 137, 145, 152, 154, 155, 170, 172], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 28, 29, 30, 37, 38, 39, 55, 62]),
    (5, 8, 8, 5, 4, 'S', 3): ([2, 4, 5, 7, 29, 30, 56, 58, 59, 60, 66, 69, 90, 95, 96, 98, 99], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 24, 25, 30, 37, 41, 45, 50]),
    (5, 8, 8, 5, 4, 'P', 3): ([2, 4, 5, 37, 65, 66, 93, 95, 100, 120, 122, 123, 124, 130, 144, 149, 150, 152], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 29, 30, 37, 45, 49, 52]),
    (5, 9, 9, 6, 2, '3', 3): ([2, 6, 9, 10, 12, 13, 14, 20, 21, 22, 23, 24, 25, 26, 28, 35, 36, 37, 38, 39, 40, 41], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 30, 31, 32, 33, 34, 37, 39, 40]),
    (5, 9, 9, 6, 4, '33', 3): ([2, 8, 9, 18, 20, 22, 29, 30, 33, 39, 40, 41, 42, 43, 44, 45, 52, 54, 55, 56, 58, 65, 67, 68, 69, 70], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 39, 40, 41, 42, 46, 47, 48, 54, 61]),
    (5, 9, 9, 6, 4, 'D', 3): ([2, 6, 9, 10, 11, 17, 18, 22, 29, 31, 32, 33, 34, 44, 45, 46, 48, 55, 57, 58, 59, 60, 74, 75, 81, 82, 84, 85, 86, 87], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 37, 38, 39, 40, 41, 42, 44, 45, 50, 53, 57, 62, 63]),
    (5, 9, 9, 6, 7, '333', 3): ([0, 2, 6, 13, 32, 33, 49, 51, 52, 60, 61, 62, 68, 69, 70, 80, 81, 87, 88, 91, 92], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 39, 41, 42, 43]),
    (5, 9, 7, 5, 3, '', 3): ([0, 2, 7, 8, 9, 11, 12], [0, 2, 3, 5, 7, 9, 13]),
    (5, 9, 8, 6, 3, '', 3): ([0, 2, 7, 8, 10, 11, 12, 13, 14], [0, 2, 3, 5, 7, 9, 11, 14, 15]),
    (7, 6, 4, 3, 4, '', 3): ([0, 2, 5, 6], [0, 2, 3, 5]),
    (7, 7, 4, 3, 4, '', 3): ([0, 2, 6, 7], [0, 2, 3, 5]),
    (7, 8, 4, 3, 4, '', 3): ([0, 2, 7, 8], [0, 2, 3, 5]),
    (7, 4, 4, 5, 4, '', 3): ([0, 2, 3, 4, 5], [0, 3, 5, 7, 9]),
    (7, 5, 4, 5, 4, '', 3): ([0, 3, 4, 5, 6], [0, 3, 5, 7, 9]),
    (7, 5, 5, 5, 5, '', 3): ([0, 3, 4, 5, 6, 7], [0, 3, 5, 7, 9, 12]),
    (7, 6, 4, 5, 4, '', 3): ([0, 4, 5, 6, 7], [0, 3, 5, 7, 9]),
    (7, 6, 5, 5, 5, '', 3): ([0, 4, 5, 6, 7, 8], [0, 3, 5, 7, 9, 12]),
    (7, 6, 6, 5, 6, '', 3): ([0, 2, 5, 6, 7, 8, 9], [0, 2, 3, 5, 7, 9, 12]),
    (7, 7, 4, 5, 4, '', 3): ('X', [(8, 4116773808), (6, 11587955904), (4, 40405372560), (0, 184492455840), (10, 914838624)]),
    (7, 7, 5, 5, 5, '', 3): ([0, 5, 6, 8, 9], [0, 3, 5, 7, 9]),
    (7, 7, 6, 5, 6, '', 3): ([0, 2, 6, 7, 8, 9, 10], [0, 2, 3, 5, 7, 9, 12]),
    (7, 8, 4, 5, 4, '', 3): ('X', [(8, 5031612432), (6, 16619568336), (4, 57024940896), (0, 241517396736), (10, 914838624)]),
    (7, 8, 5, 5, 5, '', 3): ([0, 6, 7, 9, 10], [0, 3, 5, 7, 9]),
    (7, 9, 4, 5, 4, '', 3): ('X', [(8, 5946451056), (6, 22566019392), (4, 79590960288), (0, 321108357024), (10, 914838624)]),
    (7, 9, 5, 5, 5, '', 3): ([0, 7, 8, 10, 11], [0, 3, 5, 7, 9]),
    (7, 9, 6, 5, 6, '', 3): ([0, 2, 8, 9, 11, 12], [0, 2, 3, 5, 7, 9]),
    (7, 7, 7, 5, 3, '', 3): ([0, 1, 2, 6, 7, 8, 9, 10, 11], [0, 2, 3, 5, 7, 9, 12, 13, 15]),
    (7, 7, 7, 5, 4, '3', 3): ([2, 4, 7, 8, 9, 14, 15, 16, 17, 18, 19, 20, 25, 26, 27, 28, 29], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 24, 25, 28, 31, 32, 33]),
    (7, 7, 7, 5, 5, '33', 3): ([0, 2, 6, 15, 20, 25, 26, 27, 35, 36, 37, 38, 43, 45, 46], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 28, 30, 50]),
    (7, 8, 6, 4, 3, '', 3): ([0, 2, 8, 9, 11], [0, 2, 3, 5, 7]),
    (7, 8, 6, 4, 4, '3', 3): ([2, 6, 8, 9, 15, 16, 18, 19, 20, 26, 27, 29], [0, 2, 3, 5, 7, 9, 11, 13, 19, 20, 22, 30]),
    (7, 8, 7, 5, 4, '', 3): ([0, 2, 7, 8, 9, 10, 11, 12], [0, 2, 3, 5, 7, 9, 12, 15]),
    (7, 8, 7, 5, 5, '3', 3): ([2, 6, 8, 9, 10, 16, 17, 19, 21, 22, 28, 29, 31, 32], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 24, 25, 36]),
    (7, 8, 8, 5, 0, '4', 4): ([0, 1, 3, 9, 10, 14, 17, 18, 19, 20, 26, 27, 28, 29, 36, 41, 42, 48, 49, 50, 51, 52], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 26, 35, 36, 38, 39, 40, 41, 42, 43, 44, 45]),
    (7, 8, 8, 5, 0, '5', 5): ([0, 2, 3, 7, 9, 20, 22, 23, 24, 28, 30, 32, 33, 39, 40, 41, 48, 53, 59, 60, 61, 62, 63], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 27, 29, 33, 38, 39, 42, 44, 45, 46, 47, 51, 52]),
    (7, 8, 8, 5, 0, '', 6): ([1, 4, 5, 6, 7, 8, 9, 10], [0, 2, 4, 6, 8, 11, 12, 13]),
    (7, 9, 9, 6, 0, '4', 4): ([0, 1, 6, 7, 10, 11, 18, 19, 20, 22, 23, 24, 30, 31, 32, 33, 34, 35, 49, 50, 57, 58, 59, 60, 61, 62], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 34, 43, 44, 46, 47, 48, 51, 52, 53, 54, 57]),
    (7, 9, 9, 6, 0, '5', 5): ([0, 2, 9, 14, 17, 18, 26, 27, 28, 29, 30, 34, 36, 41, 47, 48, 49, 50, 51, 52, 65, 71, 72, 73, 74, 75, 76, 77], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 37, 39, 49, 52, 53, 55, 56, 60, 61, 62, 66, 67]),
    (7, 9, 9, 6, 0, '', 6): ([0, 1, 6, 7, 8, 9, 10, 11, 12], [0, 2, 4, 6, 8, 10, 13, 14, 15]),
    (7, 8, 8, 5, 1, '3', 3): ([2, 7, 8, 9, 10, 12, 13, 18, 19, 20, 21, 22, 23, 24, 25, 31, 32, 33, 34, 35], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 24, 26, 31, 33, 34, 35, 36, 37, 38]),
    (7, 8, 8, 5, 3, '33', 3): ([1, 2, 4, 6, 18, 19, 24, 25, 26, 27, 33, 35, 38, 44, 45, 46, 47, 48, 49, 55, 57, 58], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 29, 30, 37, 49, 50, 52, 53, 56, 58, 63]),
    (7, 8, 8, 5, 6, '333', 3): ([1, 4, 5, 12, 13, 32, 37, 39, 41, 48, 54, 55, 56, 62, 63, 64, 69, 70, 72], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 28, 29, 39, 40, 46, 47, 53]),
    (7, 8, 8, 5, 4, 'D', 3): ([2, 4, 17, 25, 30, 36, 38, 39, 40, 41, 47, 49, 50, 62, 63, 69, 70, 72, 73], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 29, 35, 36, 40, 46, 48, 53]),
    (7, 8, 8, 5, 4, '33', 3): ([1, 2, 4, 6, 9, 18, 25, 26, 27, 33, 34, 35, 37, 38, 44, 45, 46, 47, 48, 49, 55, 57, 58], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 29, 30, 37, 43, 49, 50, 52, 53, 56, 58, 63]),
    (7, 9, 9, 6, 2, '3', 3): ([1, 2, 8, 10, 11, 12, 14, 21, 22, 23, 24, 25, 26, 27, 28, 29, 35, 36, 37, 38, 39, 40, 41], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 30, 31, 32, 37, 39, 40, 43, 45, 54]),
    (7, 9, 9, 6, 4, '33', 3): ([2, 7, 9, 18, 20, 22, 29, 30, 31, 32, 33, 40, 41, 42, 44, 45, 46, 53, 54, 55, 56, 57, 58, 59, 65, 66, 68, 69, 70], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 39, 40, 42, 43, 44, 46, 53, 54, 60, 70, 74, 80]),
    (7, 9, 9, 6, 4, 'D', 3): ([2, 6, 9, 18, 20, 21, 22, 29, 36, 43, 45, 46, 47, 48, 49, 55, 56, 58, 59, 60, 74, 75, 82, 83, 85, 86, 87], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 38, 39, 40, 42, 45, 47, 50, 51, 55, 68]),
    (7, 9, 9, 6, 7, '333', 3): ([0, 2, 4, 7, 33, 49, 51, 52, 53, 60, 61, 62, 69, 70, 72, 78, 80, 81, 88, 91, 92], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 39, 41, 42, 91]),
    (7, 9, 7, 5, 3, '', 3): ([0, 1, 2, 9, 10, 11, 12, 13], [0, 2, 3, 5, 7, 9, 12, 15]),
    (7, 9, 8, 6, 3, '', 3): ([0, 2, 8, 9, 10, 11, 12, 13, 14], [0, 2, 3, 5, 7, 9, 11, 14, 17]),
    (9, 6, 4, 3, 4, '', 3): ([0, 2, 6, 7], [0, 2, 3, 5]),
    (9, 7, 4, 3, 4, '', 3): ([0, 2, 6, 7], [0, 2, 3, 5]),
    (9, 8, 4, 3, 4, '', 3): ([0, 2, 7, 8], [0, 2, 3, 5]),
    (9, 4, 4, 5, 4, '', 3): ([0, 2, 3, 4, 5], [0, 3, 5, 7, 9]),
    (9, 5, 4, 5, 4, '', 3): ([0, 3, 4, 5, 6], [0, 3, 5, 7, 9]),
    (9, 5, 5, 5, 5, '', 3): ([0, 2, 3, 4, 5, 6, 7], [0, 2, 3, 5, 7, 9, 12]),
    (9, 6, 4, 5, 4, '', 3): ([0, 4, 5, 6, 7], [0, 3, 5, 7, 9]),
    (9, 6, 5, 5, 5, '', 3): ([0, 5, 6, 7, 8], [0, 3, 5, 7, 9]),
    (9, 6, 6, 5, 6, '', 3): ([0, 2, 5, 6, 7, 8, 9], [0, 2, 3, 5, 7, 9, 12]),
    (9, 7, 4, 5, 4, '', 3): ([0, 5, 6, 7, 8], [0, 3, 5, 7, 9]),
    (9, 7, 5, 5, 5, '', 3): ([0, 6, 7, 8, 9], [0, 3, 5, 7, 9]),
    (9, 7, 6, 5, 6, '', 3): ([0, 2, 6, 7, 8, 9, 10], [0, 2, 3, 5, 7, 9, 12]),
    (9, 8, 4, 5, 4, '', 3): ([0, 5, 6, 8, 9], [0, 3, 5, 7, 9]),
    (9, 8, 5, 5, 5, '', 3): ([0, 6, 7, 9, 10], [0, 3, 5, 7, 9]),
    (9, 9, 4, 5, 4, '', 3): ('X', [(8, 71833817088), (6, 248153186304), (4, 1110158991360), (0, 6282193821696), (10, 13060694016)]),
    (9, 9, 5, 5, 5, '', 3): ([0, 7, 8, 10, 11], [0, 3, 5, 7, 9]),
    (9, 9, 6, 5, 6, '', 3): ([0, 2, 8, 9, 11, 12], [0, 2, 3, 5, 7, 9]),
    (9, 7, 7, 5, 3, '', 3): ([0, 2, 3, 7, 8, 9, 10, 11], [0, 2, 3, 5, 7, 9, 14, 15]),
    (9, 7, 7, 5, 4, '3', 3): ([1, 2, 4, 8, 9, 10, 15, 16, 17, 18, 19, 20, 26, 27, 28, 29], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 24, 28, 31, 32, 33]),
    (9, 7, 7, 5, 5, '33', 3): ([0, 2, 6, 20, 25, 27, 35, 36, 37, 38, 43, 44, 45, 46], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 30, 50]),
    (9, 8, 6, 4, 3, '', 3): ([0, 1, 2, 8, 9, 11], [0, 2, 3, 5, 7, 13]),
    (9, 8, 6, 4, 4, '3', 3): ([1, 6, 7, 8, 9, 10, 16, 17, 18, 19, 20, 27, 28, 29], [0, 2, 3, 5, 7, 9, 11, 13, 17, 20, 23, 25, 28, 30]),
    (9, 8, 7, 5, 4, '', 3): ([0, 1, 2, 8, 9, 11, 12], [0, 2, 3, 5, 7, 9, 15]),
    (9, 8, 7, 5, 5, '3', 3): ([2, 6, 9, 10, 17, 18, 19, 20, 21, 22, 29, 30, 31, 32], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 31, 34, 36]),
    (9, 8, 8, 5, 0, '4', 4): ([0, 1, 3, 9, 10, 14, 15, 17, 18, 19, 20, 25, 27, 28, 29, 37, 41, 42, 49, 50, 51, 52], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 26, 28, 39, 40, 42, 43, 44, 45, 47, 48, 49]),
    (9, 8, 8, 5, 0, '5', 5): ([0, 2, 7, 9, 13, 23, 24, 29, 30, 31, 33, 38, 39, 40, 41, 42, 53, 54, 55, 59, 60, 61, 62, 63], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 27, 28, 29, 39, 43, 44, 45, 46, 47, 48, 49, 50, 52]),
    (9, 8, 8, 5, 0, '', 6): ([0, 1, 3, 5, 6, 7, 8, 9, 10], [0, 2, 4, 6, 8, 11, 12, 13, 14]),
    (9, 9, 9, 6, 0, '4', 4): ([0, 1, 6, 10, 11, 12, 18, 19, 20, 21, 22, 23, 24, 31, 32, 33, 34, 35, 49, 50, 57, 58, 59, 60, 61, 62], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 34, 37, 39, 48, 50, 51, 52, 54, 55, 56, 57]),
    (9, 9, 9, 6, 0, '5', 5): ([0, 2, 9, 14, 17, 18, 25, 27, 28, 30, 37, 40, 41, 47, 49, 50, 51, 52, 60, 65, 66, 72, 73, 74, 75, 76, 77], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 37, 38, 53, 54, 57, 59, 60, 61, 62, 66, 67]),
    (9, 9, 9, 6, 0, '', 6): ([0, 1, 3, 6, 7, 8, 9, 10, 11, 12], [0, 2, 4, 6, 8, 10, 13, 14, 15, 16]),
    (9, 8, 8, 5, 1, '3', 3): ([1, 2, 7, 8, 9, 10, 11, 12, 13, 18, 19, 20, 21, 22, 24, 25, 32, 33, 34, 35], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 24, 26, 34, 35, 36, 37, 38, 40, 41]),
    (9, 8, 8, 5, 3, '33', 3): ([2, 4, 9, 18, 26, 27, 33, 35, 36, 37, 38, 44, 45, 46, 47, 48, 49, 55, 57, 58], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 35, 43, 49, 53, 55, 56, 58, 63]),
    (9, 8, 8, 5, 6, '333', 3): ([2, 4, 5, 7, 10, 12, 13, 24, 37, 39, 41, 48, 54, 55, 56, 63, 64, 69, 70, 72], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 28, 29, 40, 42, 46, 54, 55, 62]),
    (9, 8, 8, 5, 4, 'D', 3): ([2, 5, 6, 17, 18, 25, 30, 36, 37, 38, 39, 40, 41, 47, 48, 49, 50, 62, 63, 64, 70, 71, 72, 73], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 29, 30, 31, 32, 36, 41, 45, 46, 50, 53, 54, 55]),
    (9, 8, 8, 5, 4, '33', 3): ([2, 4, 9, 18, 26, 27, 33, 35, 36, 37, 38, 44, 45, 46, 47, 48, 49, 55, 57, 58], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 35, 43, 49, 53, 55, 56, 58, 63]),
    (9, 9, 9, 6, 2, '3', 3): ([1, 2, 8, 9, 10, 11, 12, 14, 15, 21, 22, 23, 24, 25, 26, 27, 28, 29, 36, 37, 39, 40, 41], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 30, 32, 40, 41, 43, 44, 45, 46, 47]),
    (9, 9, 9, 6, 4, '33', 3): ([1, 2, 4, 7, 11, 22, 30, 31, 32, 33, 41, 42, 44, 45, 46, 53, 54, 55, 56, 57, 58, 59, 66, 67, 68, 69, 70], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 40, 41, 46, 60, 66, 67, 70, 73, 74, 80]),
    (9, 9, 9, 6, 4, 'D', 3): ([1, 2, 6, 8, 9, 18, 19, 20, 22, 33, 36, 43, 44, 45, 46, 47, 48, 49, 56, 57, 58, 59, 60, 74, 75, 83, 85, 86, 87], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 40, 41, 46, 47, 51, 52, 55, 56, 60, 61, 65, 68]),
    (9, 9, 9, 6, 7, '333', 3): ([0, 2, 6, 7, 16, 48, 49, 51, 52, 53, 61, 62, 72, 79, 80, 81, 88, 89, 90, 91, 92], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 39, 41, 42, 91]),
    (9, 9, 7, 5, 3, '', 3): ([0, 2, 9, 10, 12, 13], [0, 2, 3, 5, 7, 9]),
    (9, 9, 8, 6, 3, '', 3): ([0, 1, 2, 9, 10, 11, 12, 13, 14], [0, 2, 3, 5, 7, 9, 11, 14, 17]),
    (11, 6, 4, 3, 4, '', 3): ([0, 2, 6, 7], [0, 2, 3, 5]),
    (11, 7, 4, 3, 4, '', 3): ([0, 2, 7, 8], [0, 2, 3, 5]),
    (11, 8, 4, 3, 4, '', 3): ([0, 2, 8, 9], [0, 2, 3, 5]),
    (11, 4, 4, 5, 4, '', 3): ([0, 2, 3, 4, 5], [0, 3, 5, 7, 9]),
    (11, 5, 4, 5, 4, '', 3): ([0, 3, 4, 5, 6], [0, 3, 5, 7, 9]),
    (11, 5, 5, 5, 5, '', 3): ([0, 2, 4, 5, 6, 7], [0, 2, 3, 5, 7, 9]),
    (11, 6, 4, 5, 4, '', 3): ([0, 4, 5, 6, 7], [0, 3, 5, 7, 9]),
    (11, 6, 5, 5, 5, '', 3): ([0, 5, 6, 7, 8], [0, 3, 5, 7, 9]),
    (11, 6, 6, 5, 6, '', 3): ([0, 2, 5, 6, 7, 8, 9], [0, 2, 3, 5, 7, 9, 12]),
    (11, 7, 4, 5, 4, '', 3): ([0, 5, 6, 7, 8], [0, 3, 5, 7, 9]),
    (11, 7, 5, 5, 5, '', 3): ([0, 6, 7, 8, 9], [0, 3, 5, 7, 9]),
    (11, 7, 6, 5, 6, '', 3): ([0, 1, 2, 7, 8, 9, 10], [0, 2, 3, 5, 7, 9, 12]),
    (11, 8, 4, 5, 4, '', 3): ([0, 6, 7, 8, 9], [0, 3, 5, 7, 9]),
    (11, 8, 5, 5, 5, '', 3): ([0, 7, 8, 9, 10], [0, 3, 5, 7, 9]),
    (11, 9, 4, 5, 4, '', 3): ([0, 7, 8, 9, 10], [0, 3, 5, 7, 9]),
    (11, 9, 5, 5, 5, '', 3): ([0, 8, 9, 10, 11], [0, 3, 5, 7, 9]),
    (11, 9, 6, 5, 6, '', 3): ([0, 2, 8, 9, 11, 12], [0, 2, 3, 5, 7, 9]),
    (11, 7, 7, 5, 3, '', 3): ([0, 1, 2, 4, 6, 7, 8, 9, 10, 11], [0, 2, 3, 5, 7, 9, 12, 14, 15, 16]),
    (11, 7, 7, 5, 4, '3', 3): ([0, 1, 2, 6, 8, 9, 10, 15, 16, 17, 18, 19, 20, 26, 27, 28, 29], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 28, 31, 33, 34, 35, 36]),
    (11, 7, 7, 5, 5, '33', 3): ([0, 2, 5, 6, 12, 20, 25, 26, 27, 36, 37, 38, 43, 44, 45, 46], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 30, 37, 50, 55]),
    (11, 8, 6, 4, 3, '', 3): ([0, 2, 3, 4, 8, 9, 11], [0, 2, 3, 5, 7, 13, 14]),
    (11, 8, 6, 4, 4, '3', 3): ([2, 6, 8, 9, 10, 16, 17, 18, 19, 20, 21, 27, 28, 29], [0, 2, 3, 5, 7, 9, 11, 13, 19, 20, 22, 25, 30, 33]),
    (11, 8, 7, 5, 4, '', 3): ([0, 1, 2, 3, 4, 8, 9, 11, 12], [0, 2, 3, 5, 7, 9, 12, 15, 16]),
    (11, 8, 7, 5, 5, '3', 3): ([2, 6, 9, 10, 17, 18, 19, 20, 21, 22, 23, 29, 30, 31, 32], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 31, 34, 36, 39]),
    (11, 8, 8, 5, 0, '4', 4): ([0, 1, 3, 9, 10, 12, 14, 16, 18, 19, 20, 26, 27, 28, 29, 41, 42, 43, 49, 50, 51, 52], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 39, 40, 42, 43, 44, 45, 46, 47, 48, 49, 50]),
    (11, 8, 8, 5, 0, '5', 5): ([0, 1, 2, 7, 9, 17, 19, 21, 23, 24, 29, 33, 39, 40, 41, 42, 53, 54, 55, 60, 61, 62, 63], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 27, 29, 37, 42, 43, 44, 45, 48, 49, 50, 52, 56]),
    (11, 8, 8, 5, 0, '', 6): ([0, 1, 3, 5, 6, 7, 8, 9, 10], [0, 2, 4, 6, 8, 11, 12, 13, 14]),
    (11, 9, 9, 6, 0, '4', 4): ([0, 1, 2, 3, 10, 11, 12, 20, 21, 22, 23, 24, 31, 33, 34, 35, 49, 50, 51, 52, 58, 59, 60, 61, 62], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 34, 53, 54, 55, 56, 57, 59, 60, 61, 62]),
    (11, 9, 9, 6, 0, '5', 5): ([0, 2, 9, 11, 14, 17, 18, 28, 30, 35, 38, 40, 41, 48, 49, 50, 51, 52, 65, 66, 67, 72, 73, 74, 75, 76, 77], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 37, 57, 59, 60, 61, 62, 63, 64, 65, 66, 67]),
    (11, 9, 9, 6, 0, '', 6): ([0, 1, 3, 6, 7, 8, 9, 10, 11, 12], [0, 2, 4, 6, 8, 10, 14, 15, 16, 17]),
    (11, 8, 8, 5, 1, '3', 3): ([1, 2, 4, 6, 7, 8, 10, 11, 12, 13, 19, 20, 21, 22, 24, 25, 26, 32, 33, 34, 35], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 28, 34, 35, 36, 37, 38, 39, 40, 41, 42]),
    (11, 8, 8, 5, 3, '33', 3): ([2, 4, 9, 18, 26, 27, 35, 38, 44, 45, 46, 47, 48, 55, 56, 57, 58], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 49, 55, 58, 62, 63]),
    (11, 8, 8, 5, 6, '333', 3): ([1, 2, 4, 5, 7, 10, 12, 37, 39, 41, 48, 54, 63, 64, 69, 70, 71, 72], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 28, 29, 32, 62, 68, 73]),
    (11, 8, 8, 5, 4, 'D', 3): ([1, 6, 7, 8, 17, 25, 28, 30, 36, 37, 38, 39, 40, 41, 47, 48, 49, 50, 62, 63, 64, 70, 71, 72, 73], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 27, 29, 30, 31, 32, 36, 41, 45, 46, 50, 53, 54, 55]),
    (11, 8, 8, 5, 4, '33', 3): ([2, 4, 9, 18, 26, 27, 35, 37, 38, 44, 45, 46, 47, 48, 55, 56, 57, 58], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 49, 55, 58, 61, 62, 63]),
    (11, 9, 9, 6, 2, '3', 3): ([1, 2, 9, 10, 11, 12, 13, 14, 15, 22, 24, 25, 26, 28, 29, 30, 37, 38, 39, 40, 41], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 32, 42, 44, 45, 46, 47, 49]),
    (11, 9, 9, 6, 4, '33', 3): ([1, 2, 4, 6, 11, 22, 30, 31, 32, 33, 41, 42, 44, 45, 46, 53, 54, 55, 56, 57, 58, 66, 67, 68, 69, 70], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 40, 41, 60, 66, 70, 73, 74, 75, 80]),
    (11, 9, 9, 6, 4, 'D', 3): ([1, 2, 6, 8, 19, 20, 22, 33, 36, 43, 44, 45, 46, 47, 48, 49, 56, 57, 58, 59, 60, 74, 75, 76, 83, 84, 85, 86, 87], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 34, 35, 40, 41, 46, 51, 56, 61, 65, 68, 69, 70]),
    (11, 9, 9, 6, 7, '333', 3): ([0, 2, 6, 7, 16, 48, 49, 53, 61, 62, 70, 72, 80, 81, 82, 88, 89, 90, 91, 92], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 39, 42, 91]),
    (11, 9, 7, 5, 3, '', 3): ([0, 1, 2, 4, 9, 10, 12, 13], [0, 2, 3, 5, 7, 9, 16, 17]),
    (11, 9, 8, 6, 3, '', 3): ([0, 1, 2, 9, 10, 11, 12, 13, 14], [0, 2, 3, 5, 7, 9, 11, 18, 19]),
    (13, 6, 4, 3, 4, '', 3): ([0, 2, 6, 7], [0, 2, 3, 5]),
    (13, 7, 4, 3, 4, '', 3): ([0, 2, 7, 8], [0, 2, 3, 5]),
    (13, 8, 4, 3, 4, '', 3): ([0, 2, 8, 9], [0, 2, 3, 5]),
    (13, 4, 4, 5, 4, '', 3): ([0, 2, 3, 4, 5], [0, 3, 5, 7, 9]),
    (13, 5, 4, 5, 4, '', 3): ([0, 3, 4, 5, 6], [0, 3, 5, 7, 9]),
    (13, 5, 5, 5, 5, '', 3): ([0, 2, 4, 5, 6, 7], [0, 2, 3, 5, 7, 9]),
    (13, 6, 4, 5, 4, '', 3): ([0, 4, 5, 6, 7], [0, 3, 5, 7, 9]),
    (13, 6, 5, 5, 5, '', 3): ([0, 5, 6, 7, 8], [0, 3, 5, 7, 9]),
    (13, 6, 6, 5, 6, '', 3): ([0, 1, 2, 6, 7, 8, 9], [0, 2, 3, 5, 7, 9, 12]),
    (13, 7, 4, 5, 4, '', 3): ([0, 5, 6, 7, 8], [0, 3, 5, 7, 9]),
    (13, 7, 5, 5, 5, '', 3): ([0, 6, 7, 8, 9], [0, 3, 5, 7, 9]),
    (13, 7, 6, 5, 6, '', 3): ([0, 2, 7, 8, 9, 10], [0, 2, 3, 5, 7, 9]),
    (13, 8, 4, 5, 4, '', 3): ([0, 6, 7, 8, 9], [0, 3, 5, 7, 9]),
    (13, 8, 5, 5, 5, '', 3): ([0, 7, 8, 9, 10], [0, 3, 5, 7, 9]),
    (13, 9, 4, 5, 4, '', 3): ([0, 7, 8, 9, 10], [0, 3, 5, 7, 9]),
    (13, 9, 5, 5, 5, '', 3): ([0, 8, 9, 10, 11], [0, 3, 5, 7, 9]),
    (13, 9, 6, 5, 6, '', 3): ([0, 2, 9, 10, 11, 12], [0, 2, 3, 5, 7, 9]),
    (13, 7, 7, 5, 3, '', 3): ([0, 1, 2, 3, 4, 8, 9, 10, 11], [0, 2, 3, 5, 7, 9, 12, 15, 16]),
    (13, 7, 7, 5, 4, '3', 3): ([0, 2, 6, 8, 9, 10, 15, 16, 17, 18, 19, 20, 21, 26, 27, 28, 29], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 28, 31, 33, 34, 35, 36]),
    (13, 7, 7, 5, 5, '33', 3): ([0, 2, 5, 6, 20, 25, 26, 28, 35, 36, 37, 38, 43, 44, 45, 46], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 29, 32, 37, 55]),
    (13, 8, 6, 4, 3, '', 3): ([0, 1, 2, 4, 9, 10, 11], [0, 2, 3, 5, 7, 14, 15]),
    (13, 8, 6, 4, 4, '3', 3): ([2, 6, 7, 8, 9, 10, 16, 17, 18, 19, 20, 21, 27, 28, 29], [0, 2, 3, 5, 7, 9, 11, 13, 17, 19, 20, 23, 25, 28, 33]),
    (13, 8, 7, 5, 4, '', 3): ([0, 2, 3, 4, 9, 10, 11, 12], [0, 2, 3, 5, 7, 9, 15, 16]),
    (13, 8, 7, 5, 5, '3', 3): ([2, 6, 9, 10, 17, 18, 19, 20, 21, 22, 23, 29, 30, 31, 32], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 28, 31, 34, 39]),
    (13, 8, 8, 5, 0, '4', 4): ([1, 2, 3, 9, 10, 12, 16, 18, 19, 20, 26, 27, 28, 29, 41, 42, 43, 49, 50, 51, 52], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 40, 42, 43, 44, 45, 46, 47, 48, 49, 50]),
    (13, 8, 8, 5, 0, '5', 5): ([0, 1, 2, 3, 7, 9, 17, 20, 21, 23, 24, 26, 33, 39, 40, 41, 42, 53, 54, 55, 60, 61, 62, 63], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 27, 44, 45, 47, 48, 49, 50, 51, 52, 54, 55, 56, 60]),
    (13, 8, 8, 5, 0, '', 6): ([0, 1, 3, 5, 6, 7, 8, 9, 10], [0, 2, 4, 6, 8, 11, 12, 13, 14]),
    (13, 9, 9, 6, 0, '4', 4): ([0, 1, 2, 3, 10, 11, 12, 14, 20, 21, 22, 23, 24, 31, 33, 34, 35, 49, 50, 51, 58, 59, 60, 61, 62], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62]),
    (13, 9, 9, 6, 0, '5', 5): ([0, 1, 2, 9, 11, 15, 17, 18, 26, 27, 29, 30, 39, 41, 43, 48, 49, 50, 51, 52, 65, 66, 67, 73, 74, 75, 76, 77], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 37, 38, 57, 58, 59, 60, 63, 64, 65, 66, 67, 71]),
    (13, 9, 9, 6, 0, '', 6): ([0, 1, 3, 6, 7, 8, 9, 10, 11, 12], [0, 2, 4, 6, 8, 10, 13, 15, 16, 17]),
    (13, 8, 8, 5, 1, '3', 3): ([1, 2, 4, 9, 10, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 32, 33, 34, 35], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 34, 36, 37, 38, 39, 40, 41, 42]),
    (13, 8, 8, 5, 3, '33', 3): ([2, 4, 6, 9, 14, 16, 18, 35, 36, 37, 38, 44, 46, 47, 48, 55, 56, 57, 58], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 26, 49, 55, 57, 58, 62, 63]),
    (13, 8, 8, 5, 6, '333', 3): ([1, 2, 4, 5, 7, 10, 12, 37, 40, 41, 48, 54, 63, 64, 69, 70, 71, 72], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 28, 29, 32, 62, 68, 73]),
    (13, 8, 8, 5, 4, 'D', 3): ([1, 6, 8, 15, 27, 28, 29, 30, 36, 37, 38, 39, 40, 41, 47, 48, 49, 50, 62, 63, 64, 70, 71, 72, 73], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 26, 29, 30, 31, 32, 35, 46, 50, 51, 53, 54, 55, 58]),
    (13, 8, 8, 5, 4, '33', 3): ([2, 4, 6, 9, 14, 16, 18, 34, 35, 36, 37, 38, 44, 46, 47, 48, 55, 56, 57, 58], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 26, 29, 33, 49, 55, 58, 62, 63]),
    (13, 9, 9, 6, 2, '3', 3): ([1, 2, 9, 10, 11, 12, 13, 14, 15, 22, 24, 25, 26, 27, 28, 29, 30, 37, 38, 39, 40, 41], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 32, 45, 46, 47, 48, 49, 50, 51]),
    (13, 9, 9, 6, 4, '33', 3): ([2, 6, 11, 17, 22, 28, 31, 32, 33, 40, 42, 43, 44, 45, 46, 53, 55, 56, 57, 58, 66, 67, 68, 69, 70], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 60, 66, 70, 72, 73, 74, 75, 79]),
    (13, 9, 9, 6, 4, 'D', 3): ([1, 6, 8, 9, 19, 22, 32, 33, 35, 36, 43, 44, 45, 46, 47, 48, 49, 56, 57, 58, 72, 73, 74, 75, 76, 83, 84, 85, 86, 87], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 34, 35, 36, 40, 41, 47, 51, 56, 61, 65, 68, 69, 70]),
    (13, 9, 9, 6, 7, '333', 3): ([0, 2, 5, 6, 7, 16, 48, 49, 50, 53, 61, 62, 72, 80, 81, 82, 88, 89, 90, 91, 92], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 39, 40, 91, 96]),
    (13, 9, 7, 5, 3, '', 3): ([0, 1, 2, 4, 10, 11, 12, 13], [0, 2, 3, 5, 7, 9, 16, 17]),
    (13, 9, 8, 6, 3, '', 3): ([0, 1, 2, 4, 10, 11, 12, 13, 14], [0, 2, 3, 5, 7, 9, 11, 18, 19]),
    (5, 7, 8, 6, 0, '', 4): ([1, 4, 5, 6, 7, 8, 9, 10, 11], [0, 2, 4, 6, 8, 10, 13, 14, 17]),
    (5, 7, 8, 6, 3, '3', 3): ([2, 6, 7, 8, 9, 10, 14, 16, 17, 18, 19, 20, 23, 26, 27, 29, 30, 31, 32], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 30, 31, 32, 34, 35]),
    (5, 7, 8, 6, 6, '333', 3): ([0, 2, 4, 6, 8, 9, 32, 34, 39, 40, 41, 45, 47, 51, 53, 54, 55, 58, 61, 62], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 40, 41, 42]),
    (5, 6, 7, 6, 0, '', 4): ([1, 3, 4, 5, 6, 7, 8, 9], [0, 2, 4, 6, 8, 10, 13, 15]),
    (5, 6, 7, 6, 4, '3', 3): ([0, 2, 4, 5, 6, 7, 10, 12, 14, 15, 16, 17, 21, 23, 24, 25, 26], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 30, 31, 32]),
    (5, 5, 6, 6, 0, '', 4): ([1, 2, 3, 4, 5, 6, 7], [0, 2, 4, 6, 8, 10, 13]),
    (5, 10, 10, 6, 3, '333', 3): ([1, 2, 4, 8, 9, 20, 21, 27, 40, 50, 60, 61, 62, 63, 64, 65, 74, 75, 84, 85, 86, 87, 95, 98, 99, 107, 110, 111, 112], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 39, 41, 42, 48, 49, 57, 66, 77, 78, 86, 87, 95]),
    (5, 10, 10, 6, 6, '3333', 3): ([2, 4, 5, 6, 12, 15, 29, 47, 72, 73, 87, 88, 89, 90, 98, 99, 100, 107, 108, 109, 114, 117, 118, 122, 127], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 39, 41, 42, 43, 47, 77, 86, 102]),
    (7, 10, 10, 6, 8, '3333', 3): ([0, 1, 2, 4, 6, 14, 47, 70, 73, 87, 88, 91, 98, 99, 100, 106, 107, 108, 116, 117, 118, 123, 126, 127], [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 39, 41, 42, 47, 85, 94, 102]),
    ('split', 5, 2): ([0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 14, 15, 16, 17, 19, 23, 24, 27, 29, 30, 31, 34, 35, 36, 37, 38, 40, 42, 43, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 56, 59, 84, 88, 90, 132, 136, 155, 167, 201, 218, 591, 617, 674, 749, 760], [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 31, 38, 39, 41, 53, 55, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 121, 122, 123, 125, 129, 131, 133, 135, 137, 139, 141, 143, 145, 147]),
    ('split', 7, 6): ([0, 1, 8, 10, 17, 19, 24, 25, 27, 31, 32, 34, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 31, 36, 37, 38, 39, 40, 43, 44, 47, 48, 49, 50, 52, 54]),
    ('split', 9, 10): ([0, 2, 8, 10, 17, 19, 24, 25, 27, 31, 32, 34, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 31, 36, 37, 38, 39, 40, 43, 44, 47, 49, 52, 54, 57]),
    ('split', 11, 10): ([0, 2, 8, 10, 17, 19, 24, 25, 27, 31, 32, 34, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 31, 36, 37, 38, 39, 40, 43, 44, 47, 49, 52, 54, 57]),
    ('split', 13, 10): ([0, 2, 8, 10, 17, 19, 25, 27, 31, 32, 34, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 31, 36, 37, 38, 39, 40, 43, 44, 47, 49, 52, 54]),
}

# fmt: on


# ========================================================================
# Strict-count and moment multipliers. Identical witnesses refer to W above.
# ========================================================================

# fmt: off
DATA = {
('f', 5, 9, 3, 3): (100000000000000000000000,{
    ('MC', 1): 12770179089712308578177398079488,
    ('MC', 2): -4089612717474502097761533427712,
    ('MC', 3): 184025265050992304959332024320,
    ('MC', 4): 11719433499724048327023525888,
    ('MC', 5): 6541475314990842383609888768,
    ('MC', 6): -815848653754059681595129856,
    ('MC', 7): -781523855235441491246579712,
    ('MC', 9): 1553616794134268088401526784,
    ('ME', 1, 1): 87111385258647586380709888,
    ('ME', 1, 2): 92376921958436340011892736,
    ('ME', 1, 3): 99852312632226993393369088,
    ('ME', 1, 4): 78350812439502438455574528,
    ('ME', 1, 5): 51366794126859209791242240,
    ('ME', 1, 6): 24728297903105833997172736,
    ('ME', 1, 8): -22351684316842214236880896,
    ('ME', 1, 9): -39137340348754196370030592,
    ('ME', 2, 3): 7910643680191543139893248,
    ('ME', 2, 4): 11037890547068405442150400,
    ('ME', 2, 5): 10898375907297107751469056,
    ('ME', 2, 6): 9042810824150352031383552,
    ('ME', 2, 7): 6069161411244316669509632,
    ('ME', 2, 8): 2263909821306276683972608,
    ('ME', 2, 9): -1309885994633508757176320,
    ('ME', 3, 4): 22732670707078294142976,
    ('ME', 3, 7): 22059053252523052761088,
    ('ME', 4, 5): 1392464161613430652928,
    (0, 'pair', 1, 2): 604367136909634966432507756544,
    (0, 'pair', 1, 3): 906550705364451499670715236352,
    (0, 'pair', 1, 4): 2647079659512920723605113798656,
    (0, 'pair', 1, 5): 5748697917873067049384069300224,
    (0, 'pair', 1, 6): 4307624578051266342988095160320,
    (0, 'pair', 1, 7): 3615908285652071637862741704704,
    (0, 'pair', 1, 8): -302183568454817412847509700608,
    (0, 'pair', 2, 1): -26195835993043499336655871934464,
    (0, 'pair', 2, 2): -2601603234984210341022744444928,
    (0, 'pair', 2, 3): -18966963965759285068498309480448,
    (0, 'pair', 2, 4): -2726755947043857253465227001856,
    (0, 'pair', 2, 5): -5854528074797712655746938699776,
    (0, 'pair', 2, 6): -7685550250762577181052311175168,
    (0, 'pair', 2, 7): -5678175762642296170133493645312,
    (0, 'pair', 2, 8): -3614436013642106571128827805696,
    (0, 'contain', 3): 19979796744417195935303181795328,
    (0, 'dis', 3): 831903214606647004772628955136,
    (0, 'inc', 4): 359586346423412662500652482560,
    (0, 'contain', 4): 7191726928468265916387001630720,
    (0, 'dis', 6): 382167604064939997052136325120,
    (0, 'inc', 7): 174628799722962218271255822336,
    (0, 'contain', 7): 299184641272354432783128461312,
    (0, 'contain', 8): 2598469062979684652252162686976,
    (0, 'link', 0): 3312252445187288982359457660928,
    (0, 'link', 1): 9163584735542583711405176782848,
    (1, 'pair', 1, 5): 3443199138175506495160354603008,
    (1, 'pair', 1, 6): -3456449084231549856915392561152,
    (1, 'pair', 1, 7): -9413914642838465346076030271488,
    (1, 'pair', 1, 8): -17560502514518316726895085879296,
    (1, 'pair', 1, 9): -24460150736925369138321159094272,
    (1, 'pair', 2, 4): 21558379974742978090005436563456,
    (1, 'pair', 2, 5): 21285890443939664117639698972672,
    (1, 'pair', 2, 6): 17661739890918655900556466323456,
    (1, 'pair', 2, 7): 11853830881336554857339033747456,
    (1, 'pair', 2, 8): 4421698869738822207851271815168,
    (1, 'pair', 2, 9): -2558371083268571684263648296960,
    (1, 'contain', 6): 3524591205732364527522893791232,
    (1, 'conv', 7, 7): 2189122313072937580508278161408,
    (1, 'contain', 8): 680886369928334913818178093056,
    (1, 'link', 0): 1426736974762520315254229958656,
    (1, 'link', 1): -29614821197883800898968324407296,
    'consistent': 219195010998988798889971742146560,
    'cap': 317675901001011120045234965184512,
}),
('f', 7, 10, 2, 4): (100000000000000000000000,{
    ('MC', 1): 1346100246296368092688702892413026304,
    ('MC', 2): -1430294885496505319815264742670336,
    ('MC', 3): 456290282372090695935109497880576,
    ('MC', 4): 18967288274920729513561992200192,
    ('MC', 5): 887444751760109656510367268864,
    ('MC', 6): 231053986709874138331117256704,
    ('MC', 7): 47951550150894045546038689792,
    ('MC', 8): -24171063534248187394267283456,
    ('MC', 9): -29870833938387092327819640832,
    ('MC', 10): 9940315989794270475567759360,
    ('ME', 1, 2): 1650084979777653453497565184,
    ('ME', 1, 3): 2799720202032223492402839552,
    ('ME', 1, 4): 2492112851563233137469161472,
    ('ME', 1, 5): 1477579945380467627857543168,
    ('ME', 1, 7): -1764992791309426476669992960,
    ('ME', 1, 8): -3678019183350963375865593856,
    ('ME', 1, 9): -5630515490892429710891941888,
    ('ME', 1, 10): -7540661610639713566153768960,
    ('ME', 2, 3): 273535573515417161188769792,
    ('ME', 2, 4): 417976351271739391718981632,
    ('ME', 2, 5): 466927493908540504403869696,
    ('ME', 2, 6): 451851168256936645108957184,
    ('ME', 2, 7): 391858635002231401935273984,
    ('ME', 2, 8): 302450076476829970921947136,
    ('ME', 2, 9): 195653022219050535230636032,
    ('ME', 2, 10): 80593330087643855208841216,
    ('ME', 3, 4): 362045758395663349972992,
    ('ME', 4, 4): 58936422958073890471936,
    ('ME', 4, 7): 1027780490594192457728,
    (0, 'pair', 1, 2): 37888665131868339477791001697845248,
    (0, 'pair', 1, 3): -12269427541718583206972644095164416,
    (0, 'pair', 1, 4): -7043971837501503999818029332430848,
    (0, 'pair', 1, 5): 35252577751779459810304263465205760,
    (0, 'pair', 1, 6): 51874289443964923604643937477722112,
    (0, 'pair', 1, 7): 3587542215694236403993780783415296,
    (0, 'pair', 1, 9): -84868238869812846789152353818771456,
    (0, 'pair', 1, 10): -143539147088051109009494983263125504,
    (0, 'pair', 2, 1): -208989417998159213152043696201400320,
    (0, 'pair', 2, 2): -17534362537936551689861059263332352,
    (0, 'pair', 2, 3): -180288819149846767601551740149694464,
    (0, 'pair', 2, 4): 50984217032879801836569791710625792,
    (0, 'pair', 2, 5): 26378255151379958831723403783700480,
    (0, 'pair', 2, 6): 12526163714651502261917097398370304,
    (0, 'pair', 2, 7): 2968667940299284930678892781371392,
    (0, 'pair', 2, 8): -3665906707076930702788233938337792,
    (0, 'pair', 2, 9): -4720600003942882266159241272229888,
    (0, 'contain', 3): 535001119682566162757292648803860480,
    (0, 'inc', 4): 13349743276132894932603308009848832,
    (0, 'contain', 4): 217210924275302865884208348694315008,
    (0, 'dis', 4): 18535546942531943454405343624298496,
    (0, 'inc', 6): 16212474968962482871998778691289088,
    (0, 'dis', 6): 4130467239942827370101627001241600,
    (0, 'inc', 7): 10873108136392773974574546747916288,
    (0, 'contain', 7): 3414488305966100216027663694823424,
    (0, 'dis', 7): 38517633595488451116952687984246784,
    (0, 'inc', 8): 15409853492614360213558486852698112,
    (0, 'conv', 8, 8): 29835748269464462872561757401907200,
    (0, 'inc', 9): 8946196098031682071658352538025984,
    (0, 'inc', 10): 4689788325706018644937136050012160,
    (0, 'link', 0): 62235629307740278182958588160376832,
    (0, 'link', 1): 14424019150932585242979770830946304,
    (1, 'pair', 1, 5): -68296862952739168841699939116384256,
    (1, 'pair', 1, 6): -139405821026387683500452704159793152,
    (1, 'pair', 1, 7): -239391965657772524004306802276564992,
    (1, 'pair', 1, 8): -305263681274559528552358875058143232,
    (1, 'pair', 1, 9): -447864253695115747284799368074362880,
    (1, 'pair', 1, 10): -547850398326500716915861982157996032,
    (1, 'pair', 2, 4): 118067973901596053209621221263540224,
    (1, 'pair', 2, 5): 131895460106760945773787341987512320,
    (1, 'pair', 2, 6): 127636771264319088274966161211260928,
    (1, 'pair', 2, 7): 110690365495055433951155217284202496,
    (1, 'pair', 2, 8): 85434660662861569539687844627349504,
    (1, 'pair', 2, 9): 55267136168928824406645246749835264,
    (1, 'pair', 2, 10): 22765620984246391151128652514590720,
    (1, 'contain', 5): 88485014992237529734493782711205888,
    (1, 'inc', 8): 6074736617557934514770725564317696,
    (1, 'link', 0): 75893356755010059861541345581596672,
    (1, 'link', 1): -228415683493757594932154166293823488,
    'int': 354916556464314884377411705131499520,
    'consistent': 1112543101951700158536524271963865088,
    'cap': 10736118509363498729160023021862256640,
}),
('f', 7, 11, 3, 5): (100000000000000000000000,{
    ('MC', 3): 14337426627623891441560476633268224,
    ('MC', 4): 448953484307950537457874260459520,
    ('MC', 5): 12495671348409936082858022010880,
    ('MC', 6): 1697536306051120399179877187584,
    ('MC', 7): 758601979001202080771374841856,
    ('MC', 8): 92935088998460534647955652608,
    ('MC', 9): -119416498866842818419970015232,
    ('MC', 10): -122406345110749041476744773632,
    ('MC', 11): 64390455873381162671822340096,
    ('ME', 1, 2): 8420212079277388021519876096,
    ('ME', 1, 3): 13406313020293546603398037504,
    ('ME', 1, 4): 13604491875447127060261109760,
    ('ME', 1, 5): 10901716978589674164017168384,
    ('ME', 1, 6): 6147947203514723942512197632,
    ('ME', 1, 8): -6984109778854916423778566144,
    ('ME', 1, 9): -14314933837208453854791729152,
    ('ME', 1, 10): -21558363857945872530099142656,
    ('ME', 1, 11): -28309434780537513498617315328,
    ('ME', 2, 2): 1507995422952857869320454144,
    ('ME', 2, 3): 2952564218907902950990938112,
    ('ME', 2, 4): 3685785473891934009554894848,
    ('ME', 2, 5): 3883453320009000545392001024,
    ('ME', 2, 6): 3705254061923632919428988928,
    ('ME', 2, 7): 3261796299029426708175388672,
    ('ME', 2, 8): 2635201881639203803425144832,
    ('ME', 2, 9): 1885592064195554778053345280,
    ('ME', 2, 10): 1053298906457383287419568128,
    ('ME', 2, 11): 164454790575785881905397760,
    ('ME', 3, 4): 1430260502271066114097152,
    ('ME', 3, 5): 620329156851873947320320,
    ('ME', 3, 8): 218510301476177137631232,
    ('ME', 3, 9): 289147955007139686121472,
    ('ME', 4, 7): 3008821491539280134144,
    (0, 'pair', 1, 2): 2983898437702653631897954256519430144,
    (0, 'pair', 1, 3): 1381924661933847822218591403365105664,
    (0, 'pair', 1, 4): 3419907409882966318764095357528834048,
    (0, 'pair', 1, 5): 1430254048684231004848692170529439744,
    (0, 'pair', 1, 6): 1375997124561920924507871259851227136,
    (0, 'pair', 1, 7): -470069180526130258079130628086824960,
    (0, 'pair', 1, 9): -2731331190360751164716354379788058624,
    (0, 'pair', 1, 10): -5686332421148576334241130549702819840,
    (0, 'pair', 1, 11): -7392923661658313281802090985690234880,
    (0, 'pair', 2, 1): -6551012050075378489882005438952636416,
    (0, 'pair', 2, 2): -36636563118649665607847236673208320,
    (0, 'pair', 2, 3): -6008828760824685853357713912900878336,
    (0, 'pair', 2, 4): 2273772690554600214184671179417059328,
    (0, 'pair', 2, 5): 896659494756234743552022378901929984,
    (0, 'pair', 2, 6): 566587536803124388712921947678179328,
    (0, 'pair', 2, 7): 313460227115611745749562388962607104,
    (0, 'pair', 2, 8): -11163955514537336304681530400178176,
    (0, 'pair', 2, 9): -141352059054550527660197679621734400,
    (0, 'pair', 2, 10): -70245365889000777054719132389343232,
    (0, 'pair', 2, 11): 200846278736341030978500608651165696,
    (0, 'contain', 3): 18787693213972848266757069800954920960,
    (0, 'inc', 4): 909989130929481961999932239887990784,
    (0, 'contain', 4): 8011509806753948308569489530524008448,
    (0, 'conv', 4, 6): 1274612735694998649364178408235335680,
    (0, 'conv', 4, 7): 4651891289676071440614693098429087744,
    (0, 'inc', 5): 453545818396015364321918722387214336,
    (0, 'inc', 6): 415455098039256379363663567388672000,
    (0, 'inc', 7): 78300175551064167750437228899205120,
    (0, 'dis', 7): 1948652615960744888279781334809837568,
    (0, 'inc', 8): 323375291793986797128059566182891520,
    (0, 'dis', 8): 648387988045979709443439067958083584,
    (0, 'conv', 8, 6): 368905136823297897197131624897052672,
    (0, 'conv', 8, 7): 1570800812454620871771111225282265088,
    (0, 'inc', 9): 161960546639994387017342982840909824,
    (0, 'conv', 9, 8): 1295684373119954948564791273050865664,
    (0, 'inc', 10): 10461746474093830905335623742128128,
    (0, 'link', 0): 1873065420394149176462456822651944960,
    (0, 'link', 1): 796354420363417015800007156341669888,
    (1, 'pair', 1, 5): -671368281393711026924035734732013568,
    (1, 'pair', 1, 6): -1844367574590210362165628858296958976,
    (1, 'pair', 1, 7): -3680282968545318336042899019206230016,
    (1, 'pair', 1, 8): -6645507107227857677832464264738111488,
    (1, 'pair', 1, 9): -9633029241982436602325931358429380608,
    (1, 'pair', 1, 10): -12651129232667004565213936216998674432,
    (1, 'pair', 1, 11): -15899560059244935706021427125162082304,
    (1, 'pair', 2, 4): 7288002186487449080118917671027736576,
    (1, 'pair', 2, 5): 7678856104845933801534665498738819072,
    (1, 'pair', 2, 6): 7326497946250976336679626557181919232,
    (1, 'pair', 2, 7): 6449637052289308541778850994165121024,
    (1, 'pair', 2, 8): 5210655153769119122149579016577744896,
    (1, 'pair', 2, 9): 3728431614922443596674131925015724032,
    (1, 'pair', 2, 10): 2082716096110839760021708453756010496,
    (1, 'pair', 2, 11): 325180855419965837182689342331551744,
    (1, 'contain', 5): 3828760952772419478859327314782584832,
    (1, 'dis', 6): 2108241170951942386946046137041158144,
    (1, 'conv', 6, 9): 662916100758612475558444368931061760,
    (1, 'conv', 8, 9): 880674346729203250246168049717608448,
    (1, 'inc', 9): 22413181701813193659194207608242176,
    (1, 'inc', 10): 40458098270769880820744162941861888,
    (1, 'link', 0): 1523705223457568168283501623372677120,
    (1, 'link', 1): -9418098008306769539519335465155035136,
    'int': 12515488528152115697673347363952918528,
    'consistent': 17330764789386416438587116149769502720,
    'cap': 409221053217960783068307880461249544192,
}),
('f', 7, 12, 4, 6): (100000000000000000000000,{
    ('MC', 1): 1894866856840703113542621957907648872448,
    ('MC', 3): 467436246274628372371373772020645888,
    ('MC', 4): 11055025916299447239595932654764032,
    ('MC', 5): 535989325792852056167901810393088,
    ('MC', 6): 26973770008073680752246714793984,
    ('MC', 7): 8278914897543150937383423180800,
    ('MC', 8): 3411934016537439538875702706176,
    ('MC', 9): 301555032198020558152510996480,
    ('MC', 10): -1024588373889429446583887331328,
    ('MC', 11): -848681295147026856608981319680,
    ('MC', 12): 836715048444106231212775833600,
    ('T', 12): 94544621310304661317623310206277517312,
    ('ME', 1, 2): 52599230427041981754591150080,
    ('ME', 1, 3): 100607433483397741881426182144,
    ('ME', 1, 4): 111648455511885609122710683648,
    ('ME', 1, 5): 103420173538171679245741326336,
    ('ME', 1, 6): 79966309664248668534731702272,
    ('ME', 1, 7): 44572835417651926332396797952,
    ('ME', 1, 9): -51383385197861310706973933568,
    ('ME', 1, 10): -107511092116157163860526104576,
    ('ME', 1, 11): -166546091227823946580245872640,
    ('ME', 1, 12): -226840463193445108918847012864,
    ('ME', 2, 3): 8236502178653723552007585792,
    ('ME', 2, 4): 13021190360540876069459197952,
    ('ME', 2, 5): 15224133190176682029434798080,
    ('ME', 2, 6): 15542824673527807517009117184,
    ('ME', 2, 7): 14491993566780434654288674816,
    ('ME', 2, 8): 12455342844380923779197435904,
    ('ME', 2, 9): 9717754031271607705735790592,
    ('ME', 2, 10): 6486998718928609250711175168,
    ('ME', 2, 11): 2914293373333778069127692288,
    ('ME', 2, 12): -893398692562406471681179648,
    ('ME', 3, 4): 1513239878012234369073152,
    ('ME', 3, 5): 585543243740079284289536,
    ('ME', 3, 8): 15563529098437546999808,
    ('ME', 3, 11): 295028881782861700530176,
    ('ME', 4, 7): 6463791095215123595264,
    ('ME', 4, 9): 6620574984640357466112,
    ('ME', 7, 7): 269727817967456059392,
    (0, 'pair', 1, 2): 32383301663452729196887070916789403648,
    (0, 'pair', 1, 3): 7203499527005505758448377249994375168,
    (0, 'pair', 1, 4): 132124003759428022632646350959200436224,
    (0, 'pair', 1, 5): 80377431588687054806565849289724002304,
    (0, 'pair', 1, 6): 109990746303329884428551479617858306048,
    (0, 'pair', 1, 7): 74585931111434989350698229808767172608,
    (0, 'pair', 1, 8): -22499416966151861666212156942036500480,
    (0, 'pair', 1, 9): 6743570983749716659251916831610372096,
    (0, 'pair', 1, 11): -28668696695887968463626707857196449792,
    (0, 'pair', 1, 12): -53848498832335224958630781611507974144,
    (0, 'pair', 2, 1): -191315581039645617081958664614478610432,
    (0, 'pair', 2, 2): 63299808390185470865061863153689690112,
    (0, 'pair', 2, 3): -156109416249474142965067958772618493952,
    (0, 'pair', 2, 4): 138454565167891762222382561972241563648,
    (0, 'pair', 2, 5): 78386713217050066236033686785453195264,
    (0, 'pair', 2, 6): 73463246498709778648454801508737744896,
    (0, 'pair', 2, 7): 45366108938308647768311254104164794368,
    (0, 'pair', 2, 8): 23549525804274987196070261732157685760,
    (0, 'pair', 2, 9): 1326587992988768119994972090312687616,
    (0, 'pair', 2, 10): -2625179930675200292432002894857764864,
    (0, 'pair', 2, 11): -6718791394937682477347625336808931328,
    (0, 'pair', 2, 12): -4815734517335331679109526718907416576,
    (0, 'contain', 3): 690414419981252949893940975024218308608,
    (0, 'inc', 4): 37525076592217440981117270431056789504,
    (0, 'contain', 4): 292660924539763560882466336072720711680,
    (0, 'conv', 4, 7): 260781643190137834997289253152707575808,
    (0, 'inc', 5): 24706707266915075458997120689959337984,
    (0, 'dis', 5): 23723122052966888923355328666369261568,
    (0, 'conv', 5, 7): 59944838623099792141556269770466131968,
    (0, 'inc', 6): 27248385683372330830543232407701553152,
    (0, 'conv', 6, 7): 77094566763998918605924839441634951168,
    (0, 'inc', 7): 16884982133676473529480672328351219712,
    (0, 'conv', 7, 7): 76271163347573219368026210765255999488,
    (0, 'dis', 8): 58591379045801419625501406768626925568,
    (0, 'inc', 9): 1828079382412218073034133525195915264,
    (0, 'dis', 9): 41773304102729985782562029658664075264,
    (0, 'conv', 9, 7): 26825967509473224028563267013880840192,
    (0, 'inc', 10): 3488894559440745615483824549107073024,
    (0, 'contain', 11): 1147482979045670243985866176533102592,
    (0, 'link', 0): 27082859014049586632888809817515229184,
    (0, 'link', 1): 23843254272444248091361667653681807360,
    (1, 'pair', 1, 5): 52000872509462034525789460542781390848,
    (1, 'pair', 1, 6): 62602324543275428980662650515165806592,
    (1, 'pair', 1, 7): -41139756886949345400681829346727428096,
    (1, 'pair', 1, 8): -81943598002550343822072287314768297984,
    (1, 'pair', 1, 9): -157164382837816508399501036458453499904,
    (1, 'pair', 1, 10): -246101811416676184983641356193499185152,
    (1, 'pair', 1, 11): -344689518251475177429377047932732178432,
    (1, 'pair', 1, 12): -447930244981419626906517752855773839360,
    (1, 'pair', 2, 4): 180230035479139019686041980069751029760,
    (1, 'pair', 2, 5): 210721599871511795755041825128152301568,
    (1, 'pair', 2, 6): 215132700221087425291254566444542722048,
    (1, 'pair', 2, 7): 200587845072852415249662641427009503232,
    (1, 'pair', 2, 8): 172397977495996617789266499475016253440,
    (1, 'pair', 2, 9): 134506224495505841880779826169768837120,
    (1, 'pair', 2, 10): 89788412341209967476299304727507632128,
    (1, 'pair', 2, 11): 40337571568283940521846865675874729984,
    (1, 'pair', 2, 12): -12365787888754171385310775139916316672,
    (1, 'contain', 5): 153303347744987278149099885645296304128,
    (1, 'inc', 6): 11369138205608592813567516628626702336,
    (1, 'contain', 6): 23630616202239229175317036009084944384,
    (1, 'inc', 7): 2837330305628352897151098360413814784,
    (1, 'contain', 7): 50405994648799599137357064804535107584,
    (1, 'dis', 7): 100532436348189803470880552997292605440,
    (1, 'conv', 7, 10): 37198824638177473728856499093139095552,
    (1, 'inc', 9): 3212963110038561335564178325904556032,
    (1, 'inc', 10): 2354388759413601818469139062588440576,
    (1, 'inc', 11): 289529626796228777905370131645595648,
    (1, 'link', 0): 51434093368575223339806595360871153664,
    (1, 'link', 1): -248921694282946593271519303469707034624,
    'int': 455863350749257392623763213505945141248,
    'cap': 15355865448264497567198882736578022604800,
}),
('f', 7, 13, 5, 3): (100000000000000000000000,{
    ('MC', 1): 246797805598802211053670686193914589741056,
    ('MC', 3): 15228791338422654294979137548161384448,
    ('MC', 4): 333610044311130308506265776453320704,
    ('MC', 5): 15941841539191112915865398704865280,
    ('MC', 6): 397568522718323807483998528077824,
    ('MC', 7): 89117032416313485065859006201856,
    ('MC', 8): 42254031560040125605406618681344,
    ('MC', 9): 18447428370038788261045644296192,
    ('MC', 10): 2545035433973925992766390665216,
    ('MC', 11): -5401319037110899734894570635264,
    ('MC', 12): -5991807627416048816116656504832,
    ('MC', 13): 737786992982728152868286627840,
    ('ME', 1, 2): 534480510976243975335928922112,
    ('ME', 1, 3): 972766823517779766807231463424,
    ('ME', 1, 4): 1159418671129418208142086373376,
    ('ME', 1, 5): 1182200388202392450315386355712,
    ('ME', 1, 6): 1062040553234855012743906328576,
    ('ME', 1, 7): 815931969909244315915482300416,
    ('ME', 1, 8): 457967403091213706924260327424,
    ('ME', 1, 10): -547863157647222600960665714688,
    ('ME', 1, 11): -1176865980953435332966835290112,
    ('ME', 1, 12): -1879294714620626074109730619392,
    ('ME', 1, 13): -2648212356384453210525006823424,
    ('ME', 2, 3): 40264568889265347922034163712,
    ('ME', 2, 4): 63585686641599759323381104640,
    ('ME', 2, 5): 73976457951718624370723127296,
    ('ME', 2, 6): 74655702133122928112513843200,
    ('ME', 2, 7): 68064013939107018107432992768,
    ('ME', 2, 8): 56061901798692569874104844288,
    ('ME', 2, 9): 40058946765348453485851443200,
    ('ME', 2, 10): 21110717280271299229303963648,
    ('ME', 2, 12): -22697949180057855153982668800,
    ('ME', 2, 13): -46555485333694801544256421888,
    ('ME', 3, 4): 2910109511405193446555648,
    ('ME', 3, 7): 2600183801791480288247808,
    ('ME', 3, 8): 4511722128875339556847616,
    ('ME', 3, 9): 4079839604374842390872064,
    ('ME', 3, 10): 1837260083299012669603840,
    ('ME', 4, 5): 23566797389976689442816,
    ('ME', 4, 9): 5752029928726185639936,
    ('ME', 5, 10): 81550885103371665408,
    ('ME', 7, 7): 157546957367805476864,
    (0, 'pair', 1, 2): 6147935113257322983598909606622878760960,
    (0, 'pair', 1, 3): 5399852011473380492439754009442005286912,
    (0, 'pair', 1, 4): 7861921284481581819305397316253527310336,
    (0, 'pair', 1, 5): 14082563844278231778685164262610423513088,
    (0, 'pair', 1, 6): 13023449054588477528937402776156630941696,
    (0, 'pair', 1, 7): 11711583000435438740923576073201398054912,
    (0, 'pair', 1, 8): 10493077503962029208849970311917004128256,
    (0, 'pair', 1, 9): 7282495071201496782072719016158700765184,
    (0, 'pair', 1, 10): 7122722525227930902131672222601930866688,
    (0, 'pair', 1, 11): 4903622701468114123255627051082870423552,
    (0, 'pair', 1, 12): 3407493150385391873645746642722930819072,
    (0, 'pair', 1, 13): 2570021215684094627595108579689302589440,
    (0, 'pair', 2, 1): 2623643243938953899359962512497441767424,
    (0, 'pair', 2, 2): 10727561173736344520424747877312134905856,
    (0, 'pair', 2, 3): 1977352116991890165745225763034165673984,
    (0, 'pair', 2, 4): 11749588927852869156143471162947962667008,
    (0, 'pair', 2, 5): 9413595501533463368465648196921564594176,
    (0, 'pair', 2, 6): 7648105664146911735627070590667716558848,
    (0, 'pair', 2, 7): 5722934761780156055267844094287885107200,
    (0, 'pair', 2, 8): 4003235565700041387259180177140916158464,
    (0, 'pair', 2, 9): 2469466624819634450406403152878751449088,
    (0, 'pair', 2, 10): 1132019051025477264572591013510294536192,
    (0, 'pair', 2, 11): -9402227325217344117311864681776807936,
    (0, 'pair', 2, 12): -954270653634275363338203225408015433728,
    (0, 'pair', 2, 13): -1702353755418216947802994111617007878144,
    (0, 'contain', 3): 25046678258756893783805720723440195862528,
    (0, 'conv', 3, 8): 380200387600204704338803371218843992064,
    (0, 'inc', 4): 802538093698035803390472274169452036096,
    (0, 'contain', 4): 10330219718844816938209951259969869316096,
    (0, 'dis', 4): 2402189347617533751487648734066918817792,
    (0, 'conv', 4, 8): 1177928202517493368179055947188254277632,
    (0, 'inc', 5): 1088753961611708058388150586426578173952,
    (0, 'conv', 5, 8): 6908385856702787942705229158618717224960,
    (0, 'inc', 6): 1644641058077820348687246054833149444096,
    (0, 'contain', 6): 2007726378767663861749368045350894436352,
    (0, 'conv', 6, 8): 4507869440069946833974196547428359864320,
    (0, 'inc', 7): 1114689173729604760185052475082999332864,
    (0, 'conv', 7, 8): 3158557090500980596353292070411630018560,
    (0, 'inc', 8): 875424810848077490157548505041236656128,
    (0, 'dis', 8): 339681225365751508617935875424435306496,
    (0, 'conv', 8, 8): 837997825912223068144720682862352793600,
    (0, 'conv', 8, 9): 1789421061144286565059682946342323224576,
    (0, 'inc', 9): 218576507281008062235470502831014805504,
    (0, 'dis', 9): 2385823098338211291721521585161989259264,
    (0, 'conv', 9, 9): 1916559926084007479524970341709524238336,
    (0, 'inc', 10): 315832708081283231649858307369818128384,
    (0, 'dis', 10): 911302098345591536236951471199191302144,
    (0, 'conv', 10, 9): 2535710671124824518253117631847464960000,
    (0, 'inc', 11): 153391850803359695440970954674871992320,
    (0, 'conv', 11, 10): 684043431412776725737295401693615226880,
    (0, 'inc', 12): 7449069409779728583980979497782476800,
    (0, 'link', 1): -4206232230585831440582578178780169240576,
    (1, 'pair', 1, 5): 18686129823869647311269528786514261049344,
    (1, 'pair', 1, 6): 14174034387471904043066499483875921625088,
    (1, 'pair', 1, 7): 10394622969581282724706228552581347540992,
    (1, 'pair', 1, 8): 6615211551690661406345957621286773456896,
    (1, 'pair', 1, 9): 2103116115292915720291289089390084620288,
    (1, 'pair', 1, 10): -3557453016670420981441569836595077447680,
    (1, 'pair', 1, 11): -9151595670471315791666545649714330599424,
    (1, 'pair', 1, 12): -15105116682189188499243483096440331304960,
    (1, 'pair', 1, 13): -21381889546473269298237140709414522585088,
    (1, 'pair', 2, 4): 6160754254754200403138977708561636786176,
    (1, 'pair', 2, 5): 7167505804357063352433951063584834322432,
    (1, 'pair', 2, 6): 7233317100918038033115431346285416808448,
    (1, 'pair', 2, 7): 6594654954888332541961090930028723568640,
    (1, 'pair', 2, 8): 5431782186809736453083931514803429834752,
    (1, 'pair', 2, 9): 3881271710041305139598316250560834043904,
    (1, 'pair', 2, 10): 2045396506267440327710213255508025933824,
    (1, 'pair', 2, 12): -2199181834324183040141489106236263628800,
    (1, 'pair', 2, 13): -4510714902999289984792935236416502235136,
    (1, 'contain', 5): 6337670167003985585967642858223835283456,
    (1, 'contain', 6): 1084866449321599253085098945032201699328,
    (1, 'conv', 6, 11): 993621837758494876766965977325596835840,
    (1, 'dis', 7): 2495632060942555861067977514957387333632,
    (1, 'dis', 8): 1762948042435436026845403469214677729280,
    (1, 'inc', 12): 68467081368973032394750202753084030976,
    (1, 'link', 0): 3963510410158068421388072894127960752128,
    (1, 'link', 1): -13355350909113379146320312522731725783040,
    'int': 16524402106858696930149672998951419117568,
    'consistent': 35366537366507470888289605851442202017792,
    'cap': 517444618771014489887902957250533600002048,
}),
('f', 7, 9, 1, 3): (100000000000000000000000,{
    ('MC', 1): 25481272690560925314748081837703168,
    ('MC', 3): 15576329979146172379992076320768,
    ('MC', 4): 394994879262550856781883506688,
    ('MC', 5): 102853374802121797354574053376,
    ('MC', 6): 12443532440459068048333078528,
    ('MC', 7): -2588750572669326724824039424,
    ('MC', 8): -5251462316927002618017873920,
    ('MC', 9): -1027652481544867327655280640,
    ('ME', 1, 2): 474256910044182604534513664,
    ('ME', 1, 3): 826673030761427378565545984,
    ('ME', 1, 4): 881190581656434704673406976,
    ('ME', 1, 5): 779921489111080766713888768,
    ('ME', 1, 6): 578088667929343377822187520,
    ('ME', 1, 7): 309444519270818880216367104,
    ('ME', 1, 9): -323314117012249106270126080,
    ('ME', 2, 3): 46236470952995787139710976,
    ('ME', 2, 4): 65003589753298052311941120,
    ('ME', 2, 5): 62418944096867155869433856,
    ('ME', 2, 6): 48458266635531729290395648,
    ('ME', 2, 7): 27766894843393001207627776,
    ('ME', 2, 8): 3060149359484129517764608,
    ('ME', 2, 9): -22382139585123186278137856,
    ('ME', 3, 4): 358817583440606904975360,
    ('ME', 3, 5): 164915500435181611778048,
    ('ME', 4, 7): 2434097887692701302784,
    (0, 'pair', 1, 2): 552218151504672894305068747063296,
    (0, 'pair', 1, 3): 46646993247115479637601875394560,
    (0, 'pair', 1, 4): 409666348582874933056647152533504,
    (0, 'pair', 1, 5): 979302109017547019901313197539328,
    (0, 'pair', 1, 6): 1442550796325979936427165530193920,
    (0, 'pair', 1, 7): 1106207983833791978572285434920960,
    (0, 'pair', 1, 9): -566012896140973109573476933435392,
    (0, 'pair', 2, 1): -5134482212237224350096978264195072,
    (0, 'pair', 2, 2): -457695184790325787468018795675648,
    (0, 'pair', 2, 3): -4920204520280486386242280679800832,
    (0, 'pair', 2, 4): 1482349101943292651197129079914496,
    (0, 'pair', 2, 5): 786084365620914575364925832560640,
    (0, 'pair', 2, 6): 59236531153087269353584655859712,
    (0, 'pair', 2, 7): 75403164494100293985503079825408,
    (0, 'pair', 2, 8): -137240112906886252619980244779008,
    (0, 'pair', 2, 9): -185363768950534453591910454919168,
    (0, 'inc', 2): 270526006402983782601223940603904,
    (0, 'inc', 3): 332688394652652127091769045155840,
    (0, 'contain', 3): 15183415944071431666320130686582784,
    (0, 'inc', 4): 332688394652653784416431917498368,
    (0, 'contain', 4): 5876496812051972850427112206630912,
    (0, 'contain', 5): 704439924987084373021245980016640,
    (0, 'dis', 5): 590990114913690804826970089586688,
    (0, 'dis', 6): 490760782941017305691366015107072,
    (0, 'conv', 6, 5): 321532437175647452562012030107648,
    (0, 'inc', 7): 38278347274797501267234793717760,
    (0, 'conv', 7, 7): 546243521635258223383485490397184,
    (0, 'link', 0): 828414244141358661910555405582336,
    (0, 'link', 1): 871883939086473181436896608256000,
    (1, 'pair', 1, 5): 1634551648177680222997695898320896,
    (1, 'pair', 1, 6): 861459613892116227689155825500160,
    (1, 'pair', 1, 7): -501637969451335304385353652109312,
    (1, 'pair', 1, 8): -3438129201965008286992698693386240,
    (1, 'pair', 1, 9): -5358725450569153658843703701143552,
    (1, 'pair', 2, 4): 2623129314493816760070391960961024,
    (1, 'pair', 2, 5): 2518829539439947013030845979033600,
    (1, 'pair', 2, 6): 1955465847711459941519047010549760,
    (1, 'pair', 2, 7): 1120494362120607814932593993842688,
    (1, 'pair', 2, 8): 123488064613924299900259674357760,
    (1, 'pair', 2, 9): -903200064637204076107329039237120,
    (1, 'contain', 5): 1626928667029819283412381830479872,
    (1, 'inc', 6): 229500842863716729271335425933312,
    (1, 'contain', 6): 692856395859948345436050385010688,
    (1, 'inc', 7): 252610970212252920985226200481792,
    (1, 'link', 0): 1123408962216735526554602668294144,
    (1, 'link', 1): -6943620388351924703016172507889664,
    'int': 9651695788070043314025880314970112,
    'consistent': 44939150953096857429779459197632512,
    'cap': 284190338250103091176520105953591296,
}),
('f', 8, 10, 1, 4): (100000000000000000000000,{
    ('MC', 1): 23191374961078265452568272481070088192,
    ('MC', 2): -545012428839535334567872689581588480,
    ('MC', 3): 3069031595161922948481162588192768,
    ('MC', 4): 97935221989753759092700245655552,
    ('MC', 5): 5244506166264842449229793198080,
    ('MC', 6): 2096785018104182457100518031360,
    ('MC', 7): 1104170990364409573465709871104,
    ('MC', 8): 331079861354887663225441091584,
    ('MC', 9): -219752727223614581312472481792,
    ('MC', 10): -608636449616888520460717785088,
    ('ME', 1, 1): -50068864642232237346122629120,
    ('ME', 1, 2): -33433290275048757936638656512,
    ('ME', 1, 3): -19164139709443271691169955840,
    ('ME', 1, 4): -9861348016175688146632048640,
    ('ME', 1, 5): -3668993750902528485642731520,
    ('ME', 1, 7): 1600245621977849182843568128,
    ('ME', 1, 8): 1502144075148200535696343040,
    ('ME', 1, 10): -2670740768952084354723479552,
    ('ME', 2, 3): 721793786649262951942324224,
    ('ME', 2, 4): 1111603025040100819229212672,
    ('ME', 2, 5): 1247599481658168980380057600,
    ('ME', 2, 6): 1201845656509090732424822784,
    ('ME', 2, 7): 1024337554367039906561130496,
    ('ME', 2, 8): 756343877025476572702834688,
    ('ME', 2, 9): 430050965578998288150953984,
    ('ME', 2, 10): 72152144612657784814567424,
    ('ME', 3, 4): 560552139052105647259648,
    ('ME', 3, 8): 41982702934079049826304,
    ('ME', 4, 4): 90549188398967657857024,
    ('ME', 5, 5): 1095228572382846779392,
    (0, 'pair', 1, 2): 5642539376482685181021762699451695104,
    (0, 'pair', 1, 3): 2678257187429589783270241022838308864,
    (0, 'pair', 1, 4): 2895680841536949542251404648272363520,
    (0, 'pair', 1, 5): 2618212132228746135209583803931557888,
    (0, 'pair', 1, 6): 2086399528751395065163305808203612160,
    (0, 'pair', 1, 7): 2245750936790592486021856525125943296,
    (0, 'pair', 1, 8): 1863635049450381031075947194750074880,
    (0, 'pair', 1, 9): 887605964523086316573602794289758208,
    (0, 'pair', 2, 1): -1623064017511009250053831281535352832,
    (0, 'pair', 2, 2): 381591106054564651833865439874646016,
    (0, 'pair', 2, 3): -1735539145991363434777997381703041024,
    (0, 'pair', 2, 4): 890186213873622166172943012784504832,
    (0, 'pair', 2, 5): 440990061870710594378470826916708352,
    (0, 'pair', 2, 7): -188665938025602267971101983470780416,
    (0, 'pair', 2, 8): -436817294756172971902824744531001344,
    (0, 'pair', 2, 9): -620707689006330735117644980354547712,
    (0, 'pair', 2, 10): -739128271867924081882264316330115072,
    (0, 'contain', 3): 7241520983719220969653533210520322048,
    (0, 'inc', 4): 216463923531077011458903359975587840,
    (0, 'contain', 4): 2452646911035380963650790327171678208,
    (0, 'dis', 5): 494892363415563756318794828480512000,
    (0, 'inc', 6): 3859764568220863897055455290064896,
    (0, 'dis', 6): 1002500849104773157255210020357799936,
    (0, 'inc', 7): 162251442031131390751154588228780032,
    (0, 'dis', 7): 360656643557484185153058328383848448,
    (0, 'inc', 8): 197158540810451553157455244477595648,
    (0, 'conv', 8, 8): 110766864702197991949770104294604800,
    (0, 'inc', 9): 135913696146754867300163331070885888,
    (0, 'inc', 10): 98607926757090793146972476037660672,
    (0, 'link', 0): 821510488846552776580647292107751424,
    (0, 'link', 1): -1311436877539245273743841506233417728,
    (1, 'pair', 1, 5): -271154713766674306352761965085982720,
    (1, 'pair', 1, 6): -494892896384758049024097563764064256,
    (1, 'pair', 1, 7): -1224496297815380965668202056226177024,
    (1, 'pair', 1, 8): -2166765961318156590377697578919657472,
    (1, 'pair', 1, 9): -3339136854553621472874634457112379392,
    (1, 'pair', 1, 10): -4426184229197849431158107261414408192,
    (1, 'pair', 2, 4): 1193574659670475526783069088517193728,
    (1, 'pair', 2, 5): 1339599743057096905493503260649062400,
    (1, 'pair', 2, 6): 1290471947386548555615325158968918016,
    (1, 'pair', 2, 7): 1099874074017764594751737826277064704,
    (1, 'pair', 2, 8): 812118054088566762069257738187177984,
    (1, 'pair', 2, 9): 461763708193754911799059212958433280,
    (1, 'pair', 2, 10): 77472775361906943354593127616741376,
    (1, 'contain', 5): 1133368089496103432623529360588013568,
    (1, 'inc', 7): 82670328547276124557924734915837952,
    (1, 'inc', 8): 72131029892550358364014307880992768,
    (1, 'inc', 9): 31221828817790464333381783162716160,
    (1, 'link', 0): 598095797452914084713147776991494144,
    (1, 'link', 1): -2672395704638000186533272976613179392,
    'int': 3607939767779305394263061521523277824,
    'cap': 186104411189765596133691003654274809856,
}),
('f', 8, 11, 3, 5): (100000000000000000000000,{
    ('MC', 1): 488153270551273186521634393552024764416,
    ('MC', 3): 130579544273407000945012319541264384,
    ('MC', 4): 4265437908055507803996150990635008,
    ('MC', 5): 77261288093156488553428489863168,
    ('MC', 6): 25622197517944345605312316702720,
    ('MC', 7): 14959362655453112000471772430336,
    ('MC', 8): 8070076275423476566904121851904,
    ('MC', 9): 2348122099307608508400542941184,
    ('MC', 10): -2229051501260810920226140979200,
    ('MC', 11): -5830997204858498962448822829056,
    ('ME', 1, 1): -438532270967504634787538141184,
    ('ME', 1, 2): -308229077749798181683601604608,
    ('ME', 1, 3): -195321128168514486569980133376,
    ('ME', 1, 4): -115681529455777664039879966720,
    ('ME', 1, 5): -58649607995517165566880120832,
    ('ME', 1, 6): -20963833200956430139816673280,
    ('ME', 1, 8): 6403053275365208878326218752,
    ('ME', 1, 10): -17808544807404102558022631424,
    ('ME', 1, 11): -45944904755471957088597442560,
    ('ME', 2, 3): 4458958333602197856315244544,
    ('ME', 2, 4): 7036349329630557035311398912,
    ('ME', 2, 5): 8118762067830138507712528384,
    ('ME', 2, 6): 8062790692183771610135658496,
    ('ME', 2, 7): 7133624277702931176382005248,
    ('ME', 2, 8): 5545673902421587657551249408,
    ('ME', 2, 9): 3470488048242885021675814912,
    ('ME', 2, 10): 1047120232622773498395230208,
    ('ME', 2, 11): -1611457769536333214675632128,
    ('ME', 3, 4): 2581535934455767948591104,
    ('ME', 3, 5): 841114654405391607136256,
    ('ME', 3, 8): 470684738137479266172928,
    ('ME', 3, 9): 544831146222802454970368,
    ('ME', 4, 4): 129977417052495630303232,
    (0, 'pair', 1, 2): 83031290304643069240905157883742650368,
    (0, 'pair', 1, 3): 64381806036986522196005387356445081600,
    (0, 'pair', 1, 4): 124433902734440123665032848093730570240,
    (0, 'pair', 1, 5): 127105936259876405151825626276716085248,
    (0, 'pair', 1, 6): 117919878973754317013690760330456596480,
    (0, 'pair', 1, 7): 127811483952459431656634374632847179776,
    (0, 'pair', 1, 8): 89525064691310263393905849298130567168,
    (0, 'pair', 1, 9): 39970246569467452775175193405314564096,
    (0, 'pair', 1, 11): -18649484267656558850815977701410603008,
    (0, 'pair', 2, 1): 4687886189273012366724581120972685312,
    (0, 'pair', 2, 2): 98159096651600803007321126028022120448,
    (0, 'pair', 2, 3): -12387772803683450079211564105035939840,
    (0, 'pair', 2, 4): 110339033489517788935717319430950092800,
    (0, 'pair', 2, 5): 82079942767517640283137367668414218240,
    (0, 'pair', 2, 6): 58895223600777461456664709800856125440,
    (0, 'pair', 2, 7): 39024716007552194409781895078338363392,
    (0, 'pair', 2, 8): 20811818895263366182031175435507728384,
    (0, 'pair', 2, 9): 5787567934161771763952070503664975872,
    (0, 'pair', 2, 10): -5987995442421714593178142544328916992,
    (0, 'pair', 2, 11): -14525824938899945520998309977980403712,
    (0, 'contain', 3): 441328991376349397011487879519610601472,
    (0, 'conv', 3, 6): 11603273366555031593809561165825572864,
    (0, 'inc', 4): 19675395241277541850848290685790978048,
    (0, 'contain', 4): 125462999106401934075786718190732574720,
    (0, 'conv', 4, 6): 57380063172017272758569853857847836672,
    (0, 'inc', 5): 14856005378682462035328865541141037056,
    (0, 'inc', 6): 7846951519188002220671355632696164352,
    (0, 'dis', 6): 46917630925265218222287924144212279296,
    (0, 'conv', 6, 6): 22954536565438909152907694839091429376,
    (0, 'inc', 7): 11064416351158892016873579917042778112,
    (0, 'dis', 7): 29062249928635826711306871832068489216,
    (0, 'conv', 7, 6): 51989713061524052311024967054406975488,
    (0, 'inc', 8): 6528262019499648524196529965264535552,
    (0, 'dis', 8): 7685579515041703004013539647238963200,
    (0, 'conv', 8, 7): 35345083014694385205496866466697314304,
    (0, 'conv', 8, 8): 5614803943623707063822556313124077568,
    (0, 'inc', 9): 2368973589090099718459341984015319040,
    (0, 'conv', 9, 8): 18951788712720783580575287263186911232,
    (0, 'contain', 10): 1833465375825183082586310067080921088,
    (0, 'link', 0): 10111654771178322020037706680702599168,
    (0, 'link', 1): -67438183088568231542976198284868059136,
    (1, 'pair', 1, 5): 44322343780832587788620597611791908864,
    (1, 'pair', 1, 6): 43352322534436736237242799618032402432,
    (1, 'pair', 1, 7): 27318133354550268072658827109235425280,
    (1, 'pair', 1, 8): -6962470577715197625404535766693969920,
    (1, 'pair', 1, 9): -33881170277723946563725849923875241984,
    (1, 'pair', 1, 10): -60799869977732694321455543363645210624,
    (1, 'pair', 1, 11): -95080473909998170644843492696276336640,
    (1, 'pair', 2, 4): 60441780507989532457850351006099963904,
    (1, 'pair', 2, 5): 69739635130671566592284072096793886720,
    (1, 'pair', 2, 6): 69258844674845003774931830727489093632,
    (1, 'pair', 2, 7): 61277365949371422811799040286120738816,
    (1, 'pair', 2, 8): 47636976090362828387159727302598721536,
    (1, 'pair', 2, 9): 29811265336724122865571752322378235904,
    (1, 'pair', 2, 10): 8994694308189447780254423734091251712,
    (1, 'pair', 2, 11): -13842316838087312481580774475773771776,
    (1, 'contain', 5): 64480381695484410798938448662731161600,
    (1, 'dis', 6): 34777627196449780615146610979852255232,
    (1, 'conv', 6, 9): 16567521733014824045294814533810913280,
    (1, 'conv', 7, 9): 8988553912093119197665428128497926144,
    (1, 'link', 0): 12910637296568888432971900807504986112,
    (1, 'link', 1): -116381789098607338553557060765848961024,
    'int': 271669015667577593296825560444495200256,
    'consistent': 179813368484651730348023699348568145920,
    'cap': 8939302779813862669097494794496706084864,
}),
('f', 8, 12, 3, 6): (100000000000000000000000,{
    ('MC', 1): -29641734260862289918563944398976698023936,
    ('MC', 3): 5785673007862312104799593726327390208,
    ('MC', 4): 157815243043987906480766622906712064,
    ('MC', 5): 3810322592928147732150650641842176,
    ('MC', 6): 163473630252416302673351413858304,
    ('MC', 7): 69527934341621181425067157880832,
    ('MC', 8): 39076061847075443431177166258176,
    ('MC', 9): 15920385816479179935256342953984,
    ('MC', 10): 576041901723997492466140839936,
    ('MC', 11): -7894019155412957635405835927552,
    ('MC', 12): -9617716278463672236524978569216,
    ('T', 12): 10283090409032505733584904671329121206272,
    ('ME', 1, 1): -917629775720892617266252742656,
    ('ME', 1, 2): -619633442299602507843680337920,
    ('ME', 1, 3): -335731260872720915523677716480,
    ('ME', 1, 4): -177581056823015058625060143104,
    ('ME', 1, 5): -80496084848318480724309049344,
    ('ME', 1, 6): -27641628132678746716860579840,
    ('ME', 1, 7): -4827024969809338224735158272,
    ('ME', 1, 9): -2986134469204238768336273408,
    ('ME', 1, 10): -5301025296587323226598670336,
    ('ME', 1, 12): 18411075850900630573814906880,
    ('ME', 2, 3): 30848892148969743309879640064,
    ('ME', 2, 4): 50555384563936351831344545792,
    ('ME', 2, 5): 61501332186484789298044338176,
    ('ME', 2, 6): 65638135802487530220536463360,
    ('ME', 2, 7): 64476379734520205219597385728,
    ('ME', 2, 8): 59207338959856532276947976192,
    ('ME', 2, 9): 50774716226118727058652659712,
    ('ME', 2, 10): 39932847995409730445454082048,
    ('ME', 2, 11): 27298930519233815455515803648,
    ('ME', 2, 12): 13392965975570191263870222336,
    ('ME', 3, 4): 3295674832119429488181248,
    ('ME', 3, 5): 1276003124092371931758592,
    ('ME', 3, 8): 320587214339668222935040,
    ('ME', 3, 9): 317787435468065840562176,
    ('ME', 4, 9): 3255013626300029992960,
    (0, 'pair', 1, 2): 9055963103012810679150151496632268488704,
    (0, 'pair', 1, 3): 6141727401994103767970305364293056462848,
    (0, 'pair', 1, 4): 7489005500148035023279705505980030648320,
    (0, 'pair', 1, 5): 4348078448424584551927662549073202774016,
    (0, 'pair', 1, 6): 2890653730056757530492441847505321197568,
    (0, 'pair', 1, 8): -4641074335132770799923142743057745575936,
    (0, 'pair', 1, 9): -7514036811280109758374736844023324999680,
    (0, 'pair', 1, 10): -10480510790527085620389391337860404084736,
    (0, 'pair', 1, 11): -13291436388967934173616524396896869941248,
    (0, 'pair', 1, 12): -16345664699075407073543284860114379472896,
    (0, 'pair', 2, 1): -6102463611221148565918017521333248720896,
    (0, 'pair', 2, 2): 67270367611129434268911720332062097408,
    (0, 'pair', 2, 3): -4672352025028555702436773130366091264000,
    (0, 'pair', 2, 4): 2031966262083360366119040227032118067200,
    (0, 'pair', 2, 5): 867915524236341531475324623271751581696,
    (0, 'pair', 2, 6): 865290893456770616504969921460751564800,
    (0, 'pair', 2, 7): 411690861329094546274693512206833680384,
    (0, 'pair', 2, 8): 98790230507979646375175814891494703104,
    (0, 'pair', 2, 9): -79929789185925420098634756605542924288,
    (0, 'pair', 2, 10): -121131127468767036299196457606363217920,
    (0, 'pair', 2, 11): -24932972488367846973757562618271236096,
    (0, 'pair', 2, 12): 208747170575026470302362175959904288768,
    (0, 'contain', 3): 21971137266855380603420636727285265727488,
    (0, 'conv', 3, 7): 352765868284664549280488153598417436672,
    (0, 'inc', 4): 1065378449793075672393575803607551311872,
    (0, 'contain', 4): 6294255209905857508442803254571237900288,
    (0, 'conv', 4, 7): 4977161039321508182258341422897093935104,
    (0, 'inc', 5): 806964489693578770147682438063067234304,
    (0, 'contain', 5): 1287211389233048904372109639554405761024,
    (0, 'dis', 5): 579044967387430114282875442177085800448,
    (0, 'conv', 5, 7): 961915640990503570507502542523767717888,
    (0, 'inc', 6): 728553680519180286400946984455015235584,
    (0, 'contain', 6): 254304896562488215204484325356198690816,
    (0, 'dis', 6): 414567008196645551792276390421339308032,
    (0, 'conv', 6, 7): 1831848561536645456696045407604194672640,
    (0, 'inc', 7): 601847306777482347235224521325758382080,
    (0, 'dis', 7): 918755227102792102167150206430182637568,
    (0, 'conv', 7, 7): 2685205209153635489983135989027213148160,
    (0, 'inc', 8): 185503380549179751597104673371428225024,
    (0, 'dis', 8): 1358210950625236464066011987885120552960,
    (0, 'conv', 8, 7): 1296308191538095364494503423486468292608,
    (0, 'inc', 9): 116852453867221083857792565332473282560,
    (0, 'dis', 9): 456077916196844191079108694622091608064,
    (0, 'conv', 9, 7): 544998700936025230622078142640591732736,
    (0, 'inc', 10): 36682506510907489123206771486194925568,
    (0, 'inc', 11): 12726600826251825945439838208683671552,
    (0, 'link', 0): 3147915844082100439820763231686636863488,
    (0, 'link', 1): -843026317593877690795842883251288932352,
    (1, 'pair', 1, 5): -2011224224942527537426110442950876987392,
    (1, 'pair', 1, 6): -2875327978909838802327713403973939494912,
    (1, 'pair', 1, 7): -5909678655659174412351452079361867382784,
    (1, 'pair', 1, 8): -7553044157157775056224307249002011688960,
    (1, 'pair', 1, 9): -10034624043973082382584704388328213970944,
    (1, 'pair', 1, 10): -12834315486422404624708134379332141318144,
    (1, 'pair', 1, 11): -15739579220410503408029635773062359023616,
    (1, 'pair', 1, 12): -18772476928254356538025735008940529287168,
    (1, 'pair', 2, 4): 3474139573420957634258792510153830694912,
    (1, 'pair', 2, 5): 4226339366422149491784819667582148673536,
    (1, 'pair', 2, 6): 4510618346273450523920252443307236392960,
    (1, 'pair', 2, 7): 4430783077187861889784248705192539717632,
    (1, 'pair', 2, 8): 4068697352252328616629179173637600575488,
    (1, 'pair', 2, 9): 3489211930477768184143924963897895813120,
    (1, 'pair', 2, 10): 2744164418822783206134412708253771235328,
    (1, 'pair', 2, 11): 1875968220734168581739835511669079932928,
    (1, 'pair', 2, 12): 920357613784235454008327632970546413568,
    (1, 'contain', 5): 3536276449419346711519754529670185353216,
    (1, 'dis', 6): 43707204430661272841320009265072570368,
    (1, 'dis', 7): 2257661331643344359616340914765175980032,
    (1, 'conv', 7, 10): 779261747531291494591436534218137534464,
    (1, 'inc', 9): 68914727628568848806838500862164205568,
    (1, 'link', 0): 2166154478660721287860616382460530262016,
    (1, 'link', 1): -5560713099239285318380640602066226511872,
    'int': 13472219901279233020320387556201040183296,
    'cap': 446836691266627240027216265215349916434432,
}),
('f', 8, 13, 4, 7): (100000000000000000000000,{
    ('MC', 1): 4985835229151535364963763497486406048022528,
    ('MC', 2): -136375722693337888787455455889608432156672,
    ('MC', 3): 265823211112858923162725218123801165824,
    ('MC', 4): 6225268424462894155719026850461122560,
    ('MC', 5): 162882288348148842101464884546895872,
    ('MC', 6): 3071591380679766697811872097239040,
    ('MC', 7): 1082163584773815569123313381801984,
    ('MC', 8): 694904615027738638344833413939200,
    ('MC', 9): 429775406385828343066928844111872,
    ('MC', 10): 207172042120058431499188012318720,
    ('MC', 11): 27386868499606480900858237157376,
    ('MC', 12): -111136939008106695233173131886592,
    ('MC', 13): -208818906398610136282670647214080,
    ('T', 13): 1388494241435154374830507032460375722295296,
    ('ME', 1, 1): -15065939687108411351930505265152,
    ('ME', 1, 2): -11427919710661919446415267856384,
    ('ME', 1, 3): -8050401162086934264918782771200,
    ('ME', 1, 4): -5621733478925626250686680268800,
    ('ME', 1, 5): -3757452467437936834437565120512,
    ('ME', 1, 6): -2361760916937773894841724305408,
    ('ME', 1, 7): -1353078251193172173901537476608,
    ('ME', 1, 8): -661558465489313443500280250368,
    ('ME', 1, 9): -227481356657000551167127715840,
    ('ME', 1, 11): 63861053693193346376102051840,
    ('ME', 1, 13): -162088889381056376649625370624,
    ('ME', 2, 3): 191590105013397330096195371008,
    ('ME', 2, 4): 318151184330258088776957952000,
    ('ME', 2, 5): 392894725560969314637103235072,
    ('ME', 2, 6): 426655280082500516040593637376,
    ('ME', 2, 7): 427974197945919934841443319808,
    ('ME', 2, 8): 403636606342479443540706328576,
    ('ME', 2, 9): 359037569013215830091258396672,
    ('ME', 2, 10): 298487174086835950122619109376,
    ('ME', 2, 11): 225475777172618962688649723904,
    ('ME', 2, 12): 142901867762337547864051286016,
    ('ME', 2, 13): 53282083604578772589320601600,
    ('ME', 3, 4): 11016115769734387881476096,
    ('ME', 3, 5): 4131527300935454625366016,
    ('ME', 3, 8): 517679075493692171091968,
    ('ME', 3, 11): 3387077032336618585849856,
    ('ME', 3, 12): 8086975259996031698337792,
    ('ME', 4, 9): 17384447132618895392768,
    ('ME', 4, 10): 867542299391699976192,
    ('ME', 5, 9): 1981961382792066760704,
    (0, 'pair', 1, 2): 908810217616876134485560264952146961629184,
    (0, 'pair', 1, 3): 797740759863426182941747464716376105549824,
    (0, 'pair', 1, 4): 788369728804238726451664973894311315767296,
    (0, 'pair', 1, 5): 760066719768689652531632350774950610599936,
    (0, 'pair', 1, 6): 744724790720627253493551503048906366779392,
    (0, 'pair', 1, 7): 638692446973652454383481722629685388509184,
    (0, 'pair', 1, 8): 416547264611440804390963495066298914701312,
    (0, 'pair', 1, 9): 266536401837436849188688232766625906950144,
    (0, 'pair', 1, 10): 212294790811011166991030000999389345087488,
    (0, 'pair', 1, 11): 103608211837233495881393309074600499347456,
    (0, 'pair', 1, 13): -122593493281360754930563336884965785731072,
    (0, 'pair', 2, 1): -368906015833740624251226215994307479863296,
    (0, 'pair', 2, 3): -244875314075000111854286001366249590751232,
    (0, 'pair', 2, 4): 71688519514275666724701375387256093671424,
    (0, 'pair', 2, 5): 8370450967346871234335731892862968659968,
    (0, 'pair', 2, 6): -12824874769408361478565578549351287881728,
    (0, 'pair', 2, 7): -49784229001832281327516102177612399378432,
    (0, 'pair', 2, 8): -80564660486022427632298714846439235649536,
    (0, 'pair', 2, 9): -105492134131410645712865423924435894665216,
    (0, 'pair', 2, 10): -124410788662563980424899064730012188934144,
    (0, 'pair', 2, 11): -137333955645697394353782072477607478165504,
    (0, 'pair', 2, 12): -144265219639661628115946273289347566403584,
    (0, 'pair', 2, 13): -145211602723686252188620052477148183658496,
    (0, 'contain', 3): 1093997679598831466490829567293793836728320,
    (0, 'conv', 3, 8): 32066354892391581238196698878174186962944,
    (0, 'inc', 4): 27456001479412787954191543180405405384704,
    (0, 'contain', 4): 305539828838798348040429126987881379790848,
    (0, 'dis', 4): 99848819194072802666760562826033965826048,
    (0, 'conv', 4, 8): 258345334193487920528169172794012476637184,
    (0, 'inc', 5): 39330648849450609119939677924116804927488,
    (0, 'dis', 5): 40442012194870611919938894563391714623488,
    (0, 'conv', 5, 8): 41981744402329949080254423442843739619328,
    (0, 'inc', 6): 39529660927343209452419094839917008650240,
    (0, 'conv', 6, 8): 104911713756585608747827710624424299331584,
    (0, 'inc', 7): 37627830750347562848439191713996024578048,
    (0, 'dis', 7): 17690798931114839283138273369162011115520,
    (0, 'conv', 7, 8): 186336205321554990250012088912943295496192,
    (0, 'inc', 8): 16848927518586205439640281541652934295552,
    (0, 'dis', 8): 31963347297813803647011383556260950441984,
    (0, 'conv', 8, 8): 55704413288977345903654785648597816836096,
    (0, 'inc', 9): 839234481412625403836790261828621959168,
    (0, 'dis', 9): 62790047184687223061251324058714125631488,
    (0, 'inc', 10): 4085470063970986169300327109661179248640,
    (0, 'dis', 10): 11657742243382367758991973744226844278784,
    (0, 'conv', 10, 9): 5212073852015855657363502949621032812544,
    (0, 'dis', 11): 4062789611694345910942316066080810860544,
    (0, 'inc', 12): 621770493018049255175940666636493651968,
    (0, 'link', 0): 114185864281119617167030725033794425847808,
    (0, 'link', 1): -111998597555902942276408624835203405185024,
    (1, 'pair', 1, 5): -34662440427988289412108367851683403792384,
    (1, 'pair', 1, 6): -35198409196225979246040086585786109001728,
    (1, 'pair', 1, 7): -102079876792975446438559560187252230324224,
    (1, 'pair', 1, 8): -260742199958073924750463639302863811772416,
    (1, 'pair', 1, 9): -296979893929850333310782784716097647017984,
    (1, 'pair', 1, 10): -400197341665222862657186011877545137405952,
    (1, 'pair', 1, 11): -509707914843123437461265669842316833062912,
    (1, 'pair', 1, 12): -626027726285063439237786079897006815313920,
    (1, 'pair', 1, 13): -749633893602601138838288585374815154601984,
    (1, 'pair', 2, 4): 174905463280912147780671877402513637376000,
    (1, 'pair', 2, 5): 215996159623073082934514240359685146279936,
    (1, 'pair', 2, 6): 234556220751367666982076554362317216677888,
    (1, 'pair', 2, 7): 235281303514823231587641600513667711893504,
    (1, 'pair', 2, 8): 221901571034800049351630352124691232063488,
    (1, 'pair', 2, 9): 197382990969229437700025281176529310580736,
    (1, 'pair', 2, 10): 164095059325237640946398241873224571813888,
    (1, 'pair', 2, 11): 123956619391562469301400933704590008778752,
    (1, 'pair', 2, 12): 78561132617799208636570556886632357691392,
    (1, 'pair', 2, 13): 29292135237683663888250012509573795020800,
    (1, 'contain', 5): 193732778265415181285099149217326816034816,
    (1, 'dis', 8): 111889539203014420135035278644868726915072,
    (1, 'conv', 8, 11): 21529845480737819340290409847721184722944,
    (1, 'inc', 11): 1510997658122484172044857935145759408128,
    (1, 'inc', 12): 1994527261094480266093664792417902002176,
    (1, 'link', 0): 77328390313937488785259862125906308890624,
    (1, 'link', 1): -248721552176813992237584986663330808594432,
    'int': 670994700100750563955727405226833112727552,
    'cap': 21894997872064729035860915300668374496837632,
}),
('f', 8, 14, 5, 8): (100000000000000000000000,{
    ('MC', 1): 56234555828480761972632961698206986509746176,
    ('MC', 2): -723991158495412420268168158000395679956992,
    ('MC', 3): 12331777402568248076909595316411734949888,
    ('MC', 4): 252603827214309642537960341104769368064,
    ('MC', 5): 7212840036390372348881438146767618048,
    ('MC', 6): 66151987263371878640018449936416768,
    ('MC', 7): 4378848675301343661478605374881792,
    ('MC', 8): 1251119939894153687377275007270912,
    ('MC', 9): 455904871814844877126194704678912,
    ('MC', 10): -23896555808729644794841091014656,
    ('MC', 11): -252996334908845167787231802294272,
    ('MC', 12): -231597463057478738816082011750400,
    ('MC', 13): 34616357971689440849096123351040,
    ('MC', 14): 544305821051186248844354770698240,
    ('T', 14): 112465615941297589147318359103177321770647552,
    ('ME', 1, 1): 26367859375343363672246740582400,
    ('ME', 1, 2): 32545898773018035985247524356096,
    ('ME', 1, 3): 38271943281973775156145404510208,
    ('ME', 1, 4): 39420725325025222801375616827392,
    ('ME', 1, 5): 38279521135469599122524175597568,
    ('ME', 1, 6): 35412458295664074684138879188992,
    ('ME', 1, 7): 31301702530202959416241290215424,
    ('ME', 1, 8): 26360980989536936789745378263040,
    ('ME', 1, 9): 20945353462340941590428412542976,
    ('ME', 1, 10): 15359279025495825747728125657088,
    ('ME', 1, 11): 9863428229281232985369754992640,
    ('ME', 1, 12): 4680456352948617307531927093248,
    ('ME', 1, 14): -4016912024173569832921753190400,
    ('ME', 2, 3): 1159502379704127332564848345088,
    ('ME', 2, 4): 1939169286110314624766340759552,
    ('ME', 2, 5): 2413760937296801244350548803584,
    ('ME', 2, 6): 2644698403780457556452826939392,
    ('ME', 2, 7): 2681122511661819581538041331712,
    ('ME', 2, 8): 2562426625680967444609477115904,
    ('ME', 2, 9): 2320114310755588657383741587456,
    ('ME', 2, 10): 1979385840298250962876466462720,
    ('ME', 2, 11): 1560537648928571260376767791104,
    ('ME', 2, 12): 1080194336367168801114234552320,
    ('ME', 2, 13): 552420425863593667764510785536,
    ('ME', 2, 14): -10252195991217618119743766528,
    ('ME', 3, 4): 23743916560016995229106176,
    ('ME', 3, 7): 16534367199508285750247424,
    ('ME', 3, 8): 25429095074927414257647616,
    ('ME', 3, 9): 16517208640250471308591104,
    ('ME', 3, 12): 31642727160328379688812544,
    ('ME', 3, 13): 67643903202584730718437376,
    ('ME', 4, 9): 92873385385851841675264,
    ('ME', 4, 10): 78964764002369434288128,
    ('ME', 5, 7): 1418898700992046432256,
    ('ME', 5, 9): 9018669660663438114816,
    ('ME', 5, 10): 8322979542906005618688,
    (0, 'pair', 1, 2): 5598425550185398270722866313071166194974720,
    (0, 'pair', 1, 3): 3288519047274629465705334430077733648203776,
    (0, 'pair', 1, 4): 6107480773544738387176706170289311973376000,
    (0, 'pair', 1, 5): 10878405121038931639759726855743750159728640,
    (0, 'pair', 1, 6): 13479310534489901564860860880805220002562048,
    (0, 'pair', 1, 7): 7646586986313696030217115975541237458403328,
    (0, 'pair', 1, 8): 2323734197206972360589429048821281936375808,
    (0, 'pair', 1, 9): -4287964139898972092662746846164646512033792,
    (0, 'pair', 1, 10): -4047458545028705217893042605773850754940928,
    (0, 'pair', 1, 11): -4110753587068842466745358347463085780893696,
    (0, 'pair', 1, 12): -5948373212016300867181413290561205134426112,
    (0, 'pair', 1, 13): -8258279714927065958378827317413812983824384,
    (0, 'pair', 1, 14): -10918133879668739835734984748657834268295168,
    (0, 'pair', 2, 1): -23365387026195183061704424345448972357206016,
    (0, 'pair', 2, 2): -715945810798707618790351001110290286772224,
    (0, 'pair', 2, 3): -11840703414987865670100246539865819159986176,
    (0, 'pair', 2, 4): 4544794060403018561085338995688426388324352,
    (0, 'pair', 2, 5): 2217817737543429991946896337132095048515584,
    (0, 'pair', 2, 6): 1463413550200315303034938766382093333168128,
    (0, 'pair', 2, 7): 852118818594300988087740661047400501084160,
    (0, 'pair', 2, 9): -613718323468175734450622833264323391913984,
    (0, 'pair', 2, 10): -981374579070254623374646581621103381184512,
    (0, 'pair', 2, 11): -1103604550796725624047123318147581736910848,
    (0, 'pair', 2, 12): -980566969535192423951843170412486822199296,
    (0, 'pair', 2, 13): -612592036857637028624989942719622680674304,
    (0, 'contain', 3): 55039846177583241657423117353572150145974272,
    (0, 'inc', 4): 1457190888210670729851499394546272187711488,
    (0, 'contain', 4): 16122853100364155060264309533190830128365568,
    (0, 'dis', 4): 6284528835726197468366219226845961210822656,
    (0, 'conv', 4, 9): 11829546586410250936266539569614263152541696,
    (0, 'inc', 5): 2247855533605135688073310554659552151732224,
    (0, 'inc', 6): 2714409509064954114946019154107196057321472,
    (0, 'contain', 6): 3667670634359576306034091337500745185361920,
    (0, 'conv', 6, 9): 10520051545733647212388425879377231254388736,
    (0, 'inc', 7): 1570314876581680730916418047804323890462720,
    (0, 'conv', 7, 9): 8225410865313584784907418020962860772884480,
    (0, 'inc', 8): 1088212929684321844008205224460597095038976,
    (0, 'conv', 8, 9): 4871679853150850022696252063276929889861632,
    (0, 'dis', 9): 3206974903206467916959308640352929912455168,
    (0, 'inc', 10): 34077442510702853855987017523955993935872,
    (0, 'dis', 10): 2718864267675435100449983448172720247799808,
    (0, 'inc', 11): 122311959205928493874538217085397645656064,
    (0, 'dis', 11): 822234539794213929495053381420558307033088,
    (0, 'dis', 12): 349947661830902209602284700808703033475072,
    (0, 'contain', 13): 193324934551431397609153141572504448401408,
    (0, 'link', 0): 3272446201599306882676019696477750542991360,
    (0, 'link', 1): 2328219488082109136662948966912817367089152,
    (1, 'pair', 1, 5): 2725599603164753349938722005248683251073024,
    (1, 'pair', 1, 7): 3112822856042391590334201933363168212418560,
    (1, 'pair', 1, 8): -3426821149955422537442144176114771291013120,
    (1, 'pair', 1, 9): -4044977763112890978589723184528233628434432,
    (1, 'pair', 1, 10): -7206044036100516047509041678976748445761536,
    (1, 'pair', 1, 11): -10972116042843198457856437669984241811718144,
    (1, 'pair', 1, 12): -15736067028006616479885365645294422426910720,
    (1, 'pair', 1, 13): -19634677209595847485756314605767877753569280,
    (1, 'pair', 1, 14): -24266090019912711960501532470090996811563008,
    (1, 'pair', 2, 4): 8528556713217503602321351888760462962065408,
    (1, 'pair', 2, 5): 10615832868917317621655256955950292570996736,
    (1, 'pair', 2, 6): 11631506587668959200134108642750888063008768,
    (1, 'pair', 2, 7): 11791701508256659163707691929189711555330048,
    (1, 'pair', 2, 8): 11269671481036171762060038630614765632749568,
    (1, 'pair', 2, 9): 10203970649781079594616359582584646190235648,
    (1, 'pair', 2, 10): 8705430989052379498192173379752810283794432,
    (1, 'pair', 2, 11): 6863317162316740397463448254821032989294592,
    (1, 'pair', 2, 12): 4750744932373927371670697740582503348961280,
    (1, 'pair', 2, 13): 2429570726631964016723213571395983186591744,
    (1, 'pair', 2, 14): -45089634810329060396356084876922335526912,
    (1, 'contain', 5): 10059503938031600487742820396585364949565440,
    (1, 'inc', 6): 110252123876018724050087916704453682528256,
    (1, 'contain', 6): 2617175768480828012960312779997118837293056,
    (1, 'inc', 7): 945396734526394438840940411161861465047040,
    (1, 'inc', 8): 279918716283127104024716538898607757066240,
    (1, 'dis', 8): 4892161582427867822142191190045530517405696,
    (1, 'conv', 8, 12): 1149712988800141639483203610700534731767808,
    (1, 'inc', 9): 325214545946852936902069230993177497829376,
    (1, 'dis', 9): 1635005603620441428610349493182309234376704,
    (1, 'inc', 11): 86534080357419144566218208283802141196288,
    (1, 'link', 0): 2321411515165770315888593560990197884125184,
    (1, 'link', 1): -11100222330371530862329909769199988173176832,
    'int': 33563571740230463864064340756048631730012160,
    'cap': 1072854895731171901020550506827509935818932224,
}),
('f', 9, 11, 3, 5): (100000000000000000000000,{
    ('MC', 3): 876887086016886444325373448493727744,
    ('MC', 4): 22402442722899341069973779420020736,
    ('MC', 5): 202462140215779734050929675075584,
    ('MC', 6): 52489297348663949577974112583680,
    ('MC', 7): 34589815312047960847934761730048,
    ('MC', 8): 23045256841346254552085334851584,
    ('MC', 9): 10763333839654591286315218632704,
    ('MC', 10): -2434902506848076283499979472896,
    ('MC', 11): -16845450749851005870822647660544,
    ('ME', 1, 1): -1039049784644740144394244456448,
    ('ME', 1, 2): -670055377962971196470539059200,
    ('ME', 1, 3): -444526367844572325655718395904,
    ('ME', 1, 4): -253458826501951812743802650624,
    ('ME', 1, 5): -120693831418177150605227720704,
    ('ME', 1, 6): -38390232602993306676802617344,
    ('ME', 1, 9): -33784531359563056659818348544,
    ('ME', 1, 10): -97579203090616188755580551168,
    ('ME', 1, 11): -188386758019036554098427035648,
    ('ME', 2, 2): 45573387558604018582961520640,
    ('ME', 2, 3): 52427848626119117261066207232,
    ('ME', 2, 4): 54495434021398618580214349824,
    ('ME', 2, 5): 52680349450441728661068447744,
    ('ME', 2, 6): 47816785458267029829545099264,
    ('ME', 2, 7): 40566425681619578869205958656,
    ('ME', 2, 8): 31476665268398427511734665216,
    ('ME', 2, 9): 21000358542580630028430606336,
    ('ME', 2, 10): 9513284168830237121525579776,
    ('ME', 2, 11): -2674898101230743425753546752,
    ('ME', 3, 4): 4386956300583506685198336,
    ('ME', 3, 5): 1950198935041152512950272,
    ('ME', 3, 8): 924888980418121705717760,
    ('ME', 3, 9): 1047090504327173691670528,
    ('ME', 4, 6): 6898480140334018854912,
    (0, 'pair', 1, 2): 685861818637541619696236979332793237504,
    (0, 'pair', 1, 3): 490974289177751325165713082405785436160,
    (0, 'pair', 1, 4): 1093302745192732557536702657601103462400,
    (0, 'pair', 1, 5): 775189293853206108794958360976759455744,
    (0, 'pair', 1, 6): 829319169631118056104312331847098957824,
    (0, 'pair', 1, 7): 671982335921937969346932361127352336384,
    (0, 'pair', 1, 8): 900149735049345136234341625016998690816,
    (0, 'pair', 1, 9): 454047878633141648633343580696653856768,
    (0, 'pair', 1, 11): -217945551279056147991022069287300890624,
    (0, 'pair', 2, 1): -261604028917378779062618129834641981440,
    (0, 'pair', 2, 2): 797264175036702228728229391591253475328,
    (0, 'pair', 2, 3): -388110193646672804286772094921347170304,
    (0, 'pair', 2, 4): 1039573938934117379548002824695066918912,
    (0, 'pair', 2, 5): 635786063725698561781730503283584270336,
    (0, 'pair', 2, 6): 567088728959714847955873523715153068032,
    (0, 'pair', 2, 7): 366670829083970293114800677317316182016,
    (0, 'pair', 2, 8): 193672116309936164920281006370581381120,
    (0, 'pair', 2, 9): 64573685857289423467491115543621009408,
    (0, 'pair', 2, 10): -37632637575868835128583565121832353792,
    (0, 'pair', 2, 11): -107211415784758252873416355117793280000,
    (0, 'contain', 3): 6588033987225919025856754737981083877376,
    (0, 'conv', 3, 6): 607545072032826881505901689923119874048,
    (0, 'inc', 4): 199303996368692843946446505073419747328,
    (0, 'contain', 4): 1193490374773266165549023347520460292096,
    (0, 'conv', 4, 6): 1311534016630049946417656144958052106240,
    (0, 'inc', 5): 100745289084321664321660478569345712128,
    (0, 'inc', 6): 79659890028854472594106808630450847744,
    (0, 'inc', 7): 21870515340802752190033655546465222656,
    (0, 'dis', 7): 387421962606727683222686011022756544512,
    (0, 'inc', 8): 68260511204683905708418512753944166400,
    (0, 'dis', 8): 128319330582713985886779995935626756096,
    (0, 'conv', 8, 7): 412296964503693760249765763100572647424,
    (0, 'inc', 9): 32763306964566680462207760034158346240,
    (0, 'conv', 9, 8): 249455064028050777386533688186977124352,
    (0, 'inc', 10): 2305802181926598332557645127553646592,
    (0, 'link', 0): 125308751250900834284392761104239951872,
    (0, 'link', 1): -587565458567720247913088964007217332224,
    (1, 'pair', 1, 5): 159270269072849234247403461353219817472,
    (1, 'pair', 1, 6): 123710306513452335765379579094079897600,
    (1, 'pair', 1, 7): 88150343954055475062287559792101687296,
    (1, 'pair', 1, 8): -174594865932206306957091277438300717056,
    (1, 'pair', 1, 9): -467597307588463972857503170827118444544,
    (1, 'pair', 1, 10): -838855866527459773902532148111091957760,
    (1, 'pair', 1, 11): -1280375740174119048923922358895026110464,
    (1, 'pair', 2, 4): 1710124463443836549013481618808114249728,
    (1, 'pair', 2, 5): 1653165186327262347424403835547182694400,
    (1, 'pair', 2, 6): 1500541394776641695995618039356291284992,
    (1, 'pair', 2, 7): 1273017422438972445110670962704494100480,
    (1, 'pair', 2, 8): 987771109080150914175744160377375555584,
    (1, 'pair', 2, 9): 659013503235095145214832189227629805568,
    (1, 'pair', 2, 10): 298536937579417660537749376804342202368,
    (1, 'pair', 2, 11): -83941136762722855997075101711922626560,
    (1, 'contain', 5): 726730452368629377000351976435669270528,
    (1, 'dis', 6): 388548518515481315742749636205243006976,
    (1, 'inc', 9): 34196767004072301517952631311987376128,
    (1, 'inc', 10): 31247392980128534917724036629153185792,
    (1, 'link', 0): 41630406732737603242619382555213824000,
    (1, 'link', 1): -2581711892124834854217228050456465375232,
    'int': 3851914788850202790438926762778560561152,
    'consistent': 885416683088779068795506999064935792640,
    'cap': 128818252585181497570955210602188134940672,
}),
('f', 9, 12, 3, 6): (100000000000000000000000,{
    ('MC', 1): 29088918282412338694603123735468393365504,
    ('MC', 2): 11800259526696135754052279961929079848960,
    ('MC', 3): 51000019685095283196332559371241259008,
    ('MC', 4): 1064318849118280939539904792730009600,
    ('MC', 5): 26222143976554543215027749279236096,
    ('MC', 6): 905722515791058324731944916484096,
    ('MC', 7): 517732210867179711982261837496320,
    ('MC', 8): 335935357797921558788602895269888,
    ('MC', 9): 184682988323120402108342589194240,
    ('MC', 10): 57803676706558522467069473062912,
    ('MC', 11): -45680654802490593889348870995968,
    ('MC', 12): -126203044383293262870046859853824,
    ('T', 12): 278361381313889214460923869694692155195392,
    ('ME', 1, 1): -8705416654427449156712741732352,
    ('ME', 1, 2): -6089362624955405021394975588352,
    ('ME', 1, 3): -3797617201586758971234187214848,
    ('ME', 1, 4): -2119052528485266659193514885120,
    ('ME', 1, 5): -870701569815092648783846047744,
    ('ME', 1, 7): 537002569710709795589730598912,
    ('ME', 1, 8): 777134760785553769513932029952,
    ('ME', 1, 9): 751204387079986829720098439168,
    ('ME', 1, 10): 484966862208540135019398561792,
    ('ME', 1, 12): -685497081998027241189351096320,
    ('ME', 2, 3): 82934794367859077309131653120,
    ('ME', 2, 4): 134796009922993868627544899584,
    ('ME', 2, 5): 161266171625846090696388247552,
    ('ME', 2, 6): 167203562305186634852460396544,
    ('ME', 2, 7): 156608884202474089061835341824,
    ('ME', 2, 8): 132821536264099495856459218944,
    ('ME', 2, 9): 98636076690450187734296297472,
    ('ME', 2, 10): 56394973515851347981770948608,
    ('ME', 2, 11): 8064505695311663859014565888,
    ('ME', 2, 12): -44703347266449369415775420416,
    ('ME', 3, 4): 5781789746017489563680768,
    ('ME', 3, 5): 2288538163123920132112384,
    ('ME', 3, 8): 575120278161518825046016,
    ('ME', 3, 9): 502846178059712053903360,
    (0, 'pair', 1, 2): -27406014227889228711827780246218005807104,
    (0, 'pair', 1, 3): -32328675310235999416180064171230029152256,
    (0, 'pair', 1, 4): 21039448283088584812510412532427429773312,
    (0, 'pair', 1, 5): 12230375850593207182838336747652562026496,
    (0, 'pair', 1, 6): 25187390411577818804832801450091658346496,
    (0, 'pair', 1, 7): 25569082297687801546676022636288275382272,
    (0, 'pair', 1, 8): -2616763785332735419709923408054398746624,
    (0, 'pair', 1, 9): -8680719029644882608568078369238735126528,
    (0, 'pair', 1, 10): -3421139738143442541426916312151029186560,
    (0, 'pair', 1, 11): -9243182896384616972141076183992967888896,
    (0, 'pair', 1, 12): -14165843978731394930048277796780039471104,
    (0, 'pair', 2, 1): -6128967648010108670509897288996268015616,
    (0, 'pair', 2, 2): 75997695534450455837083407213818149863424,
    (0, 'pair', 2, 4): 91379127663820454119033140714985037496320,
    (0, 'pair', 2, 5): 67406158527774024855132308391918470955008,
    (0, 'pair', 2, 6): 59863458531057991865515343943009902264320,
    (0, 'pair', 2, 7): 44980766715274336204483698035803411185664,
    (0, 'pair', 2, 8): 33954111345359183479449216476514369929216,
    (0, 'pair', 2, 9): 22906230325744956777207824629066002071552,
    (0, 'pair', 2, 10): 15312177920613704915203792498557651517440,
    (0, 'pair', 2, 11): 8726907588820392452981002449041141792768,
    (0, 'pair', 2, 12): 3965817005240883163526251948520694087680,
    (0, 'contain', 3): 426201833197671706503633153229758616567808,
    (0, 'conv', 3, 7): 30848291566947965459537973281139212681216,
    (0, 'inc', 4): 14572696168917933633937529905557585002496,
    (0, 'contain', 4): 80716072463926785218851858110651645820928,
    (0, 'conv', 4, 7): 81708371467735553392865131307230008705024,
    (0, 'inc', 5): 10880874665104538479427053299192920276992,
    (0, 'dis', 5): 7677501031612822008048127999389829431296,
    (0, 'conv', 5, 7): 21049738788016890682892981692911413362688,
    (0, 'inc', 6): 10259281694485627400860560316302947778560,
    (0, 'conv', 6, 7): 11920029662222385008587376429678798569472,
    (0, 'inc', 7): 7782609747422455819058048693876079722496,
    (0, 'dis', 7): 13605578326721091780972017452320397721600,
    (0, 'conv', 7, 7): 39230468877146173987884387295039334645760,
    (0, 'inc', 8): 2101939355450958170589048038886993821696,
    (0, 'dis', 8): 20397998820945213522512943776306506498048,
    (0, 'conv', 8, 7): 20422701069942893091763677958081175617536,
    (0, 'inc', 9): 707587835246146303180677429189830246400,
    (0, 'dis', 9): 9282858297953816716538126952303211577344,
    (0, 'inc', 10): 899382075894377281109571876816718659584,
    (0, 'contain', 11): 1139663779440801122065820144398319484928,
    (0, 'link', 0): 161570498767267780647552332773323702272,
    (0, 'link', 1): -34845119365996683510766521126563509960704,
    (1, 'pair', 1, 5): 43761516770912263755205415555660827852800,
    (1, 'pair', 1, 6): 60494756311765253964864430709197106053120,
    (1, 'pair', 1, 7): 38250315199772261008907017304493946568704,
    (1, 'pair', 1, 8): 38548413863857573478632343192966562578432,
    (1, 'pair', 1, 9): 28261920635260251655513581290441857302528,
    (1, 'pair', 1, 10): 9989285293455128491978427601766123044864,
    (1, 'pair', 1, 12): -18569843276947326166082044906467714138112,
    (1, 'pair', 2, 4): 38070374602039431325973344137008753147904,
    (1, 'pair', 2, 5): 45546330102353108542841439945167101493248,
    (1, 'pair', 2, 6): 47223224599825879259882828109662939774976,
    (1, 'pair', 2, 7): 44230974574111356195547291627750135169024,
    (1, 'pair', 2, 8): 37512724921763960490923752928365185597440,
    (1, 'pair', 2, 9): 27857741419988216594388676816063801851904,
    (1, 'pair', 2, 10): 15927606229940168085550855696121203785728,
    (1, 'pair', 2, 11): 2277654605475257402882482832163259547648,
    (1, 'pair', 2, 12): -12625545647612473110670587287365849448448,
    (1, 'contain', 5): 51596779700621668936448548869200366534656,
    (1, 'inc', 6): 3919453976601617302600064924062922571776,
    (1, 'contain', 6): 7568675024607734942032082321948150857728,
    (1, 'conv', 6, 10): 15194706265979794172655451436128292306944,
    (1, 'dis', 7): 18992533210215252867697347750996972929024,
    (1, 'inc', 11): 807852493836338959906159458302361075712,
    (1, 'link', 0): 3791234293042202026401124247905612333056,
    (1, 'link', 1): -74495560208507949832902774572146292162560,
    'int': 248719219074271432004408666347923652476928,
    'cap': 8301034833169297840343737723318664094023680,
}),
('f', 9, 13, 4, 7): (100000000000000000000000,{
    ('MC', 1): -29253943179843983691472906103333511361462272,
    ('MC', 2): 1447137605766354483492240875017871112011776,
    ('MC', 3): 3000572314053209421542427647855770468352,
    ('MC', 4): 59947060000352428222324277943314939904,
    ('MC', 5): 1483889203086469755131364298478059520,
    ('MC', 6): 13452014875809430338846717458251776,
    ('MC', 7): 4374720808433954972708398467907584,
    ('MC', 8): 2897771137272015411638206294130688,
    ('MC', 9): 1826820660217197221523485764878336,
    ('MC', 10): 940228763684020372908884558348288,
    ('MC', 11): 221611345222538366401281550974976,
    ('MC', 12): -331422261698484759092151361470464,
    ('MC', 13): -720937095651188746577139992625152,
    ('T', 13): 38045783972836439400059775440671510959751168,
    ('ME', 1, 1): -48505560521010814123933886840832,
    ('ME', 1, 2): -34196617323723337789210078740480,
    ('ME', 1, 3): -21568082564080131273397563817984,
    ('ME', 1, 4): -12747266783975289182502969671680,
    ('ME', 1, 5): -6441633206687255766936257036288,
    ('ME', 1, 6): -2293224323916018598300425912320,
    ('ME', 1, 8): 692917535966013152071524548608,
    ('ME', 1, 10): -1898646503810117261350043385856,
    ('ME', 1, 11): -4851748709200663214629291294720,
    ('ME', 1, 12): -8731713919941058332655133655040,
    ('ME', 1, 13): -13429804154448424226012184707072,
    ('ME', 2, 3): 625058417420673199534206091264,
    ('ME', 2, 4): 1043924576787541899430376505344,
    ('ME', 2, 5): 1291782525863908610628145643520,
    ('ME', 2, 6): 1398959443664080904077877182464,
    ('ME', 2, 7): 1390676751216711184744611577856,
    ('ME', 2, 8): 1288124115203884563830562357248,
    ('ME', 2, 9): 1109123271153414010266814775296,
    ('ME', 2, 10): 868670518791033557195077713920,
    ('ME', 2, 11): 579397073011986220801207566336,
    ('ME', 2, 12): 251967584599399770250973020160,
    ('ME', 2, 13): -104581923518868007276928565248,
    ('ME', 3, 4): 35133442869859199540527104,
    ('ME', 3, 5): 14863268367127202962079744,
    ('ME', 3, 8): 5772333548771056327589888,
    ('ME', 3, 9): 8144321178633071864315904,
    ('ME', 3, 10): 4739179543241009542463488,
    ('ME', 4, 9): 21449514909059485007872,
    ('ME', 4, 10): 33898890302947602726912,
    (0, 'pair', 1, 2): -4220724674402811267828204098892979935117312,
    (0, 'pair', 1, 3): -4733262646384030998195770834163089784438784,
    (0, 'pair', 1, 4): -3490806156324114583987947355994723014672384,
    (0, 'pair', 1, 5): -1389337315593486969621151321926525444423680,
    (0, 'pair', 1, 6): 36260613705446535675169532722903856971776,
    (0, 'pair', 1, 7): -1058817727032341979391888868051230012735488,
    (0, 'pair', 1, 8): -3706888059746442310606087444657032554086400,
    (0, 'pair', 1, 9): -5055526002028867245556315052004072688189440,
    (0, 'pair', 1, 10): -4451107965498841840889966454582720140935168,
    (0, 'pair', 1, 11): -5129718125542290104214418353130711545806848,
    (0, 'pair', 1, 12): -5642256097523505501791847589569859248193536,
    (0, 'pair', 1, 13): -6267577837484909176594855758245311453069312,
    (0, 'pair', 2, 1): -2088532359246627407016812431329016164646912,
    (0, 'pair', 2, 2): 4700093734372440124844624688056871596064768,
    (0, 'pair', 2, 4): 6017147399773860797579379304269492594409472,
    (0, 'pair', 2, 5): 4761974439811758136025829002283363453632512,
    (0, 'pair', 2, 6): 4286506034081735772899757378406115201515520,
    (0, 'pair', 2, 7): 3500332175752870314573827375954469157076992,
    (0, 'pair', 2, 8): 2867626144366740652016634628817612076744704,
    (0, 'pair', 2, 9): 2314859662160008536783785053890927982018560,
    (0, 'pair', 2, 10): 1867188413874234872574961109349414217973760,
    (0, 'pair', 2, 11): 1524578147626716391000515573551023542763520,
    (0, 'pair', 2, 12): 1287077898849869307890256297526157627097088,
    (0, 'pair', 2, 13): 1154707378995615452163422180689965452623872,
    (0, 'contain', 3): 27653810647338196389409997429270018223243264,
    (0, 'conv', 3, 8): 1921417305016118612012690223457298188075008,
    (0, 'inc', 4): 495140499500373996709004431319343621472256,
    (0, 'contain', 4): 5301593035100247028860555276409096149925888,
    (0, 'dis', 4): 1943420320551611491140092800469379414228992,
    (0, 'conv', 4, 8): 4320128565226980692853773031602004022001664,
    (0, 'inc', 5): 941470515738703660188107421802806248472576,
    (0, 'dis', 5): 219986429756406766758880335258999895097344,
    (0, 'inc', 6): 984777022440334601330129694262462519443456,
    (0, 'contain', 6): 760735906871977050438167226285077762670592,
    (0, 'dis', 6): 240581964139317592898365181878649659326464,
    (0, 'conv', 6, 8): 3119011318140753684433565292507521206976512,
    (0, 'inc', 7): 761588609042528659185571040476868345069568,
    (0, 'dis', 7): 334367283601476566760738480708798394662912,
    (0, 'conv', 7, 8): 3312450395753534508022953113943528404156416,
    (0, 'inc', 8): 320576562532350728022703370693602921414656,
    (0, 'dis', 8): 947217661121062875290269330547843610443776,
    (0, 'conv', 8, 8): 1497826139316003819504961680260579362603008,
    (0, 'inc', 9): 37532022267172975026599623240204278562816,
    (0, 'dis', 9): 1234379764881199479466806106799450896728064,
    (0, 'inc', 10): 100489740532850042724026983018008582029312,
    (0, 'dis', 10): 225274197764076199360933576472605751246848,
    (0, 'conv', 10, 9): 278562617846126049127544269211313272520704,
    (0, 'dis', 11): 112783767980179031360910519552376349655040,
    (0, 'contain', 12): 102262430624281021912001882862629915983872,
    (0, 'link', 0): 492951220107144789944764454981893252710400,
    (0, 'link', 1): -1463651689421099707034526116494837045788672,
    (1, 'pair', 1, 5): 1300363981315593498130139190963599168241664,
    (1, 'pair', 1, 6): 890086259579900271441007411381451362402304,
    (1, 'pair', 1, 7): 276668082852354220107170848455733832318976,
    (1, 'pair', 1, 9): -747027815610884438945777851361994054041600,
    (1, 'pair', 1, 10): -1884829542055789572625941417011305519251456,
    (1, 'pair', 1, 11): -3397970384042965943247725564792546172862464,
    (1, 'pair', 1, 12): -4523453324794345220218532139763162339606528,
    (1, 'pair', 1, 13): -6048912952475046519094643814187892117340160,
    (1, 'pair', 2, 4): 2653516209089065918113998454456028713975808,
    (1, 'pair', 2, 5): 3283537860125992009907362117626315015192576,
    (1, 'pair', 2, 6): 3555967205067875624558679815886614546087936,
    (1, 'pair', 2, 7): 3534913712169348699492880594888577951727616,
    (1, 'pair', 2, 8): 3274238671083282392934955830488506336018432,
    (1, 'pair', 2, 9): 2819242542349343153978545865229712318529536,
    (1, 'pair', 2, 10): 2208043907791752918478640252981636482727936,
    (1, 'pair', 2, 11): 1472749620923010470019574111793101410402304,
    (1, 'pair', 2, 12): 640467793139810546635331697862251332501504,
    (1, 'pair', 2, 13): -265833217653527568097164896577796087742464,
    (1, 'contain', 5): 3663307107262365279096734882094498413805568,
    (1, 'conv', 5, 11): 628665574687505885303402997556593125490688,
    (1, 'inc', 6): 86237647346757419407990473331993407913984,
    (1, 'contain', 6): 397567751731719880610491736066812364718080,
    (1, 'dis', 6): 959911398795965743744131091440114782437376,
    (1, 'inc', 8): 88752612739704557942176022240644944625664,
    (1, 'dis', 8): 826301759912626891904675070986235171307520,
    (1, 'inc', 12): 37348822115187510882389978638804133609472,
    (1, 'link', 0): 667028564730173061375451417235647442714624,
    (1, 'link', 1): -4469001756492823114682156814998117912936448,
    'int': 16167158814918277653380185477400515772940288,
    'cap': 531266229322835061781999214292394502017515520,
}),
('f', 9, 14, 4, 8): (100000000000000000000000,{
    ('MC', 1): 8588522437555623510404146392514341260335513600,
    ('MC', 2): 169261489111934097342159208708256523471552512,
    ('MC', 3): 175469352668170031870537500377484286230528,
    ('MC', 4): 4225673881617941497985677529886316560384,
    ('MC', 5): 16167739213678207060336955386729857024,
    ('MC', 6): 2480436880351884423557072923819769856,
    ('MC', 7): 147559957282799417281789540631052288,
    ('MC', 8): 108524806956343290763018757476450304,
    ('MC', 9): 81997676907368604942401851847868416,
    ('MC', 10): 56740023229926537295467429255708672,
    ('MC', 11): 32501193206134373606372798055317504,
    ('MC', 12): 9284665940902026727736611929325568,
    ('MC', 13): -12911185605083172292739995006926848,
    ('MC', 14): -34083614035022371509322146012725248,
    ('T', 14): 3765082359689833849937206132111029580121243648,
    ('ME', 1, 1): -2005851343469130535265087969558528,
    ('ME', 1, 2): -1564562564579246088352887293870080,
    ('ME', 1, 3): -1173648874397811272565875818889216,
    ('ME', 1, 4): -846018094272675951141777104175104,
    ('ME', 1, 5): -573895741415815678249376279429120,
    ('ME', 1, 6): -355065412641750487610851468509184,
    ('ME', 1, 7): -187576684430450551435622396985344,
    ('ME', 1, 8): -69718988122488620433716340064256,
    ('ME', 1, 10): 22871619177111586979077215485952,
    ('ME', 1, 12): -67687012187304765920052076609536,
    ('ME', 1, 13): -179429228849411399021411291889664,
    ('ME', 1, 14): -334627373989959758342565241290752,
    ('ME', 2, 3): 3534432207264481315552933969920,
    ('ME', 2, 4): 5653957869169398759297474625536,
    ('ME', 2, 5): 6609486070327045437220332765184,
    ('ME', 2, 6): 6606430641665060781074197512192,
    ('ME', 2, 7): 5814338139734342226819558670336,
    ('ME', 2, 8): 4373916806101609388346406076416,
    ('ME', 2, 9): 2402795900079963789565513170944,
    ('ME', 2, 11): -2750715574346042086632519106560,
    ('ME', 2, 12): -5778574162804735319378143215616,
    ('ME', 2, 13): -9024447585841436141934102970368,
    ('ME', 2, 14): -12440437760239888943658691461120,
    ('ME', 3, 5): 11155657838419849439608832,
    ('ME', 3, 8): 54628991339392949687418880,
    ('ME', 3, 9): 171617529646216531629047808,
    ('ME', 3, 10): 299976803372392794957021184,
    ('ME', 3, 11): 345117832372497030030819328,
    ('ME', 3, 12): 228653585257362043447541760,
    ('ME', 4, 9): 63437618527751198736384,
    ('ME', 4, 10): 123249945646002241273856,
    ('ME', 4, 11): 107389715602702589755392,
    ('ME', 5, 9): 1244202106882736783360,
    (0, 'pair', 1, 2): 9783416618158522757254242459293233721638912,
    (0, 'pair', 1, 3): -21778308646690701844555256462139358885969920,
    (0, 'pair', 1, 4): 6390037642603252142194002267727480267735040,
    (0, 'pair', 1, 5): 158586070199553109983369808156628951249190912,
    (0, 'pair', 1, 6): 249622181064690027441630477044747202335866880,
    (0, 'pair', 1, 7): 245302323693329263881881761063258583023484928,
    (0, 'pair', 1, 8): 150623961219642487407308674972614476701892608,
    (0, 'pair', 1, 9): -58731389287466383958700551849595348736540672,
    (0, 'pair', 1, 10): -29890859952305579914474033908802819545104384,
    (0, 'pair', 1, 12): -20259987947467023335514962836678512989962240,
    (0, 'pair', 1, 13): -51821713212316364303688154583856946115248128,
    (0, 'pair', 1, 14): -93860009806474158808400573863970212342136832,
    (0, 'pair', 2, 1): 961520810281883026994033745021605664293650432,
    (0, 'pair', 2, 2): 1389729408985186075720674117386184866712780800,
    (0, 'pair', 2, 3): 997981719688406929436772589617577431610163200,
    (0, 'pair', 2, 4): 1291664485830440412052619434866799273819766784,
    (0, 'pair', 2, 5): 1103547097417406004728940645544307445297315840,
    (0, 'pair', 2, 6): 987304734393458277869854184277355037810753536,
    (0, 'pair', 2, 7): 850396744791628100922741624357888488414117888,
    (0, 'pair', 2, 8): 712267200933710759802556252790462282354130944,
    (0, 'pair', 2, 9): 573320094690020864063145977948078229686321152,
    (0, 'pair', 2, 10): 452551966789160676275748476214918908078981120,
    (0, 'pair', 2, 11): 331064146118156925407951137779528958509842432,
    (0, 'pair', 2, 12): 215147547410300713427982557600747744904871936,
    (0, 'pair', 2, 13): 104795149460549568233872620543508778584113152,
    (0, 'contain', 3): 1808038879733297295212702665567304478063853568,
    (0, 'conv', 3, 9): 133971219720412637391860900472110374853804032,
    (0, 'contain', 4): 261285662858925248581495744618074156398804992,
    (0, 'dis', 4): 143996790949986170101366982659251884223627264,
    (0, 'conv', 4, 9): 267955743964146781055198863749510991827697664,
    (0, 'inc', 5): 54983508672773614450267208987771611587280896,
    (0, 'contain', 5): 27518739637767570358302509509199829674229760,
    (0, 'dis', 5): 35684436249660606803188930896549023513051136,
    (0, 'conv', 5, 9): 44569775705179989238219851853998413941047296,
    (0, 'inc', 6): 51550457056108522045124892510094932897169408,
    (0, 'dis', 6): 10981728307869967387278586916310377994125312,
    (0, 'conv', 6, 9): 88223523837559265713486403533152387445293056,
    (0, 'inc', 7): 40984961040506678126872394247053235676250112,
    (0, 'dis', 7): 32223698309191623161871222660180152338612224,
    (0, 'conv', 7, 9): 189162237944292805683162687258491094183182336,
    (0, 'inc', 8): 29732117311264976126334995381283566494154752,
    (0, 'dis', 8): 48643001467037900506204693209687335809056768,
    (0, 'conv', 8, 9): 243003662766666359287099193579377766831226880,
    (0, 'dis', 9): 81328092130758771047209658971616659533463552,
    (0, 'inc', 10): 672183045866888510989729513050479091777536,
    (0, 'contain', 10): 4315175899171070670380125486695485930471424,
    (0, 'dis', 10): 74307359654103249006829667519523220262748160,
    (0, 'inc', 11): 3179045381558060352998524594354300022423552,
    (0, 'dis', 11): 21778308646690699368675177891378809087721472,
    (0, 'dis', 12): 10476571329308499340320681092005004369199104,
    (0, 'contain', 13): 4190733221071871881281779307081185653424128,
    (0, 'link', 0): -62756852866391744018599258414268914778243072,
    (0, 'link', 1): -860999386739503488359980555789045772522094592,
    (1, 'pair', 1, 5): 1408010363124110850198003836006132850031067136,
    (1, 'pair', 1, 6): 1262613381868691302348406105961779233451671552,
    (1, 'pair', 1, 7): 1132801718882362977458363904117473335348035584,
    (1, 'pair', 1, 8): 933718312115565994607562520682344574384865280,
    (1, 'pair', 1, 9): 800264980059137284727462961133532599210213376,
    (1, 'pair', 1, 10): 654867998803718291475002830939542137438470144,
    (1, 'pair', 1, 11): 464201928297696561285820485309021978395410432,
    (1, 'pair', 1, 12): 265729995862767034782030040389880859171225600,
    (1, 'pair', 1, 13): 62616495320624639708357324247402263831642112,
    (1, 'pair', 1, 14): -149563644128867663288652491296673879130374144,
    (1, 'pair', 2, 4): 129344420722081856346117815028440215790288896,
    (1, 'pair', 2, 5): 151203841064827570712322720614778758729039872,
    (1, 'pair', 2, 6): 151133942657466383568952116425029368552620032,
    (1, 'pair', 2, 7): 133013406885666580124456771397621364411072512,
    (1, 'pair', 2, 8): 100061186988452414702997062214198547827392512,
    (1, 'pair', 2, 9): 54968263117760529726082462735201870012219392,
    (1, 'pair', 2, 11): -62927549296943273345187535420556121366069248,
    (1, 'pair', 2, 12): -132195241808083937897968651452956264003272704,
    (1, 'pair', 2, 13): -206450414441968372011262200157645298592645120,
    (1, 'pair', 2, 14): -284597312689867807376112861675249604562518016,
    (1, 'contain', 5): 244655244302928184155814290871211194910244864,
    (1, 'conv', 5, 12): 41077001759795155829996317511865157097095168,
    (1, 'dis', 6): 80446807534685261088137409588295020593545216,
    (1, 'conv', 6, 12): 4210312356185162012932379458581329348657152,
    (1, 'dis', 7): 5587531877108211194066246165976011230937088,
    (1, 'inc', 8): 3641669070100423985168595193984736393428992,
    (1, 'dis', 9): 68503158335694076495428239186276407434018816,
    (1, 'inc', 13): 1826549563942115207138953819967139870670848,
    (1, 'link', 0): 135753241343214218690736250562152315622522880,
    (1, 'link', 1): -559904859361757401545533587156832492850249728,
    'int': 1052733995449417326679944714539234211280191488,
    'cap': 34001038676661443954047949714713248129120993280,
}),
('f', 9, 15, 5, 9): (100000000000000000000000,{
    ('MC', 1): 223134596649413518527319184027075112761552797696,
    ('MC', 2): -1325337367197585258323879845084376483133128704,
    ('MC', 3): 10861093434108484273291769869008652042502144,
    ('MC', 4): 213159809548225675953720797266382665285632,
    ('MC', 5): 2187715203753005090486387608869845073920,
    ('MC', 6): 75081902367606107735054939792047341568,
    ('MC', 7): 716110139436950613363708689842700288,
    ('MC', 8): 152850426660509807682244259400908800,
    ('MC', 9): 100260371501376742381998413747060736,
    ('MC', 10): 61159046376344901663429900724338688,
    ('MC', 11): 31167876840531138131056920205721600,
    ('MC', 12): 9524811492926870411304487088029696,
    ('MC', 13): -3678389934588476480887284549287936,
    ('MC', 14): -8496849697529129785542177751826432,
    ('MC', 15): -4929144770805901740906201594462208,
    ('T', 15): 288958753181882943317808333428741898410188079104,
    ('ME', 1, 1): -661469788011579406528258045378560,
    ('ME', 1, 2): -424972782662668438243812067770368,
    ('ME', 1, 3): -188161011016075337049195887460352,
    ('ME', 1, 4): -66858390596957237878462829559808,
    ('ME', 1, 5): 541195846429832171228946759680,
    ('ME', 1, 6): 28737110448415229812687559983104,
    ('ME', 1, 7): 30675931602677383066952371535872,
    ('ME', 1, 8): 17756911344678261450963928743936,
    ('ME', 1, 10): -13813742898764240345196658688000,
    ('ME', 1, 11): -16025091340149453915323835088896,
    ('ME', 1, 13): 39949550637596871826287445934080,
    ('ME', 1, 14): 108629422454595326488264231092224,
    ('ME', 1, 15): 210014082502718519321895574175744,
    ('ME', 2, 3): 33498638941611430470894154153984,
    ('ME', 2, 4): 57559366960711522121943760240640,
    ('ME', 2, 5): 73840531965834333564675219783680,
    ('ME', 2, 6): 83724647714652212875131927658496,
    ('ME', 2, 7): 88361247779559134805526700883968,
    ('ME', 2, 8): 88707354352318113376625148035072,
    ('ME', 2, 9): 85561038257220503587810690727936,
    ('ME', 2, 10): 79589699684472593582151566360576,
    ('ME', 2, 11): 71353735859646858975320207261696,
    ('ME', 2, 12): 61325982898958471512304291676160,
    ('ME', 2, 13): 49907403401105344351279094169600,
    ('ME', 2, 14): 37439312744574466480136196718592,
    ('ME', 2, 15): 24212438701608489238179579166720,
    ('ME', 3, 4): 41468367986860817169514496,
    ('ME', 3, 7): 7577676472631181956874240,
    ('ME', 3, 10): 40571224567901298316279808,
    ('ME', 3, 11): 124476518516730690942271488,
    ('ME', 3, 12): 192553284947229248629768192,
    ('ME', 3, 13): 155009495588296694446424064,
    ('ME', 4, 9): 142005198505435539177472,
    ('ME', 4, 12): 9496405668316089155584,
    ('ME', 5, 9): 22814104853612366659584,
    ('ME', 5, 10): 15293402088660568899584,
    ('ME', 5, 11): 18020847014108607807488,
    ('ME', 6, 11): 2173634120971879972864,
    (0, 'pair', 1, 2): 19735933571891378860751556042665396055299850240,
    (0, 'pair', 1, 3): 10373655633907214149027472780534851903730745344,
    (0, 'pair', 1, 4): 16806515200720443527124867576843094169195905024,
    (0, 'pair', 1, 5): 14006946536877288217977022788090237131983683584,
    (0, 'pair', 1, 6): 17095440737536851034958777696056186101387231232,
    (0, 'pair', 1, 7): 16529253623654993797072062081695547938903687168,
    (0, 'pair', 1, 8): 12749099381520825307367121148851819561258844160,
    (0, 'pair', 1, 9): 6195947574215800997751493029898484049126621184,
    (0, 'pair', 1, 10): 490286066367614093265122622625541627473559552,
    (0, 'pair', 1, 11): -5374057715647106129410739727686338130649022464,
    (0, 'pair', 1, 12): -11898785058543698564964576116265793026137260032,
    (0, 'pair', 1, 13): -20489880801101984451209855813938641968606216192,
    (0, 'pair', 1, 14): -29857510624703874343645321260270699659055333376,
    (0, 'pair', 1, 15): -39979087677516367291237886021417200269404405760,
    (0, 'pair', 2, 1): -85758204609012637494684433847805801356597395456,
    (0, 'pair', 2, 2): -8226143607144587992744836818301106724477599744,
    (0, 'pair', 2, 3): -24735409813294659873612014567209887626977869824,
    (0, 'pair', 2, 4): 2573639524354220636961963945645590080101810176,
    (0, 'pair', 2, 5): -1576466968685228087300032672244861919209455616,
    (0, 'pair', 2, 6): 190496678830471249347487103464838531590914048,
    (0, 'pair', 2, 7): -846421920476112183827276754104465991390986240,
    (0, 'pair', 2, 8): -1622193916980419689679302488285467832142004224,
    (0, 'pair', 2, 9): -2151409043885210286890575345110400162800336896,
    (0, 'pair', 2, 10): -2426754681252072019724587162454796217509478400,
    (0, 'pair', 2, 11): -2448522702696540116771831356116919221292630016,
    (0, 'pair', 2, 12): -2216663701467276925515876861380693222611746816,
    (0, 'pair', 2, 13): -1731247243117990707353427664457326426647953408,
    (0, 'pair', 2, 14): -992337440846999460089545507005772139446927360,
    (0, 'contain', 3): 122263181550978477644339977543669864644101537792,
    (0, 'contain', 4): 16166971397596374057068335475050519510575480832,
    (0, 'contain', 5): 29680815576873437990012504928714512189293068288,
    (0, 'contain', 6): 5119534138418103654409438151754703727784624128,
    (0, 'inc', 7): 341325520373756629515184690109906662193102848,
    (0, 'inc', 8): 255077073872709836766789122440760927612567552,
    (0, 'dis', 9): 3792297175328380679003069677134638798413496320,
    (0, 'conv', 9, 10): 60776887717314269038710269036968224447528960,
    (0, 'contain', 10): 181228929015085902191517357037083826365399040,
    (0, 'dis', 10): 4764154253295486442212773806503051756973326336,
    (0, 'dis', 11): 3927523741772754459207705218747695221658615808,
    (0, 'conv', 11, 10): 198726257887343580186169108791009964036456448,
    (0, 'inc', 12): 121479864606498063720302526391506691730440192,
    (0, 'dis', 12): 1525129424636486000500353621017692993285521408,
    (0, 'inc', 13): 5351885617718909926113184107731037366255616,
    (0, 'dis', 13): 753947229210605748914624799801921100394266624,
    (0, 'contain', 14): 125642297656597042394739658887891764383842304,
    (0, 'link', 0): 11113914493659490823118859982865520878916993024,
    (0, 'link', 1): -789695875369523653676798935212878679620190208,
    (1, 'pair', 1, 5): -6052357065311791104667571108869335995327184896,
    (1, 'pair', 1, 6): -9707298251676212155204882531325953868554043392,
    (1, 'pair', 1, 7): -19281456233097002756089179459807164540987113472,
    (1, 'pair', 1, 8): -18427638293766309018977690014040470496709967872,
    (1, 'pair', 1, 9): -25088551435323713946901820332701535777461370880,
    (1, 'pair', 1, 10): -39904097820564054061407587880408312694087614464,
    (1, 'pair', 1, 11): -43559039006928459900137696564112112606876008448,
    (1, 'pair', 1, 12): -52144075281814717108386858634516650581446098944,
    (1, 'pair', 1, 13): -61276455458758833979519291744901186473116565504,
    (1, 'pair', 1, 14): -70642884582503548631210879668981896091122270208,
    (1, 'pair', 1, 15): -80265784616567355469470881589878265000480473088,
    (1, 'pair', 2, 4): 11850963226192231216618919168644210725199282176,
    (1, 'pair', 2, 5): 15203110720916751542777725208521723206233489408,
    (1, 'pair', 2, 6): 17238162502195411221968252803674051767932289024,
    (1, 'pair', 2, 7): 18192797338629221351386231032289892584717811712,
    (1, 'pair', 2, 8): 18264057612719965698983314662047132056482217984,
    (1, 'pair', 2, 9): 17616259029972705754996270406243286840971886592,
    (1, 'pair', 2, 10): 16386813371109192934217095292194595285371977728,
    (1, 'pair', 2, 11): 14691101455325246652794505326095177046292430848,
    (1, 'pair', 2, 12): 12626476045883645017382769054551938988920274944,
    (1, 'pair', 2, 13): 10275491786157914631157760038370847620390191104,
    (1, 'pair', 2, 14): 7708422485826057801065979202847358321998954496,
    (1, 'pair', 2, 15): 4985126415046465271092224560102509416107999232,
    (1, 'contain', 5): 15419119780523993009194309602745506448451567616,
    (1, 'dis', 8): 675449633158274549821935950390710328889442304,
    (1, 'conv', 9, 13): 2847366426666686448827950728385564897391411200,
    (1, 'dis', 10): 6075443565504124264987962736686974857254010880,
    (1, 'inc', 12): 94351250834325488230717762277710657258258432,
    (1, 'link', 0): 7007088681088938841394917005875327360854654976,
    (1, 'link', 1): -15578575070291382988453148412690604503804674048,
    'int': 70262042156401951762457568517180227600710107136,
    'cap': 2176066475306332413059068781741647880263743569920,
}),
('f', 9, 16, 6, 5): (100000000000000000000000,{
    ('MC', 1): 11285588490889657725520890824884407202220852903936,
    ('MC', 2): 404792603489458157246974834331628954566539608064,
    ('MC', 3): 67612636547660497499815295168687692968886272,
    ('MC', 4): 31837723705421245987801945687477112105074688,
    ('MC', 5): 72796045959989540909252814944807581384704,
    ('MC', 6): 1243013575218030760207875341275327627264,
    ('MC', 7): 9100994536445074082251805372337618944,
    ('MC', 8): 13493465315408940279491698768727769088,
    ('MC', 9): 4116870954500630918634102509226950656,
    ('MC', 10): 3106849052803703670381456318540021760,
    ('MC', 11): 2297250726737776896966007931042529280,
    ('MC', 12): 1536946133150295955618987979353096192,
    ('MC', 13): 795269680355010323624358877597794304,
    ('MC', 14): 109508162500796264357469616464723968,
    ('MC', 15): -530831700377565943259313150925733888,
    ('MC', 16): -1124620196041261489234165387419975680,
    ('ME', 1, 1): -60247716611141299619593854677680128,
    ('ME', 1, 2): -48099250938417803129950768533078016,
    ('ME', 1, 3): -37235335596476737611769884528607232,
    ('ME', 1, 4): -28198875612993118829379371684331520,
    ('ME', 1, 5): -20596450739620833688108498384060416,
    ('ME', 1, 6): -14294252087082144981075847056195584,
    ('ME', 1, 7): -9175891923507765796252070944178176,
    ('ME', 1, 8): -5141274551310081593241152427917312,
    ('ME', 1, 9): -2105831943456532412459806325997568,
    ('ME', 1, 11): 1230983179826431210797900914229248,
    ('ME', 1, 12): 1627072430064022225324075498078208,
    ('ME', 1, 13): 1213362025560913600562231823564800,
    ('ME', 1, 15): -2017928622446904112816587221762048,
    ('ME', 1, 16): -4860586341285510521399160598429696,
    ('ME', 2, 3): 162484123017611484681786085081088,
    ('ME', 2, 4): 263197480416039411640676128915456,
    ('ME', 2, 5): 315338270067173942901073084678144,
    ('ME', 2, 6): 330078611929929780395232213336064,
    ('ME', 2, 7): 316956176362398059328465853743104,
    ('ME', 2, 8): 283989620377232341930560555319296,
    ('ME', 2, 9): 237769944898352138507468610207744,
    ('ME', 2, 10): 183584591922697336925812428898304,
    ('ME', 2, 11): 125484933541205801071632650862592,
    ('ME', 2, 12): 66311935744282942974987262230528,
    ('ME', 2, 13): 7725231578859578714869775466496,
    ('ME', 2, 14): -49767559741628358201475388669952,
    ('ME', 2, 15): -106781111106407724794335299895296,
    ('ME', 2, 16): -165027918517350075588398574206976,
    ('ME', 3, 8): 7104494253272171374136262656,
    ('ME', 3, 9): 14207824402168101604174069760,
    ('ME', 3, 10): 15499712928729919227762311168,
    ('ME', 3, 11): 12033479040632943994619297792,
    ('ME', 3, 12): 6667167129962502396540092416,
    ('ME', 3, 13): 2161150138308758031705309184,
    ('ME', 4, 4): 3274892877990844741000888320,
    ('ME', 4, 5): 1680205181037490695709917184,
    ('ME', 4, 8): 5303323046224265866050011136,
    ('ME', 4, 9): 13216144113612071521277181952,
    ('ME', 4, 10): 19412182809709546341608194048,
    ('ME', 4, 11): 21118106971548685021288071168,
    ('ME', 4, 12): 17114920435451725304521818112,
    ('ME', 4, 13): 8588586010095986638447443968,
    ('ME', 4, 16): 22305763547412977710079672320,
    ('ME', 5, 6): 189383568657911872195919872,
    ('ME', 5, 9): 203493269555774045389062144,
    ('ME', 5, 10): 327158480376074681213517824,
    ('ME', 5, 11): 330394629496199682868641792,
    ('ME', 5, 12): 227445089291619384774623232,
    ('ME', 5, 13): 88073858102866069419982848,
    ('ME', 6, 9): 7801069004182531099066368,
    ('ME', 6, 10): 7947042779333269877948416,
    ('ME', 6, 11): 7347488067972572251160576,
    ('ME', 6, 12): 4121926455722121069854720,
    ('ME', 6, 15): 868257278299830703095808,
    ('ME', 7, 10): 109099445082835141001216,
    ('ME', 7, 11): 799101184535576272961536,
    ('ME', 7, 12): 725032263123675201404928,
    (0, 'pair', 1, 2): -801522387574989841896312835413674589344761905152,
    (0, 'pair', 1, 3): -531218865694658613388950919772732166196049215488,
    (0, 'pair', 1, 4): -85636159640600911448772820261525443756280512512,
    (0, 'pair', 1, 5): 359946546413457865459114272788213747887806349312,
    (0, 'pair', 1, 6): 297495828549913769436609987100313004872411643904,
    (0, 'pair', 1, 8): 1044576201252068923191415001902016811620836048896,
    (0, 'pair', 1, 9): 547644226035691177876970753017298547213539999744,
    (0, 'pair', 1, 10): 1152248500588567783824910742325903442644498907136,
    (0, 'pair', 1, 11): -364501453978795366441624260295826482319471935488,
    (0, 'pair', 1, 12): 925941748825769448399681304926454692688252895232,
    (0, 'pair', 1, 13): 149451259301307729733116368872911366695499595776,
    (0, 'pair', 1, 14): 399724066398797631400790573196181485051946467328,
    (0, 'pair', 1, 15): -222260400894449096227912618869865172354094596096,
    (0, 'pair', 1, 16): -446315558087832319087564576705993766079016468480,
    (0, 'pair', 2, 1): -30881507577476054864787653485515982409664823296,
    (0, 'pair', 2, 2): 851805517179177047427085905398525046594604105728,
    (0, 'pair', 2, 4): 1814659972330801637719354498961800957086889148416,
    (0, 'pair', 2, 5): 1752833623715736893104371180972649850473747054592,
    (0, 'pair', 2, 6): 1685544869624779609609061327310591638412583763968,
    (0, 'pair', 2, 7): 1206864918656495182049424877244851853016923373568,
    (0, 'pair', 2, 8): 936330765739479355997964412956430972712577400832,
    (0, 'pair', 2, 9): 1268590005712671559646079056543301582748200730624,
    (0, 'pair', 2, 10): 695530226863174638934021736825432950215591067648,
    (0, 'pair', 2, 11): 678090075476998044651551558714206229681087184896,
    (0, 'pair', 2, 12): 775554660361466913255172960364527719426033713152,
    (0, 'pair', 2, 13): 564025506568112775844959165982194770035221725184,
    (0, 'pair', 2, 14): 442020934588737185824620902803014506873161252864,
    (0, 'pair', 2, 15): 275384874877718671608136573420000796732737716224,
    (0, 'pair', 2, 16): 107413379972612726912708209098981371344926539776,
    (0, 'contain', 3): 10059911363044808467687346874286662571204422926336,
    (0, 'conv', 3, 11): 139035481074558153330495803704115055511260364800,
    (0, 'inc', 4): 219596591264418277772796326739190527853682753536,
    (0, 'contain', 4): 2150984215164239337218037757586612279531611881472,
    (0, 'inc', 5): 221405383823122831005771418416692259136460554240,
    (0, 'conv', 5, 11): 332754239743874107585289982228617729329030234112,
    (0, 'dis', 7): 743078534603971380105944870179002819549549559808,
    (0, 'inc', 9): 49644790786910170379019396819033363727677128704,
    (0, 'inc', 10): 61941476320909540432160151288346636709756141568,
    (0, 'conv', 10, 11): 1289795102370999602032224060200575454401408270336,
    (0, 'inc', 12): 165347289661541912755793849909377310271524044800,
    (0, 'inc', 13): 43706586499629980280659105641895739341206978560,
    (0, 'dis', 13): 377212698828013402955734167043878489016135319552,
    (0, 'inc', 14): 67993278807480275239265104328115847586306326528,
    (0, 'dis', 14): 397243413610854668948193067406539521966647279616,
    (0, 'conv', 14, 11): 854752132215564030365421234160852301066228727808,
    (0, 'inc', 15): 30457421849466739905006101076634729082368557056,
    (0, 'link', 0): 26961675632897963667559126463562548515316957184,
    (0, 'link', 1): -605259041538024184996097457692460459760753311744,
    (1, 'pair', 1, 5): 1835282353768458450293396496087293543352484495360,
    (1, 'pair', 1, 6): 1801735311962071744231257774467191161446272598016,
    (1, 'pair', 1, 7): 1961299594830673967286008436245506419214518321152,
    (1, 'pair', 1, 8): 2308447127969614704825454425202990914857794011136,
    (1, 'pair', 1, 9): 1863344679495408093877311788501685678031968927744,
    (1, 'pair', 1, 10): 2207053669054904724885049059425807995283598999552,
    (1, 'pair', 1, 11): 406567718171208890856182409884920228244992557056,
    (1, 'pair', 1, 12): 324472114605982528878358472173413633261792395264,
    (1, 'pair', 1, 13): 40111313437239385313181410228106778168206032896,
    (1, 'pair', 1, 14): -245137529044747882558142771158542157233822629888,
    (1, 'pair', 1, 15): -530895537251833620563238146643738382525597220864,
    (1, 'pair', 1, 16): -816144379733820589269020674168248564705669414912,
    (1, 'pair', 2, 4): 487710244865858056769083376754912601711535194112,
    (1, 'pair', 2, 5): 584328180752087459346245951403390321122051358720,
    (1, 'pair', 2, 6): 611642331814351844422396054999057286567311704064,
    (1, 'pair', 2, 7): 587326193780808313154908860938236578970300579840,
    (1, 'pair', 2, 8): 526238499983381692671806215956316869462629285888,
    (1, 'pair', 2, 9): 440592508198836273058928398938368324378503938048,
    (1, 'pair', 2, 10): 340185955194884725421479880291349029256406499328,
    (1, 'pair', 2, 11): 232526115248585872643206179380311435580190752768,
    (1, 'pair', 2, 12): 122877355696002318397826266926301885565123952640,
    (1, 'pair', 2, 13): 14315010079182577539335362362226033134063845376,
    (1, 'pair', 2, 14): -92220292951127431722925628597573871916579553280,
    (1, 'pair', 2, 15): -197867554668205024699983208042783920209585504256,
    (1, 'pair', 2, 16): -305800064736846331100013278562047056839450820608,
    (1, 'contain', 5): 467342711898480708075276537738014898128752214016,
    (1, 'conv', 5, 14): 66239774794023617867977028931063498714153746432,
    (1, 'inc', 6): 41950300112600165468398256227423843729151098880,
    (1, 'contain', 6): 135381459107544475541435904240392567730290556928,
    (1, 'dis', 6): 686528380409351647587782548806931995494646284288,
    (1, 'conv', 6, 14): 22436671289572843986814138788781151207785758720,
    (1, 'dis', 7): 239949030047305791712991331094274936475020689408,
    (1, 'conv', 7, 14): 15108697147712583837533447071930988185065095168,
    (1, 'inc', 8): 160741647305452499669972400115216632256105807872,
    (1, 'dis', 8): 79905986261019886279251241017923436549117050880,
    (1, 'conv', 8, 14): 479010018781380510850415492597125602697801629696,
    (1, 'dis', 9): 233102905306501366107743582598337512970297278464,
    (1, 'inc', 10): 157303103726008372855854078430184029917208903680,
    (1, 'dis', 10): 51560355523759586917320109942678399144568029184,
    (1, 'conv', 10, 14): 1844697430138889707719294263554749870988035358720,
    (1, 'dis', 11): 211148707601331642772532273969409881477759369216,
    (1, 'conv', 11, 14): 6598261646228710346582619001150041383778648064,
    (1, 'link', 0): 178713539451677106490991163039320850747000619008,
    (1, 'link', 1): -659660249216364227559661533164290359521158627328,
    'int': 5604491038868607404350700920024022354599656554496,
    'cap': 139268254419605274435780402031465464336879588474880,
}),
('k', 5, 4, 4): (737280,{
    0: 15,
    1: 165,
    2: 203,
    3: 1761,
}),
('k', 5, 5, 5): (2949120,{
    't': 24455,
    0: 30,
    1: 15,
    3: 645,
    4: 993,
}),
('k', 5, 6, 12): (1056964608,{
    't': 5326768,
    0: 84,
    1: 924,
    2: 3347,
    3: 3231,
    5: 187564,
}),
('k', 7, 10, 74): (2111431499136368640,{
    0: 693,
    1: 249249,
    5: 46106324,
    8: 7489623848,
    12: 3474410507832,
}),
('k', 7, 4, 4): (13996800,{
    0: 10,
    1: 290,
    2: 1793,
    3: 4541,
}),
('k', 7, 5, 5): (41990400,{
    0: 20,
    1: 5,
    3: 865,
    4: 4741,
}),
('k', 7, 6, 6): (38093690880,{
    't': 645162,
    0: 21,
    1: 609,
    2: 6944,
    5: 1392532,
}),
('k', 7, 7, 8): (1959104102400,{
    0: 720,
    1: 180,
    3: 31140,
    4: 170676,
    7: 41320309,
}),
('k', 7, 8, 18): (8145954857779200,{
    0: 3465,
    1: 100485,
    2: 1145760,
    5: 229767780,
    8: 5542221727,
    9: 95723192187,
}),
('k', 7, 9, 34): (363076845089587200,{
    0: 102960,
    1: 25740,
    3: 16656354,
    7: 5965753079,
    10: 943740874842,
}),
('k', 8, 10, 36): (236983030903907642970,{
    0: 3465,
    1: 142065,
    2: 2233770,
    5: 813026280,
    8: 246865941952,
    12: 213430285056384,
}),
('k', 8, 11, 64): (299275713312934794836400,{
    0: 4375800,
    3: 900102060,
    7: 598509550210,
    10: 177926637588780,
    14: 178197529790615621,
}),
('k', 8, 4, 4): (4941258,{
    0: 1,
    1: 41,
    2: 257,
    3: 1163,
}),
('k', 8, 5, 5): (172944030,{
    't': 50340,
    0: 25,
    1: 5,
    3: 1430,
    4: 11536,
}),
('k', 8, 6, 6): (747429508854,{
    0: 63,
    1: 2583,
    2: 40614,
    5: 12281978,
    6: 7500954,
}),
('k', 8, 7, 7): (3737147544270,{
    0: 225,
    1: 45,
    3: 12870,
    4: 103824,
    7: 42842576,
}),
('k', 8, 8, 10): (32900601263904990,{
    0: 1155,
    1: 47355,
    2: 744590,
    5: 271008760,
    9: 246865941952,
}),
('k', 8, 9, 22): (116647586299299510,{
    0: 2925,
    1: 585,
    3: 167310,
    4: 1349712,
    7: 556953488,
    10: 26812976064,
    11: 512277715776,
}),
('k', 9, 10, 26): (1377020622064802856960,{
    0: 1365,
    1: 75075,
    2: 1555190,
    5: 952623880,
    9: 1484302298752,
    12: 122240265958708,
    13: 2601291051413236,
}),
('k', 9, 4, 4): (14680064,{
    0: 1,
    1: 55,
    3: 3418,
}),
('k', 9, 5, 5): (939524096,{
    't': 350552,
    0: 1,
    1: 55,
    3: 3418,
    4: 38984,
}),
('k', 9, 6, 6): (420906795008,{
    0: 7,
    1: 385,
    3: 23926,
    5: 3198204,
    6: 4965436,
}),
('k', 9, 7, 7): (86586540687360,{
    0: 1080,
    1: 180,
    3: 79020,
    4: 873756,
    7: 583959959,
}),
('k', 9, 8, 8): (25860513485291520,{
    0: 105,
    1: 5775,
    2: 119630,
    5: 73278760,
    9: 114177099904,
}),
('k', 9, 9, 14): (50716161303725998080,{
    0: 154440,
    1: 25740,
    3: 73773414,
    7: 83797817389,
    10: 1214070039579,
    11: 152446578623691,
}),
('m', 7, 4, 5, 6, 5, 0): (100000000000000000000000,{
    'total': 69005247813410987400232960,
    (0, 1): -30370262390670539018469376,
    (0, 2): -12368804664723026959400960,
    (0, 3): -4338817159516864406093824,
    (0, 4): -1145980841316116496121856,
    (0, 5): -160974593919199937036288,
}),
('m', 7, 5, 6, 6, 6, 0): (100000000000000000000000,{
    'total': 256747251570349843912065024,
    (0, 1): -120536829892306829083410432,
    (0, 2): -53510739572797076255277056,
    (0, 3): -21361010293330178736128000,
    (0, 4): -7024126851906947153657856,
    (0, 5): -1524536970139990667296768,
    (0, 7): 113963994594088289566720,
}),
('m', 7, 6, 7, 6, 7, 0): (100000000000000000000000,{
    'total': 708928429480911509118779392,
    'cap': 31826896500000001343548976791552,
    (0, 1): -296476289641220732757213184,
    (0, 2): -113693556256321778751635456,
    (0, 3): -38045486999464510064951296,
    (0, 4): -10164371987862200596299776,
    (0, 5): -1729672160409352910405632,
    (0, 7): 68378396756453544165376,
}),
('m', 7, 7, 8, 6, 6, 0): (100000000000000000000000,{
    'total': 5835588550688916904771321856,
    'cap': 1356476074800000067293330194563072,
    (0, 1): -2501212479494088053596618752,
    (0, 2): -971210391928532454552371200,
    (0, 3): -327670312539842989378240512,
    (0, 4): -88895961716631665622646784,
    (0, 5): -15791666119327210442588160,
    (0, 7): 999220691646466798649344,
    (0, 8): 241569517133270372843520,
}),
('m', 9, 4, 5, 6, 5, 0): (100000000000000000000000,{
    'total': 133451120256058432656769024,
    (0, 1): -61603983132652485136613376,
    (0, 2): -26300482650002517793964032,
    (0, 3): -9737479042828826409172992,
    (0, 4): -2777239241985466373767168,
    (0, 5): -452512320276380161933312,
}),
('m', 9, 5, 6, 6, 6, 0): (100000000000000000000000,{
    'total': 842391077400325501082402816,
    (0, 1): -419708754344596439344087040,
    (0, 2): -193449154988927092449607680,
    (0, 3): -78675480483307417453461504,
    (0, 4): -25931261873239878575063040,
    (0, 5): -5557369602314330250936320,
    (0, 7): 385285799530394965508096,
}),
('m', 9, 6, 7, 6, 7, 0): (100000000000000000000000,{
    'total': 2267572681190429819978907648,
    'cap': 817804859109677357526462706483200,
    (0, 1): -977860929277435724177604608,
    (0, 2): -381248221733836257685929984,
    (0, 3): -128132251672886236661415936,
    (0, 4): -34013428978338928592420864,
    (0, 5): -5694083918276725548515328,
    (0, 7): 211285761032799553323008,
}),
('m', 9, 7, 8, 6, 5, 0): (100000000000000000000000,{
    'total': 44734707567192285715632226304,
    'cap': 56825942467718920014550616518950912,
    (0, 1): -19190800083406270123340726272,
    (0, 2): -7360434000957213622457597952,
    (0, 3): -2415386370915956461899087872,
    (0, 4): -623769073088397954802253824,
    (0, 5): -101714996996691920227926016,
    (0, 7): 3742136102695414882369536,
    (0, 10): 263727024737936652369920,
}),
('m', 9, 7, 8, 6, 6, 3): (100000000000000000000000,{
    'total': 7083376790549653265975621976064,
    'cap': 51966455301524193526020626198822912,
    (0, 1): -4379648630735775338132930560,
    (0, 2): -2048299247950105067802066944,
    (0, 3): -1026438720013166716418785280,
    (0, 4): -562236539637349893286133760,
    (0, 5): -256658467758010456258641920,
    (2, 0): -2076336588123276014142881792,
    (2, 1): -697974503427304104717713408,
    (2, 2): -189173819926399157717172224,
    (2, 3): -25694987722242488130338816,
    (3, 0): -1699439297644905825820475392,
    (3, 1): -551512711061921777542234112,
    (3, 2): -125318766188268358033473536,
    (3, 4): 7603405374520108374818816,
    (4, 0): -63121093562822982780321792,
    (4, 1): -2718608388059226238353408,
    (4, 3): 172930340986566094094336,
    (5, 0): -25291361553780456665645056,
    (7, 1): 88569844716490509516800,
    (9, 1): 87194237340243904692224,
    (9, 2): 171136162414459988475904,
}),
('m', 9, 8, 9, 6, 0, 0): (100000000000000000000000,{
    'total': 289095701867255638432719831040,
    (0, 1): -115159848556786158973388587008,
    (0, 2): -40956443945592113955447242752,
    (0, 3): -12464751272998149950202183680,
    (0, 4): -2992476310441891247882764288,
    (0, 5): -456325233840754976087867392,
    (0, 7): 15396714313276159382519808,
    (0, 10): 1875212094091111060996096,
    (0, 11): 1168674085055868579086336,
    (0, 12): 194852107975116070060032,
}),
('m', 9, 8, 9, 6, 3, 1): (100000000000000000000000,{
    'total': 4037073498867327217321495232512,
    'cap': 4289939068260482954223167519280070656,
    (0, 1): -183853917058285809467691892736,
    (0, 2): -66612966650990646139186839552,
    (0, 3): -20349797240154061191434469376,
    (0, 4): -4794832737362856148419477504,
    (0, 5): -692613651004896400350642176,
    (0, 7): 16768752401945952576864256,
    (0, 11): 1028780930519455217221632,
    (0, 12): 77245147211228692611072,
    (2, 0): -10157025478027663841012219904,
    (2, 1): -3292538945320931754088857600,
    (2, 2): -846911158886630583338795008,
    (2, 3): -139190999720029243169570816,
    (2, 5): 5552477968971813091278848,
    (2, 8): 880756533620543810699264,
    (2, 9): 557754450316498764300288,
    (2, 10): 52109177283592616673280,
    (3, 0): -2760928541915415587548299264,
    (3, 1): -701426218445466642635816960,
    (3, 2): -113711509906985538904129536,
    (3, 4): 4391464761346968367661056,
    (3, 7): 656756580980486154747904,
    (3, 8): 414780959334009690652672,
    (3, 9): 49254597524440123179008,
}),
('m', 9, 8, 9, 6, 7, 2): (100000000000000000000000,{
    'total': 27192699629063665477645135511552,
    'cap': 3885224624277860658812772417737326592,
    (0, 1): -140724926520405464697544900608,
    (0, 2): -54455071083367055111621705728,
    (0, 3): -17746346669361014275355705344,
    (0, 4): -4390814750875601628815163392,
    (0, 5): -631484795569088004714659840,
    (2, 0): -24301836331292916973635108864,
    (2, 1): -4335909159973992936129953792,
    (2, 2): -866758535752839259546976256,
    (2, 3): -95412693256998073346818048,
    (2, 6): 1436043373045898763304960,
    (2, 9): 293405146523400459517952,
    (2, 10): 20509184242304245825536,
    (3, 0): -20150793032593155315950682112,
    (3, 1): -3474762634029597100540428288,
    (3, 2): -548134749545734968931516416,
    (3, 4): 18676875013508654295941120,
    (3, 9): 48003176149478105153536,
    (4, 0): -4247720105366948348830941184,
    (4, 1): -7491749700030586840678400,
    (4, 3): 529169478293714488000512,
    (4, 5): 54311757421581655080960,
    (4, 6): 724573129455516054978560,
    (5, 0): -2104436147523903085049020416,
    (5, 5): 116087546376988945022976,
    (5, 6): 404461276206100958412800,
}),
('meet', 9, 8, 4): (100000000000000000000000,{
    'mass': 30402227965617504023087144763392,
    'cap': 4027944471437576034648684519426621440,
    (0, 1): -155872319623938148325000216576,
    (0, 2): -56554799345503087869273571328,
    (0, 3): -16941845382722960253182279680,
    (0, 4): -3761795971150270251682234368,
    (0, 5): -470120592138339071104647168,
    (0, 12): 930781913013835343593472,
    (2, 0): -1889373847370501448792014848,
    (2, 1): -549320900230220035152412672,
    (2, 2): -129997010801308137041166336,
    (2, 3): -19880140881606660593811456,
    (2, 5): 644231283848698470072320,
    (2, 10): 223367153365855475073024,
    (3, 0): -305631163896321397355446272,
    (3, 1): -44399168506971619558686720,
    (3, 2): -2925437224045933240516608,
    (3, 5): 566752305914898230018048,
    (3, 6): 810594721602785115111424,
    (3, 7): 536311264606722612789248,
    (3, 8): 180447325789148296511488,
    (4, 0): -114292728458458417160257536,
    (4, 1): -10346258726193925625741312,
    (4, 3): 38137361387640131158016,
    (4, 5): 100425174812121685295104,
    (4, 6): 118856748353053456859136,
    (4, 7): 40724797264516964417536,
    (5, 0): 42224222861028653633896448,
    (5, 1): 18441140894196182101786624,
    (5, 2): 2718987357351514919141376,
}),
('s', 5, 5, 5, 5, 5): (100000000000000000000000,{
    ('MC', 1): 1032951941176470115855630336,
    ('MC', 2): 271381823529411683826008064,
    ('MC', 3): 37654647058823515343945728,
    ('MC', 4): -8817823529411763257737216,
    ('MC', 5): -17373823529411770580992000,
    ('ME', 1, 1): -3147945882352941271089152,
    ('ME', 1, 2): -2053030588235293898309632,
    ('ME', 1, 3): -440731764705882540081152,
    ('ME', 2, 2): -232868823529411691151360,
    ('ME', 2, 4): 42360000000000044040192,
    ('ME', 3, 3): 18287647058823502364672,
}),
('s', 5, 6, 6, 5, 6): (100000000000000000000000,{
    ('MC', 1): 3872626233846168751861399552,
    ('MC', 2): 1544007403076919717657575424,
    ('MC', 3): 347169495384616134420463616,
    ('MC', 4): 51615587692307643671511040,
    ('MC', 5): -30097396923077020591587328,
    ('MC', 6): -43589458461538342148243456,
    ('T', 6): 77856346153846136104980316160,
    ('ME', 1, 1): -5802830769230763144511488,
    ('ME', 1, 2): -3105939692307692681953280,
    ('ME', 1, 3): -539815384615382713106432,
    ('ME', 1, 5): 80972307692304994402304,
    ('ME', 2, 2): -268301538461539446554624,
    ('ME', 2, 6): 214153846154910007296,
    ('ME', 3, 3): 19707692307692386254848,
    ('ME', 4, 4): 321230769230677409792,
}),
('s', 5, 7, 6, 5, 0): (100000000000000000000000,{
    ('MC', 1): 10628817442253523215676604416,
    ('MC', 2): 2841781926760565593234997248,
    ('MC', 3): 892234298591548820670119936,
    ('MC', 4): 163864698591550367110004736,
    ('MC', 5): 57771718309860132918394880,
    ('MC', 6): 106130005633800996720214016,
    ('T', 0): 337008380281690892959112757248,
    ('ME', 0, 1): -68737892957746285311426560,
    ('ME', 0, 2): -25619265802816814695055360,
    ('ME', 0, 3): -6788085183098568818294784,
    ('ME', 0, 4): -1799423999999991074521088,
    ('ME', 0, 6): 541035267605577137651712,
    ('ME', 0, 7): 9673915492810964860928,
    ('ME', 1, 1): -17161484619718343604043776,
    ('ME', 1, 2): -6355665727699536350019584,
    ('ME', 1, 3): -1286756056338026433871872,
    ('ME', 1, 5): 250316619718309059756032,
    ('ME', 2, 1): -6040399323943654339379200,
    ('ME', 2, 2): -1227643192488259164831744,
    ('ME', 2, 4): 60507042253521431822336,
    ('ME', 3, 1): -1332434028169020020097024,
    ('ME', 4, 2): 101723943661972156841984,
    ('ME', 5, 1): 444587267605632687013888,
    ('ME', 6, 1): 91355943661969422155776,
}),
('s', 5, 7, 7, 6, 3): (100000000000000000000000,{
    ('MC', 1): 32904563312208639091049234432,
    ('MC', 2): 9982059680208734059038244864,
    ('MC', 3): 2465474079513045413660721152,
    ('MC', 4): 549954510121745686848339968,
    ('MC', 5): 79872276382601066311581696,
    ('MC', 6): -78392795617397989236015104,
    ('MC', 7): -135458445008691990898933760,
    ('T', 3): 1215455739130434099461775949824,
    ('ME', 1, 1): -17045098852173891212673024,
    ('ME', 1, 2): -11723816347826082992357376,
    ('ME', 1, 3): -3559233808695647549784064,
    ('ME', 1, 4): -705336208695649760182272,
    ('ME', 1, 6): 33956452173913727696896,
    ('ME', 2, 2): -1779767999999996009119744,
    ('ME', 2, 3): -705260660869566864293888,
    ('ME', 2, 5): 33805356521739962548224,
    ('ME', 3, 4): 33805356521738725228544,
}),
('s', 5, 8, 8, 6, 5): (100000000000000000000000,{
    ('MC', 1): 643311919104846228165708742656,
    ('MC', 2): 163320316073723837871386787840,
    ('MC', 3): 21536626361568874424610848768,
    ('MC', 4): 4700766632898062623879200768,
    ('MC', 5): 986268532872269946052149248,
    ('MC', 6): -146880215927735421482565632,
    ('MC', 7): -446306813501940126829248512,
    ('MC', 8): -484284059850324982783541248,
    ('T', 5): 21824698277419354914313975365632,
    ('ME', 1, 1): -70217275370322858279436288,
    ('ME', 1, 2): -46605337455484015877292032,
    ('ME', 1, 3): -15547012490322621375709184,
    ('ME', 1, 4): -4563717367741938797641728,
    ('ME', 1, 6): 1668889455483852198772736,
    ('ME', 1, 7): 1485841641290297868550144,
    ('ME', 2, 2): -5067527783225804770508800,
    ('ME', 2, 3): -1735318141935481761300480,
    ('ME', 2, 5): 430707963870966341173248,
    ('ME', 2, 6): 483330270967741760405504,
    ('ME', 2, 7): 304314642580644405706752,
    ('ME', 3, 4): 33888000000000310378496,
    ('ME', 5, 5): 2386079999999972737024,
}),
('s', 5, 9, 8, 5, 0): (100000000000000000000000,{
    ('MC', 1): 3835253733508465925413046059008,
    ('MC', 2): 1667355509387527503748662296576,
    ('MC', 3): 50351718290015984497861853184,
    ('MC', 4): 7101114476404742791920353280,
    ('MC', 5): 3403565101947077669804834816,
    ('MC', 6): 1602534703489803703027761152,
    ('MC', 7): 896992712611516499883982848,
    ('MC', 8): 327960771417442385783685120,
    ('T', 0): 96393691235328923847518788255744,
    ('ME', 0, 1): -1251956584212540292104978432,
    ('ME', 0, 2): -546767084597392454463782912,
    ('ME', 0, 3): -274462219013052790929883136,
    ('ME', 0, 4): -109868497716378845243768832,
    ('ME', 0, 6): 71659628291873340062171136,
    ('ME', 0, 7): 114615114738189034074406912,
    ('ME', 0, 8): 137208979793683975264796672,
    ('ME', 0, 9): 148450456030989337619333120,
    ('ME', 1, 1): -298940172557805238309879808,
    ('ME', 1, 2): -53293450093811086387052544,
    ('ME', 1, 3): -14443357377347273277571072,
    ('ME', 1, 5): 7027836926652573934419968,
    ('ME', 1, 6): 9531103566820971875663872,
    ('ME', 1, 7): 8543586834189402840760320,
    ('ME', 1, 8): 4990255318231534742274048,
    ('ME', 2, 1): -111380458926313683952861184,
    ('ME', 2, 2): -4646377557895131550449664,
    ('ME', 2, 4): 99469136842130133614592,
    ('ME', 2, 5): 12892496842119236812800,
    ('ME', 3, 1): -41697136917894121681584128,
    ('ME', 3, 6): 3277844210525748592640,
    ('ME', 4, 2): 1273063595789605501140992,
    ('ME', 5, 1): 23824550273684074968121344,
    ('ME', 5, 2): 1206823141052761767936000,
    ('ME', 6, 1): 33841567877894683175682048,
    ('ME', 6, 2): 635982778947438316093440,
    ('ME', 6, 3): 8907789473683476578304,
    ('ME', 7, 1): 32083525263157750426238976,
    ('ME', 8, 1): 21113469701052001998077952,
    ('ME', 8, 3): 7029221052639380242432,
}),
('s', 7, 11, 10, 5, 0): (100000000000000000000000,{
    ('MC', 1): 1082063748399181303497215895207411712,
    ('MC', 2): 358972458583014533632007644219703296,
    ('MC', 3): 1924253146010892240639157591867392,
    ('MC', 4): 175897417748475714237135669166080,
    ('MC', 5): 3146294968138546388645445632000,
    ('MC', 6): 2467661293336578259811336978432,
    ('MC', 7): 2018941504888686796398223425536,
    ('MC', 8): 1869472714410757070502435487744,
    ('MC', 9): 1714004168532914087024266313728,
    ('MC', 10): 1563592552437774218133891973120,
    ('T', 0): 58669980666264255743805292743615315968,
    ('ME', 0, 1): -1498590228228560930932353138688,
    ('ME', 0, 2): -879545188963068264130684125184,
    ('ME', 0, 3): -523621272312493594898551799808,
    ('ME', 0, 4): -233514892013408788391781203968,
    ('ME', 0, 6): 180878875899943840546469969920,
    ('ME', 0, 7): 312435640622899284854091808768,
    ('ME', 0, 8): 397427818935484001474989522944,
    ('ME', 0, 9): 438126654020758792001057456128,
    ('ME', 0, 10): 436338886268877876070644187136,
    ('ME', 0, 11): 393386409746677751665951506432,
    ('ME', 1, 1): -147437716038511940643109994496,
    ('ME', 1, 2): -8780069080771540060492267520,
    ('ME', 1, 3): -2399857760024135006255316992,
    ('ME', 1, 5): 1144205573719479210129489920,
    ('ME', 1, 6): 1442558046337285258305601536,
    ('ME', 1, 7): 1229348996635462471207878656,
    ('ME', 1, 8): 774650174830315619802415104,
    ('ME', 1, 9): 303334922609988147989184512,
    ('ME', 2, 1): -78001935687965624875849089024,
    ('ME', 2, 2): -797551224216442699889246208,
    ('ME', 2, 7): 1002639152518043541700608,
    ('ME', 2, 8): 1404858110242611563331584,
    ('ME', 2, 9): 637850446357483818582016,
    ('ME', 3, 1): -33845518648172305195154276352,
    ('ME', 3, 3): 2054170368849383511818240,
    ('ME', 3, 7): 66333400167892528398336,
    ('ME', 3, 8): 75286533267553882472448,
    ('ME', 4, 2): 338951884801433292729483264,
    ('ME', 5, 1): 25236542030790967782748979200,
    ('ME', 5, 2): 411440302117283017328164864,
    ('ME', 6, 1): 43122811006273191771985936384,
    ('ME', 6, 2): 340958019647601944819662848,
    ('ME', 6, 3): 2085896542282204460351488,
    ('ME', 6, 4): 162675738948827462238208,
    ('ME', 7, 1): 54589556784867510806651076608,
    ('ME', 7, 2): 210303824095231883121524736,
    ('ME', 7, 3): 3459611308446061640548352,
    ('ME', 7, 4): 304216354754852030513152,
    ('ME', 7, 5): 6771815322175225724928,
    ('ME', 8, 1): 60305078993904635796128792576,
    ('ME', 8, 2): 80121358532900418217836544,
    ('ME', 8, 3): 2142575324316581173919744,
    ('ME', 8, 4): 161494715947413514747904,
    ('ME', 9, 1): 60708986266671069059140812800,
    ('ME', 10, 1): 55991643890813711678246486016,
}),
('s', 7, 4, 4, 5, 4): (100000000000000000000000,{
    ('MC', 1): 653739504373167070084333568,
    ('MC', 2): 249474198250731414971482112,
    ('MC', 3): -3362536443149094720897024,
    ('MC', 4): -16270699708454720539459584,
    ('ME', 1, 1): -3213556851311952950984704,
    ('ME', 1, 2): -1788629737609330270666752,
    ('ME', 1, 3): 158892128279896199790592,
    ('ME', 2, 2): -288143828960159419334656,
}),
('s', 7, 5, 4, 5, 0): (100000000000000000000000,{
    ('MC', 1): 1113713702623906607333900288,
    ('MC', 2): 224121865889213142452404224,
    ('MC', 3): 35672886297376342660874240,
    ('MC', 4): 5366763848396561203593216,
    ('T', 0): 16232999999999995507313213440,
    ('ME', 0, 1): -19102040816326514032246784,
    ('ME', 0, 2): -6734693877551026277449728,
    ('ME', 0, 3): -1924198250728863001739264,
    ('ME', 0, 4): -341107871720116542504960,
    ('ME', 1, 1): -6734693877551017687515136,
    ('ME', 1, 2): -1924198250728863538610176,
    ('ME', 1, 3): -341107871720116609613824,
    ('ME', 2, 1): -1924198250728863807045632,
    ('ME', 2, 2): -341107871720116274069504,
    ('ME', 3, 1): -341107871720116878049280,
}),
('s', 7, 5, 5, 5, 5): (100000000000000000000000,{
    ('MC', 1): 34372699717710247302262685696,
    ('MC', 2): 1260883391179596187926790144,
    ('MC', 3): 263327835624045232911286272,
    ('MC', 4): 8779082789578481919328256,
    ('MC', 5): -80239057799990721378254848,
    ('ME', 1, 1): -12711960294321809864523776,
    ('ME', 1, 2): -8239946318663519339282432,
    ('ME', 1, 3): -3068119764912766091001856,
    ('ME', 1, 5): 2596857790735339592089600,
    ('ME', 2, 2): -393169512703040551911424,
    ('ME', 3, 3): 52512841871442504056832,
}),
('s', 7, 6, 6, 5, 6): (100000000000000000000000,{
    ('MC', 1): 79118681299458496874791567360,
    ('MC', 2): 37404592378175725427570507776,
    ('MC', 3): 2524513660974593852450013184,
    ('MC', 4): 429873719283630852213309440,
    ('MC', 5): -18898875468554585019252736,
    ('MC', 6): -245375551853394877095084032,
    ('T', 6): 5484949166666666880948403961856,
    ('ME', 1, 1): -27730841316118291523043328,
    ('ME', 1, 2): -14656254338470086665306112,
    ('ME', 1, 3): -4156497292794669998014464,
    ('ME', 1, 5): 913334721643758955266048,
    ('ME', 2, 2): -550708038317367720148992,
    ('ME', 2, 4): 105025683742885075222528,
}),
('s', 7, 7, 6, 5, 0): (100000000000000000000000,{
    ('MC', 1): 370430012414742694837786509312,
    ('MC', 2): 76456697148374096790150971392,
    ('MC', 3): 7921681882008667559697580032,
    ('MC', 4): 2456293888368973678123155456,
    ('MC', 5): 321478622002735802820329472,
    ('MC', 6): 73936082909169807624503296,
    ('T', 0): 34443640318181829544808225439744,
    ('ME', 0, 1): -493090078268253846231842816,
    ('ME', 0, 2): -177025419603301574771736576,
    ('ME', 0, 3): -64549500478695203688939520,
    ('ME', 0, 4): -21411240987250521836355584,
    ('ME', 0, 6): 9920298360531548213608448,
    ('ME', 0, 7): 7581224273436315672903680,
    ('ME', 1, 1): -151091514358196844286181376,
    ('ME', 1, 2): -35291599279521076938276864,
    ('ME', 1, 3): -6266155335709600243515392,
    ('ME', 1, 5): 1950767266885521566072832,
    ('ME', 1, 6): 2012408249809289716170752,
    ('ME', 2, 1): -44637141450803178360537088,
    ('ME', 2, 2): -5513246104166643416432640,
    ('ME', 3, 1): -11272880888374525756964864,
    ('ME', 3, 3): 227007686191353685868544,
    ('ME', 4, 2): 758785030047029243412480,
    ('ME', 5, 1): 4487248819485162352934912,
    ('ME', 5, 2): 980181417915677405085696,
    ('ME', 6, 1): 1949953753035714678751232,
}),
('s', 7, 7, 7, 6, 7): (100000000000000000000000,{
    ('MC', 1): 41638220847830276942063569207296,
    ('MC', 2): 430497845079428836800375816192,
    ('MC', 3): 25667517352889838377164079104,
    ('MC', 4): 12172997983974723694517813248,
    ('MC', 5): 2311386972689982984363704320,
    ('MC', 6): -587315680966252271337734144,
    ('MC', 7): -2467909976993774634591584256,
    ('ME', 1, 1): -310299263203823836534407168,
    ('ME', 1, 2): -223491354792645943850172416,
    ('ME', 1, 3): -123657694781369533914415104,
    ('ME', 1, 4): -56774083644286594166292480,
    ('ME', 1, 6): 51462503435359820640681984,
    ('ME', 1, 7): 96006393877834348730777600,
    ('ME', 2, 2): -8461232847991302921388032,
    ('ME', 2, 3): -2925311449027751314456576,
    ('ME', 2, 5): 895563639866613573877760,
    ('ME', 2, 6): 1041292602005388414418944,
    ('ME', 3, 4): 46734098887365460230144,
}),
('s', 7, 8, 8, 6, 8): (100000000000000000000000,{
    ('MC', 1): 171749491893228258098629423661056,
    ('MC', 2): 11932515676469714684233969041408,
    ('MC', 3): 557299600835253096802433368064,
    ('MC', 4): 56510150243818013347316498432,
    ('MC', 5): 17905224613618093295436562432,
    ('MC', 6): 3059019863062609715519291392,
    ('MC', 7): -3173348089491780505599737856,
    ('MC', 8): -4718983325677336225990574080,
    ('T', 8): 7420453560618008191901654002434048,
    ('ME', 1, 1): -628066284603831994560806912,
    ('ME', 1, 2): -440611431386093826437283840,
    ('ME', 1, 3): -194686277949056472280203264,
    ('ME', 1, 4): -74598845444621705624420352,
    ('ME', 1, 6): 42114253446389720821006336,
    ('ME', 1, 7): 58971807736815157784870912,
    ('ME', 1, 8): 56642752417299292072443904,
    ('ME', 2, 2): -34560562792714280447770624,
    ('ME', 2, 3): -12954851974942375804928000,
    ('ME', 2, 5): 5825942489948910616838144,
    ('ME', 2, 6): 7152728998971497036906496,
    ('ME', 2, 7): 4926607858970319243968512,
    ('ME', 3, 4): 67265340121902412201984,
    ('ME', 5, 5): 4380848965993269559296,
}),
('s', 7, 9, 8, 5, 0): (100000000000000000000000,{
    ('MC', 1): 527518581660859654879320848990208,
    ('MC', 2): 275096339690765018755111990591488,
    ('MC', 3): 2637946129874136643399296483328,
    ('MC', 4): 166334185612799741874763988992,
    ('MC', 5): 61714201701308611389781180416,
    ('MC', 6): 48716978139694586224906862592,
    ('MC', 7): 43428914927938533761931542528,
    ('MC', 8): 38580154923178725410449915904,
    ('T', 0): 44709972216664956325561705747709952,
    ('ME', 0, 1): -37609349994164704187628126208,
    ('ME', 0, 2): -20371297399500425453232979968,
    ('ME', 0, 3): -11529843582544994197066219520,
    ('ME', 0, 4): -4858030980895904278830383104,
    ('ME', 0, 6): 3181799454066136284800221184,
    ('ME', 0, 7): 4791672232172440359188561920,
    ('ME', 0, 8): 4913571319894644969288237056,
    ('ME', 0, 9): 3618261102820399303767359488,
    ('ME', 1, 1): -4533776079528220301031636992,
    ('ME', 1, 2): -272022998550149427212845056,
    ('ME', 1, 3): -61867330151547757364510720,
    ('ME', 1, 5): 21143238361566220382109696,
    ('ME', 1, 6): 20215952111791431571472384,
    ('ME', 1, 7): 9833379161745756621111296,
    ('ME', 2, 1): -2292907201519939121697521664,
    ('ME', 2, 2): -28527023263248570271137792,
    ('ME', 2, 4): 156561750064474385022976,
    ('ME', 2, 7): 45304535808459549966336,
    ('ME', 3, 1): -942153031402568823313793024,
    ('ME', 4, 2): 9369549025196030386241536,
    ('ME', 5, 1): 601552387946266245229182976,
    ('ME', 5, 2): 8938728420113098966302720,
    ('ME', 6, 1): 909289213482396848475865088,
    ('ME', 6, 2): 4625974380554660167548928,
    ('ME', 6, 3): 29648360802108582133760,
    ('ME', 7, 1): 957289792199684088913723392,
    ('ME', 7, 2): 365948484604447462260736,
    ('ME', 8, 1): 774090939540674139798896640,
}),
('s', 8, 11, 10, 5, 0): (100000000000000000000000,{
    ('MC', 1): 5340621415143568392143601249955086336,
    ('MC', 2): 3873237392583270928862663063180935168,
    ('MC', 3): 90829338860341623854760827658698752,
    ('MC', 4): 975628384083079018065404639576064,
    ('MC', 5): 11374120777173000696643792666624,
    ('MC', 6): 9632838846171555610315844485120,
    ('MC', 7): 8293977100231226577108548452352,
    ('MC', 8): 7780112171776181332900023631872,
    ('MC', 9): 7270114981621646516679874707456,
    ('MC', 10): 6744594635884781741718307340288,
    ('T', 0): 1099549256426588104451144521542679920640,
    ('ME', 0, 1): -6313208639693300557813647409152,
    ('ME', 0, 2): -3696735218266822576799771262976,
    ('ME', 0, 3): -2226400378022114122160224075776,
    ('ME', 0, 4): -1000267922638050146388302364672,
    ('ME', 0, 6): 785946302805460067300310777856,
    ('ME', 0, 7): 1367436567475594006171675000832,
    ('ME', 0, 8): 1752869313697905459339376721920,
    ('ME', 0, 9): 1949272064141928552309144420352,
    ('ME', 0, 10): 1962349675030610575822849835008,
    ('ME', 0, 11): 1796441105475817977114779451392,
    ('ME', 1, 1): -629499627312136076198487785472,
    ('ME', 1, 2): -21910084614047009061898027008,
    ('ME', 1, 3): -7270472191146336036197498880,
    ('ME', 1, 5): 3515659261032638146464972800,
    ('ME', 1, 6): 4466122460825088783053488128,
    ('ME', 1, 7): 3829607347331451732252164096,
    ('ME', 1, 8): 2429700700259919622211371008,
    ('ME', 1, 9): 959850703758044118481108992,
    ('ME', 2, 1): -342132715719299711352573001728,
    ('ME', 2, 2): -712544538648073531004289024,
    ('ME', 2, 4): 3631182006755966368874496,
    ('ME', 2, 7): 2609677419728720239788032,
    ('ME', 2, 8): 4366959905975677552164864,
    ('ME', 2, 9): 2556751930745669992579072,
    ('ME', 3, 1): -147675866316953876199725072384,
    ('ME', 3, 7): 12176920309503956615168,
    ('ME', 3, 8): 113757645374674551439360,
    ('ME', 4, 2): 187984304846363424551075840,
    ('ME', 4, 8): 11448518501050422919168,
    ('ME', 5, 1): 107711245150021448099189227520,
    ('ME', 5, 2): 143618565286113366153101312,
    ('ME', 6, 1): 181376306141833975670687924224,
    ('ME', 6, 2): 54087463590751189281538048,
    ('ME', 6, 3): 3902088728447180559351808,
    ('ME', 6, 4): 574566946771815230341120,
    ('ME', 7, 1): 226103985120502138247468548096,
    ('ME', 7, 3): 6434601624067218136367104,
    ('ME', 7, 4): 958941514565932743131136,
    ('ME', 7, 5): 4276038478705485414400,
    ('ME', 8, 1): 246331751898365957673316253696,
    ('ME', 8, 3): 4181859798652062565138432,
    ('ME', 8, 4): 614729159281515127898112,
    ('ME', 9, 1): 245876226270432889178091945984,
    ('ME', 9, 2): 27463121091613770972659712,
    ('ME', 10, 1): 227905009557936842284443107328,
}),
('s', 8, 4, 4, 5, 4): (100000000000000000000000,{
    ('MC', 1): 1278190624999999997250371584,
    ('MC', 2): 468040624999998897130569728,
    ('MC', 3): -4309375000000210208292864,
    ('MC', 4): -23659374999999979592876032,
    ('ME', 1, 1): -4807031249999999507890176,
    ('ME', 1, 2): -2760937500000000306839552,
    ('ME', 1, 3): 173437500000000108658688,
    ('ME', 2, 2): -439843749999999996395520,
}),
('s', 8, 5, 4, 5, 0): (100000000000000000000000,{
    ('MC', 1): 1959245312500001275945943040,
    ('MC', 2): 360620312500000414849040384,
    ('MC', 3): 51395312500000157144711168,
    ('MC', 4): 6770312499999970055684096,
    ('T', 0): 56985599999999925898929242112,
    ('ME', 0, 1): -24412499999999994349223936,
    ('ME', 0, 2): -8564062500000001637220352,
    ('ME', 0, 3): -2428125000000006688604160,
    ('ME', 0, 4): -426562500000005847252992,
    ('ME', 1, 1): -8564062500000008079671296,
    ('ME', 1, 2): -2428125000000006151733248,
    ('ME', 1, 3): -426562500000001619394560,
    ('ME', 2, 1): -2428124999999999172411392,
    ('ME', 2, 2): -426562500000000075890688,
    ('ME', 3, 1): -426562499999999539019776,
}),
('s', 8, 5, 5, 5, 5): (100000000000000000000000,{
    ('MC', 1): 109971559114583266376607072256,
    ('MC', 2): 2428204947916664748451561472,
    ('MC', 3): 522734114583331329290534912,
    ('MC', 4): 48213281250000446378999808,
    ('MC', 5): -139357552083332661388509184,
    ('ME', 1, 1): -21719140624999985845370880,
    ('ME', 1, 2): -14127864583333336959680512,
    ('ME', 1, 3): -5683463541666664568324096,
    ('ME', 1, 5): 5067057291666665968238592,
    ('ME', 2, 2): -505664062500000076136448,
    ('ME', 3, 3): 65820312499999928745984,
}),
('s', 8, 6, 6, 5, 6): (100000000000000000000000,{
    ('MC', 1): 202831369921875090344689795072,
    ('MC', 2): 126711490234375132582059704320,
    ('MC', 3): 4299810546874983398760251392,
    ('MC', 4): 1051130859374981836255002624,
    ('MC', 5): 45851171874999603300401152,
    ('MC', 6): -445228515624999428059824128,
    ('T', 6): 26371251199999996426993084137472,
    ('ME', 1, 1): -49393798828124977905008640,
    ('ME', 1, 2): -26210449218750004894629888,
    ('ME', 1, 3): -8157958984375001860276224,
    ('ME', 1, 5): 2628076171874993742807040,
    ('ME', 1, 6): 540136718749998071676928,
    ('ME', 2, 2): -703124999999999644270592,
    ('ME', 3, 3): 49365234374999975919616,
}),
('s', 8, 7, 6, 5, 0): (100000000000000000000000,{
    ('MC', 1): 1932532991005578734591635619840,
    ('MC', 2): 170038675529432717547662213120,
    ('MC', 3): 32843914758136741293407076352,
    ('MC', 4): 5055652350370750029600129024,
    ('MC', 5): 2335745348800039312525623296,
    ('MC', 6): 163938347229318529750663168,
    ('T', 0): 192387312080420783597803123245056,
    ('ME', 0, 1): -1370933654478375477797978112,
    ('ME', 0, 2): -546173982000657521145020416,
    ('ME', 0, 3): -197093519072362609179099136,
    ('ME', 0, 4): -50522979754164240215179264,
    ('ME', 0, 6): 7079793089750111069667328,
    ('ME', 0, 7): 20892647414706269518299136,
    ('ME', 1, 1): -333880453453755259358806016,
    ('ME', 1, 2): -89380147700084030570496000,
    ('ME', 1, 3): -20361539418651370457137152,
    ('ME', 1, 5): 4439745637145673809788928,
    ('ME', 1, 6): 1675874226055666206769152,
    ('ME', 2, 1): -80152588147465009286348800,
    ('ME', 2, 2): -7632423701417306340982784,
    ('ME', 3, 1): -23440231920751763987103744,
    ('ME', 4, 2): 2173202462923730305679360,
    ('ME', 5, 1): 5890348354854610383405056,
    ('ME', 5, 2): 1458338394031267784949760,
    ('ME', 6, 1): 7524928883876379593015296,
}),
('s', 8, 7, 7, 6, 7): (100000000000000000000000,{
    ('MC', 1): 241179684030523999573452378865664,
    ('MC', 2): 1554652219352228207787411243008,
    ('MC', 3): 65501741617837219560621604864,
    ('MC', 4): 31702666487631005839700000768,
    ('MC', 5): 7536856461588547304494727168,
    ('MC', 6): -364325960286547881700098048,
    ('MC', 7): -5858418277994817128044167168,
    ('ME', 1, 1): -724907473958332928761004032,
    ('ME', 1, 2): -529511757812499789461323776,
    ('ME', 1, 3): -307591529947916625640423424,
    ('ME', 1, 4): -144408387044270790217302016,
    ('ME', 1, 6): 133623157552083294973067264,
    ('ME', 1, 7): 254288209635416652310904832,
    ('ME', 2, 2): -15617260742187535057289216,
    ('ME', 2, 3): -5508121744791660558024704,
    ('ME', 2, 5): 1779736328124999390986240,
    ('ME', 2, 6): 1988777669270838829907968,
    ('ME', 3, 4): 79663085937501229023232,
}),
('s', 8, 8, 8, 6, 8): (100000000000000000000000,{
    ('MC', 1): 413900302134959722324235181359104,
    ('MC', 2): 258013668330202984265150642520064,
    ('MC', 3): 2110335523046866951192795152384,
    ('MC', 4): 147767960579426296854306881536,
    ('MC', 5): 76736063216140473009541480448,
    ('MC', 6): 23932424707031225619158401024,
    ('MC', 7): -3107761197916391833308495872,
    ('MC', 8): -24565100748698149879713628160,
    ('T', 8): 64293681140053326445321645243498496,
    ('ME', 1, 1): -2308166009114573240113561600,
    ('ME', 1, 2): -1479771148681634917554061312,
    ('ME', 1, 3): -762025383707681368804687872,
    ('ME', 1, 4): -299702560628255164419014656,
    ('ME', 1, 6): 159897453206380362952867840,
    ('ME', 1, 7): 192219590250650984347860992,
    ('ME', 1, 8): 111657634277343863670571008,
    ('ME', 2, 2): -27010504150390465032617984,
    ('ME', 2, 3): -8230686442057416860237824,
    ('ME', 2, 5): 1837786865234385930551296,
    ('ME', 2, 6): 1323073323567693093142528,
    ('ME', 3, 4): 59747314453130178985984,
}),
('s', 8, 9, 8, 5, 0): (100000000000000000000000,{
    ('MC', 1): 3337567026693815191640366997569536,
    ('MC', 2): 1844110357168041390711997609279488,
    ('MC', 3): 10811665308305053867845038899200,
    ('MC', 4): 531008896371549614350450819072,
    ('MC', 5): 177143309723494269986935930880,
    ('MC', 6): 142529014293145534369233895424,
    ('MC', 7): 130795400554728550883378855936,
    ('MC', 8): 118959165013268208367989424128,
    ('T', 0): 457567235917356821256754545798676480,
    ('ME', 0, 1): -111472133204562387555424665600,
    ('ME', 0, 2): -61486954794858720540965732352,
    ('ME', 0, 3): -35297073566058671434775920640,
    ('ME', 0, 4): -15041462778302846515541966848,
    ('ME', 0, 6): 10109561623786885975526866944,
    ('ME', 0, 7): 15513118262635415658890788864,
    ('ME', 0, 8): 16401190272072354716553576448,
    ('ME', 0, 9): 12941964643007196666802470912,
    ('ME', 1, 1): -12792569269459306037397946368,
    ('ME', 1, 2): -578973304703465634920398848,
    ('ME', 1, 3): -135193923483044761516900352,
    ('ME', 1, 5): 47936945372510238346838016,
    ('ME', 1, 6): 46354100295553518019805184,
    ('ME', 1, 7): 22740848357930416071507968,
    ('ME', 2, 1): -6754528276989185405841571840,
    ('ME', 2, 2): -59528581549795447125573632,
    ('ME', 2, 4): 270872887950783501303808,
    ('ME', 2, 7): 84901889555290168229888,
    ('ME', 3, 1): -2827548929235641130477944832,
    ('ME', 4, 2): 19621893673131395619225600,
    ('ME', 5, 1): 1868190412318488732477947904,
    ('ME', 5, 2): 18331991455498130243452928,
    ('ME', 6, 1): 2878183819499936758838067200,
    ('ME', 6, 2): 9050107232699927484170240,
    ('ME', 6, 3): 119900981165696959381504,
    ('ME', 6, 4): 13796973423453985046528,
    ('ME', 7, 1): 3103690197670476811805392896,
    ('ME', 8, 1): 2607873589294398606860615680,
}),
('s', 8, 9, 9, 6, 9): (100000000000000000000000,{
    ('MC', 1): 23023175230355216758163793577508864,
    ('MC', 2): 12536596146102068483687469664960512,
    ('MC', 3): 76016207837409963939138260434944,
    ('MC', 4): 3247677312183549201104492298240,
    ('MC', 5): 683969840294329935358549032960,
    ('MC', 6): 359976359143311418849365065728,
    ('MC', 7): 137518738396486164740067819520,
    ('MC', 8): -37678746946358457690348322816,
    ('MC', 9): -179542141884816941491423281152,
    ('T', 9): 3176396079241931069811723324440444928,
    ('ME', 1, 1): -15315987355660398598914310144,
    ('ME', 1, 2): -10131676186481813683548717056,
    ('ME', 1, 3): -5536747192952529086115217408,
    ('ME', 1, 4): -2308841941151268309370404864,
    ('ME', 1, 6): 1499814550607653823152390144,
    ('ME', 1, 7): 2272321468306951489896579072,
    ('ME', 1, 8): 2383271646439186395924791296,
    ('ME', 1, 9): 1884665831499587604304625664,
    ('ME', 2, 2): -146665677523708371428966400,
    ('ME', 2, 3): -48830093363436087632986112,
    ('ME', 2, 5): 16401381240054941715791872,
    ('ME', 2, 6): 15504291305881785488900096,
    ('ME', 2, 7): 7320070141149779641499648,
    ('ME', 3, 4): 92374674479743514968064,
    ('ME', 5, 5): 2971788194439921926144,
}),
('s', 9, 10, 10, 6, 10): (100000000000000000000000,{
    ('MC', 1): 3211901329136113760810641245033463808,
    ('MC', 2): 5166880726462147262065232828119908352,
    ('MC', 3): 15602715897379282550693677643071488,
    ('MC', 4): 440418033398398577888326766821376,
    ('MC', 5): 22202170917150041593390978564096,
    ('MC', 6): 12784991598091570818650105446400,
    ('MC', 7): 7574510720614615521159339311104,
    ('MC', 8): 3213013785756234949387247157248,
    ('MC', 9): -640040935029027305893583126528,
    ('MC', 10): -4032402385218836130226562400256,
    ('T', 10): 1724635920499698688400037094769041604608,
    ('ME', 1, 1): -306384639616496189324128157696,
    ('ME', 1, 2): -206799242328063395748365991936,
    ('ME', 1, 3): -119272796917839167539136954368,
    ('ME', 1, 4): -51933359107061177101206945792,
    ('ME', 1, 6): 37779544226509382875195899904,
    ('ME', 1, 7): 62418322905568783146749526016,
    ('ME', 1, 8): 74750087507148770709665218560,
    ('ME', 1, 9): 75455180604126836154146226176,
    ('ME', 1, 10): 65072810822846954656988397568,
    ('ME', 2, 2): -1557304158858545554731827200,
    ('ME', 2, 3): -525236187139793524629700608,
    ('ME', 2, 5): 184988947614154969592102912,
    ('ME', 2, 6): 175557424390813523896172544,
    ('ME', 2, 7): 83615490698438169610682368,
    ('ME', 2, 10): 145712657406099002075643904,
    ('ME', 3, 4): 375708550519188810104832,
    ('ME', 3, 7): 232954725396115307364352,
    ('ME', 3, 8): 257060259012397441744896,
}),
('s', 9, 11, 10, 5, 0): (100000000000000000000000,{
    ('MC', 1): 45246971189935420404118947433633808384,
    ('MC', 2): 32181090331714808511523707209631399936,
    ('MC', 3): 701957847570498938751614201328828416,
    ('MC', 4): 3479251620695117032217958284263424,
    ('MC', 5): 99284136091500290271487515951104,
    ('MC', 6): 30158922780134468884755969474560,
    ('MC', 7): 28886692273949815324434744999936,
    ('MC', 8): 26917848184957012883065322602496,
    ('MC', 9): 25544579389025316342728023343104,
    ('MC', 10): 24257498950408932319919601614848,
    ('T', 0): 14027134131971104063892934517791223971840,
    ('ME', 0, 1): -21832696575767092847260727246848,
    ('ME', 0, 2): -12934509476705476613738579623936,
    ('ME', 0, 3): -7817910243471253239699557318656,
    ('ME', 0, 4): -3520322673437031879010315927552,
    ('ME', 0, 6): 2771327433731445164253185572864,
    ('ME', 0, 7): 4818048335147015421836228820992,
    ('ME', 0, 8): 6161134921209759749653040988160,
    ('ME', 0, 9): 6818500768781127708366564491264,
    ('ME', 0, 10): 6804889018495946471409434230784,
    ('ME', 0, 11): 6132037265570107242981663703040,
    ('ME', 1, 1): -2030138430287640337064669478912,
    ('ME', 1, 2): -46046419831380226873290129408,
    ('ME', 1, 3): -15267434244667262719747948544,
    ('ME', 1, 5): 6763906245168666314746626048,
    ('ME', 1, 6): 7910146216816926372598382592,
    ('ME', 1, 7): 5883210691895849018948845568,
    ('ME', 1, 8): 2746987542175431277693370368,
    ('ME', 1, 9): 292852754260754888038285312,
    ('ME', 1, 11): 3068939221564553915095056384,
    ('ME', 2, 1): -1133871321189005328455437385728,
    ('ME', 2, 2): -1035143682868981297353588736,
    ('ME', 2, 4): 3655029914808214574071808,
    ('ME', 2, 7): 6636147659965315829202944,
    ('ME', 2, 8): 8483861417511039057002496,
    ('ME', 2, 9): 5552283050477314071592960,
    ('ME', 3, 1): -492960055832084990545983700992,
    ('ME', 3, 7): 820268232162314849091584,
    ('ME', 3, 8): 1027103214467167702482944,
    ('ME', 3, 9): 619784344639585157906432,
    ('ME', 4, 2): 208032775040806594275180544,
    ('ME', 5, 1): 364374448549458835760058728448,
    ('ME', 5, 2): 117179960119976677473255424,
    ('ME', 6, 1): 617168371951442168733073670144,
    ('ME', 6, 4): 645527931907898408435712,
    ('ME', 7, 1): 773836147340152173356547833856,
    ('ME', 7, 3): 2703072413170719518621696,
    ('ME', 7, 4): 2213712607707226261422080,
    ('ME', 7, 5): 78694990641146619756544,
    ('ME', 8, 1): 848428634416638060878251425792,
    ('ME', 8, 2): 113859936155635415217340416,
    ('ME', 8, 3): 2267457541521213409460224,
    ('ME', 8, 4): 1769494729809987951919104,
    ('ME', 9, 1): 853688061730656137948646342656,
    ('ME', 9, 2): 206032447795633909825273856,
    ('ME', 10, 1): 801176589403252185076517044224,
}),
('s', 9, 13, 12, 5, 0): (100000000000000000000000,{
    ('MC', 1): 506167753798401986750127194766917349933056,
    ('MC', 2): 81525266835998326370851496643907213590528,
    ('MC', 3): 4153811227232689219689729883854855995392,
    ('MC', 4): 5919028032316821041468799745509031936,
    ('MC', 5): 360563939408885567768251534741078016,
    ('MC', 6): 2438373145398957498255322371850240,
    ('MC', 7): 2267520986974355041339093536473088,
    ('MC', 8): 2337051563256268526028218077020160,
    ('MC', 9): 2225892597735155638643393573158912,
    ('MC', 10): 2201629182144301123046209755283456,
    ('MC', 11): 2174503268666597873960602363232256,
    ('MC', 12): 2155899989889817220022937820594176,
    ('T', 0): 58550787955937821060582143791697735591133184,
    ('ME', 0, 1): -1762354262427052446266204270624768,
    ('ME', 0, 2): -1078359133387370801668157182312448,
    ('ME', 0, 3): -648215183318882097464317648568320,
    ('ME', 0, 4): -291071960837788516218274112864256,
    ('ME', 0, 6): 231249755759519235763542553526272,
    ('ME', 0, 7): 408651233090029349708015188574208,
    ('ME', 0, 8): 537986818257112295218322362859520,
    ('ME', 0, 9): 624894797180118046683699850772480,
    ('ME', 0, 10): 674891703487907342738451815464960,
    ('ME', 0, 11): 693383903642713968444315166310400,
    ('ME', 0, 12): 685678721790208038816114225971200,
    ('ME', 0, 13): 656995199210165573171213737394176,
    ('ME', 1, 1): -117546308073799428523663139274752,
    ('ME', 1, 2): -644486320883910279801457344512,
    ('ME', 1, 3): -158732262173635274756663017472,
    ('ME', 1, 5): 43955467286592538512703094784,
    ('ME', 1, 6): 36618498945681932164242866176,
    ('ME', 1, 7): 15181936727864302748471132160,
    ('ME', 1, 10): 14472890072113687421058547712,
    ('ME', 1, 11): 33294397858389136157125378048,
    ('ME', 1, 12): 37628630239483052396409520128,
    ('ME', 2, 1): -68646312586732311102241405665280,
    ('ME', 2, 2): -28931902095079513711339110400,
    ('ME', 2, 7): 39376822143588796932816896,
    ('ME', 2, 8): 44679967873750518254796800,
    ('ME', 2, 11): 55397497095979308580601856,
    ('ME', 2, 12): 122120392161314473093627904,
    ('ME', 3, 1): -30294906815382866589550160904192,
    ('ME', 3, 3): 208270422218936329233760256,
    ('ME', 3, 8): 11950131066051253118173184,
    ('ME', 3, 9): 15171894403745116300771328,
    ('ME', 3, 10): 16206950567155426989703168,
    ('ME', 3, 11): 11905795303397309018013696,
    ('ME', 4, 2): 2740563751895523565401800704,
    ('ME', 4, 8): 3415032772908408744443904,
    ('ME', 4, 9): 3092429809659392397672448,
    ('ME', 4, 10): 1105138707044030985797632,
    ('ME', 5, 1): 23337135650110830356531781828608,
    ('ME', 5, 10): 113000790717212861136896,
    ('ME', 6, 1): 40706620369081275725486137278464,
    ('ME', 7, 1): 53034510863329446377632907132928,
    ('ME', 7, 2): 7129591781878562244618354688,
    ('ME', 7, 3): 110382855993686788528930816,
    ('ME', 7, 4): 17034012320865697583333376,
    ('ME', 8, 1): 61192411814957004106936369545216,
    ('ME', 8, 2): 21718972937594877221852413952,
    ('ME', 8, 3): 500482319003531523120955392,
    ('ME', 8, 4): 70212385224064092495413248,
    ('ME', 8, 5): 8724085283880378635911168,
    ('ME', 8, 6): 871167530741563826110464,
    ('ME', 9, 1): 66004800381629409751880767111168,
    ('ME', 9, 2): 39472925184377268287005786112,
    ('ME', 9, 3): 1055279814291104300378619904,
    ('ME', 9, 4): 85776503047957213188456448,
    ('ME', 9, 5): 9828527298201197266075648,
    ('ME', 9, 6): 465120037793888529809408,
    ('ME', 10, 1): 68256466859147818678992628613120,
    ('ME', 10, 2): 51605227815107543103392710656,
    ('ME', 10, 3): 1562078922988145964547571712,
    ('ME', 10, 4): 55750390818354621149347840,
    ('ME', 10, 5): 5918677047242937801375744,
    ('ME', 11, 1): 68700660511759025409700315267072,
    ('ME', 11, 2): 44594342039685798879970721792,
    ('ME', 11, 3): 1506587260512547959822352384,
    ('ME', 12, 1): 68066657952567000264421230510080,
}),
('s', 9, 4, 4, 5, 4): (100000000000000000000000,{
    ('MC', 1): 2266293758573388113217847296,
    ('MC', 2): 804676474622771969705115648,
    ('MC', 3): -5163031550068553374760960,
    ('MC', 4): -32324759945130303188631552,
    ('ME', 1, 1): -6710493827160495972417536,
    ('ME', 1, 2): -3937860082304526231535616,
    ('ME', 1, 3): 185322359396434410733568,
    ('ME', 2, 2): -624462734339277357842432,
}),
('s', 9, 5, 4, 5, 0): (100000000000000000000000,{
    ('MC', 1): 3202909190672157135582789632,
    ('MC', 2): 543254869684498822424690688,
    ('MC', 3): 70089437585733796455514112,
    ('MC', 4): 8212894375857715396214784,
    ('T', 0): 160322399999999949279187697664,
    ('ME', 0, 1): -29928120713305863332298752,
    ('ME', 0, 2): -10462551440329224071675904,
    ('ME', 0, 3): -2949794238683126798745600,
    ('ME', 0, 4): -514677640603566503624704,
    ('ME', 1, 1): -10462551440329219776708608,
    ('ME', 1, 2): -2949794238683126798745600,
    ('ME', 1, 3): -514677640603566436515840,
    ('ME', 2, 1): -2949794238683125725003776,
    ('ME', 2, 2): -514677640603566839169024,
    ('ME', 3, 1): -514677640603566302298112,
}),
('s', 9, 5, 5, 5, 5): (100000000000000000000000,{
    ('MC', 1): 295503172575318898447386411008,
    ('MC', 2): 4257497495300497592486461440,
    ('MC', 3): 934387847380996173164707840,
    ('MC', 4): 127095483412082572935561216,
    ('MC', 5): -221861078087690558849941504,
    ('ME', 1, 1): -34242333485749137886412800,
    ('ME', 1, 2): -22350353096580800641499136,
    ('ME', 1, 3): -9445287811817305179947008,
    ('ME', 1, 5): 8674444952497081313918976,
    ('ME', 2, 2): -624462734339277357842432,
    ('ME', 3, 3): 79680434893055460376576,
}),
('s', 9, 6, 6, 5, 6): (100000000000000000000000,{
    ('MC', 1): 530386112703011054150005817344,
    ('MC', 2): 341781115167064175013026332672,
    ('MC', 3): 7677911458280409954454077440,
    ('MC', 4): 2001079354434486705875582976,
    ('MC', 5): 224396633304537464397889536,
    ('MC', 6): -736258927331531324280274944,
    ('T', 6): 101971688699999966737451200806912,
    ('ME', 1, 1): -80573575335737960383381504,
    ('ME', 1, 2): -42956101994388880890003456,
    ('ME', 1, 3): -14162014315794242146926592,
    ('ME', 1, 5): 4955767808656084809285632,
    ('ME', 1, 6): 1715173274173425865195520,
    ('ME', 2, 2): -863504039018441977364480,
    ('ME', 3, 3): 59760326169789519101952,
}),
('s', 9, 7, 6, 5, 0): (100000000000000000000000,{
    ('MC', 1): 6333154767017074468349500456960,
    ('MC', 2): 384685396625483769843994853376,
    ('MC', 3): 37412318707134583322194214912,
    ('MC', 4): 13323600645426659644107915264,
    ('MC', 5): 6462971472607645075198967808,
    ('MC', 6): 449808966455261690039631872,
    ('T', 0): 842608839303226387683726501871616,
    ('ME', 0, 1): -2878160416508398151548272640,
    ('ME', 0, 2): -1300351576574701007794077696,
    ('ME', 0, 3): -508907494759674830489911296,
    ('ME', 0, 4): -135168598778088391385808896,
    ('ME', 0, 6): 29619632901929238867738624,
    ('ME', 0, 7): 83761837016355114019979264,
    ('ME', 1, 1): -560100116742838083022487552,
    ('ME', 1, 2): -182995782483298951402356736,
    ('ME', 1, 3): -49995286121341926701531136,
    ('ME', 1, 5): 10345097635030049925103616,
    ('ME', 1, 6): 3147494332360484435525632,
    ('ME', 2, 1): -98157662608256790219980800,
    ('ME', 2, 2): -7230423867038222839185408,
    ('ME', 3, 1): -35316546618746595860021248,
    ('ME', 4, 2): 2754523352848820300939264,
    ('ME', 5, 1): 16686596970586255826878464,
    ('ME', 5, 2): 2452848472664568380784640,
    ('ME', 6, 1): 20688069776932285035053056,
}),
('s', 9, 7, 7, 6, 7): (100000000000000000000000,{
    ('MC', 1): 1092471143657237322182027812798464,
    ('MC', 2): 4573627755427092070675431555072,
    ('MC', 3): 227019538164408903350276325376,
    ('MC', 4): 55786074342304144835699802112,
    ('MC', 5): 21802804701274256880621846528,
    ('MC', 6): 1343718130233510633003810816,
    ('MC', 7): -12373952037478552671222759424,
    ('ME', 1, 1): -1500256723493288625867587584,
    ('ME', 1, 2): -1104653431669747347491913728,
    ('ME', 1, 3): -667708994200043160749473792,
    ('ME', 1, 4): -318601403655343813240553472,
    ('ME', 1, 6): 295445827275903346438832128,
    ('ME', 1, 7): 572403515385526113116618752,
    ('ME', 2, 2): -23731732727100739606806528,
    ('ME', 2, 3): -8586191108493370248396800,
    ('ME', 2, 5): 3588570404700265016983552,
    ('ME', 2, 6): 3355828482266993956749312,
}),
('s', 9, 8, 8, 6, 8): (100000000000000000000000,{
    ('MC', 1): 1852414720822334613825214455218176,
    ('MC', 2): 1173358735113468077816242325422080,
    ('MC', 3): 6349780047205391250504342831104,
    ('MC', 4): 349284350831034884919983603712,
    ('MC', 5): 188728139169233404854043410432,
    ('MC', 6): 67972541092668272276867645440,
    ('MC', 7): 986295510264385640645787648,
    ('MC', 8): -54110003830502082370806480896,
    ('T', 8): 422319735724828095748124262872907776,
    ('ME', 1, 1): -5027788770448110708726956032,
    ('ME', 1, 2): -3248240343698217780843118592,
    ('ME', 1, 3): -1719844037311984271529869312,
    ('ME', 1, 4): -687797167936868932833509376,
    ('ME', 1, 6): 381351955213450707868844032,
    ('ME', 1, 7): 478039220428337245694459904,
    ('ME', 1, 8): 315044709221507724361072640,
    ('ME', 2, 2): -45332705156903745276084224,
    ('ME', 2, 3): -13954350562346999471931392,
    ('ME', 2, 5): 3204164426106004207304704,
    ('ME', 2, 6): 2269640226300555882921984,
    ('ME', 3, 4): 91800576776307017252864,
}),
('s', 9, 9, 8, 5, 0): (100000000000000000000000,{
    ('MC', 1): 16634021367710259365355665974362112,
    ('MC', 2): 9449639613017064282460914393808896,
    ('MC', 3): 36427551243261955706530000011264,
    ('MC', 4): 1470853140547542512669116334080,
    ('MC', 5): 430296365696020736113480040448,
    ('MC', 6): 356370463012745454114077409280,
    ('MC', 7): 332319798831656000450702868480,
    ('MC', 8): 307270819486598287428079845376,
    ('T', 0): 3420178065053240554033515954706579456,
    ('ME', 0, 1): -280873541216837603884305219584,
    ('ME', 0, 2): -156774872988846444825385369600,
    ('ME', 0, 3): -90801143997557157586230312960,
    ('ME', 0, 4): -38981455663394912031190548480,
    ('ME', 0, 6): 26662531734393016906848141312,
    ('ME', 0, 7): 41437442804285988192445792256,
    ('ME', 0, 8): 44697606180792661941698953216,
    ('ME', 0, 9): 36776684908328218767103361024,
    ('ME', 1, 1): -31126722201760308504010162176,
    ('ME', 1, 2): -1091885622457371271511408640,
    ('ME', 1, 3): -258512666931863098474102784,
    ('ME', 1, 5): 93683212261057565193928704,
    ('ME', 1, 6): 90957774462090841566478336,
    ('ME', 1, 7): 44645460664703602621677568,
    ('ME', 2, 1): -16915802420629743330526232576,
    ('ME', 2, 2): -111767081320192703385829376,
    ('ME', 2, 4): 391354304815780679647232,
    ('ME', 2, 7): 126374233907971781296128,
    ('ME', 3, 1): -7169340897454033625115787264,
    ('ME', 4, 2): 37612956486341302163603456,
    ('ME', 5, 1): 4848180593647399729773936640,
    ('ME', 5, 2): 35215295074215029668577280,
    ('ME', 6, 1): 7567195490956092907699830784,
    ('ME', 6, 2): 17293234474854058154786816,
    ('ME', 6, 3): 214069271521772225691648,
    ('ME', 6, 4): 28184548465642246766592,
    ('ME', 7, 1): 8299745011502253615785967616,
    ('ME', 8, 1): 7166347227230334204409544704,
}),
('s', 9, 9, 9, 6, 9): (100000000000000000000000,{
    ('MC', 1): 133551701316159415369411041681211392,
    ('MC', 2): 73783680989772427537688130270265344,
    ('MC', 3): 299510781275128803452432668426240,
    ('MC', 4): 10047545743845975728052515110912,
    ('MC', 5): 1979615989446725844671530008576,
    ('MC', 6): 1063204302301965711043821830144,
    ('MC', 7): 463091242410982093241897189376,
    ('MC', 8): -38525960596341221742077804544,
    ('MC', 9): -455978847460802963936775241728,
    ('T', 9): 27185461695720551320005938594113912832,
    ('ME', 1, 1): -38423918640655838489912279040,
    ('ME', 1, 2): -25557298888214969384922251264,
    ('ME', 1, 3): -14256320540009278499203317760,
    ('ME', 1, 4): -6020955419266177271792140288,
    ('ME', 1, 6): 4014518774583068821513306112,
    ('ME', 1, 7): 6183051558601841544838250496,
    ('ME', 1, 8): 6634358461661870644072022016,
    ('ME', 1, 9): 5475953587948250005650800640,
    ('ME', 2, 2): -282253328771315108461674496,
    ('ME', 2, 3): -94599714190077566327455744,
    ('ME', 2, 5): 32652420762083132474130432,
    ('ME', 2, 6): 31055562245960721925931008,
    ('ME', 2, 7): 15003551296276493475250176,
    ('ME', 3, 4): 114674002695834914783232,
    ('ME', 3, 7): 54215607502387225296896,
}),
('p', 11, 2, 2, 3, 0): W[('p', 11, 2, 2, 3, 0)],
('p', 11, 2, 2, 3, 1): W[('p', 11, 2, 2, 3, 1)],
('p', 11, 2, 2, 3, 2): W[('p', 11, 2, 2, 3, 2)],
('p', 11, 3, 3, 3, 0): W[('p', 11, 3, 3, 3, 0)],
('p', 11, 3, 3, 3, 1): W[('p', 11, 3, 3, 3, 1)],
('p', 11, 3, 3, 3, 2): W[('p', 11, 3, 3, 3, 2)],
('p', 11, 3, 3, 3, 3): W[('p', 11, 3, 3, 3, 3)],
('p', 8, 0, 1, 4, 0): W[('p', 8, 0, 1, 4, 0)],
('p', 8, 0, 1, 4, 1): W[('p', 8, 0, 1, 4, 1)],
('p', 8, 0, 1, 5, 0): W[('p', 8, 0, 1, 5, 0)],
('p', 8, 0, 1, 5, 1): W[('p', 8, 0, 1, 5, 1)],
('p', 8, 1, 1, 3, 0): W[('p', 8, 1, 1, 3, 0)],
('p', 8, 1, 1, 3, 1): W[('p', 8, 1, 1, 3, 1)],
('p', 8, 4, 2, 3, 0): W[('p', 8, 4, 2, 3, 0)],
('p', 8, 4, 2, 3, 1): W[('p', 8, 4, 2, 3, 1)],
('p', 8, 4, 2, 3, 2): W[('p', 8, 4, 2, 3, 2)],
('p', 8, 7, 3, 3, 0): W[('p', 8, 7, 3, 3, 0)],
('p', 8, 7, 3, 3, 1): W[('p', 8, 7, 3, 3, 1)],
('p', 8, 7, 3, 3, 2): W[('p', 8, 7, 3, 3, 2)],
('p', 8, 7, 3, 3, 3): W[('p', 8, 7, 3, 3, 3)],
('p', 11, 7, 4, 3, 0): W[('p', 11, 7, 4, 3, 0)],
('p', 11, 7, 4, 3, 1): W[('p', 11, 7, 4, 3, 1)],
('p', 11, 7, 4, 3, 2): W[('p', 11, 7, 4, 3, 2)],
('p', 11, 7, 4, 3, 3): W[('p', 11, 7, 4, 3, 3)],
('p', 11, 7, 4, 3, 4): W[('p', 11, 7, 4, 3, 4)],
('p', 8, 0, 0, 6, 0): W[('p', 8, 0, 0, 6, 0)],
('D', 0, 0): W[('D', 0, 0)],
('D', 0, 1): W[('D', 0, 1)],
('D', 1, 1): W[('D', 1, 1)],
('D', 1, 2): W[('D', 1, 2)],
('D', 1, 3): W[('D', 1, 3)],
('D', 1, 4): W[('D', 1, 4)],
('m', 5, 10, 10, 6, 3, 3): W[('m', 5, 10, 10, 6, 3, 3)],
('m', 5, 10, 10, 6, 6, 4): W[('m', 5, 10, 10, 6, 6, 4)],
('b', 5, 10, 10, 6, 2): W[('b', 5, 10, 10, 6, 2)],
('b', 5, 11, 11, 6, 1): W[('b', 5, 11, 11, 6, 1)],
('m', 5, 5, 6, 6, 0, 0): W[('m', 5, 5, 6, 6, 0, 0)],
('m', 5, 6, 7, 6, 0, 0): W[('m', 5, 6, 7, 6, 0, 0)],
('m', 5, 7, 8, 6, 0, 0): W[('m', 5, 7, 8, 6, 0, 0)],
('m', 5, 7, 8, 6, 3, 1): W[('m', 5, 7, 8, 6, 3, 1)],
('m', 5, 7, 8, 6, 6, 3): W[('m', 5, 7, 8, 6, 6, 3)],
('m', 5, 6, 7, 6, 2, 1): W[('m', 5, 6, 7, 6, 2, 1)],
('a', 3): (100000000000000000000000,{
    'mass': 108336770994517363871702843392,
    'cap': 1833288714433281983248801925693440,
    (0, 1): -1778969708166451789104676864,
    (0, 2): -725591668077069517249839104,
    (0, 3): -279608027185337468767436800,
    (0, 4): -97817754834989314295726080,
    (0, 5): -28021535074792858168852480,
    (0, 6): -5189525486448415623610368,
    (0, 8): 241500120844001087586304,
    (2, 0): -557637388661770227604783104,
    (2, 1): -213805589587090400633421824,
    (2, 2): -83708585800940531981746176,
    (2, 3): -25137484909647009266270208,
    (2, 4): -5217378352192451759833088,
    (2, 6): 453532814958983517306880,
    (2, 7): 140498247479483646869504,
    (2, 8): 7352993602744948359168,
    (3, 0): -182046291707810517008515072,
    (3, 1): -43568211381715506372280320,
    (3, 2): -15500291759260654876229632,
    (3, 3): -2674319001049558056697856,
    (3, 5): 382048365645274133037056,
    (3, 6): 181426136624621405863936,
    (3, 7): 35442703990181718917120,
    (3, 9): 733217828703231672320,
    (4, 0): -111875162112050436874698752,
    (4, 1): -12926423040000987171389440,
    (4, 2): -4447272959999726732705792,
    (4, 5): 8300543999980812107776,
    (5, 0): -36881141760082325262041088,
    (5, 1): 7912012799999413636300800,
    (5, 3): 574571519999863668342784,
    (5, 6): 1582080000006740508672,
}),
('a', 4): (100000000000000000000000,{
    'mass': 23835461061576044390591234048,
    (0, 1): -2086903333096682862422261760,
    (0, 2): -894112899012929644841140224,
    (0, 3): -364406864986461951318032384,
    (0, 4): -135049034073425456314449920,
    (0, 5): -41975339945424889998999552,
    (0, 6): -8902969868569823070388224,
    (0, 8): 935598443179917497597952,
    (0, 9): 329684026268912684367872,
    (0, 12): 38411119345211812085760,
    (2, 0): -1014514674400765514054893568,
    (2, 1): -352577577170554506671292416,
    (2, 2): -111469704227428061788766208,
    (2, 3): -30495040668781574744965120,
    (2, 4): -6060038250083372995969024,
    (2, 6): 751021166417910463201280,
    (2, 7): 386738445421806245380096,
    (2, 8): 86472296217267083935744,
    (3, 0): -560545857131041468681551872,
    (3, 1): -162501892324666611727335424,
    (3, 2): -38374569251861378245853184,
    (3, 3): -6212192102709244784017408,
    (3, 5): 525312547656897327529984,
    (3, 6): 269313439142257071489024,
    (3, 7): 71961632563889145118720,
    (3, 10): 6122664078886194642944,
    (4, 0): -347253029117644376020877312,
    (4, 1): -81267490208648851840040960,
    (4, 2): -12033747467299437510918144,
    (4, 4): 374676989080002747170816,
    (4, 7): 34038616153219900899328,
    (4, 8): 15416653443038726586368,
}),
('a', 5): (100000000000000000000000,{
    'mass': 26807786165510183743983190016,
    (0, 1): -2349689864145694570307387392,
    (0, 2): -1009888716288637144053841920,
    (0, 3): -410951584608374181544853504,
    (0, 4): -152713254676743081603104768,
    (0, 5): -47869084920034530022129664,
    (0, 6): -10377371329179433052405760,
    (0, 8): 1194851087296736218054656,
    (0, 9): 448691009487184618061824,
    (0, 12): 35806993116729888997376,
    (2, 0): -934460290338009489279549440,
    (2, 1): -331798830167239687806124032,
    (2, 2): -114264602769487084180733952,
    (2, 3): -33487456565710520338874368,
    (2, 4): -7210452168318571866226688,
    (2, 6): 864487681411210381623296,
    (2, 7): 401345574633822425710592,
    (2, 8): 72465388967608585289728,
    (3, 0): -460357705134998945045413888,
    (3, 1): -125969030428213715924942848,
    (3, 2): -32291968454392180543324160,
    (3, 3): -5397709947667928527667200,
    (3, 5): 694486908785864835334144,
    (3, 6): 360251871357071175712768,
    (3, 7): 87407075507374359838720,
    (4, 0): -246056251192476801014169600,
    (4, 1): -46242038670973688520638464,
    (4, 2): -7370606359806630369951744,
    (4, 9): 4806295625696254361600,
    (5, 0): -182540160823774990741536768,
    (5, 1): -22815673148817723554267136,
    (5, 3): 1764227930595313382850560,
    (5, 4): 236506509283528980561920,
    (5, 6): 15569885055560879964160,
    (5, 7): 16617823287161080774656,
}),
('a', 6): (100000000000000000000000,{
    'total': 2954885148043655099076050944,
    (0, 1): -1064542469658668126468833280,
    (0, 2): -373004721225625775349170176,
    (0, 3): -126020805602795550438064128,
    (0, 4): -39844588469951370289479680,
    (0, 5): -10927820169130238931894272,
    (0, 6): -2107692968156114414731264,
    (0, 8): 202508169683579617411072,
    (0, 9): 82341404753800554610688,
    (0, 10): 13566480408984537792512,
}),
('m', 5, 9, 10, 7, 2, 1): (100000000000000000000000,{
    'total': 25547146966943299113387556864,
    'cap': 1979356931421420412272993227505664,
    (0, 1): -2189528756567906211827023872,
    (0, 2): -911575745103174592999981056,
    (0, 3): -358909964463039973332877312,
    (0, 4): -127757148889115168855818240,
    (0, 5): -37831129679634571448025088,
    (0, 6): -7538979652295146659119104,
    (0, 8): 638806972274510397440000,
    (0, 9): 183996954061878346121216,
    (0, 12): 1494294396179270336512,
    (2, 0): -473060498763629816644108288,
    (2, 1): -200807950501827115273420800,
    (2, 2): -76169886052367036898607104,
    (2, 3): -23790027553455665678647296,
    (2, 4): -5009523291748498990432256,
    (2, 6): 541949043153235051806720,
    (2, 7): 235037270041969955962880,
    (2, 8): 42283683743167244402688,
    (3, 0): -208752199680049660223815680,
    (3, 1): -58805237760000005704253440,
    (3, 2): -13098473813332013984251904,
    (3, 3): -1859343359999984934060032,
    (3, 5): 61637973333357193330688,
    (3, 6): 7125643636363946360832,
    (3, 8): 833060202020297900032,
}),
('m', 5, 9, 10, 7, 4, 2): (100000000000000000000000,{
    'total': 110850339206347682332404613120,
    'cap': 1644754825036240901931851877187584,
    (0, 1): -1881315378742508714568187904,
    (0, 2): -774674939733308560392585216,
    (0, 3): -299990898969923672011177984,
    (0, 4): -104630041868208667667464192,
    (0, 5): -30193365603546433694203904,
    (0, 6): -5768001722031345137352704,
    (0, 8): 323583840062563111927808,
    (0, 11): 20816938527729203019776,
    (2, 0): -680585036691192999967719424,
    (2, 1): -257842922454165210456391680,
    (2, 2): -90062761776031273423208448,
    (2, 3): -25892082825171845664210944,
    (2, 4): -4995601879676655803301888,
    (2, 6): 393062503258393824722944,
    (2, 7): 110426091352465757700096,
    (3, 0): -398330035088956326827524096,
    (3, 1): -125585399990757097690103808,
    (3, 2): -33985061194129999669493760,
    (3, 3): -6060148650752907342249984,
    (3, 5): 408987096014757239455744,
    (3, 6): 101893409295073277902848,
    (4, 0): -60452943560892542084972544,
    (4, 1): -12057056686287009991360512,
    (4, 2): -2486919030387917201604608,
    (4, 4): 224268539267311204302848,
    (4, 5): 93936083016422006980608,
    (4, 6): 13696659568094810734592,
    (5, 0): -15734409585570198950248448,
    (5, 1): 789474721985937570529280,
    (5, 5): 6745715217706704175104,
    (6, 0): -20237573218389048170643456,
    (6, 3): 40413148475139697934336,
    (6, 7): 1756493458214898106368,
}),
('m', 5, 9, 10, 7, 7, 3): (100000000000000000000000,{
    'total': 509162694110448179542650519552,
    'cap': 1275453183231844217724016405774336,
    (0, 1): -1557838667395472822940729344,
    (0, 2): -732137152774463521139195904,
    (0, 3): -317944835877356195559768064,
    (0, 4): -136867811669292219300315136,
    (0, 5): -51000981224759961396969472,
    (0, 6): -13791804239222423056023552,
    (0, 8): 2087219854243722296295424,
    (2, 0): -645685094331550847364759552,
    (2, 1): -200495672509595161058082816,
    (2, 2): -69862075359883323905146880,
    (2, 3): -19226618952878456811028480,
    (2, 4): -3707978845470533160534016,
    (2, 6): 206851936629000276803584,
    (3, 0): -370173031364096079702261760,
    (3, 1): -99508834741364310688137216,
    (3, 2): -31052813782053680003940352,
    (3, 3): -6938714466430529493270528,
    (3, 5): 621447031423456566575104,
    (3, 6): 185275299047497038561280,
    (4, 0): -95684578504788272912269312,
    (4, 1): -17474056057198911959334912,
    (4, 2): -5172023618066021001199616,
    (4, 5): 25798545552376768495616,
    (5, 0): -19292425226164309380300800,
    (5, 1): -6171882715398645311602688,
    (5, 3): 178848372450006927409152,
    (5, 4): 118654732235684286824448,
    (6, 0): -23200482429998340738383872,
    (8, 0): 7132950143332686397177856,
    (9, 4): 11214171428567419715584,
}),
('u', 7, 0, 0, 0): (100000000000000000000000,{
    ('MC', 1): -188407452661507992563575684532797440,
    ('MC', 3): 397439701876716881118970672840704,
    ('MC', 4): 31337822581774475297107788955648,
    ('MC', 5): 2318587937692065034767704260608,
    ('MC', 6): 655447482292907754352594124800,
    ('MC', 7): 363570714148827420771783540736,
    ('MC', 8): 132249655749619936066648670208,
    ('MC', 9): 25988609193756177904336633856,
    ('MC', 10): -54231177548842078956890882048,
    ('MC', 11): -117927983157636490481425711104,
    ('MC', 12): -146852918232906859649265827840,
    ('ME', 1, 1): -12373297469009358186551967744,
    ('ME', 1, 2): -8460681801296514781743677440,
    ('ME', 1, 3): -4905064194745378043819196416,
    ('ME', 1, 4): -2655604981535845606892765184,
    ('ME', 1, 5): -1074585807566596570274070528,
    ('ME', 1, 7): 675508236504290923913412608,
    ('ME', 1, 8): 1022870632781345120986333184,
    ('ME', 1, 9): 1096748653594646117395464192,
    ('ME', 1, 10): 935038152230766524953001984,
    ('ME', 1, 11): 561909480943099161637552128,
    ('ME', 2, 3): 239556107673610095958163456,
    ('ME', 2, 4): 356720887454744338342346752,
    ('ME', 2, 5): 387898811595246026138583040,
    ('ME', 2, 6): 366061542953759616391970816,
    ('ME', 2, 7): 312108621155396919582785536,
    ('ME', 2, 8): 237608479976434851716792320,
    ('ME', 2, 9): 151528837652933437783277568,
    ('ME', 2, 10): 59992411487203100511436800,
    ('ME', 2, 11): -33148482509985749781184512,
    ('ME', 2, 12): -123817321898772103111376896,
    ('ME', 3, 4): 980328094262036801781760,
    ('ME', 3, 5): 876997018976461856440320,
    ('ME', 3, 6): 219579859691021883408384,
    ('ME', 3, 9): 125381691461952123961344,
    ('ME', 3, 10): 180137027136264951824384,
    ('ME', 4, 5): 35588797063898828111872,
    ('ME', 5, 8): 59682169361005559808,
    ('ME', 6, 6): 498766417552752312320,
    (0, 'pair', 1, 2): 63006271570957271410098711654563840,
    (0, 'pair', 1, 3): 54809242708271727794088412237004800,
    (0, 'pair', 1, 4): 50289366084652835193247549158850560,
    (0, 'pair', 1, 5): 58704691202351863693019667345965056,
    (0, 'pair', 1, 6): 56091623483439948401167139313025024,
    (0, 'pair', 1, 7): 56896842052216070364621440251068416,
    (0, 'pair', 1, 8): 50726601995954274669017075464273920,
    (0, 'pair', 1, 9): 43117694437374921774714903049797632,
    (0, 'pair', 1, 10): 35814026072306578576229449473196032,
    (0, 'pair', 1, 11): 25770087803095973789319734423977984,
    (0, 'pair', 1, 12): 17573058940410395585664296801009664,
    (0, 'pair', 2, 1): 29386894434047746447939124640874496,
    (0, 'pair', 2, 2): 21189865571362184385184751513763840,
    (0, 'pair', 2, 3): 12992836708676620016587369172959232,
    (0, 'pair', 2, 4): 84203851099002794592197898412228608,
    (0, 'pair', 2, 5): 63122943488223699157896101822988288,
    (0, 'pair', 2, 6): 50618979225869980217037403172372480,
    (0, 'pair', 2, 7): 33672197247925158125728958831919104,
    (0, 'pair', 2, 8): 18894771628578059696754722911289344,
    (0, 'pair', 2, 9): 5496667804685142623528475749777408,
    (0, 'pair', 2, 10): -6127739720900811795329132189974528,
    (0, 'pair', 2, 11): -16046318196499140905710336281149440,
    (0, 'pair', 2, 12): -24243347059184698356778690980872192,
    (0, 'dis', 2): 1721549612912780882684886246227968,
    (0, 'inc', 4): 919288059766672121279584015482880,
    (0, 'contain', 4): 123758836843330208680819973853020160,
    (0, 'inc', 5): 893494690344651788177339613970432,
    (0, 'contain', 5): 51647213166378889161268857145393152,
    (0, 'contain', 6): 11277289087758713828060180204486656,
    (0, 'dis', 6): 6070562971846561897726058359160832,
    (0, 'contain', 7): 782729825987799988103179290017792,
    (0, 'dis', 7): 659307484376052368728447044812800,
    (0, 'dis', 8): 2309670917019012533106426792378368,
    (0, 'contain', 9): 2288570462198369475839978276651008,
    (0, 'contain', 11): 2309670917022325741280290718875648,
    (0, 'link', 1): -43660242835248423126793706501308416,
    'int': 45558251539883171840,
    'no3': 206761266677929149404865790545494016,
    'dc': 45270081650085114043660347648245760,
    (1, 'pair', 1, 6): 68708077985200423935375901624107008,
    (1, 'pair', 1, 7): 60409492429291511850466316535201792,
    (1, 'pair', 1, 8): 47938134986484746597624277844885504,
    (1, 'pair', 1, 9): 45470841642938550361345894704480256,
    (1, 'pair', 1, 10): 28148972463703728916822486186721280,
    (1, 'pair', 1, 11): 12471357442806712218452826775355392,
    (1, 'pair', 2, 5): 94701858299620606078982012165685248,
    (1, 'pair', 2, 6): 89370493885195231788653682494537728,
    (1, 'pair', 2, 7): 76198393836766840500300653573177344,
    (1, 'pair', 2, 8): 58009882806746798032675153444339712,
    (1, 'pair', 2, 9): 36994345130110716478189483604312064,
    (1, 'pair', 2, 10): 14646584835742946306494283433115648,
    (1, 'pair', 2, 11): -8092891237789490584153837367459840,
    (1, 'pair', 2, 12): -30228838354192408815931641131171840,
    (1, 'conv', 6, 2): 5186867520095239391740049458462720,
    (1, 'contain', 7): 5505698990274137015759041225293824,
    (1, 'inc', 9): 1214016393531757950105448389541888,
    (1, 'conv', 9, 8): 6601728110907448892329638714408960,
    (1, 'conv', 10, 8): 4712206922628510487897495268491264,
    (1, 'link', 0): -9203547952333551643670612218478592,
    (1, 'link', 1): -85678403078571526239919513412829184,
}),
('u', 7, 1, 1, 0): (100000000000000000000000,{
    ('MC', 3): 306462385497208383702725170298880,
    ('MC', 4): 11981638748561332007958489333760,
    ('MC', 5): 1942696878101291320449509097472,
    ('MC', 7): -563525831672252845710597160960,
    ('MC', 8): -460079802562192204465967202304,
    ('MC', 9): -194362591436932513457328095232,
    ('MC', 10): -33794976364703376614889619456,
    ('ME', 1, 1): -814871562095706766940569600,
    ('ME', 1, 2): -257394048718414649921372160,
    ('ME', 1, 3): 1181622034919096068123656192,
    ('ME', 1, 4): 1475821666405636936094973952,
    ('ME', 1, 5): 1180791577183786524230025216,
    ('ME', 1, 6): 670055667491723026125291520,
    ('ME', 1, 8): -796607347851380649566928896,
    ('ME', 1, 9): -1685000560138273951489982464,
    ('ME', 1, 10): -2635841657101068203534057472,
    ('ME', 1, 11): -3623704318427266028054511616,
    ('ME', 1, 12): -4627073883251381292782059520,
    ('ME', 2, 2): 241899163408940994888990720,
    ('ME', 2, 3): 486982778118240800409124864,
    ('ME', 2, 4): 534034830627907321779453952,
    ('ME', 2, 5): 525090741024306255187935232,
    ('ME', 2, 6): 487612314252263010886221824,
    ('ME', 2, 7): 425069456253377474803531776,
    ('ME', 2, 8): 345863556038840355565600768,
    ('ME', 2, 9): 255901911040790590400757760,
    ('ME', 2, 10): 160113903829568881619369984,
    ('ME', 2, 11): 62451002113759289077137408,
    ('ME', 2, 12): -34113241259828525219708928,
    ('ME', 3, 5): 1740111922431303857733632,
    ('ME', 3, 6): 1334976390741985238974464,
    ('ME', 3, 7): 739599199381790360862720,
    ('ME', 3, 8): 246122196253219772956672,
    ('ME', 3, 11): 98202356378632535932928,
    (0, 'pair', 1, 2): -13105169368106732738924574716985344,
    (0, 'pair', 1, 3): -11473306525532851735632898179465216,
    (0, 'pair', 1, 4): -8998009368900746911765165967933440,
    (0, 'pair', 1, 5): 7515712697997858429300327669825536,
    (0, 'pair', 1, 6): 13638270559617684635216087217078272,
    (0, 'pair', 1, 7): 22408833021101549875259402635706368,
    (0, 'pair', 1, 8): 25662703333171969280215729555111936,
    (0, 'pair', 1, 9): 26112131686216820533131369181609984,
    (0, 'pair', 1, 10): 28295693012803940019195964295217152,
    (0, 'pair', 1, 11): 26510508755688542792662669752008704,
    (0, 'pair', 1, 12): 27203912349510377970320657524719616,
    (0, 'pair', 2, 1): -44180469259878937300080237616300032,
    (0, 'pair', 2, 2): -43174245916473096839197393514659840,
    (0, 'pair', 2, 3): -42793662072235285391508335780429824,
    (0, 'pair', 2, 4): 33600564832973145702604855176069120,
    (0, 'pair', 2, 5): 21750264623872696027281490666586112,
    (0, 'pair', 2, 6): 17862286996678273082816726803939328,
    (0, 'pair', 2, 7): 10464287570883128599383735156080640,
    (0, 'pair', 2, 8): 4986649022325008807326276720263168,
    (0, 'pair', 2, 9): 370574167725722192673803612454912,
    (0, 'pair', 2, 10): -2636954653890066246113169372086272,
    (0, 'pair', 2, 11): -3871387542261826014374253071171584,
    (0, 'pair', 2, 12): -3177983948439994871941531422425088,
    (0, 'inc', 3): 312819749584018433735768250777600,
    (0, 'inc', 4): 680088202890582470840560197304320,
    (0, 'contain', 4): 118230461135590131324626388916371456,
    (0, 'inc', 5): 1068940205181914007404648857600000,
    (0, 'contain', 5): 50565205199918072723564943061811200,
    (0, 'contain', 6): 11293104515939329979318530973106176,
    (0, 'dis', 6): 5907557424843329566844765452894208,
    (0, 'contain', 7): 710328518947433863099726302281728,
    (0, 'dis', 7): 2074726516846503976306537134030848,
    (0, 'dis', 8): 1296153361408186368798992833183744,
    (0, 'contain', 9): 1931537323223608096704727623925760,
    (0, 'dis', 9): 2478587850937216263290217820061696,
    (0, 'contain', 11): 2234612610160217927029062088261632,
    'no3': 197765570869392446161687660854247424,
    'dc': 42584086527926054710518385584635904,
    (1, 'pair', 1, 6): 20584377579237784827087081189670912,
    (1, 'pair', 1, 7): 5274203201846927733001269075247104,
    (1, 'pair', 1, 8): -15390737391846902012675574609215488,
    (1, 'pair', 1, 9): -37397917261591669590248143577939968,
    (1, 'pair', 1, 10): -58501457233244588184944514682585088,
    (1, 'pair', 1, 11): -80159268129767922929604106127409152,
    (1, 'pair', 1, 12): -102696064525288098498530908433285120,
    (1, 'pair', 2, 5): 128195981695387271798373802806607872,
    (1, 'pair', 2, 6): 119045975159243926703225596886908928,
    (1, 'pair', 2, 7): 103776722718109774247524515432103936,
    (1, 'pair', 2, 8): 84439344736045007412110478280753152,
    (1, 'pair', 2, 9): 62476052500193035484782144337739776,
    (1, 'pair', 2, 10): 39090308552140847280295031697571840,
    (1, 'pair', 2, 11): 15246826687929514255268486020333568,
    (1, 'pair', 2, 12): -8328428041950324332426359881072640,
    (1, 'contain', 7): 964821741015598050019527962394624,
    (1, 'conv', 7, 8): 4706779931460206919211719447281664,
    (1, 'conv', 8, 8): 3148263059214067134639260318040064,
    (1, 'inc', 11): 267407971689486487840032569688064,
    (1, 'link', 0): -826976606585013576169573490622464,
    (1, 'link', 1): -100474233539237527106890773831876608,
    ('m', 3): -191670626379473311942212063246417920,
    ('m', 4): -81219009352885995540581770172825600,
    ('m', 5): -98551983293416548450539217709170688,
    ('m', 6): -4109051127320013760425127466500096,
    ('m', 7): -5534675127351546372736892771762176,
    ('m', 8): -758319887955600821976144315154432,
    ('m', 9): -268460696203034715592415265161216,
    ('m', 10): -54688121358824705160365534609408,
    ('m', 11): -26331695695199781062819203514368,
    ('m', 12): -14158080550395963364632359337984,
    ('m', 13): -5784383544856494792540107571200,
    ('m', 14): -1151005418105184015088942579712,
    ('m', 15): 1024394912956095084494302740480,
    ('m', 16): 1555295880159649387458808774656,
    ('m', 17): 1141885475271149085779988316160,
    ('m', 18): 439923624506827617121807106048,
    ('m', 19): -38653967535273168111109406720,
    ('m', 20): -74939198527939193931636408320,
    ('m', 21): 176389132412001493010819842048,
    ('m', 22): 293601413071284919059078971392,
    'total': 1489535723041381909357733609472,
    'markcap': 1449462646770019510775318012162473984,
    (0, 1): -25040297738791222261214871552,
    (0, 2): -386579363418529643878154240,
    (0, 3): 680993038287258119917535232,
    (0, 5): -81258657586605315170762752,
    (0, 6): -18023718610350278510116864,
    (0, 8): 546990694225769920462848,
    (0, 9): 252435917704933092098048,
    (0, 10): 38615639988271220523008,
    (2, 0): -300804750758787765097201664,
    (2, 1): 803914153770086863531409408,
    (2, 2): 59572333057314679540416512,
    (2, 3): -58563655526445263880192000,
    (2, 4): -13167372006341939503824896,
    (2, 7): 33078598746140856811520,
    (2, 10): 728284836289095925760,
    (2, 11): 206554807439282208768,
    (3, 0): 240149710377837705809625088,
    (3, 1): -30449600392992330870685696,
    (3, 2): -73008123346016552815165440,
    (3, 3): -12870884507477952648183808,
    (3, 9): 593453771598120353792,
}),
('u', 7, 1, 1, 1): (100000000000000000000000,{
    ('MC', 1): 30104786127560455662159791538141396992,
    ('MC', 3): 823461849829772940098542797586432,
    ('MC', 4): 362065074695439220593190861012992,
    ('MC', 5): 156721767045746280888337017339904,
    ('MC', 7): -80579709183378282901271276945408,
    ('MC', 8): -89925166456641682870510058209280,
    ('MC', 9): -57405293576152286016660477837312,
    ('MC', 10): -19230272488583511739199339364352,
    ('MC', 11): -931510445217015887791256502272,
    ('ME', 1, 1): -9517244887422065012513964032,
    ('ME', 1, 2): -472552518974990503200686080,
    ('ME', 1, 3): 146337745424193595481782222848,
    ('ME', 1, 4): 115904863299353510190761639936,
    ('ME', 1, 5): 73756680460251137776992387072,
    ('ME', 1, 6): 36967541194074866330432962560,
    ('ME', 1, 8): -37106193228501437362590449664,
    ('ME', 1, 9): -74309342800188416500544045056,
    ('ME', 1, 10): -111575194749479756811972116480,
    ('ME', 1, 11): -148876187087203674699780325376,
    ('ME', 1, 12): -186191323191086621461078605824,
    ('ME', 2, 3): 5675347129786649458904137728,
    ('ME', 2, 4): 949915303362137,
    ('ME', 2, 5): -138282161141137039295512576,
    ('ME', 2, 6): -309315204931884080808591360,
    ('ME', 2, 7): -509970017865956783294513152,
    ('ME', 2, 8): -730228672070902768482648064,
    ('ME', 2, 9): -962571948733345434630619136,
    ('ME', 2, 10): -1201229588852001574836240384,
    ('ME', 2, 11): -1442053683722729009348345856,
    ('ME', 2, 12): -1682543996840525004122619904,
    ('ME', 3, 5): 2026778004027432371224576,
    ('ME', 3, 6): 1809117366615329006944256,
    ('ME', 3, 7): 1052186647178445525614592,
    ('ME', 3, 8): 362966715881428422230016,
    ('ME', 3, 11): 152529386445309256663040,
    ('ME', 4, 5): 25321903165019367931904,
    ('ME', 5, 7): 7023955514532,
    (0, 'pair', 1, 2): -14476387101967784448956389744705536,
    (0, 'pair', 1, 3): -13253447859364187197359814353092608,
    (0, 'pair', 1, 4): -8827797423847556365347737219104768,
    (0, 'pair', 1, 5): 9471322824306008006118846123474944,
    (0, 'pair', 1, 6): 16539596462719201304695270201622528,
    (0, 'pair', 1, 7): 25184649991674809852821546043703296,
    (0, 'pair', 1, 8): 27551642115939535849338693601984512,
    (0, 'pair', 1, 9): 29618488247183932617499471312322560,
    (0, 'pair', 1, 10): 30759777588160062818860703317753856,
    (0, 'pair', 1, 11): 28062751680466255908481555291439104,
    (0, 'pair', 1, 12): 29285690923069860077607158324133888,
    (0, 'pair', 2, 1): -48075873601614958024299261785538560,
    (0, 'pair', 2, 2): -46313044446241343232584477176758272,
    (0, 'pair', 2, 3): -45629995116407768132792129429700608,
    (0, 'pair', 2, 4): 35805504273802546775562134002597888,
    (0, 'pair', 2, 5): 22570413466539835694604554191503360,
    (0, 'pair', 2, 6): 18574293259263474583846195252166656,
    (0, 'pair', 2, 7): 9757714182860168858289262785724416,
    (0, 'pair', 2, 8): 4811539374948519217743317667151872,
    (0, 'pair', 2, 9): -160881350114613846941499719155712,
    (0, 'pair', 2, 10): -3269898457948800737978714171637760,
    (0, 'pair', 2, 11): -4313795576577315803578722930393088,
    (0, 'pair', 2, 12): -3090856333973718551982147538780160,
    (0, 'contain', 4): 123165726358632542690695971705192448,
    (0, 'inc', 5): 1165517589736667770454502035947520,
    (0, 'contain', 5): 50137708258224094693715591177437184,
    (0, 'contain', 6): 10516105394425089938407654762217472,
    (0, 'dis', 6): 5367794792923554553802809883492352,
    (0, 'dis', 7): 1827617171943028891435847640940544,
    (0, 'dis', 8): 2956988049733918021100526293221376,
    (0, 'inc', 9): 153755200139006044436848114139136,
    (0, 'contain', 9): 877085657682495624940332129452032,
    (0, 'dis', 9): 2113081161093111875237672485126144,
    (0, 'inc', 10): 72105298511530473391009742979072,
    (0, 'contain', 11): 2956988049574145006070604832440320,
    'int': 269944956385018533863096747819008,
    'no3': 212155803999400193470443552818331648,
    'dc': 46155877403938798662435545850839040,
    (1, 'pair', 1, 6): 830967989014777731708020486035210240,
    (1, 'pair', 1, 7): 5790624149795602004755621043240960,
    (1, 'pair', 1, 8): -822403980428574183816105471110021120,
    (1, 'pair', 1, 9): -1648986302893331815173425799175864320,
    (1, 'pair', 1, 10): -2476173284869914622182528620978765824,
    (1, 'pair', 1, 11): -3304247760280620671293548819078184960,
    (1, 'pair', 1, 12): -4132442364858988779613620708269096960,
    (1, 'pair', 2, 5): -33760293247347901397693129126051840,
    (1, 'pair', 2, 6): -75516407454073269778262321553997824,
    (1, 'pair', 2, 7): -124504398893055899803149225145925632,
    (1, 'pair', 2, 8): -178278484392310261244712668421423104,
    (1, 'pair', 2, 9): -235002917171227029887081899171512320,
    (1, 'pair', 2, 10): -293268942590820734876261998936457216,
    (1, 'pair', 2, 11): -352063887627619529896024885774254080,
    (1, 'pair', 2, 12): -410777342978643745600306962367512576,
    (1, 'conv', 6, 2): 4491268887657193137151096140070912,
    (1, 'contain', 7): 8537972780961118668012070994182144,
    (1, 'conv', 7, 8): 11712663511220617561412789046607872,
    (1, 'conv', 8, 8): 1200669839023655158177455520350208,
    (1, 'conv', 9, 8): 385007843825378483880338359582720,
    (1, 'inc', 10): 213164706563639207597857115734016,
    (1, 'link', 0): 770392008984639060208457431631527936,
    (1, 'link', 1): -1045713004005839696709177570775531520,
    ('m', 3): -158981949616065442206336743404208128,
    ('m', 4): -64053381908223772743359344762945536,
    ('m', 5): -73197046321005451236914643513376768,
    ('m', 6): 14572599425895515420267269268176896,
    ('m', 7): 4005166131043708455549750357262336,
    ('m', 8): 3760348559679654331906272064962560,
    ('m', 9): 1189985647827138170799286340550656,
    ('m', 10): -173544845893680965972071307804672,
    ('m', 11): -787712305455767255167417192546304,
    ('m', 12): -809154835458576944804617122742272,
    ('m', 13): -554233339131521490695639388913664,
    ('m', 14): -234759469950858902322526084399104,
    ('m', 15): 24896464038535911927626833330176,
    ('m', 16): 170592862863725438314410577756160,
    ('m', 17): 200978015485491966466264502632448,
    ('m', 18): 149842129294440639199513644367872,
    ('m', 19): 68366260968925937903236187947008,
    ('m', 20): 7413766897604621632118353559552,
    ('m', 22): 44016631568310472083718390415360,
    ('m', 23): 85178171700268007466804583596032,
    'total': 347112609543893913949419597725696,
    'markcap': 1526326369387956271240203674505445376,
    (0, 1): -3120378975543731315050123624448,
    (0, 2): 452622178464350631943135559680,
    (0, 3): 182276250398468662398233346048,
    (0, 5): -5651801606021011818531520512,
    (0, 6): -13188091291172224016318464,
    (0, 12): 456617254518384492544,
    (2, 0): 450747896581933161313730560000,
    (2, 1): 181800198440051442330642677760,
    (2, 2): -111641301066913464224579584,
    (2, 3): -5669983493575310725536022528,
    (2, 4): -15403372628144644413194240,
    (2, 7): 406882910943329779712,
    (2, 11): 34622895802885685248,
    (3, 0): 181351420794293606205494394880,
    (3, 1): -290502687977036679043088384,
    (3, 2): -5702677573724842924118638592,
    (3, 3): -23226793174287155004964864,
    (3, 5): 133221488110744106958848,
    (3, 6): 91888727490250510696448,
    (3, 10): 398521729246410637312,
}),
('u', 7, 2, 2, 0): (100000000000000000000000,{
    ('MC', 1): 263726915983772971931260109935607808,
    ('MC', 3): 261671477285462388800792349900800,
    ('MC', 4): 1234559145831623714771338002432,
    ('MC', 5): 2493198153821959800723857211392,
    ('MC', 6): 1612587439149154889000852389888,
    ('MC', 7): 528836473586243054236092858368,
    ('MC', 10): 124440730846874294412921274368,
    ('MC', 12): -310920154396868694817999159296,
    ('ME', 1, 1): -878431649295339460346511360,
    ('ME', 1, 2): -267208944194670573576519680,
    ('ME', 1, 3): 1861894002057588458456612864,
    ('ME', 1, 4): 1839182260248424302124204032,
    ('ME', 1, 5): 1737648267354856569524191232,
    ('ME', 1, 6): 1631146737850516763079344128,
    ('ME', 1, 7): 1416072357442995358365908992,
    ('ME', 1, 8): 1118898857317980242754666496,
    ('ME', 1, 9): 766190455789897462084272128,
    ('ME', 1, 10): 384404915727614996121649152,
    ('ME', 1, 12): -360566528524076935173636096,
    ('ME', 2, 3): 60313771516660943123644416,
    ('ME', 2, 5): 42599843743124293052006400,
    ('ME', 2, 6): 62209238868126142943985664,
    ('ME', 2, 7): 63251563014871354213138432,
    ('ME', 2, 8): 50240680951921567256805376,
    ('ME', 2, 9): 27584002002306371017506816,
    ('ME', 2, 10): -311064510946732245254144,
    ('ME', 2, 11): -29037109264811338172989440,
    ('ME', 2, 12): -54186722936259861559640064,
    ('ME', 3, 5): 62099009898430261624832,
    ('ME', 3, 6): 31936633661775014789120,
    ('ME', 3, 7): 13306930692721544790016,
    ('ME', 3, 8): 3548514851440785620992,
    ('ME', 3, 11): 887128712697642876928,
    (0, 'pair', 1, 2): 6439932356195449760046271367741440,
    (0, 'pair', 1, 3): 7449358794443617868702453008957440,
    (0, 'pair', 1, 4): 327077311276027256692539559772160,
    (0, 'pair', 1, 5): 6206171397029010488398272293502976,
    (0, 'pair', 1, 6): 9169794874550740320290375844495360,
    (0, 'pair', 1, 7): 8270882379805171780683792805527552,
    (0, 'pair', 1, 8): 5609519287970309944223285536358400,
    (0, 'pair', 1, 10): -6439932356195449760046271367741440,
    (0, 'pair', 1, 11): -12879864712390897214249533521788928,
    (0, 'pair', 1, 12): -19319797068586351585981823316918272,
    (0, 'pair', 2, 1): -54076274938264704696483849042919424,
    (0, 'pair', 2, 2): -48948745451787526066729755284078592,
    (0, 'pair', 2, 3): -51269605701702513377744502659219456,
    (0, 'pair', 2, 4): 21321060895449852868876363389468672,
    (0, 'pair', 2, 5): 12553727277780845234570411401805824,
    (0, 'pair', 2, 6): 10806857328617994918820386774712320,
    (0, 'pair', 2, 7): 5815675878016665764872423231979520,
    (0, 'pair', 2, 8): 2094734274857903908524084099547136,
    (0, 'pair', 2, 9): -351635797690030126079421601284096,
    (0, 'pair', 2, 10): -1519102656459061146924750399864832,
    (0, 'pair', 2, 11): -1403334618281093641757040129867776,
    (0, 'inc', 4): 760461435305986088051548415328256,
    (0, 'contain', 4): 112623120685198254275015206009569280,
    (0, 'inc', 5): 38556202753136713614918644924416,
    (0, 'contain', 5): 51055134109569424484568270016348160,
    (0, 'contain', 6): 11516667291418993269668045995900928,
    (0, 'dis', 6): 780192340354842916353309069541376,
    (0, 'contain', 7): 3573831769447712566043849210724352,
    (0, 'dis', 7): 389438799317458099762813894393856,
    (0, 'conv', 8, 5): 1122364156779054355706209741307904,
    (0, 'dis', 9): 1425101977424147256779142116409344,
    (0, 'conv', 9, 5): 1425101977424146968548765964697600,
    (0, 'contain', 10): 746282592276361147086182570524672,
    (0, 'contain', 11): 830413068225133762985086645436416,
    (0, 'link', 0): 7843266974476540807729926132203520,
    (0, 'link', 1): -826593883071082110547138489352192,
    'int': 5586776831319819867123564706529280,
    'no3': 180847688289230917954276790615670784,
    'dc': 38472055273436868358687067291516928,
    (1, 'pair', 1, 6): 29896562595607423573996708248420352,
    (1, 'pair', 1, 7): 19750972860025680801252508973400064,
    (1, 'pair', 1, 8): 5413417366457053053618262581968896,
    (1, 'pair', 1, 9): -10755896889990148782124752091217920,
    (1, 'pair', 1, 10): -23318616674984998286255653656723456,
    (1, 'pair', 1, 11): -39115274859236143107837832586067968,
    (1, 'pair', 1, 12): -55062232540309116771747688605548544,
    (1, 'pair', 2, 5): 10400352476348703309452798861508608,
    (1, 'pair', 2, 6): 15187802458038612067817332532051968,
    (1, 'pair', 2, 7): 15442276126677579621497568072040448,
    (1, 'pair', 2, 8): 12265791248027730811881022902239232,
    (1, 'pair', 2, 9): 6734375488844331368757827599335424,
    (1, 'pair', 2, 10): -75943484117854552979586766864384,
    (1, 'pair', 2, 11): -7089138004104330060055075801268224,
    (1, 'pair', 2, 12): -13229180404360319576447553422491648,
    (1, 'conv', 6, 1): 2041954023197964058033662852071424,
    (1, 'contain', 7): 1171713630361312521722759655456768,
    (1, 'conv', 7, 7): 4834449550575620348609852147236864,
    (1, 'inc', 8): 128854585068341668061959572946944,
    (1, 'inc', 10): 176678016472611490763924918239232,
    (1, 'inc', 11): 101060013146562407992475852472320,
    (1, 'link', 0): 9228349773859381519685422587838464,
    (1, 'link', 1): -29599646346859758415561525957754880,
    ('m', 3): -245763804965954913223034976438583296,
    ('m', 4): -54992810793919647784121115275689984,
    ('m', 5): -91250650448415855600434953660137472,
    ('m', 6): -2547861811997725750762322807226368,
    ('m', 7): -4068165987107998064387534608138240,
    ('m', 8): 255552822385135873080410591199232,
    ('m', 9): 133911717516951237317265480220672,
    ('m', 10): 59849451276997498201243878686720,
    ('m', 11): 19040519330229044869497073172480,
    ('m', 13): -6098055620304127646248298610688,
    ('m', 14): -5660700882386881637931171184640,
    ('m', 15): -2966321293302812861223692926976,
    ('m', 16): -496695888970689233029672468480,
    ('m', 17): 697424560579524835860035928064,
    ('m', 18): 605539345963481746922482434048,
    ('m', 19): -150263555110067860775723073536,
    ('m', 20): -731535188027547938561349124096,
    ('m', 21): -499942836409420268184520359936,
    ('m', 22): 574320089483628374912556597248,
    ('m', 23): 1520508322759138676229216927744,
    'total': -3079280085374765579381216641024,
    'markcap': 1278115450687532326321302709131542528,
    (0, 1): 14439279731495514189227622400,
    (0, 2): -704829996806208431706865664,
    (0, 3): -65745740984022943838240768,
    (0, 4): -690585617853094836517732352,
    (0, 5): -218342921237457988363485184,
    (0, 6): -15681546567517592455479296,
    (0, 8): 1272616460024966773997568,
    (0, 9): 477102567564506449313792,
    (0, 10): 61098611334256850370560,
    (0, 12): 5114902266201779470336,
    (2, 0): -2594306360095566798117666816,
    (2, 1): -551220973359456859396767744,
    (2, 2): -785360219815378324199309312,
    (2, 3): -223522532185976795276771328,
    (2, 4): -12869974555096643845226496,
    (2, 6): 423827701948224995590144,
    (2, 7): 78406195259872724910080,
    (3, 0): -2908257910241591762758926336,
    (3, 1): -1457573684570998001178247168,
    (3, 2): -387712724198895799578394624,
    (3, 3): -39208148762362900482359296,
    (3, 5): 1896211731581555026427904,
    (3, 6): 432343610057570580955136,
    (3, 9): 11074944597359186673664,
    (3, 10): 2979041499400561491968,
    (4, 0): -423268026729508402527993856,
    (4, 1): -128013391616457903819456512,
    (4, 2): -965170693008262462177280,
    (4, 5): 19937584158007413964800,
    (5, 0): -233196067260467145804349440,
    (5, 1): 33552475286267089649664,
    (6, 0): -108728015841930980836245504,
}),
('u', 7, 2, 2, 1): (100000000000000000000000,{
    ('MC', 3): 293943136874688923286236439773184,
    ('MC', 4): 132568032918525285517217497088,
    ('MC', 5): -669647785126615774992158162944,
    ('MC', 6): -326239156630435896873629777920,
    ('MC', 7): 12562085085679127788768985088,
    ('MC', 9): -213810829198281858423514464256,
    ('MC', 10): -288490667831076043243921604608,
    ('MC', 12): 452755100864373081907438551040,
    ('ME', 1, 1): -2737895041229910486510731264,
    ('ME', 1, 2): 644794260326205774725382144,
    ('ME', 1, 3): 16755368184052975463825408,
    ('ME', 1, 4): 234345020170785426319081472,
    ('ME', 1, 5): 361669787888604774444040192,
    ('ME', 1, 6): 241283986565540487054229504,
    ('ME', 1, 8): -333483506635329608525807616,
    ('ME', 1, 9): -730467868167751158567272448,
    ('ME', 1, 10): -1162254419424610248042741760,
    ('ME', 1, 11): -1600144495233229934882193408,
    ('ME', 1, 12): -2015439430421015121912397824,
    ('ME', 2, 2): 44143629218119951438577664,
    ('ME', 2, 3): 91267843593502840510742528,
    ('ME', 2, 4): 245470503229268791505453056,
    ('ME', 2, 5): 271291966077004455190986752,
    ('ME', 2, 6): 271629061624048232670691328,
    ('ME', 2, 7): 251264900732579227558215680,
    ('ME', 2, 8): 214982594264687689183789056,
    ('ME', 2, 9): 167565253082475755347116032,
    ('ME', 2, 10): 113795988048055699970719744,
    ('ME', 2, 11): 58457910023539642358300672,
    ('ME', 2, 12): 6334129871043617749991424,
    (0, 'pair', 1, 2): -5824104707893968635393766332563456,
    (0, 'pair', 1, 3): -6254987644050424632567225611452416,
    (0, 'pair', 1, 4): -6587652976457469013655051703418880,
    (0, 'pair', 1, 5): 4545964638760076438069425356144640,
    (0, 'pair', 1, 6): 9417370340579412428034150213091328,
    (0, 'pair', 1, 7): 12625655044039573270537799118880768,
    (0, 'pair', 1, 8): 12292989711632521971920945385832448,
    (0, 'pair', 1, 9): 9892272108254416989891648563445760,
    (0, 'pair', 1, 10): 7020668060274561991047364600659968,
    (0, 'pair', 1, 11): 2912052353946984317696883166281728,
    (0, 'pair', 2, 1): -53780502229203012244633501707534336,
    (0, 'pair', 2, 2): -51966971202530089618040379634876416,
    (0, 'pair', 2, 3): -50355797868868608812085323994497024,
    (0, 'pair', 2, 4): 21463908370749941012727671881203712,
    (0, 'pair', 2, 5): 15674993546315865183698820779737088,
    (0, 'pair', 2, 6): 12987326807447352401246115772497920,
    (0, 'pair', 2, 7): 6945865691464378849052704131514368,
    (0, 'pair', 2, 8): 2455167234711347713309897429876736,
    (0, 'pair', 2, 9): -484768562811205618058602527850496,
    (0, 'pair', 2, 10): -1873941701104314306836111552413696,
    (0, 'pair', 2, 11): -1712352180167199122200703491112960,
    (0, 'inc', 3): 684847581476626281213369161613312,
    (0, 'inc', 4): 1012565257749731018469686556753920,
    (0, 'contain', 4): 121760998343119271499892807650246656,
    (0, 'inc', 5): 507224282619785465968283246133248,
    (0, 'contain', 5): 48665362547170963148345611300896768,
    (0, 'contain', 6): 9710488872136538983245719720165376,
    (0, 'dis', 6): 2269964819280859884864920044437504,
    (0, 'contain', 7): 1882723096637819017460976655007744,
    (0, 'conv', 8, 5): 441459418172014092006575388491776,
    (0, 'conv', 8, 6): 331811896669054219332214562226176,
    (0, 'dis', 9): 1196563352380589608658708295843840,
    (0, 'contain', 10): 791112193212612890474744165433344,
    (0, 'contain', 11): 1707898102949467214944037729468416,
    (0, 'link', 0): 4624404534114183151667210505682944,
    (0, 'link', 1): 1584677967927761119719608803131392,
    'int': 426626673360654088569334829940736,
    'no3': 195716085947579611070790563073622016,
    'dc': 51880183113435324367998565836914688,
    (1, 'pair', 1, 6): 2963812739887707860279715862413312,
    (1, 'pair', 1, 7): -6728081194753592965118105323831296,
    (1, 'pair', 1, 8): -14351619645904700813239837385555968,
    (1, 'pair', 1, 9): -32885378221746864439347179165843456,
    (1, 'pair', 1, 10): -44639473868451259203995665703108608,
    (1, 'pair', 1, 11): -58436533333430034816970835049316352,
    (1, 'pair', 1, 12): -72478303767651529987403594741055488,
    (1, 'pair', 2, 5): 66233390155518656717974291538247680,
    (1, 'pair', 2, 6): 66315688873058648519172423663222784,
    (1, 'pair', 2, 7): 61343969905414855239103268259889152,
    (1, 'pair', 2, 8): 52485984927902276508495231867420672,
    (1, 'pair', 2, 9): 40909485615838812708582311851982848,
    (1, 'pair', 2, 10): 27782223644544854531048456369209344,
    (1, 'pair', 2, 11): 14271950689340737327345392446078976,
    (1, 'pair', 2, 12): 1546418425547758273690065371660288,
    (1, 'conv', 6, 2): 5012573178156715126206263631806464,
    (1, 'contain', 7): 3571085255418386257646914545647616,
    (1, 'inc', 8): 716830295559391868959512049221632,
    (1, 'conv', 9, 8): 7100726003809735994956438793355264,
    (1, 'inc', 10): 240218981743857306663929023299584,
    (1, 'inc', 11): 200059987736377614692245827485696,
    (1, 'link', 0): 1190534218606169049003811451961344,
    (1, 'link', 1): -51978687296070134458161823475564544,
    ('m', 3): -258964672904114919125768489771466752,
    ('m', 4): -91903690896921400529987393518829568,
    ('m', 5): -99956240422159882989356703664832512,
    ('m', 6): -8754104614076080631667431709868032,
    ('m', 7): -5204428839406145113304619951325184,
    ('m', 8): -169109433163373786968575673630720,
    ('m', 9): -86206687046309900491440537993216,
    ('m', 10): -37315070439417715280987989999616,
    ('m', 11): -11413160411201624136046776156160,
    ('m', 13): 3211507157371480003599631646720,
    ('m', 14): 2601202196182169010838674866176,
    ('m', 15): 948276394469883836482040365056,
    ('m', 16): -262123456248972044143094136832,
    ('m', 17): -532289680283401835189131804672,
    ('m', 18): -45348347058745392311553753088,
    ('m', 19): 641346099590704013733087150080,
    ('m', 20): 902816212124199017187800776704,
    ('m', 21): 353066909998917554318360969216,
    ('m', 22): -848309149627773701312636518400,
    ('m', 23): -1689526201186110812102389137408,
    'total': 6103589130911490027567733276672,
    'markcap': 1364077657234026209903573131994333184,
    (0, 1): -22344192405810811575187013632,
    (0, 3): -2157854258629877668962631680,
    (0, 4): -265361838969182801369235456,
    (0, 5): -6194746536712249387515904,
    (0, 6): -21152114392409622867607552,
    (0, 8): 2476732647148826939883520,
    (0, 9): 1177677319284977045602304,
    (0, 10): 241637792887438749728768,
    (0, 13): 5314732346088797241344,
    (2, 0): -3099141718106404726348185600,
    (2, 1): -2935846253421005394679955456,
    (2, 2): -389038614118000721049681920,
    (2, 4): -12163755284003174987333632,
    (2, 6): 285481561822760477392896,
    (2, 7): 23122770601147205943296,
    (2, 9): 2695871752929985691648,
    (3, 0): -6411789933979874286752497664,
    (3, 1): -1388890530641968291681140736,
    (3, 2): -236663769077557944714788864,
    (3, 3): -48963361149279148858933248,
    (3, 5): 2130357433380418382462976,
    (3, 6): 442669027343472066035712,
    (3, 9): 5402810992889798066176,
    (4, 0): 57435776097569349568561152,
    (4, 1): 103294418358799640473632768,
    (4, 2): 597746488844854579167232,
    (4, 5): 1073493332820737523712,
    (5, 0): 10672266181482678688153600,
    (5, 1): -1042689777696248527060992,
    (6, 0): -84166791111781843636060160,
    (6, 2): 147651555520878257111040,
}),
('u', 7, 2, 2, 2): (100000000000000000000000,{
    ('MC', 3): 327150765421228121902398918623232,
    ('MC', 4): 71181355886369295099769126912,
    ('MC', 5): 33936796896520639952900325376,
    ('MC', 6): 12783804916158239598478098432,
    ('MC', 7): 2982284349643850440276705280,
    ('MC', 10): 328038765381147215288860672,
    ('MC', 12): 189319650041751380133150720,
    ('ME', 1, 1): -513957698835209410941288448,
    ('ME', 1, 2): 79487048511244909833879552,
    ('ME', 1, 3): 459765745173907778192801792,
    ('ME', 1, 4): 613568965566217433745719296,
    ('ME', 1, 5): 565294437824255837824090112,
    ('ME', 1, 6): 350021173011828797352181760,
    ('ME', 1, 8): -452362276988247658683432960,
    ('ME', 1, 9): -974658853729847651545907200,
    ('ME', 1, 10): -1534482926001894117571821568,
    ('ME', 1, 11): -2099427689581347879960707072,
    ('ME', 1, 12): -2637086340245230303771099136,
    ('ME', 2, 2): 156840320099795584461832192,
    ('ME', 2, 3): 254414989848108219156660224,
    ('ME', 2, 4): 311345255870002476789792768,
    ('ME', 2, 5): 334602318651202256364371968,
    ('ME', 2, 6): 329431336876975897052184576,
    ('ME', 2, 7): 301233444584494350150402048,
    ('ME', 2, 8): 255409775810927089487446016,
    ('ME', 2, 9): 197361464593440255997116416,
    ('ME', 2, 10): 132489644969199990613213184,
    ('ME', 2, 11): 66195450975370561663795200,
    ('ME', 2, 12): 3880016649118051026862080,
    (0, 'pair', 1, 2): -6579695500585504416464912642998272,
    (0, 'pair', 1, 3): -6925122289403383682255540113637376,
    (0, 'pair', 1, 4): -7116988425266812749710340258791424,
    (0, 'pair', 1, 5): 4616645449016332688422471267778560,
    (0, 'pair', 1, 6): 10274970615168639375350135911350272,
    (0, 'pair', 1, 7): 13754976551523063536684198875103232,
    (0, 'pair', 1, 8): 13563110415659637927993912550490112,
    (0, 'pair', 1, 9): 10905713407732520466239513599934464,
    (0, 'pair', 1, 10): 7679885684890949653359558551142400,
    (0, 'pair', 1, 11): 3289847750292752208232456321499136,
    (0, 'pair', 2, 1): -59636477026109117567088244926971904,
    (0, 'pair', 2, 2): -56500322072341128930176343065231360,
    (0, 'pair', 2, 3): -55971330840182554716181919927631872,
    (0, 'pair', 2, 4): 24928276184746567156059112747302912,
    (0, 'pair', 2, 5): 16617523892652297663809257123872768,
    (0, 'pair', 2, 6): 13992995548986970776812163101097984,
    (0, 'pair', 2, 7): 7496090606358190613264592311156736,
    (0, 'pair', 2, 8): 2665081270853558206126135860789248,
    (0, 'pair', 2, 9): -500032457536925084294315092475904,
    (0, 'pair', 2, 10): -1999250578808750398165025283899392,
    (0, 'pair', 2, 11): -1832573092963279696070905589399552,
    (0, 'inc', 4): 1100390868808508164519851188027392,
    (0, 'contain', 4): 130940842918727228089600758610132992,
    (0, 'inc', 5): 444066028026618567225116092006400,
    (0, 'contain', 5): 54779291157626689620012115345539072,
    (0, 'contain', 6): 11229739322458758426282163905232896,
    (0, 'dis', 6): 2242631599335651489708799311216640,
    (0, 'contain', 7): 2448309629862120119308149762031616,
    (0, 'conv', 8, 5): 1055746323957787278378027064492032,
    (0, 'dis', 9): 1256223895151450629355368263712768,
    (0, 'conv', 9, 6): 156033710846005230331135770230784,
    (0, 'contain', 10): 869105876601245027793729061126144,
    (0, 'contain', 11): 1732640926671084018597969403052032,
    (0, 'link', 0): 5122420843256031904303361910898688,
    (0, 'link', 1): 1904084280400658362305503947653120,
    'int': 2124001411139786329955394134212608,
    'no3': 212278303439722035934489376674807808,
    'dc': 51670617994765182831266477226590208,
    (1, 'pair', 1, 6): 4677909713235249557623791889154048,
    (1, 'pair', 1, 7): -7751166186804563694950561431420928,
    (1, 'pair', 1, 8): -23610153216506778890487811241148416,
    (1, 'pair', 1, 9): -38771068001818409540976910213840896,
    (1, 'pair', 1, 10): -57005890366369785747472871680114688,
    (1, 'pair', 1, 11): -72008641166300583123079621955813376,
    (1, 'pair', 1, 12): -89263607540121016049551088631676928,
    (1, 'pair', 2, 5): 81690019201953667976324191765921792,
    (1, 'pair', 2, 6): 80427572479730447306865459798736896,
    (1, 'pair', 2, 7): 73543321431761318546080672937672704,
    (1, 'pair', 2, 8): 62355902297589644515104987220541440,
    (1, 'pair', 2, 9): 48183951316757884144613946917126144,
    (1, 'pair', 2, 10): 32346104728808593210689483272355840,
    (1, 'pair', 2, 11): 16160998773283829427323537373265920,
    (1, 'pair', 2, 12): 947269689726086745182355922616320,
    (1, 'conv', 6, 2): 5621804325745959972793762201993216,
    (1, 'contain', 7): 3761546929814421444313411255009280,
    (1, 'conv', 7, 7): 28163770425951596654355376242688,
    (1, 'conv', 7, 8): 6797353471411410343599467275485184,
    (1, 'conv', 8, 8): 697576617791524214454620006645760,
    (1, 'inc', 9): 176830765533914715840333276512256,
    (1, 'inc', 11): 199425620588319278957027418701824,
    (1, 'link', 0): 1783277922256238836124558460715008,
    (1, 'link', 1): -64495648633555196949210905538723840,
    ('m', 3): -281050591473674940820090524467724288,
    ('m', 4): -98052608632569464860738243780411392,
    ('m', 5): -108945416693281829295783872833781760,
    ('m', 6): -7056889399276467605481872244604928,
    ('m', 7): -5538792333888162984468554352427008,
    ('m', 8): -374432163544344300267621056512,
    ('m', 9): -245382714479555269978981662720,
    ('m', 10): -138624130785072234147948265472,
    ('m', 11): -56791949757300308170053255168,
    ('m', 13): 33672175093168866124565053440,
    ('m', 14): 47691894546226511753536077824,
    ('m', 15): 46585916743019279515473936384,
    ('m', 16): 35453016483156255839363268608,
    ('m', 17): 19476561997278210920330297344,
    ('m', 18): 3437091967286716563479068672,
    ('m', 19): -8775107434180987793774215168,
    ('m', 20): -14647425527447702190711373824,
    ('m', 21): -13532350099069336395261673472,
    ('m', 22): -7134890375511521264310157312,
    'total': 626631124094293239242388668416,
    'markcap': 1491491178615361507963516808576630784,
    (0, 1): -10362026647600317356924993536,
    (0, 2): -3309499883293469113709494272,
    (0, 3): -1014462894825188192352731136,
    (0, 4): -319004292891549388486213632,
    (0, 5): -86173779877800494369865728,
    (0, 6): -17032212145733273454116864,
    (0, 8): 1754656355173157985845248,
    (0, 9): 777426824015727650930688,
    (0, 10): 139281966753088245071872,
    (2, 0): -6878338650671643470029914112,
    (2, 1): -1890410810658650943786057728,
    (2, 2): -505327805978436502573547520,
    (2, 3): -97469705007960280197496832,
    (2, 4): -13517988847857462423846912,
    (2, 6): 226921562134967471833088,
    (2, 7): 39758001685068360187904,
    (2, 9): 5419869821348397187072,
    (3, 0): -5093397837694347363009691648,
    (3, 1): -1424283108841668904226914304,
    (3, 2): -330591422434274707102498816,
    (3, 3): -50576160037264197242847232,
    (3, 5): 2352364690218024901279744,
    (3, 6): 533135044930642523455488,
    (3, 9): 13884162297131159257088,
    (3, 10): 3421794045369265946624,
    (4, 0): -367478087780106672264970240,
    (4, 1): -57855131301031002031259648,
    (4, 2): -15133671575269442876080128,
    (4, 5): 165168127773021413834752,
    (5, 0): -71093389181744655483535360,
    (5, 1): -7111209950646378357063680,
    (5, 8): 884726697359288041472,
    (6, 0): -92697511079046226875777024,
    (6, 9): 256310993757596123136,
}),
('u', 7, 8, 3, 0): (100000000000000000000000,{
    ('MC', 1): -179587914463071700278818042516865024,
    ('MC', 3): 42613857101653873213336509743104,
    ('MC', 4): 18157760516814369590544101801984,
    ('MC', 5): 6122625192601044964712386658304,
    ('MC', 6): 1212615956773987261815858397184,
    ('MC', 7): -155736338956576524299017388032,
    ('MC', 8): -176366383157933779141710053376,
    ('MC', 9): 23494031118188392750512078848,
    ('MC', 10): 60484442184997529392615784448,
    ('MC', 11): -27715844443949332247523360768,
    ('MC', 12): -105219320223526140395854495744,
    ('ME', 1, 1): -1475055909072274666693853184,
    ('ME', 1, 2): -496418959528249858208038912,
    ('ME', 1, 3): 1719031172438066535767998464,
    ('ME', 1, 4): 2264929897716994752624197632,
    ('ME', 1, 5): 2016622067400181432067293184,
    ('ME', 1, 6): 1647771309007131890526715904,
    ('ME', 1, 7): 1261683723070581719772954624,
    ('ME', 1, 8): 858359309590542327239147520,
    ('ME', 1, 9): 437798068567016599143317504,
    ('ME', 1, 11): -455034896110510081530920960,
    ('ME', 1, 12): -927306619764500038993051648,
    ('ME', 2, 3): 347061816718274229457387520,
    ('ME', 2, 4): 405676195731799857808015360,
    ('ME', 2, 5): 357715800000898844743172096,
    ('ME', 2, 6): 306486730058374436358193152,
    ('ME', 2, 7): 251988985904223918233747456,
    ('ME', 2, 8): 194222567538453578201956352,
    ('ME', 2, 9): 133187474961061492117471232,
    ('ME', 2, 10): 68883708172047118814412800,
    ('ME', 2, 11): 1311267171409732443308032,
    ('ME', 2, 12): -69529848040850473722314752,
    (0, 'pair', 1, 2): -3906995209125115668301650501566464,
    (0, 'pair', 1, 3): 19327655156017956882294711898865664,
    (0, 'pair', 1, 4): 12887064115292524271651383056269312,
    (0, 'pair', 1, 5): 17310283442393680829844412346400768,
    (0, 'pair', 1, 6): 16568717753589324634570442569416704,
    (0, 'pair', 1, 7): 17227917036749761178255095549132800,
    (0, 'pair', 1, 8): 13349159823187903755249189891604480,
    (0, 'pair', 1, 9): 8612006583197445271449121255849984,
    (0, 'pair', 1, 10): 5069307542644510779211633410441216,
    (0, 'pair', 1, 12): -3906995209125112785997888984449024,
    (0, 'pair', 2, 1): -49123881614098489059933368350670848,
    (0, 'pair', 2, 2): -47966367841629564388712876435570688,
    (0, 'pair', 2, 3): -47295894428126227314730315301257216,
    (0, 'pair', 2, 4): 15032503874624097981087411148423168,
    (0, 'pair', 2, 5): 10360384312981149403218862325891072,
    (0, 'pair', 2, 6): 6486280916286024655672070778126336,
    (0, 'pair', 2, 7): 3410193684537892482042214968459264,
    (0, 'pair', 2, 8): 1132122617736593490931283000295424,
    (0, 'pair', 2, 9): -347932284117832325696034076360704,
    (0, 'pair', 2, 10): -1029971021025397001457940595474432,
    (0, 'pair', 2, 11): -913993592986121360999113518219264,
    (0, 'conv', 2, 4): 34272759135496030415669783766761472,
    (0, 'contain', 4): 98220759676860567721961515686821888,
    (0, 'contain', 5): 40221634073261866989145008744955904,
    (0, 'contain', 6): 16588212988644779750314814100996096,
    (0, 'conv', 6, 5): 352471259572223793808719197765632,
    (0, 'contain', 9): 867082137967287418068574041800704,
    (0, 'dis', 9): 1162312333519396696177051743289344,
    (0, 'contain', 11): 918792154036594538877177953255424,
    (0, 'link', 0): 4820988802111236164609635564650496,
    (0, 'link', 1): -2211349335647239558291375741992960,
    'int': 30828962444623484887545545802907648,
    'no3': 185716502268793697528347593006907392,
    'dc': 34272759135496025803983765339373568,
    (1, 'pair', 1, 6): 35422693543632570974114610096898048,
    (1, 'pair', 1, 7): 22368125671974032722949269643853824,
    (1, 'pair', 1, 8): 10617030565452459344898063123611648,
    (1, 'pair', 1, 9): -5457932253210771275372323204497408,
    (1, 'pair', 1, 10): -21555046550081906056814453676048384,
    (1, 'pair', 1, 11): -33968168760868400521415804596518912,
    (1, 'pair', 1, 12): -49507134423207627297143708018802688,
    (1, 'pair', 2, 5): 87332958984594453642164793516228608,
    (1, 'pair', 2, 6): 74825861830657827074327799419371520,
    (1, 'pair', 2, 7): 61520748511773433169322773783248896,
    (1, 'pair', 2, 8): 47417619027942784560163760791093248,
    (1, 'pair', 2, 9): 32516473379165410854876880849338368,
    (1, 'pair', 2, 10): 16817311565441192149625654845898752,
    (1, 'pair', 2, 11): 320133586769954281205293108953088,
    (1, 'pair', 2, 12): -16975060556848262181958761008070656,
    (1, 'contain', 7): 1871580512409931719932984608948224,
    (1, 'inc', 8): 305030576044487202380880260628480,
    (1, 'conv', 8, 9): 2945144859872092067472671554666496,
    (1, 'inc', 11): 236093789072323169194192312205312,
    (1, 'link', 0): -1324109794688006489776959122309120,
    (1, 'link', 1): -74458444313114644024791560754298880,
    ('m', 3): -642207294464550169694302174590271488,
    ('m', 4): -64030681563847282338992475663761408,
    ('m', 5): -69497561786760592838787283107708928,
    ('m', 6): -1171093687806229680226037980463104,
    ('m', 7): -781192450414577414036554296328192,
    ('m', 8): -500774011074686280062665781936128,
    ('m', 9): -305454221530175089946974612357120,
    ('m', 10): -174691987871258776221053077159936,
    ('m', 11): -91466438971152518133982647287808,
    ('m', 12): -41954094922155256223420536324096,
    ('m', 13): -15206035471432607374137976946688,
    ('m', 14): -2825068456781216601844429619200,
    ('m', 15): 1357101757444582276842706173952,
    ('m', 16): 1602705844538730791004954165248,
    ('m', 17): 590741079597847757314649489408,
    ('m', 18): -260197096306495152236418564096,
    ('m', 19): -469083511966501332766680940544,
    ('m', 20): -169631701873683870508052905984,
    ('m', 21): 212537657947168704342242885632,
    ('m', 22): 282728314103787938805230600192,
    'markcap': 773605200277731711732761311034998784,
    (0, 3): 633323336623076443183644672,
    (0, 4): -100838947775430241107836928,
    (0, 5): -174930042806742984536621056,
    (0, 6): -47861272603026266796326912,
    (0, 8): 2345525285495884027527168,
    (0, 9): 118936570487467608637440,
    (0, 11): 290926378271291339702272,
    (2, 0): 1140325621880814703537553408,
    (2, 1): 1083836381735308076607602688,
    (2, 3): -148811612182395142744834048,
    (2, 4): -44807917824879577383567360,
    (2, 6): 2624325270887681369309184,
    (2, 7): 684091993190506998792192,
    (2, 10): 15091971527916338020352,
    (2, 15): 89849307155158624370688,
    (3, 0): -1956435993221337498662207488,
    (3, 1): -865579390492833115396898816,
    (3, 2): -401755059879675683777019904,
    (3, 3): -85501387640233607020150784,
    (3, 5): 5976756476908803882745856,
    (3, 6): 1474866925962884846452736,
    (3, 9): 42965135873727078072320,
    (3, 15): 37045089609764627808256,
    (4, 0): 637816706722441593159155712,
    (4, 1): 55824465253213030129336320,
    (4, 2): -15511841655161641903325184,
    (4, 5): 166634162382936985305088,
    (4, 7): 2717562393233167220736,
    (5, 0): 64934796703243423918850048,
    (5, 1): -4994581057483058135957504,
    (6, 0): -41734391254035754555277312,
    (8, 0): 10668797084644874727194624,
}),
('u', 7, 8, 3, 1): (100000000000000000000000,{
    ('MC', 1): -64587249008475482214807529364389888,
    ('MC', 3): 75831856873640109901895851573248,
    ('MC', 4): 13892063366766755349046180708352,
    ('MC', 5): 5056315975047733740523126521856,
    ('MC', 6): 1248401747859453801058415935488,
    ('MC', 7): 30610874026854468806172999680,
    ('MC', 8): -119986046378416839834164264960,
    ('MC', 9): -18008017243936625160502640640,
    ('MC', 10): 23766338566166069185664253952,
    ('MC', 11): -12071235808081433755822063616,
    ('MC', 12): -54028646258261990303411994624,
    ('ME', 1, 1): -1977272001025261208606867456,
    ('ME', 1, 2): -476482535857375908628267008,
    ('ME', 1, 3): 1455433127135970677458206720,
    ('ME', 1, 4): 1864723271260601855607046144,
    ('ME', 1, 5): 1691896270955175522848473088,
    ('ME', 1, 6): 1413956227960827123316293632,
    ('ME', 1, 7): 1101385063228346955275960320,
    ('ME', 1, 8): 758594292897531736029659136,
    ('ME', 1, 9): 389995433108157704475508736,
    ('ME', 1, 11): -406980490287146927837413376,
    ('ME', 1, 12): -826534521613489866427858944,
    ('ME', 2, 3): 259133989333288103996030976,
    ('ME', 2, 4): 306608565355219687091208192,
    ('ME', 2, 5): 280349666340229295789572096,
    ('ME', 2, 6): 247162949789373822851350528,
    ('ME', 2, 7): 207783668392650162699239424,
    ('ME', 2, 8): 162947074840032944645472256,
    ('ME', 2, 9): 113388421821481954595307520,
    ('ME', 2, 10): 59842962026951248967630848,
    ('ME', 2, 11): 3045948146406178334703616,
    ('ME', 2, 12): -56267367130177437748428800,
    (0, 'pair', 1, 2): -4024031974686795553386693167939584,
    (0, 'pair', 1, 3): 14701694471354390670538694090293248,
    (0, 'pair', 1, 4): 10397166896700656923731308553699328,
    (0, 'pair', 1, 5): 15153356832030009591193017985794048,
    (0, 'pair', 1, 6): 16529325435123329756708377351684096,
    (0, 'pair', 1, 7): 17395939775913536082703368128036864,
    (0, 'pair', 1, 8): 13616304179802709753206039109435392,
    (0, 'pair', 1, 9): 9021405447511800782717885677043712,
    (0, 'pair', 1, 10): 5300494856567012803127844806852608,
    (0, 'pair', 1, 12): -4024031974686791518161427043975168,
    (0, 'pair', 2, 1): -52302883877064819204501756331425792,
    (0, 'pair', 2, 2): -50925791537989062802732598457008128,
    (0, 'pair', 2, 3): -50109690398847202387470403636297728,
    (0, 'pair', 2, 4): 16470331458181328516542142961680384,
    (0, 'pair', 2, 5): 9327239130363646370891638094430208,
    (0, 'pair', 2, 6): 8020542035958018979507466661789696,
    (0, 'pair', 2, 7): 4250431284864440752802992270344192,
    (0, 'pair', 2, 8): 1453662031808957686729729359478784,
    (0, 'pair', 2, 9): -369765723204265794180088101601280,
    (0, 'pair', 2, 10): -1219851980176927294784399657140224,
    (0, 'pair', 2, 11): -1096596739108805958557479058014208,
    (0, 'conv', 2, 4): 42733666697191734953577266790006784,
    (0, 'contain', 4): 108497587415078412359856646208356352,
    (0, 'contain', 5): 48744009740944023066824483411066880,
    (0, 'contain', 6): 15860284981189042311760753251581952,
    (0, 'contain', 9): 606832597861260488959891618136064,
    (0, 'dis', 9): 1276462881880218258547468169904128,
    (0, 'contain', 11): 1050941552983291953914231201464320,
    (0, 'link', 0): 5120628713795600503137855694962688,
    (0, 'link', 1): -1887449398269998644842427915960320,
    'int': 32881960358943338703139689709174784,
    'no3': 198139088533843699002130050981036032,
    'dc': 42733666697191734953577266790006784,
    (1, 'pair', 1, 6): 30292783398974674200680755082821632,
    (1, 'pair', 1, 7): 18079656523459929106772196465836032,
    (1, 'pair', 1, 8): 5229270643663031848156628967751680,
    (1, 'pair', 1, 9): -7367259357119042153732015260696576,
    (1, 'pair', 1, 10): -21734025095034313810184462443479040,
    (1, 'pair', 1, 11): -34372234068459731837745083604533248,
    (1, 'pair', 1, 12): -49068377254663916383770373567545344,
    (1, 'pair', 2, 5): 68444742758845039378948260974559232,
    (1, 'pair', 2, 6): 60342517038421354886084994007040000,
    (1, 'pair', 2, 7): 50728434666174354462845488718675968,
    (1, 'pair', 2, 8): 39782000693367424161259246996946944,
    (1, 'pair', 2, 9): 27682720171260246849482973536845824,
    (1, 'pair', 2, 10): 14610098151111142642454927740239872,
    (1, 'pair', 2, 11): 743639684181196072651040076333056,
    (1, 'pair', 2, 12): -13737150178265977664750146956558336,
    (1, 'contain', 7): 3574411368354569950720601976995840,
    (1, 'conv', 7, 9): 3571438890788089527767265492074496,
    (1, 'conv', 8, 9): 485688876390410745358069551595520,
    (1, 'inc', 9): 269633754150092580924616173682688,
    (1, 'inc', 11): 263679615201042456475557525716992,
    (1, 'link', 0): 536489786736699040886647360061440,
    (1, 'link', 1): -61434265037348017713045592805998592,
    ('m', 3): -668812978010391971114982852110843904,
    ('m', 4): -85961243769746012828493746723094528,
    ('m', 5): -77720301216849581395991428425842688,
    ('m', 6): -2805443603055187101542591544426496,
    ('m', 7): -1287700797787104065817557327675392,
    ('m', 8): -344999139547135685659841735426048,
    ('m', 9): -212706430286391524083812448337920,
    ('m', 10): -123446137426286972587520611581952,
    ('m', 11): -66040426186007943605259857821696,
    ('m', 12): -31382474285915435983143081869312,
    ('m', 13): -12230001924678855612882164383744,
    ('m', 14): -2998801766524385362794764042240,
    ('m', 15): 443731074271403785402875641856,
    ('m', 16): 985069048221987426766914846720,
    ('m', 17): 474022185718654414963815219200,
    ('m', 18): -72791887937695925423327674368,
    ('m', 19): -264477937502813740746078683136,
    ('m', 20): -129393102753682987197784915968,
    ('m', 21): 91323116544303006828076204032,
    ('m', 22): 150218875673871244604223782912,
    'markcap': 846833646391352728087228798430347264,
    (0, 4): -323941738771277591164747776,
    (0, 5): -197115584517940251960803328,
    (0, 6): -48131986300291821894369280,
    (0, 8): 3410357480174554150076416,
    (0, 9): 815359656870257929224192,
    (0, 11): 114386637674539613421568,
    (2, 0): 489996343766620996429152256,
    (2, 1): 239015601362562493263642624,
    (2, 2): -276129429413168680118779904,
    (2, 3): -175489060410091060018020352,
    (2, 4): -43030916375885293920714752,
    (2, 6): 2458956094958394461388800,
    (2, 7): 633758294225695168004096,
    (2, 10): 10240254988349614325760,
    (2, 15): 93152666996391377108992,
    (3, 0): -2654477255817013904818569216,
    (3, 1): -1074324880701171301284315136,
    (3, 2): -410101893909012495472787456,
    (3, 3): -79558400431862185052864512,
    (3, 5): 5583628248472624023207936,
    (3, 6): 1358077827777422180745216,
    (3, 9): 39891423609573175459840,
    (4, 0): 282403165246117553085874176,
    (4, 1): 12069493721743233424293888,
    (4, 2): -17321749522918809133907968,
    (4, 5): 179137386094462542807040,
    (4, 7): 3590299495987667795968,
    (5, 0): 27332508514706931425738752,
    (5, 1): -5337244444484541949673472,
    (6, 0): -40374044444410019267477504,
    (8, 0): 11154014814858244291297280,
}),
('u', 7, 8, 3, 2): (100000000000000000000000,{
    ('MC', 1): 94882321754867183644684842237427712,
    ('MC', 3): 85078164761774431415446278242304,
    ('MC', 4): 15105866181113754274035474104320,
    ('MC', 5): 4909562299132149432058845855744,
    ('MC', 6): 931524329394246053453715472384,
    ('MC', 7): -94751712069739909513230680064,
    ('MC', 8): -91323842257127986856261058560,
    ('MC', 9): 27446458401480297652372373504,
    ('MC', 10): 18144815786652524440304222208,
    ('MC', 11): -28445468219491075817098706944,
    ('MC', 12): -24092846028929779297857568768,
    ('ME', 1, 1): -1392944702949701083784544256,
    ('ME', 1, 2): -342732822155074737149050880,
    ('ME', 1, 3): 1128558911211874613630861312,
    ('ME', 1, 4): 1449505673550622351448604672,
    ('ME', 1, 5): 1079865267304108808388739072,
    ('ME', 1, 6): 559171071186299387526512640,
    ('ME', 1, 8): -592830849147289571604561920,
    ('ME', 1, 9): -1214504379148052089953845248,
    ('ME', 1, 10): -1860203492894762277535744000,
    ('ME', 1, 11): -2525111093279908875611406336,
    ('ME', 1, 12): -3204410083195940424548089856,
    ('ME', 2, 3): 309022488033191973043044352,
    ('ME', 2, 4): 395263502833769110373924864,
    ('ME', 2, 5): 365244308179909393413832704,
    ('ME', 2, 6): 327527571284860491955961856,
    ('ME', 2, 7): 282916141666533092196614144,
    ('ME', 2, 8): 232212868842844511761596416,
    ('ME', 2, 9): 176220602331713545745465344,
    ('ME', 2, 10): 115742191651061841101062144,
    ('ME', 2, 11): 51580486318807969584644096,
    ('ME', 2, 12): -15461664147127031736303616,
    (0, 'pair', 1, 2): -7361946271642354210477454613544960,
    (0, 'pair', 1, 3): 10959997171846659311395757155680256,
    (0, 'pair', 1, 4): 9214331928618132755630978825715712,
    (0, 'pair', 1, 5): 15862089714124094755243436806242304,
    (0, 'pair', 1, 6): 17938673140799419234083108162633728,
    (0, 'pair', 1, 7): 19555783162862454645536338936332288,
    (0, 'pair', 1, 8): 16197105994065874940704625541513216,
    (0, 'pair', 1, 9): 12138169448850864238859969603043328,
    (0, 'pair', 1, 10): 8651032460808843391188945971707904,
    (0, 'pair', 1, 11): 3680973135821174799395718093078528,
    (0, 'pair', 2, 1): -57753273890963815047116702890328064,
    (0, 'pair', 2, 2): -56323011858478123401190277642190848,
    (0, 'pair', 2, 3): -55299510592213102861260857580453888,
    (0, 'pair', 2, 4): 18580302430623781562330887279869952,
    (0, 'pair', 2, 5): 11042541414511443794214944841400320,
    (0, 'pair', 2, 6): 9010195312567616747474340009738240,
    (0, 'pair', 2, 7): 4770370990338542443290838433792000,
    (0, 'pair', 2, 8): 1625796709496611406663616714244096,
    (0, 'pair', 2, 9): -423527529958165625825813497643008,
    (0, 'pair', 2, 10): -1377601728025903874270318848638976,
    (0, 'pair', 2, 11): -1236425884706553546872419130540032,
    (0, 'conv', 2, 4): 50640470558820146878906038143156224,
    (0, 'contain', 4): 121348549804357817694549001889644544,
    (0, 'contain', 5): 51605161423391665471846142089101312,
    (0, 'contain', 6): 16957262559909226817648821903818752,
    (0, 'contain', 9): 347673951917032622288813047152640,
    (0, 'dis', 9): 1289086189166485866062165613477888,
    (0, 'contain', 11): 1076161570724942482825625083052032,
    (0, 'link', 0): 4917399020527730940341522589024256,
    (0, 'link', 1): -1119605827548783148106884839374848,
    'int': 36428155878285921565537620937670656,
    'no3': 219888648408061744973132368120381440,
    'dc': 50640470558820146878906038143156224,
    (1, 'pair', 1, 6): 10705419917850391616787808610418688,
    (1, 'pair', 1, 7): -6713296504324000312318102249406464,
    (1, 'pair', 1, 8): -24869666490504481895258098109513728,
    (1, 'pair', 1, 9): -42743400495163128611627562256302080,
    (1, 'pair', 1, 10): -63959561323081069588995950008860672,
    (1, 'pair', 1, 11): -80324531522471284798596380098560000,
    (1, 'pair', 1, 12): -100625001438417202903041345272676352,
    (1, 'pair', 2, 5): 89170973676735704690308404230488064,
    (1, 'pair', 2, 6): 79962785958217913311555621591449600,
    (1, 'pair', 2, 7): 69071323649055940191954814034247680,
    (1, 'pair', 2, 8): 56692594932335114142312245330182144,
    (1, 'pair', 2, 9): 43022607991141013004479174329499648,
    (1, 'pair', 2, 10): 28257371008560026277046103102717952,
    (1, 'pair', 2, 11): 12592892167677729496021281286389760,
    (1, 'pair', 2, 12): -3774820348419686718964333730070528,
    (1, 'contain', 7): 3997416516333080226245538438184960,
    (1, 'conv', 7, 9): 4008093549517936157383359226445824,
    (1, 'conv', 8, 9): 237477804892720759379485270212608,
    (1, 'inc', 11): 306299989966495162453731271770112,
    (1, 'link', 0): 4213112187323511677196305231249408,
    (1, 'link', 1): -73121377275730570213154865832525824,
    ('m', 3): -745340514081549096516672170640801792,
    ('m', 4): -114699460516804132855794380155387904,
    ('m', 5): -86607233290426192044540755217219584,
    ('m', 6): -3286086311614327221786867891437568,
    ('m', 7): -1544006044174563869457865466970112,
    ('m', 8): -456819818566198229580405830320128,
    ('m', 9): -274773105850003589679973532696576,
    ('m', 10): -154369293440402517328047724560384,
    ('m', 11): -78913129920141199220098277048320,
    ('m', 12): -34939606648514061426861950369792,
    ('m', 13): -11877208330948210933458068832256,
    ('m', 14): -1711163588889317738262892118016,
    ('m', 15): 1353304470544102066428424749056,
    ('m', 16): 1227727684868277568881901436928,
    ('m', 17): 277142266524375957066223714304,
    ('m', 18): -343161766825283249503970787328,
    ('m', 19): -350891161999763128312676745216,
    ('m', 21): 256059734287728764651694981120,
    ('m', 22): 101087582390224315411412811776,
    ('m', 23): -307115957454513173869600178176,
    'markcap': 911569472882583691235834483062079488,
    (0, 3): 416311533864815637013987328,
    (0, 5): -105225696085464631685939200,
    (0, 6): -37342238134870020559208448,
    (0, 8): 1642478042280166026117120,
    (0, 11): 256920386781321246015488,
    (2, 0): -1006156998644832642044788736,
    (2, 1): 179110794807016819802505216,
    (2, 2): -173224465804306964985937920,
    (2, 3): -142911129673503125075394560,
    (2, 4): -47136588913267168614809600,
    (2, 6): 2261919877597298163712000,
    (2, 7): 622871688996498389860352,
    (2, 10): 1765619816264502607872,
    (2, 15): 18377015817154613739520,
    (3, 0): -3120336037092656095801901056,
    (3, 1): -1145954088148523309445677056,
    (3, 2): -418835634078344934057836544,
    (3, 3): -93032311621096716741115904,
    (3, 5): 5906867220224435504021504,
    (3, 6): 1547963280578586735542272,
    (3, 9): 40093403799032371871744,
    (4, 0): 338532816689275289158549504,
    (4, 1): 36274851029849870828568576,
    (4, 2): -23470091062116021673394176,
    (4, 5): 243836658233971990069248,
    (4, 7): 5180674104675269607424,
    (5, 0): 63564262139580190495342592,
    (5, 1): -6976000000039830318743552,
    (6, 0): -35157333333391217323409408,
    (8, 0): 12060444444540438633775104,
}),
('u', 7, 8, 3, 3): (100000000000000000000000,{
    ('MC', 1): 397915040352327428791288687386165248,
    ('MC', 3): 69505641546895287221694209458176,
    ('MC', 4): 10782710453243757928641554546688,
    ('MC', 5): 4048362796387408121190890340352,
    ('MC', 6): 1066521018106037317941390737408,
    ('MC', 7): 57017379884676593662973444096,
    ('MC', 8): -105223109894457536901401280512,
    ('MC', 9): -35481959718138042672650125312,
    ('MC', 10): 15453541328660442114319974400,
    ('MC', 11): 15991059799559965030221873152,
    ('MC', 12): 8433954127245033501049749504,
    ('ME', 1, 1): 1379565575334235576561827840,
    ('ME', 1, 2): 2455585179043991620256006144,
    ('ME', 1, 3): 3609563567463772273432854528,
    ('ME', 1, 4): 3478684036158355119068413952,
    ('ME', 1, 5): 2901080068383495501744439296,
    ('ME', 1, 6): 2231987907700380894746378240,
    ('ME', 1, 7): 1522427633049521958934282240,
    ('ME', 1, 8): 776923558969759151538831360,
    ('ME', 1, 10): -803818729320855664823631872,
    ('ME', 1, 11): -1630008314453873652335116288,
    ('ME', 1, 12): -2474044440860144923265990656,
    ('ME', 2, 3): 198663412988349973641822208,
    ('ME', 2, 4): 235731823157874181837684736,
    ('ME', 2, 5): 217571600839499782245318656,
    ('ME', 2, 6): 191432562858403947985502208,
    ('ME', 2, 7): 158068761637719711516983296,
    ('ME', 2, 8): 118234249600592955840659456,
    ('ME', 2, 9): 72683079170174597659099136,
    ('ME', 2, 10): 22169302769615081228468224,
    ('ME', 2, 11): -32553027177931760465870848,
    ('ME', 2, 12): -90729858249313365748875264,
    (0, 'pair', 1, 2): -71556783803993582277981666352824320,
    (0, 'pair', 1, 3): -28105762582454665701460615175864320,
    (0, 'pair', 1, 4): -22308737566211944458727269366497280,
    (0, 'pair', 1, 6): 20233975712765146603906094306689024,
    (0, 'pair', 1, 7): 37838305076311399522011016423538688,
    (0, 'pair', 1, 8): 49654190174326380618351358970429440,
    (0, 'pair', 1, 9): 61092324011606541781162422884630528,
    (0, 'pair', 1, 10): 72970995942501531823140139352195072,
    (0, 'pair', 1, 11): 83232817319559066642804844525518848,
    (0, 'pair', 1, 12): 94908850835124532560883948988661760,
    (0, 'pair', 2, 1): -64544474183640679510797809692442624,
    (0, 'pair', 2, 2): -62989614317117244211368584848343040,
    (0, 'pair', 2, 3): -61875292544208628567733975702831104,
    (0, 'pair', 2, 4): 21044430544891248990500475235205120,
    (0, 'pair', 2, 5): 15204299742933896796166184325087232,
    (0, 'pair', 2, 6): 10060277140515035641282714484604928,
    (0, 'pair', 2, 7): 5354629975815923890504942829436928,
    (0, 'pair', 2, 8): 1860556534295428945956796905816064,
    (0, 'pair', 2, 9): -421943184046317038734257726423040,
    (0, 'pair', 2, 10): -1492869179209389435811584739901440,
    (0, 'pair', 2, 11): -1352221451193904546231961350307840,
    (0, 'conv', 2, 4): 56737222240815836540140821967536128,
    (0, 'inc', 3): 6944708308883288534076801591279616,
    (0, 'contain', 4): 151128440686927799238779072891846656,
    (0, 'contain', 5): 55732037215664412831970007839670272,
    (0, 'contain', 6): 19175075508078855166137782811754496,
    (0, 'contain', 8): 421959254234764250775310106099712,
    (0, 'contain', 9): 380294382240003986492984957861888,
    (0, 'dis', 9): 1414212138507925910267628559007744,
    (0, 'contain', 11): 1176312460222624037303349527183360,
    (0, 'link', 0): -10323812064371562812999023871393792,
    (0, 'link', 1): 14459133458654749488841277109698560,
    'int': 37430346503653970549360455604764672,
    'no3': 253797199727716957749756587210178560,
    'dc': 70626638858582395161550351440543744,
    (1, 'pair', 1, 6): 47610745007889868156684776153022464,
    (1, 'pair', 1, 7): 42160847114356566502496884416839680,
    (1, 'pair', 1, 8): 39125738820509280734797511293665280,
    (1, 'pair', 1, 9): 34322142398935544357756184463147008,
    (1, 'pair', 1, 10): 23324761499786503720163482192052224,
    (1, 'pair', 1, 11): 15455721785123470074119139123789824,
    (1, 'pair', 1, 12): 7032440016286525840128503372054528,
    (1, 'pair', 2, 5): 53118066611205998519578925228621824,
    (1, 'pair', 2, 6): 46736465541602538635861945548275712,
    (1, 'pair', 2, 7): 38591006259208923949974067202752512,
    (1, 'pair', 2, 8): 28865783593894768617069790900518912,
    (1, 'pair', 2, 9): 17744892375530908889098500607836160,
    (1, 'pair', 2, 10): 5412427433988057655408587358339072,
    (1, 'pair', 2, 11): -7947516400862245549932754705055744,
    (1, 'pair', 2, 12): -22150844299148777093350593715503104,
    (1, 'contain', 7): 4190985515987438640850726935330816,
    (1, 'inc', 8): 755691364047710292507785575792640,
    (1, 'contain', 8): 1413672903996574023533196876972032,
    (1, 'inc', 9): 937182136028429165502189990313984,
    (1, 'conv', 9, 9): 4536565913624799036805553395335168,
    (1, 'inc', 10): 270477402268564052888002035187712,
    (1, 'inc', 11): 14047703807954705672293064900608,
    (1, 'link', 0): -5122688692057539800765336840568832,
    (1, 'link', 1): -51327017133018135659613119919947776,
    ('m', 3): -838811792381344349032643703657725952,
    ('m', 4): -130143938071490084606748249607372800,
    ('m', 5): -95482163160866722942495766536519680,
    ('m', 6): -2642163410009376875762425633177600,
    ('m', 7): -1164380467973849058731661893566464,
    ('m', 8): -254097037414868577935226340114432,
    ('m', 9): -157678114890663495368506146291712,
    ('m', 10): -92317016832582795666028601802752,
    ('m', 11): -50019413018232602248303708471296,
    ('m', 12): -24259741849436905313031616987136,
    ('m', 13): -9835911088181428177801922478080,
    ('m', 14): -2723998592768108400016615276544,
    ('m', 15): 67046945790503039261315432448,
    ('m', 16): 640705267577967997977458900992,
    ('m', 17): 358183807512835271383735861248,
    ('m', 18): -16283040890053181186102001664,
    ('m', 19): -170134661764286157918207737856,
    ('m', 20): -97184953136218188280095571968,
    ('m', 21): 47676936832277347402644455424,
    ('m', 22): 93785873599618100443803025408,
    'markcap': 966801661555416904762548636321054720,
    (0, 4): -207861801949231161534316544,
    (0, 5): -114632403684581727251988480,
    (0, 6): -25539191154579629611679744,
    (0, 8): 1057714981758843744157696,
    (0, 11): 179388164821544152858624,
    (2, 0): -3179467306857403490251046912,
    (2, 1): -1145945319623204026074529792,
    (2, 2): -638909417632599400534507520,
    (2, 3): -224246858044952124908896256,
    (2, 4): -45233955123302410626269184,
    (2, 6): 2025480900253452379095040,
    (2, 7): 445972252012776802746368,
    (2, 11): 7147518413288602861568,
    (2, 13): 303024829466064781312,
    (3, 0): -5261416247872209219825434624,
    (3, 1): -1890667521661628607992168448,
    (3, 2): -609089450190599435973558272,
    (3, 3): -110609584202274819230662656,
    (3, 5): 7899991664809363738984448,
    (3, 6): 1953070968877239444176896,
    (3, 9): 60594363202651765604352,
    (4, 0): -12667170419985959400505344,
    (4, 1): -15655481465660809276293120,
    (4, 2): -22292024282899357687087104,
    (4, 5): 219483073564735130566656,
    (5, 0): -1277983746089456123248640,
    (5, 1): -8147555555552180356251648,
    (6, 0): -38183822222150133105033216,
    (8, 0): 11191940740682380287672320,
}),
('u', 6, 3, 3, 0): (100000000000000000000000,{
    ('MC', 1): -2073369170543679001564192814133149696,
    ('MC', 3): 159475567568295112115157785903104,
    ('MC', 4): 4275399526106544493109339750400,
    ('MC', 5): 531644910826775682201761611776,
    ('MC', 6): 413654742982601184392452767744,
    ('MC', 7): 1634522832168969951480496783360,
    ('MC', 8): 2442234722520781432620010438656,
    ('MC', 9): 3015854158967807465103934095360,
    ('MC', 10): 2998859107932562331608591368192,
    ('MC', 11): 2113610878924241732019754631168,
    ('MC', 12): 593631623363520060116315406336,
    ('ME', 1, 1): 9080759848874069790847664128,
    ('ME', 1, 2): -240754548968318780997369856,
    ('ME', 1, 3): -158635282157395952921477120,
    ('ME', 1, 4): 150567952897014301137567744,
    ('ME', 1, 5): 259540855701595382341435392,
    ('ME', 1, 6): 353597551695870839863902208,
    ('ME', 1, 7): 358016434871096613294571520,
    ('ME', 1, 8): 304483641523801599898550272,
    ('ME', 1, 9): 218230691254178544246325248,
    ('ME', 1, 10): 113388223845503481050824704,
    ('ME', 1, 12): -103626043738656364212256768,
    ('ME', 2, 2): 1653278226543600085883682816,
    ('ME', 2, 3): 1631480400798078128239935488,
    ('ME', 2, 4): 1420331279669137782859628544,
    ('ME', 2, 5): 1290891894712443687432880128,
    ('ME', 2, 6): 1133284300600766295701454848,
    ('ME', 2, 7): 959452700192081756920217600,
    ('ME', 2, 8): 775157932684516454356221952,
    ('ME', 2, 9): 585783494163462581907357696,
    ('ME', 2, 10): 393295092456202218386751488,
    ('ME', 2, 11): 198537256173040410243891200,
    ('ME', 2, 12): 5504665853192300513984512,
    ('ME', 3, 7): 178424219472000788201472,
    ('ME', 3, 10): 116940197898175616385024,
    ('ME', 4, 7): 54250607272271791783936,
    ('ME', 4, 10): 21700242908834189803520,
    (0, 'pair', 1, 2): 14570610992031031235723445688860672,
    (0, 'pair', 1, 3): 6319389207394811896384004003201024,
    (0, 'pair', 1, 4): -2618727153509514095970115242688512,
    (0, 'pair', 1, 5): 4893138102952949309167706623180800,
    (0, 'pair', 1, 6): 538883754150064912151422429036544,
    (0, 'pair', 1, 7): 7551416626308002586154074307035136,
    (0, 'pair', 1, 8): 2093093020542663082523768068767744,
    (0, 'pair', 1, 9): -5582975677440057557500529966317568,
    (0, 'pair', 1, 10): -13149968848738355337732757353660416,
    (0, 'pair', 1, 11): -22569165539664040682852369236492288,
    (0, 'pair', 1, 12): -32545881621212934781152102073761792,
    (0, 'pair', 2, 1): -54163442252847606936112897177157632,
    (0, 'pair', 2, 2): -53126753005558345119587764197654528,
    (0, 'pair', 2, 3): -52090063758269064856318557508599808,
    (0, 'pair', 2, 4): 18485384806189646438248352925614080,
    (0, 'pair', 2, 5): 9708895021421562571622433465303040,
    (0, 'pair', 2, 6): 6842870535608772755366687631474688,
    (0, 'pair', 2, 7): 4194744939703442581042581957771264,
    (0, 'pair', 2, 8): 1505846697665102366026354518917120,
    (0, 'pair', 2, 9): -263398374460354574189731877224448,
    (0, 'pair', 2, 10): -2073378494578557067773899557568512,
    (0, 'pair', 2, 11): -1036689247289277236850257096081408,
    (0, 'conv', 2, 1): 68802345787214680151178743528816640,
    (0, 'conv', 3, 4): 33494482937964571813116812072058880,
    (0, 'contain', 4): 104797103212732967776310142777163776,
    (0, 'contain', 5): 43176560760372040931169778479923200,
    (0, 'contain', 6): 15028302024690227913885523860520960,
    (0, 'dis', 6): 11159289861315058582964290558361600,
    (0, 'inc', 7): 782226855012163398886725127241728,
    (0, 'contain', 7): 1175990627666865759070374907084800,
    (0, 'inc', 8): 564799059472945189024806780010496,
    (0, 'dis', 8): 1311566616608231709150782460788736,
    (0, 'dis', 9): 49518953686627248533687469342720,
    (0, 'conv', 10, 9): 785932483641379975128494907588608,
    (0, 'link', 0): 10024324561880229730140525667811328,
    'int': 34769379658584720127334870299967488,
    'no3': 203775399626074443927511536089694208,
    'dc': 34401172893607358522333445473959936,
    (1, 'pair', 1, 5): 2902137429438062784021824794525696,
    (1, 'pair', 1, 6): -4183345349912208102118765923139584,
    (1, 'pair', 1, 7): -5554867683330361248730649475416064,
    (1, 'pair', 1, 8): -12503815506377271055349528647434240,
    (1, 'pair', 1, 9): -24828078894133263744293112463228928,
    (1, 'pair', 1, 10): -36231675954223868380797805122289664,
    (1, 'pair', 1, 11): -50121622809401150956545637552750592,
    (1, 'pair', 1, 12): -62445886197157097528629037094666240,
    (1, 'pair', 2, 4): 346760566325473075615686367754846208,
    (1, 'pair', 2, 5): 315159153982530181947877540046569472,
    (1, 'pair', 2, 6): 276680737451358947437077561262211072,
    (1, 'pair', 2, 7): 234241381882832467216134496281690112,
    (1, 'pair', 2, 8): 189247542159305763830036574628741120,
    (1, 'pair', 2, 9): 143013548379751602396246841055248384,
    (1, 'pair', 2, 10): 96019309681689974883397278220943360,
    (1, 'pair', 2, 11): 48471009807871183472836473471893504,
    (1, 'pair', 2, 12): 1343912561814526476820904576811008,
    (1, 'contain', 6): 6525893630715950739145365903114240,
    (1, 'dis', 6): 4935634757213089511991631811706880,
    (1, 'inc', 7): 1403980109789555518838141936992256,
    (1, 'dis', 7): 4157309068494062437376061064871936,
    (1, 'conv', 8, 10): 3431445158335345075821139407667200,
    (1, 'conv', 9, 10): 962434108437850900111841636122624,
    (1, 'conv', 10, 10): 2486349795086672751096369040588800,
    (1, 'link', 0): -34480325288422775071189802816634880,
    (1, 'link', 1): -184647558699498151828773713456660480,
    ('m', 3): -284056964522716934949585412159438848,
    ('m', 4): -56666549117692137535636070348095488,
    ('m', 5): -81152130839240829936647300131586048,
    ('m', 7): -2857488777359163650029646816215040,
    ('m', 8): -251584848649079147898790735773696,
    ('m', 9): -74007100247308073519657064071168,
    ('m', 10): 468717516759457020400166240256,
    ('m', 11): 20282948258063343169685151547392,
    ('m', 12): 16387066745280246544256011862016,
    ('m', 14): -2693977328621371284279334535168,
    ('m', 15): -3261068524745455047404723109888,
    ('m', 16): -3609839116347781413456006086656,
    ('m', 17): -4196453570018100123745124352000,
    ('m', 18): -5199259328312930281606728384512,
    ('m', 19): -6176689633399144474519275569152,
    ('m', 20): -6280933682986736526294335356928,
    ('m', 21): -4993373303927664285471404457984,
    ('m', 22): -2576409506670814184173429850112,
    'total': -609291358230415011082186054959104,
    'markcap': 1197935738897413025205885428364738560,
    (0, 2): -24732044954267158587285438464,
    (0, 4): -386725426366403794079580160,
    (0, 5): -149161863452578738518097920,
    (0, 7): 2638406081525368181751808,
    (0, 8): 1076289919910779675475968,
    (0, 9): 149749961697085928505344,
    (0, 15): 668993070165713886380032,
    (2, 0): -27130585999748807738915815424,
    (2, 1): -518018446149347235405496320,
    (2, 2): -482045441346975372784173056,
    (2, 3): -155304014542601068379897856,
    (2, 5): 1245853172023778990882816,
    (2, 6): 579284079014143191941120,
    (2, 7): 322525210399315991724032,
    (2, 8): 78845773877734142902272,
    (3, 0): -2903458993620496702819532800,
    (3, 1): -1000105227495573724933914624,
    (3, 2): -247116246777466655980126208,
    (3, 4): 6351830413590505157820416,
    (3, 5): 1572472558343896562663424,
    (3, 8): 166835315872883998720,
    (4, 0): -471782489615089567874940928,
    (4, 1): -138054169296166224792649728,
    (4, 6): 2398045957126986661888,
    (4, 7): 459971008974919892992,
    (5, 0): -179840095416743094023880704,
    (5, 6): 23662907303954726518784,
    (5, 7): 19056248155429589221376,
    (6, 6): 10078296371794821513216,
    (7, 5): 23181232986714647035904,
    (7, 6): 13187317703085643530240,
    (8, 6): 1839506691033752141824,
}),
('u', 6, 3, 3, 1): (100000000000000000000000,{
    ('MC', 3): 220852761768703737051730128404480,
    ('MC', 4): 10302080420176736530511979085824,
    ('MC', 5): 2676517331259579030137164791808,
    ('MC', 6): 322782407459368551694790033408,
    ('MC', 7): 122279427173361549713562664960,
    ('MC', 8): 23723982670032501793020182528,
    ('MC', 10): -11753685645834145948210561024,
    ('MC', 11): -16841404343035176207280766976,
    ('ME', 1, 1): -810819257369553684880424960,
    ('ME', 1, 2): 461360127873690716883386368,
    ('ME', 1, 3): 1015837023597571795354386432,
    ('ME', 1, 4): 1097966891737328973267337216,
    ('ME', 1, 5): 871408664207448897132429312,
    ('ME', 1, 6): 484217473106885937473781760,
    ('ME', 1, 8): -550248534385250085038456832,
    ('ME', 1, 9): -1140450039192100895788630016,
    ('ME', 1, 10): -1752337360418268365237256192,
    ('ME', 1, 11): -2370009446353122869693644800,
    ('ME', 1, 12): -2970795704403205325536100352,
    ('ME', 2, 2): 223310061161349029033934848,
    ('ME', 2, 3): 368311896793068448134463488,
    ('ME', 2, 4): 423719834689107605701263360,
    ('ME', 2, 5): 420386993860693913589776384,
    ('ME', 2, 6): 390655818888913417951772672,
    ('ME', 2, 7): 343423086688501400346820608,
    ('ME', 2, 8): 284239014097447634207768576,
    ('ME', 2, 9): 218367168867774283160485888,
    ('ME', 2, 10): 148706879659824260250075136,
    ('ME', 2, 11): 77406454648215004174614528,
    ('ME', 2, 12): 8709741060829145649381376,
    ('ME', 3, 7): 113458173051725068369920,
    ('ME', 3, 10): 78088610455943659913216,
    ('ME', 4, 7): 52069967219658539925504,
    ('ME', 4, 8): 11821533459973285085184,
    ('ME', 4, 10): 9006453427934534303744,
    (0, 'pair', 1, 2): 7622248334636955178897977139789824,
    (0, 'pair', 1, 4): -7807201981023416840213968640278528,
    (0, 'pair', 1, 5): -1512851012507785079805951455789056,
    (0, 'pair', 1, 6): 8572656236634517538941342572347392,
    (0, 'pair', 1, 7): -567826281006035492382879944540160,
    (0, 'pair', 1, 8): 3309910972322703179169989912428544,
    (0, 'pair', 1, 10): -6802932346705389123147603682263040,
    (0, 'pair', 1, 11): -13861086196259205327949350100271104,
    (0, 'pair', 1, 12): -23521773528658628859597143955996672,
    (0, 'pair', 2, 1): -61144767084540829036544740361764864,
    (0, 'pair', 2, 2): -58513934896292280400104820119175168,
    (0, 'pair', 2, 3): -57208541282329601848769003007246336,
    (0, 'pair', 2, 4): 17024722987834518008748032261095424,
    (0, 'pair', 2, 5): 10228931575428877544224694940467200,
    (0, 'pair', 2, 6): 8462528969226301423166777760677888,
    (0, 'pair', 2, 7): 4611139250816035948600747247009792,
    (0, 'pair', 2, 8): 1603064226641116959934488556601344,
    (0, 'pair', 2, 9): -359581833928510876119307791630336,
    (0, 'pair', 2, 10): -1269980927534315012493068921208832,
    (0, 'pair', 2, 11): -1162832997975273827410138384826368,
    (0, 'conv', 2, 1): 72742917009814956586435134518984704,
    (0, 'conv', 3, 4): 8254045519032986960304796069789696,
    (0, 'conv', 3, 5): 20750720202728791280015201766735872,
    (0, 'contain', 4): 116666021944254608123081308770402304,
    (0, 'contain', 5): 50725132680294043137280205817643008,
    (0, 'dis', 5): 3856770037633471620440416275398656,
    (0, 'contain', 6): 5933958999898648832748119440490496,
    (0, 'contain', 7): 3797085592613532744776970693246976,
    (0, 'dis', 7): 10725823490059956398237688474370048,
    (0, 'dis', 8): 4497291008700714237504731031273472,
    (0, 'inc', 9): 142560615987420828797946203996160,
    (0, 'inc', 11): 155538612308053646730357022654464,
    (0, 'link', 0): 9112595594986112685372354854912000,
    (0, 'link', 1): 2300536763870592036633248066961408,
    'int': 35893692864151016441196553263120384,
    'no3': 215037932607460382618825972862943232,
    'dc': 36371458504907473681531548832104448,
    (1, 'pair', 1, 5): 6664457083528690381275535373238272,
    (1, 'pair', 1, 6): -9252586984277605047164189571809280,
    (1, 'pair', 1, 7): -20793699281472567276343256797937664,
    (1, 'pair', 1, 8): -36663083484816695611393849839058944,
    (1, 'pair', 1, 9): -56640144403903729450453752388517888,
    (1, 'pair', 1, 10): -78637143073744569439968393261219840,
    (1, 'pair', 1, 11): -97811574058738877989661441209139200,
    (1, 'pair', 1, 12): -120611202662672480162031084102483968,
    (1, 'pair', 2, 4): 103447225265895402990983845121097728,
    (1, 'pair', 2, 5): 102633543423020978406808495073525760,
    (1, 'pair', 2, 6): 95374955783426133990332808227192832,
    (1, 'pair', 2, 7): 83843527023559934232669993538945024,
    (1, 'pair', 2, 8): 69394290551134695792347683686973440,
    (1, 'pair', 2, 9): 53312297086858965799237822443421696,
    (1, 'pair', 2, 10): 36305390541949285002457440457850880,
    (1, 'pair', 2, 11): 18898060216849370018214449644568576,
    (1, 'pair', 2, 12): 2126401626178990750084424167063552,
    (1, 'contain', 6): 5949927326210198877099132398338048,
    (1, 'dis', 6): 4999783731919626429299102754799616,
    (1, 'inc', 7): 1161960830018268714447060133216256,
    (1, 'dis', 7): 5623635693227917353494538576986112,
    (1, 'contain', 9): 1379478768885024082563061486977024,
    (1, 'inc', 11): 352820960605820321087777163706368,
    (1, 'link', 0): 5930982000382100498869041267474432,
    (1, 'link', 1): -72449534044538143555391093490057216,
    ('m', 3): -293298523404985861252305894812680192,
    ('m', 4): -62900426686245481846228128932823040,
    ('m', 5): -91290505137082657470608924418768896,
    ('m', 6): -3877555475246098980013981244063744,
    ('m', 7): -4027184786508306362794170898186240,
    ('m', 8): -444260283967604852903133409443840,
    ('m', 9): -199994691057063441728509128474624,
    ('m', 10): -80734548008200187780043703844864,
    ('m', 11): -25144226508117807097969983356928,
    ('m', 12): -2746597079351619645328928538624,
    ('m', 13): -2944929772534666662264856117248,
    ('m', 14): -654614182008939319576789778432,
    ('m', 15): 61074154969057787855782281216,
    ('m', 16): 55777473728451050662818480128,
    ('m', 17): -986667632750648346229604352,
    ('m', 18): -37704377796108744682362634240,
    ('m', 19): -52853476576481383460041129984,
    ('m', 20): 7829280775225631365457248256,
    ('m', 21): 61569770177083375913141272576,
    ('m', 22): -39191370975710859793419730944,
    ('m', 23): -74364769019224359525995773952,
    'total': -504393477889654200326024069120,
    'markcap': 1264455648741458134553757211888189440,
    (0, 2): 33010349692327903319031808,
    (0, 5): -8275713871278096938696704,
    (0, 7): 3403269095073170092720128,
    (0, 8): 1543096093083224521048064,
    (0, 9): 247147179225259565907968,
    (0, 15): 607628032278156317556736,
    (2, 0): -3056753663802601173040496640,
    (2, 1): -724644780742692404654505984,
    (2, 2): -131610064497929973789622272,
    (2, 3): -15428376278741571520692224,
    (2, 5): 699489103662600966635520,
    (2, 7): 76576266809928780349440,
    (2, 8): 42945262006138489012224,
    (2, 15): 172004308093762325708800,
    (3, 0): -3726069357515709458923126784,
    (3, 1): -821222666332162128315678720,
    (3, 2): -141246484542631588092968960,
    (3, 4): 8684791771023777688715264,
    (3, 5): 2097154919333504154075136,
    (3, 8): 27115143219390739120128,
    (4, 0): -52787911189331183094726656,
    (4, 1): 6760847300721531462615040,
    (4, 7): 647957557000537899008,
    (5, 0): -33117833993060815353151488,
    (5, 6): 9233682710447403302912,
    (5, 7): 10595009693316496228352,
    (6, 5): 1202725115224759468032,
    (7, 5): 24180410303713311195136,
    (7, 6): 10897914003496722497536,
    (8, 6): 10922520298511996551168,
    (8, 7): 1483765290367850905600,
    (9, 6): 4896819950668066324480,
    (9, 7): 3057172402789593120768,
}),
('u', 6, 3, 3, 2): (100000000000000000000000,{
    ('MC', 1): -31979275754454820281309263348891648,
    ('MC', 3): 224223516462635963282452408958976,
    ('MC', 4): 13637666248533147199994377273344,
    ('MC', 5): 3187351024289913109871876636672,
    ('MC', 6): 283519410534713852720614211584,
    ('MC', 7): 169821816727097639722909958144,
    ('MC', 8): 50077976822544849127384023040,
    ('MC', 10): -10636315499986429720481759232,
    ('MC', 11): 6610736856557473016152326144,
    ('ME', 1, 1): -421735496390590543867936768,
    ('ME', 1, 2): 800239766761741514717528064,
    ('ME', 1, 3): 1954759871405059617876606976,
    ('ME', 1, 4): 2275323645237099192511365120,
    ('ME', 1, 5): 2310408159377983877343608832,
    ('ME', 1, 6): 2153289331930364782795816960,
    ('ME', 1, 7): 1890746801681524757155020800,
    ('ME', 1, 8): 1558586894254351931827814400,
    ('ME', 1, 9): 1186116702143401666119991296,
    ('ME', 1, 10): 791465705096823381260500992,
    ('ME', 1, 11): 388648253930311631822127104,
    ('ME', 2, 3): 161987630175629693079781376,
    ('ME', 2, 4): 256368598274676721924964352,
    ('ME', 2, 5): 270942759803596085041037312,
    ('ME', 2, 6): 253839431778130685922902016,
    ('ME', 2, 7): 217735573368464396852920320,
    ('ME', 2, 8): 169082038643072141229031424,
    ('ME', 2, 9): 113949730237959941446959104,
    ('ME', 2, 10): 54968137655336940462931968,
    ('ME', 2, 11): -6362178778740171124768768,
    ('ME', 2, 12): -65368731923887267342450688,
    ('ME', 3, 7): 179657546313234533842944,
    ('ME', 3, 10): 117748526975330245672960,
    ('ME', 4, 7): 54625605297977633538048,
    ('ME', 4, 10): 21850242119085458456576,
    (0, 'pair', 1, 2): 1095954219773629997700026957037568,
    (0, 'pair', 1, 3): -4859484106247615315078006406381568,
    (0, 'pair', 1, 4): -11434498608925912320266425872678912,
    (0, 'pair', 1, 5): -1479719249958993169733962168270848,
    (0, 'pair', 1, 6): 9375534572572265049683000026988544,
    (0, 'pair', 1, 7): 12919207760138452156309910751019008,
    (0, 'pair', 1, 8): 5189859890360624790698615029891072,
    (0, 'pair', 1, 9): 5479060282904675077938924757188608,
    (0, 'pair', 1, 11): -7670968722451940837946501705498624,
    (0, 'pair', 1, 12): -14245983225130222278694608979361792,
    (0, 'pair', 2, 1): -64247970387145567811186143698878464,
    (0, 'pair', 2, 2): -62989810132121343770530198920888320,
    (0, 'pair', 2, 3): -61731649877097128953246290997673984,
    (0, 'pair', 2, 4): 19004539520421848773574788430954496,
    (0, 'pair', 2, 5): 11268767644910944563756154325303296,
    (0, 'pair', 2, 6): 8920290455427693453519012424056832,
    (0, 'pair', 2, 7): 3834665037139081770383708593848320,
    (0, 'pair', 2, 8): 1704635303085814667124831021957120,
    (0, 'pair', 2, 9): -870925506534833620391558731792384,
    (0, 'pair', 2, 10): -1361987142948913973894123328897024,
    (0, 'pair', 2, 11): -1258160255024222023043311716007936,
    (0, 'conv', 2, 1): 78858452965837677205942399500550144,
    (0, 'conv', 3, 4): 3275556656016698004420958003134464,
    (0, 'conv', 3, 5): 28796545087054469280420814586380288,
    (0, 'contain', 4): 126264380365261289547999615215730688,
    (0, 'contain', 5): 53954303150314401497749516500074496,
    (0, 'dis', 5): 4514971925057082883214904102223872,
    (0, 'contain', 6): 7743564527693916883964493951926272,
    (0, 'inc', 7): 701929366848178447972308082491392,
    (0, 'dis', 8): 6864214895222350174732490710712320,
    (0, 'conv', 9, 9): 619576176657061348127987185221632,
    (0, 'contain', 11): 1739458405851377084021946640760832,
    (0, 'link', 0): 7833174757702520469383611940864000,
    (0, 'link', 1): 4167508045541407442529928033075200,
    'int': 39739014571247346867123447547297792,
    'no3': 232724205899361439514803532585762816,
    'dc': 39429226482918857049715273459826688,
    (1, 'pair', 1, 5): 36201370500204171427360205713702912,
    (1, 'pair', 1, 6): 26243123631494852894192027220049920,
    (1, 'pair', 1, 7): 22264170014535750015493529642467328,
    (1, 'pair', 1, 8): 12380039726467939431144583868710912,
    (1, 'pair', 1, 9): -411271020695102961155806123261952,
    (1, 'pair', 1, 10): -14543031766298314142789718002106368,
    (1, 'pair', 1, 11): -33857905619461064587819143590313984,
    (1, 'pair', 1, 12): -46999048546215118204615653217796096,
    (1, 'pair', 2, 4): 62589989813153494052613534502617088,
    (1, 'pair', 2, 5): 66148134717674848278432091274739712,
    (1, 'pair', 2, 6): 61972517523957688544008904781070336,
    (1, 'pair', 2, 7): 53158098966910257442426590163107840,
    (1, 'pair', 2, 8): 41279794590593788896550790813974528,
    (1, 'pair', 2, 9): 27819758358876944736234438156877824,
    (1, 'pair', 2, 10): 13419955482259993212022590099423232,
    (1, 'pair', 2, 11): -1553266303403362288231333790482432,
    (1, 'pair', 2, 12): -15959163067355292632406776168316928,
    (1, 'contain', 6): 7161197198032705340820304594731008,
    (1, 'dis', 6): 5675202503215732370621525116583936,
    (1, 'inc', 7): 1564851666643818139556792795922432,
    (1, 'dis', 7): 5371111754681241016322837069168640,
    (1, 'inc', 9): 43729022448880276157694493065216,
    (1, 'inc', 10): 345809080446910270184355539189760,
    (1, 'contain', 11): 4055241973348672110911512683479040,
    (1, 'link', 0): 2488313526082446480181237525774336,
    (1, 'link', 1): -55246834963159819846319157857484800,
    ('m', 3): -335294538660884489338264556285198336,
    ('m', 4): -77033346661603781245107257045155840,
    ('m', 5): -97995383072955185894814248433876992,
    ('m', 6): -3769982661755012100812063742361600,
    ('m', 7): -4173297076867050414607272566063104,
    ('m', 8): -630785639729080876742888092860416,
    ('m', 9): -286246753905704273721507004284928,
    ('m', 10): -107926463211985293540657935155200,
    ('m', 11): -27978220753886466244183821647872,
    ('m', 12): -353857696405801685087980355584,
    ('m', 13): -2568656898605702884191278989312,
    ('m', 14): -269499964601070689737563439104,
    ('m', 15): 179032395605826816064847085568,
    ('m', 16): -75409151162383537261961543680,
    ('m', 17): -140782234431187376001391788032,
    ('m', 18): -69241613341184458214676103168,
    ('m', 19): -18562997350887352962331443200,
    ('m', 20): 26824154343278709932680019968,
    ('m', 21): 9430694096215746099103662080,
    ('m', 22): -162127627421021320079273361408,
    ('m', 23): -45045564268599220111325265920,
    ('m', 24): 766129531185240393661531815936,
    'total': -2920074628984184507567397928960,
    'markcap': 1360118709539383597307656446918262784,
    (0, 2): -275861117175151286607151104,
    (0, 5): 11205966008471733527379968,
    (0, 7): 1851765814091816940601344,
    (0, 8): 820984136090559212158976,
    (0, 9): 92904165332647355088896,
    (2, 0): -3756405882515424155652849664,
    (2, 1): -774450480318938636559056896,
    (2, 2): -142813835309672011271241728,
    (2, 5): 325225786801255786479616,
    (2, 7): 86967073872211840335872,
    (2, 8): 38255895127989046738944,
    (3, 0): -3660586561950221608752775168,
    (3, 1): -774342115160926856664842240,
    (3, 2): -111449607893802493363093504,
    (3, 4): 7213891332303999184404480,
    (3, 5): 1568111842469550835630080,
    (3, 8): 14859700061765472616448,
    (3, 15): 157582990741290398777344,
    (4, 0): -206049896230711035812642816,
    (4, 1): 8490476398082695018577920,
    (5, 0): -56953536750605744193142784,
    (5, 6): 43537311466582643310592,
    (5, 7): 22952829308635269038080,
    (6, 5): 8629616394298381565952,
    (7, 5): 31275888062070270197760,
    (7, 6): 13863487121500290416640,
    (8, 6): 9093127887366404440064,
    (9, 7): 1392230290879228936192,
}),
('u', 6, 3, 3, 3): (100000000000000000000000,{
    ('MC', 1): -2406249881007306392336804006068224,
    ('MC', 3): 147023157671365038623096785862656,
    ('MC', 4): 15545279969130609161805248856064,
    ('MC', 5): 4466231788161892877104178003968,
    ('MC', 6): 783469289022911124113270505472,
    ('MC', 7): 252375387213048974837614116864,
    ('MC', 8): 28331829413760154512778067968,
    ('MC', 10): 8390223028925518389071314944,
    ('MC', 11): -399725703023986438500777984,
    ('ME', 1, 1): -1126082453315070714867351552,
    ('ME', 1, 2): 574040594286812056935989248,
    ('ME', 1, 3): 2072137866791899131585495040,
    ('ME', 1, 4): 2399555330216481026903900160,
    ('ME', 1, 5): 2353507642492969824316030976,
    ('ME', 1, 6): 2162973876591602222990622720,
    ('ME', 1, 7): 1890927590623872056352047104,
    ('ME', 1, 8): 1564115745697165994574741504,
    ('ME', 1, 9): 1202580808265255588242391040,
    ('ME', 1, 10): 815722489653540244699480064,
    ('ME', 1, 11): 409722934761711587477684224,
    ('ME', 2, 3): 194053021417655299339190272,
    ('ME', 2, 4): 256867336865779380102627328,
    ('ME', 2, 5): 261522023140475799735369728,
    ('ME', 2, 6): 241305239393071781642240000,
    ('ME', 2, 7): 205746399931163793711693824,
    ('ME', 2, 8): 159827604244807895511728128,
    ('ME', 2, 9): 108140115833568790986096640,
    ('ME', 2, 10): 52054322075256424652341248,
    ('ME', 2, 11): -8082216671659377473617920,
    ('ME', 2, 12): -69068182406555554633744384,
    ('ME', 3, 7): 154441153554297001082880,
    ('ME', 3, 10): 106346957369495760404480,
    ('ME', 4, 7): 71121014127714661040128,
    ('ME', 4, 8): 16254809913403260272640,
    ('ME', 4, 10): 12193595737586603655168,
    (0, 'pair', 1, 3): -7391901772259891685422923146854400,
    (0, 'pair', 1, 4): -6799279365385689312241912796676096,
    (0, 'pair', 1, 5): 6204604477952468088849742518288384,
    (0, 'pair', 1, 6): 8900225402564550344203833811402752,
    (0, 'pair', 1, 7): 15461665796448261679633487015968768,
    (0, 'pair', 1, 8): 14597756152119454213366427670282240,
    (0, 'pair', 1, 9): 7391901772259897450030446181089280,
    (0, 'pair', 1, 11): -7391901772259910132166996856406016,
    (0, 'pair', 1, 12): -14783803544519804123432929216954368,
    (0, 'pair', 2, 1): -74320556431998745630961061389664256,
    (0, 'pair', 2, 2): -72940070772551534994627198038573056,
    (0, 'pair', 2, 3): -71559585113104278241433150413602816,
    (0, 'pair', 2, 4): 18459082474353725617690427447574528,
    (0, 'pair', 2, 5): 14092869236417836191008769630535680,
    (0, 'pair', 2, 6): 9956526022553555831411542897721344,
    (0, 'pair', 2, 7): 3489900917082631296840555143626752,
    (0, 'pair', 2, 8): 1880586072954509468597451342479360,
    (0, 'pair', 2, 9): -2038458460603811114055620211245056,
    (0, 'pair', 2, 10): -1509222602282083405278201243500544,
    (0, 'pair', 2, 11): -1380485659447233982994331639742464,
    (0, 'conv', 2, 1): 88638181928010774776045640800534528,
    (0, 'conv', 3, 5): 8239702415391630199045058572845056,
    (0, 'conv', 3, 6): 7180547969152999328591096391401472,
    (0, 'contain', 4): 153871589292342813283714642464473088,
    (0, 'inc', 5): 1610610862363610939954748224176128,
    (0, 'contain', 5): 60953616685349896929068287304663040,
    (0, 'contain', 6): 29876882810269126560367462410354688,
    (0, 'inc', 8): 747328809891128709513731043753984,
    (0, 'dis', 9): 4135647481326752207727644584706048,
    (0, 'conv', 9, 7): 4135647481326757395874415315517440,
    (0, 'link', 0): 8772387431707132297715906275966976,
    (0, 'link', 1): 4294718737058408268290441116385280,
    'int': 44319090964005415058138930964594688,
    'no3': 259749867912502915918922957333725184,
    'dc': 44319090964005368941278746690715648,
    (1, 'pair', 1, 5): 41687450919983369795241478715342848,
    (1, 'pair', 1, 6): 31562528343538876936252781051772928,
    (1, 'pair', 1, 7): 25155410992254603622008397909458944,
    (1, 'pair', 1, 8): 15668830577391073312630365289971712,
    (1, 'pair', 1, 9): -1171390684054664689129987330015232,
    (1, 'pair', 1, 10): -17430149663067456991930136213323776,
    (1, 'pair', 1, 11): -34768299579484891855815825053188096,
    (1, 'pair', 1, 12): -52634324590242807621353492937965568,
    (1, 'pair', 2, 4): 62711752164496933197215789521829888,
    (1, 'pair', 2, 5): 63848150180780231810914918852460544,
    (1, 'pair', 2, 6): 58912411961199172708135935387107328,
    (1, 'pair', 2, 7): 50231054670694295779834637236305920,
    (1, 'pair', 2, 8): 39020411192580060934620910500970496,
    (1, 'pair', 2, 9): 26401395467179884451199845299912704,
    (1, 'pair', 2, 10): 12708574725404399135349746652151808,
    (1, 'pair', 2, 11): -1973197429604340687259740965699584,
    (1, 'pair', 2, 12): -16862349220350477849566352131489792,
    (1, 'contain', 6): 5120153786119743642275988098777088,
    (1, 'dis', 6): 5256575153892319406912118196273152,
    (1, 'inc', 7): 1073982820353024975235685793398784,
    (1, 'dis', 7): 6795345082624412351550894230208512,
    (1, 'conv', 8, 10): 4083615426743511083405935858679808,
    (1, 'inc', 9): 128225468664038793718793131524096,
    (1, 'conv', 10, 10): 2105194686716966457663564139200512,
    (1, 'link', 0): 3105098688675798643961001479766016,
    (1, 'link', 1): -55475802455433599636586459333394432,
    ('m', 3): -420413603186141312707201075836354560,
    ('m', 4): -110974551791570329969052017118674944,
    ('m', 5): -108557717749066127758226660849090560,
    ('m', 6): -6417670368398506888569747125829632,
    ('m', 7): -2838872730876646478971028914569216,
    ('m', 8): -607173290119706368574761558081536,
    ('m', 9): -276479631189094985178602966876160,
    ('m', 10): -114505477147010610047677798285312,
    ('m', 11): -38236724525020606651377360306176,
    ('m', 12): -6706779453720558680584308654080,
    ('m', 13): -5911633671941427910251342987264,
    ('m', 14): -1887225558248097916861938663424,
    ('m', 15): -276592029889636366024368455680,
    ('m', 16): 63946443413511068022661447680,
    ('m', 17): 92931810456490049959742144512,
    ('m', 18): -4853691944006407067935965184,
    ('m', 19): -125203256770042577041366188032,
    ('m', 20): -103689848000381007712311312384,
    ('m', 22): -24459957144449909692066430976,
    ('m', 23): 26084668571396396826849443840,
    'total': -5167520927049544997257225437184,
    'markcap': 1470326393094234620952746128486432768,
    (0, 2): -159493602820514965939552256,
    (0, 4): -66752478453069752014209024,
    (0, 5): -31192344788357845528608768,
    (0, 7): 5704812401552863606603776,
    (0, 8): 2518245082319176400371712,
    (0, 9): 410185088356482356871168,
    (2, 0): -6233019941950718280632107008,
    (2, 1): -1568939389063125715359105024,
    (2, 2): -398594579204014371990667264,
    (2, 3): -68911443540890465970683904,
    (2, 5): 2267806457676304104816640,
    (2, 8): 27259290043703135043584,
    (3, 0): -7201630967747934208122683392,
    (3, 1): -1808596215228302263922458624,
    (3, 2): -326195273920388087794368512,
    (3, 4): 24310741419924754188468224,
    (3, 5): 7736447896619393585512448,
    (3, 6): 834815707308931413966848,
    (4, 0): -127478574465561888349487104,
    (4, 1): -2123379536278327411081216,
    (4, 7): 3340298328979227017216,
    (5, 0): -62945267519144785791156224,
    (5, 5): 88037471943956927348736,
    (5, 6): 72644809404154126532608,
    (5, 7): 32713448920172359319552,
    (6, 5): 38581473902559519309824,
    (6, 6): 25416877985342838276096,
    (7, 5): 29063923273516525289472,
    (7, 6): 15114409011717976621056,
    (7, 7): 52080938428543221760,
    (8, 6): 11502972554602075914240,
    (8, 7): 3124051776687051374592,
    (9, 5): 11790841580058711162880,
    (9, 6): 16930344530867778486272,
    (9, 7): 3841360738176960823296,
}),
('u', 6, 5, 4, 0): (100000000000000000000000,{
    ('MC', 3): 20369198115686959104888445861888,
    ('MC', 4): 96430922152204241660968697856,
    ('MC', 5): -401703687634367343667233947648,
    ('MC', 6): 312562942838036791766483468288,
    ('MC', 7): 900840158698909683360263569408,
    ('MC', 8): 269789312552055075734663725056,
    ('MC', 9): -421807925421528822591061491712,
    ('MC', 10): -557669857639254924693134639104,
    ('MC', 12): 802037586029825893277343154176,
    ('ME', 1, 1): 5454780180431934552771919872,
    ('ME', 1, 2): 11160728957397104651313086464,
    ('ME', 1, 3): 7144087217125023420841459712,
    ('ME', 1, 4): 5192121769777254006723182592,
    ('ME', 1, 5): 4027467866031057127675527168,
    ('ME', 1, 6): 2920883515312100374023766016,
    ('ME', 1, 7): 1952289241290889078889250816,
    ('ME', 1, 8): 1137157766619542570831708160,
    ('ME', 1, 9): 486109297935473166008713216,
    ('ME', 1, 11): -323950164325016386561638400,
    ('ME', 1, 12): -480899483155755719867760640,
    ('ME', 2, 2): 271761007360119427949395968,
    ('ME', 2, 4): 90511698629135638326149120,
    ('ME', 2, 5): 105244159835333445623480320,
    ('ME', 2, 6): 103400671298028453366857728,
    ('ME', 2, 7): 94054409045622377379004416,
    ('ME', 2, 8): 80223290579876149544878080,
    ('ME', 2, 9): 64828204638925916165111808,
    ('ME', 2, 10): 47644790403609324651806720,
    ('ME', 2, 11): 27385327648822813983244288,
    ('ME', 2, 12): 5710964769842706379702272,
    ('ME', 3, 7): 179850585045159039205376,
    ('ME', 3, 10): 136058476849322388357120,
    ('ME', 3, 11): 48929960446133507457024,
    ('ME', 4, 7): 53031260302756475305984,
    ('ME', 4, 10): 21212504120698941210624,
    (0, 'pair', 1, 2): -75496158979481900599743462233866240,
    (0, 'pair', 1, 3): -66525427767923416265237529578438656,
    (0, 'pair', 1, 4): -57672492454536264471771671181656064,
    (0, 'pair', 1, 5): -40736755290593256327972392806645760,
    (0, 'pair', 1, 6): -36809442832458960699718393489522688,
    (0, 'pair', 1, 7): -19113607166325187892053490448465920,
    (0, 'pair', 1, 8): -16080526174583775636511705737986048,
    (0, 'pair', 1, 9): -10721684916473257566044985959120896,
    (0, 'pair', 1, 10): -7147789944315491593279103559532544,
    (0, 'pair', 1, 11): -3573894972157745796639551779766272,
    (0, 'pair', 2, 1): -121117051115204660049012363964186624,
    (0, 'pair', 2, 2): -111842430289000144324116876185567232,
    (0, 'pair', 2, 3): -102567809462795647045965462116499456,
    (0, 'pair', 2, 4): -36792974480397049739026141296984064,
    (0, 'pair', 2, 5): -32045043148230825960357686329475072,
    (0, 'pair', 2, 6): -26279020659434875166871471517597696,
    (0, 'pair', 2, 7): -19699977113343376295714015814877184,
    (0, 'pair', 2, 8): -13690793184923643284898856002650112,
    (0, 'pair', 2, 9): -5329581674103076751462265981501440,
    (0, 'pair', 2, 10): 2746034897591714224383624617132032,
    (0, 'pair', 2, 11): 11386366404744841834962566676217856,
    (0, 'pair', 2, 12): 20660987230949350642329026813755392,
    (0, 'conv', 2, 2): 51103377916793357455696259750821888,
    (0, 'conv', 3, 4): 7135833702533323367184928056803328,
    (0, 'contain', 4): 95188718029224696415131555139158016,
    (0, 'inc', 5): 966701195054228262227525473665024,
    (0, 'contain', 5): 37199446909358104092491897626427392,
    (0, 'contain', 6): 15256401720634273750221861645451264,
    (0, 'inc', 7): 1145547488332812718990124491210752,
    (0, 'conv', 9, 7): 1725546288931472287383191969333248,
    (0, 'dis', 10): 1103186835385311640366074887667712,
    (0, 'conv', 10, 7): 1103186835385317837319162149470208,
    (0, 'link', 0): 5700725854046758975501642233806848,
    (0, 'link', 1): 44904020078024441688131433553461248,
    'int': 28250107078097066155295017871081472,
    'no3': 165269000667533626165740376049057792,
    'dc': 25551688958396669504476093020635136,
    (1, 'pair', 1, 5): 653264105517981323914104419647488,
    (1, 'pair', 1, 6): -4283201447521655541823703407919104,
    (1, 'pair', 1, 7): -7083852471665995440517808983638016,
    (1, 'pair', 1, 8): -11591724832356071590766772379189248,
    (1, 'pair', 1, 9): -19660812189187821518182254366425088,
    (1, 'pair', 1, 10): -26820470786150783980495882051125248,
    (1, 'pair', 1, 11): -35534279151378065042971858485379072,
    (1, 'pair', 1, 12): -44877727886082655922890882097872896,
    (1, 'pair', 2, 4): 22097582673128818110640805164089344,
    (1, 'pair', 2, 5): 25694374959798200835893461656797184,
    (1, 'pair', 2, 6): 25244304516120226167550294248914944,
    (1, 'pair', 2, 7): 22962502208403898458445423847669760,
    (1, 'pair', 2, 8): 19585764301727569854090259260768256,
    (1, 'pair', 2, 9): 15827198398175271318097166944174080,
    (1, 'pair', 2, 10): 11632028907131179302862480369254400,
    (1, 'pair', 2, 11): 6685871008013380211534593670512640,
    (1, 'pair', 2, 12): 1394278508262379317570042578599936,
    (1, 'contain', 6): 2736197159471470923006049316241408,
    (1, 'dis', 6): 2822925728743567686582053753585664,
    (1, 'inc', 7): 618719333184874503352875495718912,
    (1, 'dis', 7): 3510036928591834515010327207215104,
    (1, 'conv', 8, 9): 2102092697447457981752292772151296,
    (1, 'inc', 10): 142127578005705126716200707948544,
    (1, 'conv', 10, 9): 554469898045882497180667664662528,
    (1, 'inc', 11): 159295172234103912098242567864320,
    (1, 'link', 0): 3773629315065347872440220955705344,
    (1, 'link', 1): -18071376209050348795915585347125248,
    ('m', 3): -365834091467679006348046484170080256,
    ('m', 4): -63520589592957624237125593909428224,
    ('m', 5): -62712816246910386786266632090025984,
    ('m', 6): -1076469049582667574987874432450560,
    ('m', 7): -764974205962910468236616415576064,
    ('m', 8): -370196115126344017694724292870144,
    ('m', 9): -108148950804139940143088166502400,
    ('m', 11): 30154774341864941899443456704512,
    ('m', 12): 27313452174762943604202248601600,
    ('m', 13): 8310931326508894013191817789440,
    ('m', 14): 1252824918325105170088202338304,
    ('m', 15): -2142865910720138490987071668224,
    ('m', 16): -2745294566313684552518830391296,
    ('m', 17): -1425010727424164967665943707648,
    ('m', 18): 374356758581237845208971870208,
    ('m', 19): 1523733268575758303035144536064,
    ('m', 20): 1536476113810450852482692153344,
    ('m', 21): 376529001242303091269882085376,
    ('m', 22): -1459076087833500112329828728832,
    ('m', 23): -2340326874806832705790931894272,
    'total': 183672258959427206057592174411776,
    'markcap': 987875206203085716694519906262056960,
    (0, 2): 3968313598744298085391794176,
    (0, 3): -4316021059070156636359229440,
    (0, 4): -819019393674723601527341056,
    (0, 5): 11592575836085895875788800,
    (0, 7): 2201235868034849239465984,
    (0, 12): 4840899340612811624546304,
    (2, 1): -5267002666557032430521286656,
    (2, 2): -992777237236578676207779840,
    (2, 12): 825659412725928669741056,
    (3, 0): -9475396151059264664605032448,
    (3, 1): -1864022689946806217649160192,
    (3, 2): -157872425158494313598943232,
    (3, 4): 9015131259647223362748416,
    (3, 5): 1297536218743169146159104,
    (4, 0): -1166954541317211871971901440,
    (4, 1): -20457034651524826755235840,
    (4, 3): 192611417374131799195648,
    (4, 5): 2148627338586728693760,
    (4, 6): 112591102324213341487104,
    (5, 0): -39925920850481733840142336,
    (5, 12): 17580734468636389933056,
    (6, 4): 5879776864815328264192,
    (6, 5): 38925736500944621797376,
    (7, 4): 72067207028715158503424,
    (7, 5): 48295937939851104485376,
    (10, 4): 1481709405432818696192,
    (11, 4): 2835466777860469424128,
}),
('u', 6, 6, 4, 1): (100000000000000000000000,{
    ('MC', 3): -8602962518542816415698472927232,
    ('MC', 4): -3406885960076889321095982743552,
    ('MC', 7): -465969864852020292791589404672,
    ('MC', 8): -767786531707645866704516415488,
    ('MC', 10): 917480567378396107593073295360,
    ('MC', 11): 877047212349240965605806309376,
    ('ME', 1, 1): 5356050249379660232415772672,
    ('ME', 1, 2): 291086999045627529167634432,
    ('ME', 1, 3): 4242359154111830624519061504,
    ('ME', 1, 4): 3871613831791113803428528128,
    ('ME', 1, 5): 4090837685698937388307316736,
    ('ME', 1, 6): 4654753858483535905982251008,
    ('ME', 1, 7): 5170557030330024391761461248,
    ('ME', 1, 8): 5660026164904197665916452864,
    ('ME', 1, 9): 6137108823349027177318318080,
    ('ME', 1, 10): 6602283841661870643542491136,
    ('ME', 1, 11): 7051071435266191595025727488,
    ('ME', 1, 12): 7489018764727950759623131136,
    ('ME', 2, 2): 222944667759703111009042432,
    ('ME', 2, 4): -349955490864732873905143808,
    ('ME', 2, 5): -299327695189902160021159936,
    ('ME', 2, 6): -269688953174159710016765952,
    ('ME', 2, 7): -249324984468754986552000512,
    ('ME', 2, 8): -234023799262675751923613696,
    ('ME', 2, 9): -220031239083998369374273536,
    ('ME', 2, 10): -207739956471605705924673536,
    ('ME', 2, 11): -198902933502322633204563968,
    ('ME', 2, 12): -191451065067319215068807168,
    ('ME', 3, 7): 216482550123668051066880,
    ('ME', 3, 10): 141883833527812726194176,
    ('ME', 4, 7): 65822396997370153795584,
    ('ME', 4, 10): 26328958799002388660224,
    (0, 'pair', 1, 3): 1841136038298738221670936807997440,
    (0, 'pair', 1, 4): 1285176552795971228588483870195712,
    (0, 'pair', 1, 5): 9095945769218002680364791515578368,
    (0, 'pair', 1, 6): 11686885731554472164986467135782912,
    (0, 'pair', 1, 7): 12451369258269510749187157862121472,
    (0, 'pair', 1, 8): 7802800343463198518268363592957952,
    (0, 'pair', 1, 9): 5736870288561907195273151344803840,
    (0, 'pair', 1, 10): 1178495246217446981147280594173952,
    (0, 'pair', 1, 11): -5736870288561902583587132917415936,
    (0, 'pair', 1, 12): -11473740577123805167174265834831872,
    (0, 'pair', 2, 1): -53178838833757518012833315766140928,
    (0, 'pair', 2, 2): -52516668240551859648842040193581056,
    (0, 'pair', 2, 3): -51854497647346182838106690911469568,
    (0, 'pair', 2, 4): 12194015385189759573858586797801472,
    (0, 'pair', 2, 5): 8149355132173710909175592183136256,
    (0, 'pair', 2, 6): 5116344197782088981157742727135232,
    (0, 'pair', 2, 7): 2997168900231211867991448471207936,
    (0, 'pair', 2, 8): -1938463126667820625195005108027392,
    (0, 'pair', 2, 9): -53808999702755013214506575724544,
    (0, 'pair', 2, 10): -650443042376534318644488998748160,
    (0, 'pair', 2, 11): -662170593205661390410225165533184,
    (0, 'conv', 2, 3): 55808336112469635748726152466792448,
    (0, 'conv', 3, 5): 6549276156189899135002394159480832,
    (0, 'contain', 4): 107464491592550888962303158512517120,
    (0, 'contain', 5): 39950961285065499899441831462567936,
    (0, 'contain', 6): 11162882540462020980254326279634944,
    (0, 'contain', 8): 3592437104751276828054868455325696,
    (0, 'dis', 10): 2036056679524361881835845437095936,
    (0, 'conv', 10, 7): 3214551925741809007098314107125760,
    (0, 'link', 0): 6399040881767566712185931524210688,
    (0, 'link', 1): 2099512831705287478848123813494784,
    'int': 31693171219665117812635404324569088,
    'no3': 184971326570546328683945109416312832,
    'dc': 27904168056234822486049094660784128,
    (1, 'pair', 1, 5): 83679131591703406565703573036859392,
    (1, 'pair', 1, 6): 91723037824730606087975981616726016,
    (1, 'pair', 1, 7): 101673630779374496064906474924539904,
    (1, 'pair', 1, 8): 110898460015315691452023783393591296,
    (1, 'pair', 1, 9): 115401544353556246634267685142134784,
    (1, 'pair', 1, 10): 120269676539124161396360953993363456,
    (1, 'pair', 1, 11): 124669387182940858135165503153373184,
    (1, 'pair', 1, 12): 127821547605522719683155189404008448,
    (1, 'pair', 2, 4): -85438352261897664914987828859895808,
    (1, 'pair', 2, 5): -73078050583472214638861022792777728,
    (1, 'pair', 2, 6): -65842029583535092469030611457146880,
    (1, 'pair', 2, 7): -60870357536317157937310467901882368,
    (1, 'pair', 2, 8): -57134716616864203945491760316153856,
    (1, 'pair', 2, 9): -53718564229491802639616536840503296,
    (1, 'pair', 2, 10): -50717762810450605952658006559686656,
    (1, 'pair', 2, 11): -48560286499590507726612965288312832,
    (1, 'pair', 2, 12): -46740982682450977102271000977866752,
    (1, 'contain', 6): 3386593520111197217565716120600576,
    (1, 'dis', 6): 3249475361777942973590387596197888,
    (1, 'dis', 7): 4592264001939178775160873665167360,
    (1, 'conv', 8, 10): 2204754212971119759208441660309504,
    (1, 'conv', 9, 10): 776341430242052805132911827222528,
    (1, 'inc', 10): 113709091088118307660530332991488,
    (1, 'inc', 11): 168865489457336920454559051022336,
    (1, 'link', 0): -1632338413948474558329258411819008,
    (1, 'link', 1): 24118824967745825116378518121349120,
    ('m', 3): -458042154849922162725601409763377152,
    ('m', 4): -60019259160411148440106573206913024,
    ('m', 5): -66277992287240115275689713092001792,
    ('m', 6): 1217032456668940888227851685330944,
    ('m', 7): 655447965038318587193103707275264,
    ('m', 8): 455258214886196946121256828141568,
    ('m', 9): 331398109979084476329996685672448,
    ('m', 10): 210122813356141017066670395490304,
    ('m', 11): 112284727047743362685316620091392,
    ('m', 12): 45472634769342862199235268313088,
    ('m', 13): 397317265058991663575103176704,
    ('m', 14): -7901528214717903118560474955776,
    ('m', 15): -4907653891699678506638911733760,
    ('m', 17): 2699747631711901077041701715968,
    ('m', 18): 2009908388941769223748982931456,
    ('m', 19): -788249223844335863124616806400,
    ('m', 20): -3101877567673767974366380818432,
    ('m', 21): -2810980469645650268371600539648,
    ('m', 22): 291261040796943133551603220480,
    ('m', 23): 3695497496524129637333825748992,
    'total': -345239193742156098558364779282432,
    'markcap': 939759077059104582931100425475063808,
    (0, 1): -84292538451085529508342661120,
    (0, 2): -13328599804145599787839782912,
    (0, 3): -295087528187646449308139520,
    (0, 4): -1805648300595550353543397376,
    (0, 5): -476179809896848691046645760,
    (0, 7): 3372954244336656794517504,
    (0, 8): 976443665774592055574528,
    (2, 0): -16910719528677690836621721600,
    (2, 1): -1168124172099517781569961984,
    (2, 2): -1958934947936004096082837504,
    (2, 3): -481527219145332068293017600,
    (2, 5): 161250831252517424201728,
    (2, 7): 27521225897846612426752,
    (2, 12): 1202086348822995380731904,
    (3, 0): -4979438302226286997634285568,
    (3, 1): -2837031062826667397701697536,
    (3, 2): -629974850037428666920599552,
    (3, 4): 9186323411977586513805312,
    (3, 5): 1440246918428863257116672,
    (4, 0): -2081243908598193760180895744,
    (4, 1): -489391160152301429332115456,
    (4, 3): 1158352730450653616275456,
    (4, 6): 98047027103453891526656,
    (5, 0): -510436949523832897007517696,
    (5, 12): 9010874505038034632704,
    (7, 5): 7926079748953659670528,
    (10, 4): 246568453748072644608,
    (11, 4): 5607062850141238067200,
}),
('u', 6, 7, 4, 2): (100000000000000000000000,{
    ('MC', 3): -2798172602311031559395083288576,
    ('MC', 4): -1399967937734075502601141485568,
    ('MC', 7): -183125922557234051835637006336,
    ('MC', 8): -341137520082428902151439777792,
    ('MC', 10): 424957559708890035837089087488,
    ('MC', 11): 411774375925259119456403062784,
    ('ME', 1, 1): -2863739365562686195713966080,
    ('ME', 1, 2): -4804591657169544560680894464,
    ('ME', 1, 3): -2501072902051118304339165184,
    ('ME', 1, 4): -2264971633731661748529790976,
    ('ME', 1, 5): -1739342694978448440283889664,
    ('ME', 1, 6): -1066264452742461712693723136,
    ('ME', 1, 7): -428175669957892636915269632,
    ('ME', 1, 8): 186213470650302344646885376,
    ('ME', 1, 9): 784133130220780265291120640,
    ('ME', 1, 10): 1365831528595314205479927808,
    ('ME', 1, 11): 1928986427210322108137603072,
    ('ME', 1, 12): 2476473372861710933344387072,
    ('ME', 2, 2): 87082704260527049616130048,
    ('ME', 2, 4): -136699376258415047087226880,
    ('ME', 2, 5): -88762446174658978453127168,
    ('ME', 2, 6): -53540271021074837026111488,
    ('ME', 2, 7): -24960381662921656341889024,
    ('ME', 2, 8): -839359455447471831908352,
    ('ME', 2, 9): 20768882835811488470401024,
    ('ME', 2, 10): 39660801301020143517696000,
    ('ME', 2, 11): 54927682025338575976923136,
    ('ME', 2, 12): 67642111333800120818860032,
    ('ME', 3, 7): 112220602947486718361600,
    ('ME', 3, 10): 73549989769438635753472,
    ('ME', 4, 7): 34121129274522162167808,
    ('ME', 4, 10): 13648451709812011433984,
    (0, 'pair', 1, 2): 110706705824832348193898649201147904,
    (0, 'pair', 1, 3): 84814772299454674011926137680166912,
    (0, 'pair', 1, 4): 58489484117493463311516439314169856,
    (0, 'pair', 1, 5): 35244881614585096680705767306690560,
    (0, 'pair', 1, 6): 7842393768869699609844852692353024,
    (0, 'pair', 1, 7): -13833719652563562905188821909897216,
    (0, 'pair', 1, 8): -45104819550169421827432663557865472,
    (0, 'pair', 1, 9): -76989061969159963132686181794316288,
    (0, 'pair', 1, 10): -109648134560825086126163554922921984,
    (0, 'pair', 1, 11): -144424349680507795414627352393547776,
    (0, 'pair', 1, 12): -178141993536183242635356055585947648,
    (0, 'pair', 2, 1): -57544475378178205726064332918226944,
    (0, 'pair', 2, 2): -56706590270683666354192838536724480,
    (0, 'pair', 2, 3): -55868705163189191545925602138652672,
    (0, 'pair', 2, 4): 14904061149417193039196142897725440,
    (0, 'pair', 2, 5): 10167028604436694055862286285799424,
    (0, 'pair', 2, 6): 6402271237773161532038276471324672,
    (0, 'pair', 2, 7): 3559084221976422658581873242931200,
    (0, 'pair', 2, 8): 1313722609735911330029481408593920,
    (0, 'pair', 2, 9): -168213569630780298749516579864576,
    (0, 'pair', 2, 10): -878579081270340202442479154233344,
    (0, 'pair', 2, 11): -837885107494495416739131245461504,
    (0, 'conv', 2, 3): 62109170874814104456296187975172096,
    (0, 'conv', 3, 5): 5564156557420195400476333837385728,
    (0, 'contain', 4): 119087539848791588076962880983924736,
    (0, 'contain', 5): 46494566526155605039958324334821376,
    (0, 'contain', 6): 18326983852895832953040866994290688,
    (0, 'dis', 10): 1828686977569632293614567798341632,
    (0, 'conv', 10, 7): 2887258241576887443820634435485696,
    (0, 'link', 0): 34555528963169931252367976445247488,
    (0, 'link', 1): -26308633821690288614263103038685184,
    'int': 34967440602555924912468134541131776,
    'no3': 205747174011328465345480852926103552,
    'dc': 31054585437407089121636241406689280,
    (1, 'pair', 1, 5): -17641379543565058002476304284254208,
    (1, 'pair', 1, 6): -34704790165092526206034328638455808,
    (1, 'pair', 1, 7): -51322222319522353346434393958252544,
    (1, 'pair', 1, 8): -67325247081129269331019584373784576,
    (1, 'pair', 1, 9): -88245935064386319310109892589649920,
    (1, 'pair', 1, 10): -108505272504198847044944407243522048,
    (1, 'pair', 1, 11): -129752617421331626808317101010321408,
    (1, 'pair', 1, 12): -152368832229354504879289900885606400,
    (1, 'pair', 2, 4): -33373871156839609774698856821293056,
    (1, 'pair', 2, 5): -21670519085610102334948249538920448,
    (1, 'pair', 2, 6): -13071355229754602518419999566069760,
    (1, 'pair', 2, 7): -6093843179424233450293679076933632,
    (1, 'pair', 2, 8): -204921742052605416585928558772224,
    (1, 'pair', 2, 9): 5070528036086790283353870345175040,
    (1, 'pair', 2, 10): 9682812817631870546903432502968320,
    (1, 'pair', 2, 11): 13410078619467428414135313262182400,
    (1, 'pair', 2, 12): 16514187337353548322982995752386560,
    (1, 'contain', 6): 1773995028181538888220089897713664,
    (1, 'dis', 6): 2859566342295945646267202709487616,
    (1, 'dis', 7): 5273154217494245617690427957182464,
    (1, 'conv', 8, 10): 2073391403272099069156320801193984,
    (1, 'conv', 9, 10): 292910300548933355442989483163648,
    (1, 'inc', 10): 167720893880378818575990297460736,
    (1, 'inc', 11): 211940853095725160807188693778432,
    (1, 'link', 0): 25440673556907844106389676263211008,
    (1, 'link', 1): 4796136556084698044596469199011840,
    ('m', 3): -547650154265519753837224943920611328,
    ('m', 4): -92312746758681435415214282187472896,
    ('m', 5): -75204667994277021454555925796880384,
    ('m', 6): 509287622606409711577734995509248,
    ('m', 7): 264868868141877676215892170506240,
    ('m', 8): 192720171844945168511985654956032,
    ('m', 9): 148915024925256151236715827167232,
    ('m', 10): 98379084791380323330222666547200,
    ('m', 11): 54449292749747197204635265794048,
    ('m', 12): 23026975231515583149935704408064,
    ('m', 13): 770413831991679012952598380544,
    ('m', 14): -3478038620164770523402521804800,
    ('m', 15): -2244039881793918375291286192128,
    ('m', 17): 1277943897228380790050353315840,
    ('m', 18): 974908992963121906019207217152,
    ('m', 19): -343829311196894197576026292224,
    ('m', 20): -1463485500894215178698029531136,
    ('m', 21): -1378579124144624392647712178176,
    ('m', 22): 26627714898566885925976014848,
    ('m', 23): 1628075435432328723923516522496,
    'total': -129200956399800475654408930066432,
    'markcap': 967006141753559658489788882571231232,
    (0, 1): -64491677153583866364379004928,
    (0, 2): -13263317232017000594870894592,
    (0, 3): -2352165659641421309841244160,
    (0, 4): -1436321990321273378086846464,
    (0, 5): -338846210822595554456895488,
    (0, 7): 8532072623894414059634688,
    (0, 8): 333714928989526598615040,
    (2, 0): -16169075414994217795638525952,
    (2, 1): -2778308453499434894071169024,
    (2, 2): -1480086686464384860082405376,
    (2, 3): -306159677111824552839610368,
    (3, 0): -9015846066011351051164188672,
    (3, 1): -2790421835802445942358016000,
    (3, 2): -558163214560368782842265600,
    (3, 4): 19122456136010156543574016,
    (3, 5): 1168226559730551023992832,
    (3, 7): 251817911215523985620992,
    (4, 0): -1101041423045094512336568320,
    (4, 1): -247365445452533152939507712,
    (4, 3): 2181060162837233105108992,
    (4, 4): 583832105996908134137856,
    (4, 6): 3858821623942522863616,
    (5, 0): -246929894183280684941967360,
    (5, 12): 72187655063789820182528,
    (7, 5): 5108951725978688684032,
}),
('u', 6, 8, 4, 3): (100000000000000000000000,{
    ('MC', 3): 15132267120138761181382039306240,
    ('MC', 4): 1842522199915095512689835769856,
    ('MC', 7): -42989772266911623351357145088,
    ('MC', 8): -98425447462945454067539771392,
    ('MC', 10): 130336832904478080524533891072,
    ('MC', 11): 128292427587874150799105851392,
    ('ME', 1, 1): -2343455444431213747888979968,
    ('ME', 1, 2): -2620263093720621538944745472,
    ('ME', 1, 3): -1524689798575411601678008320,
    ('ME', 1, 4): -1159632658169059440064462848,
    ('ME', 1, 5): -729283104950461932102483968,
    ('ME', 1, 6): -282429613855652690853363712,
    ('ME', 1, 7): 128587890973881197618266112,
    ('ME', 1, 8): 512080250485344940807159808,
    ('ME', 1, 9): 873251366284904402318786560,
    ('ME', 1, 10): 1213898220287526488386830336,
    ('ME', 1, 11): 1534232183985851635521814528,
    ('ME', 1, 12): 1835621695937473259759468544,
    ('ME', 2, 2): 7621710775676632278499328,
    ('ME', 2, 4): -25061086275334307336683520,
    ('ME', 2, 5): 2750013172108427251417088,
    ('ME', 2, 6): 21471064335210473695739904,
    ('ME', 2, 7): 33793193253495130655031296,
    ('ME', 2, 8): 41160464796493914067435520,
    ('ME', 2, 9): 44566973308486742878191616,
    ('ME', 2, 10): 44235435090461337912868864,
    ('ME', 2, 11): 40217149100451849209643008,
    ('ME', 2, 12): 33313365171921692787736576,
    ('ME', 3, 7): 21427167869228422266880,
    ('ME', 3, 12): 224985262628832387530752,
    ('ME', 4, 7): 6428150360697419595776,
    ('ME', 4, 12): 38568902164858519158784,
    (0, 'pair', 1, 2): 62083616623006210736784690231902208,
    (0, 'pair', 1, 3): 47830419500381584968940834416230400,
    (0, 'pair', 1, 4): 34036019334911950072109663294324736,
    (0, 'pair', 1, 5): 31155575955350045848848908609912832,
    (0, 'pair', 1, 6): 14621173970510804055945619972292608,
    (0, 'pair', 1, 7): -4529440624459985049957261461422080,
    (0, 'pair', 1, 8): -21716198084433149005187155520126976,
    (0, 'pair', 1, 9): -39995648354617108609546771683606528,
    (0, 'pair', 1, 10): -60968668417019700591419574238314496,
    (0, 'pair', 1, 11): -84060344336594586807736126391975936,
    (0, 'pair', 1, 12): -106259553159784405767888490473717760,
    (0, 'pair', 2, 1): -64144543651960807582285878886662144,
    (0, 'pair', 2, 2): -63089268129155316417324072149450752,
    (0, 'pair', 2, 3): -62033992606349788358874117993136128,
    (0, 'pair', 2, 4): 15415016880296801281741179439808512,
    (0, 'pair', 2, 5): 11923001187090925747556270561296384,
    (0, 'pair', 2, 6): 8008249361508850976873066098851840,
    (0, 'pair', 2, 7): 4351389158151085837914822538166272,
    (0, 'pair', 2, 8): 1579935560530748703772446570840064,
    (0, 'pair', 2, 9): -261122748815444351408648002469888,
    (0, 'pair', 2, 10): -1143537062246864812199703448911872,
    (0, 'pair', 2, 11): -1055275522805494191380756330184704,
    (0, 'conv', 2, 4): 68558962818076626727945446390497280,
    (0, 'conv', 3, 6): 1210811842754557121560468340604928,
    (0, 'contain', 4): 135448316836243694222333069829865472,
    (0, 'inc', 5): 2517594356715570169769453179371520,
    (0, 'contain', 5): 54415727182945362309180236396232704,
    (0, 'contain', 6): 13834012220167848203679141250203648,
    (0, 'contain', 7): 11435800749556680033716515708600320,
    (0, 'contain', 8): 4105732052763096898257270140305408,
    (0, 'dis', 10): 1585868030280094847521065961259008,
    (0, 'conv', 10, 7): 2700816236266599516509035072323584,
    (0, 'link', 0): 23143243791194593292199725285507072,
    (0, 'link', 1): -14169588733762734835856926885019648,
    'int': 38196866981920523873553643997233152,
    'no3': 225483924448118957359030965356199936,
    'dc': 34279481409038308752286704767860736,
    (1, 'pair', 1, 5): -7881298855441664767247126466920448,
    (1, 'pair', 1, 6): -17911532480044535052886677513043968,
    (1, 'pair', 1, 7): -28256076933632530447527729013194752,
    (1, 'pair', 1, 8): -37522661928146092349022183878557696,
    (1, 'pair', 1, 9): -52495625084983330263285736067301376,
    (1, 'pair', 1, 10): -67820615605393963743568466806833152,
    (1, 'pair', 1, 11): -81452965797329922654258365068214272,
    (1, 'pair', 1, 12): -98118569282646243909948366317944832,
    (1, 'pair', 2, 4): -6118429266439040312107840992968704,
    (1, 'pair', 2, 5): 671389934596784106336661700345856,
    (1, 'pair', 2, 6): 5241959066213495032979680558841856,
    (1, 'pair', 2, 7): 8250291321654083747291860570210304,
    (1, 'pair', 2, 8): 10048941600706523299397183503073280,
    (1, 'pair', 2, 9): 10880608717892271684881992611004416,
    (1, 'pair', 2, 10): 10799666770132165809106944832569344,
    (1, 'pair', 2, 11): 9818639917102504692569611612192768,
    (1, 'pair', 2, 12): 8133145793926197654416584265957376,
    (1, 'contain', 6): 1040399904008993994122624896073728,
    (1, 'dis', 6): 2906461899072972075475929120374784,
    (1, 'inc', 7): 198053758373415896297767146881024,
    (1, 'dis', 7): 6127234627131069259953358694776832,
    (1, 'conv', 8, 10): 2522442013761653710090546513444864,
    (1, 'inc', 11): 211580041059332051384891865038848,
    (1, 'link', 0): 14670027886931046854499377726095360,
    (1, 'link', 1): -6440355237104685698602857148710912,
    ('m', 3): -663620362614200418197623787074093056,
    ('m', 4): -95870771838307712946349611755241472,
    ('m', 5): -86278706949419711377987442711724032,
    ('m', 6): -1708807108190016333144086301114368,
    ('m', 7): -385064513413675990342636964675584,
    ('m', 8): 124413235671597143894787725721600,
    ('m', 9): 38389029968091921713675913658368,
    ('m', 10): 22857275587821014843237733498880,
    ('m', 11): 17077480397405995820534596632576,
    ('m', 12): 8165749400923596189581690535936,
    ('m', 13): 597158264561274688302171029504,
    ('m', 14): -1031134640861109174275514826752,
    ('m', 15): -705917590030449201071853142016,
    ('m', 17): 404379249082689104702227873792,
    ('m', 18): 313052212430635864771887366144,
    ('m', 19): -99504745414539456962218688512,
    ('m', 20): -462161097791093611936778027008,
    ('m', 21): -453447791673511726590396989440,
    ('m', 22): -18410527606339821146627637248,
    ('m', 23): 485012254678703801072491692032,
    'total': -4001446200144437476398811054080,
    'markcap': 991633676701816174788252778891313152,
    (0, 1): -41076741805441501233143611392,
    (0, 2): -10350263688391247620227465216,
    (0, 3): -2475646585508689343053561856,
    (0, 4): -869325900637392870798524416,
    (0, 5): -185765941063033893926469632,
    (0, 7): 6620864349799635843284992,
    (0, 10): 294816175105906306973696,
    (2, 0): -15774958624937425585775312896,
    (2, 1): -3731773539203666953575071744,
    (2, 2): -1134835895703421520881647616,
    (2, 3): -188908518659369767779958784,
    (2, 9): 116269419990128651141120,
    (3, 0): -11800375231804037487564685312,
    (3, 1): -2984425197176932745160425472,
    (3, 2): -556170963241153900249612288,
    (3, 4): 30120673285029855527698432,
    (3, 5): 4328558924790245638537216,
    (4, 0): -583047627571948560588996608,
    (4, 1): -111522079020866542793392128,
    (4, 3): 1492540261332698873724928,
    (4, 4): 88609102539901749952512,
    (4, 6): 55518903888076949422080,
    (5, 0): -74727117542555665163091968,
    (6, 5): 3458779198490022510592,
    (7, 5): 2109322126180413865984,
}),
('u', 6, 8, 4, 4): (100000000000000000000000,{
    ('MC', 1): 249017315098206969258118673564958720,
    ('MC', 3): 90909567947819011907002564608,
    ('MC', 4): -960908576489116185820217212928,
    ('MC', 7): -94227867743582259994345603072,
    ('MC', 8): -158126430875562091279911223296,
    ('MC', 10): 189038756770853910485240119296,
    ('MC', 11): 179377140402172153993352970240,
    ('ME', 1, 1): 1111046958640369590253649920,
    ('ME', 1, 2): 56022197702754995087081472,
    ('ME', 1, 3): 983008540664582102725951488,
    ('ME', 1, 4): 956566413200399787481890816,
    ('ME', 1, 5): 1035476273562460699232305152,
    ('ME', 1, 6): 1165435609562598933599879168,
    ('ME', 1, 7): 1264717723409980822510370816,
    ('ME', 1, 8): 1337808515440055347274842112,
    ('ME', 1, 9): 1387953515169275609899597824,
    ('ME', 1, 10): 1415464779993313343965233152,
    ('ME', 1, 11): 1419049281726669443410427904,
    ('ME', 1, 12): 1398619904878613395471859712,
    ('ME', 2, 2): 25094097937928159626264576,
    ('ME', 2, 4): -56326190742128777962192896,
    ('ME', 2, 5): -33334074843276534920249344,
    ('ME', 2, 6): -18914336748378741750628352,
    ('ME', 2, 7): -10192265626847266220277760,
    ('ME', 2, 8): -6367779113731433898704896,
    ('ME', 2, 9): -6646025909721361310285824,
    ('ME', 2, 10): -11096922856611952361209856,
    ('ME', 2, 11): -20032080276445901940064256,
    ('ME', 2, 12): -32795422175104199976550400,
    ('ME', 3, 7): 52310656351572244561920,
    ('ME', 3, 10): 33059118287287683645440,
    ('ME', 4, 7): 12718788654741548171264,
    ('ME', 4, 10): 1459832270274711257088,
    ('ME', 4, 12): 54415247874530035630080,
    (0, 'pair', 1, 3): 1809311029336962278985654253649920,
    (0, 'pair', 1, 4): 4832710099231110877677432334188544,
    (0, 'pair', 1, 5): 9203531018906349674602789227986944,
    (0, 'pair', 1, 6): 16506870194553939547871148593119232,
    (0, 'pair', 1, 7): 17009766800397237441592561074438144,
    (0, 'pair', 1, 8): 10758735262184907637223302023348224,
    (0, 'pair', 1, 9): 7146087439404231900362103985274880,
    (0, 'pair', 1, 11): -7016956946495242807203270271959040,
    (0, 'pair', 1, 12): -14292174878809898035075938888187904,
    (0, 'pair', 2, 1): -69432943809583917633266543935619072,
    (0, 'pair', 2, 2): -68318012510098063153272081824612352,
    (0, 'pair', 2, 3): -67203081210612227120021693423157248,
    (0, 'pair', 2, 4): 19023764335750086067417035363581952,
    (0, 'pair', 2, 5): 13835508030949874359989857574453248,
    (0, 'pair', 2, 6): 8856410748881054457089745118822400,
    (0, 'pair', 2, 7): 3739974869505067379424918836871168,
    (0, 'pair', 2, 8): 636817184351837016260876519342080,
    (0, 'pair', 2, 9): -1892233279696247327321354334633984,
    (0, 'pair', 2, 10): -1235684653571412708262049010941952,
    (0, 'pair', 2, 11): -1114931299485850877114760214609920,
    (0, 'conv', 2, 4): 76156515778134535881705596909518848,
    (0, 'conv', 3, 6): 3188986958532473260568733867311104,
    (0, 'contain', 4): 147909956557179411606675583821414400,
    (0, 'contain', 5): 57122331774211115159780085161000960,
    (0, 'contain', 6): 16149468235925221947070391850631168,
    (0, 'contain', 8): 3646611817359730320267127526785024,
    (0, 'conv', 9, 7): 1774421116470194112613589121499136,
    (0, 'dis', 10): 718708547892995390290449435459584,
    (0, 'conv', 10, 7): 718708547892995390290449435459584,
    (0, 'link', 0): 8261018738890797732924908520865792,
    (0, 'link', 1): 717946882253732481485921845248000,
    'int': 42555957123438232812486647158407168,
    'no3': 251931433616914108075715926830350336,
    'dc': 38078257889067263329166780027371520,
    (1, 'pair', 1, 5): 16546007887568947616407273116532736,
    (1, 'pair', 1, 6): 14142542743651926376898148140318720,
    (1, 'pair', 1, 7): 11919775444447867855172866930638848,
    (1, 'pair', 1, 8): 10717139562425192893420874229612544,
    (1, 'pair', 1, 9): 6429291274812780561883034384596992,
    (1, 'pair', 1, 11): -9809859281131247652602577336401920,
    (1, 'pair', 1, 12): -18524299913844315979607453403709440,
    (1, 'pair', 2, 4): -13751511411652535626297018163396608,
    (1, 'pair', 2, 5): -8138201866034312288015426508554240,
    (1, 'pair', 2, 6): -4617757995209654512804597797486592,
    (1, 'pair', 2, 7): -2488346100304508691721203388252160,
    (1, 'pair', 2, 8): -1554633572688338351440753298767872,
    (1, 'pair', 2, 9): -1622564919365567227145411023077376,
    (1, 'pair', 2, 10): -2709209681790026945117595338014720,
    (1, 'pair', 2, 11): -4890644598741675332261109697609728,
    (1, 'pair', 2, 12): -8006694866968800114469734803570688,
    (1, 'contain', 6): 1272997306641193893860005403164672,
    (1, 'dis', 6): 3215413694249900602738682869317632,
    (1, 'inc', 7): 159800126020522004647014148603904,
    (1, 'dis', 7): 6250129543786847711065558826876928,
    (1, 'inc', 9): 502838502901331310468666197278720,
    (1, 'conv', 10, 10): 2689133407928458113080741232377856,
    (1, 'link', 0): 5697344545497258246677728673660928,
    (1, 'link', 1): -2742286955912345422403153111810048,
    ('m', 3): -768751487798322750476917560651546624,
    ('m', 4): -127894710567707468984187012662689792,
    ('m', 5): -93782036504533165099396561991892992,
    ('m', 6): -384770458095308381534628551327744,
    ('m', 7): 81074261834359341258114852716544,
    ('m', 8): 141884866552894175690707011895296,
    ('m', 9): 67109137419541043331835673706496,
    ('m', 10): 41968426572341309719597287473152,
    ('m', 11): 24273388934966729846037617311744,
    ('m', 12): 9514000476805469651592732999680,
    ('m', 13): 60393675037991689378376712192,
    ('m', 14): -1606428104026523189405127016448,
    ('m', 15): -991873094519667246326899277824,
    ('m', 17): 552519067390960241369283559424,
    ('m', 18): 415443142432840777997559529472,
    ('m', 19): -162215201233545995500551929856,
    ('m', 20): -644767133449615499933800988672,
    ('m', 21): -582463239364209083773360275456,
    ('m', 22): 70239147637133234253089210368,
    ('m', 23): 778655771895259478028143558656,
    'total': -20896535811076513006551446847488,
    'markcap': 1052844729758951723794047651832397824,
    (0, 1): -42818004718327280349954965504,
    (0, 2): -10751248220331050238490968064,
    (0, 3): -2206913830631540404829290496,
    (0, 4): -869599045595557947066286080,
    (0, 5): -194186158929473902290665472,
    (0, 7): 5330327936874179830218752,
    (2, 0): -17467441788809336886166290432,
    (2, 1): -3953942896281907951831089152,
    (2, 2): -1288985617393223952439967744,
    (2, 3): -226201933448288461404504064,
    (2, 7): 106328552041720903106560,
    (3, 0): -12764744355182835351244767232,
    (3, 1): -3307127914801680574335418368,
    (3, 2): -623844659150480962362540032,
    (3, 4): 32497350498836763891466240,
    (3, 5): 4727023952239524814258176,
    (4, 0): -751844229644786148560601088,
    (4, 1): -153652793571598790314426368,
    (4, 3): 2614017185889069926711296,
    (4, 4): 435908979725232077012992,
    (4, 6): 30841856905723999420416,
    (4, 10): 7690849006253424771072,
    (5, 0): -106753677016397351206518784,
    (7, 4): 1721526670024242626560,
}),
}


# Two fractional points and a dual bound in rank seven.
WEAK7 = (7850258556, {(1, 3, 0): 8346086700, (1, 4, 1): 101557533084, (2, 3, 1): 875489764548, (2, 7, 1): 443353672860, (3, 4, 1): 2801784907180, (3, 6, 1): 2986630496220, (3, 7, 1): 1466278650312, (3, 7, 0): 653759677760, (4, 4, 1): 204021351646, (4, 4, 0): 591008876409, (4, 5, 1): 15192922134600, (4, 6, 0): 3537085706126, (4, 7, 1): 9629010620964, (4, 7, 0): 2316736972816, (5, 5, 1): 4332743267706, (5, 6, 1): 44943103470720, (5, 7, 1): 13469798758920, (5, 7, 0): 2134669094460, (6, 6, 1): 18120776040374, (6, 6, 0): 1053448810141, (6, 7, 1): 21028398983368, (6, 7, 0): 1697638301352, (7, 7, 1): 4661584704734, (7, 7, 0): 1073251974236})

FULL7 = (52608, {(1, 3, 0): 28672, (1, 4, 1): 707840, (2, 3, 1): 5856816, (2, 7, 1): 2293200, (2, 7, 0): 688128, (3, 4, 1): 18673760, (3, 6, 1): 19941040, (3, 6, 0): 526848, (3, 7, 1): 7568064, (3, 7, 0): 6325760, (4, 4, 1): 5294835, (4, 5, 1): 102881310, (4, 6, 1): 1560370, (4, 6, 0): 20827520, (4, 7, 1): 64570730, (4, 7, 0): 15872640, (5, 5, 1): 11767203, (5, 5, 0): 16128000, (5, 6, 1): 254920890, (5, 6, 0): 47725440, (5, 7, 1): 74204130, (5, 7, 0): 30119040, (6, 6, 1): 90355755, (6, 6, 0): 37399040, (6, 7, 1): 120893710, (6, 7, 0): 32282880, (7, 7, 1): 21997195, (7, 7, 0): 16076032})

DUAL7 = (1000000000000000000, {('mar', 3): 105848759554349962625024, ('mar', 5): -9580420593709454721024, ('mar', 6): 4805746612895738757120, 'tri': 16320752071928304554213376, ('X', 0, 0, 1): -116751760719016280064, ('X', 0, 0, 5): 68718947319251779584, ('X', 0, 0, 6): 98801680477346512896, ('X', 0, 0, 7): 78957292602111787008, ('X', 0, 1, 1): -35805155109488324608, ('X', 0, 1, 4): 3900193886860495872, ('X', 0, 1, 5): 5011612935927709696, ('X', 0, 1, 6): 3597578315085265920, ('X', 0, 2, 3): 325000000000004736, ('X', 0, 2, 4): 133860502838512480, ('X', 0, 2, 5): 89973641524565392, ('X', 0, 4, 4): 11861313868605746, ('X', 1, 0, 2): 11813691200329779200, ('X', 1, 0, 3): 33119677615585898496, ('X', 1, 0, 4): 51036724452577550336, ('X', 1, 0, 5): 58778791565316431872, ('X', 1, 0, 6): 59495878953802342400, ('X', 1, 0, 7): 70634093674003456000, ('X', 1, 1, 3): 1434063260341085952, ('X', 1, 1, 4): 2914416058395312640, ('X', 1, 1, 5): 2524168694242824704, ('X', 1, 2, 4): 153639497161492704, ('X', 1, 2, 5): 297526358475437376, ('X', 1, 4, 4): 19388686131394336, 'dualtri': 12793358424573657088})

# fmt: on


# ========================================================================
# Full verification, with deterministic reporting
# ========================================================================


def verify_group(name):
    log = StringIO()
    counts = (0, 0)
    with redirect_stdout(log):
        if name == "Strict counts":
            strict_cuts()
            counts = strict_certificates(triangle_bounds())
            seven()
        elif name == "Mixed sets":
            fibres()
        elif name == "Character certificates":
            counts = certificates()
            obstructions()
        elif name == "Support certificates":
            counts = support_certificates()
            rank_ten_obstructions()
        elif name == "Field size":
            endpoint()
            geometry_controls()
            ranges()
            projection()
            large()
            effective()
        elif name == "Cut regressions":
            trace_regression5()
            contraction_regression5()
        elif name == "Grid and cut tests":
            traps()
            check_grids()
            controls()
            cuts()
            lowcuts()
            masks()
            collision(True)
            collision(False)
        elif name == "Perturbation bounds":
            scalar_plane()
            rank_small()
            rank_checks()
            section_regression()
        else:
            raise ValueError(name)
    return log.getvalue(), counts


def main():
    if sys.argv[1:] not in ([], ["--serial"]):
        raise SystemExit("Usage: python3 -I -B verify.py [--serial]")
    start = monotonic()
    groups = (
        "Strict counts",
        "Mixed sets",
        "Character certificates",
        "Support certificates",
        "Field size",
        "Cut regressions",
        "Grid and cut tests",
        "Perturbation bounds",
    )
    print("Sharp affine hyperplane avoidance over finite fields | v1.1.0", flush=True)
    workers = min(4, max(0, (os.cpu_count() or 1) - 1))
    pool = None
    if workers and "--serial" not in sys.argv:
        try:
            from concurrent.futures import ProcessPoolExecutor

            pool = ProcessPoolExecutor(max_workers=workers)
        except (ImportError, OSError, NotImplementedError):
            pool = None
    try:
        # The projective orbit computation runs in the parent process.
        logs = map(verify_group, groups) if pool is None else pool.map(verify_group, groups)
        check4(orbits(), pool)
        systems = columns = 0
        for details, (n, m) in logs:
            print(details, end="")
            systems += n
            columns += m
    finally:
        if pool is not None:
            pool.shutdown()
    assert (systems, columns) == (504 + 135, 33916 + 123191)
    print(
        "PASS | %d systems, %d columns | 25 triangle bounds | %.3f seconds"
        % (systems, columns, monotonic() - start)
    )


if __name__ == "__main__":
    main()
