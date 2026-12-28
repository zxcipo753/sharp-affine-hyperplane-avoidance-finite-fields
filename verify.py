#!/usr/bin/env python3
"""Sharp affine hyperplane avoidance over finite fields, version 1.0.0.

Run python3 -I -B verify.py (Python 3.9+). Add --serial for one process.
All witnesses are literal integers in the last part of this file. No solver,
data files, network access, randomness or floating-point decisions are used.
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
    assert (
        count == {(4, 1): 1, (4, 2): 3, (4, 3): 55, (4, 4): 7100, (8, 2): 5, (16, 2): 9}[q, n]
    )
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
            {e | 1 << i for i in V if not e >> i & 1 and e | 1 << i not in H} or {32}
            for e in es
        ]
        for pick in product(*opts):
            if all(
                sum(e & s == e and d & s != d for e, d in zip(es, pick)) <= k for s, k in bad
            ):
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
                    sum(e & s == e and d & s != d for e, d in zip(es, pick)) <= k
                    for s, k in bad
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
                    assert (q - 5) * a**3 * target(q, h - 4) + 6 * target(q, h - 2) >= target(
                        q, h
                    )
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
                    + [
                        2 * i - 2 if l == 3 else int(i == j == 3 and l == 4) for i, j, l, w in P
                    ],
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
        [(x, y) for x, y in product(range(1, 5), repeat=2) if (-x - y - c) % 5]
        for _, _, c in rhs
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
        sorted(
            sum(3 - int(u in (0, 1, 2)) for u in word) for word in product(alphabet, repeat=b)
        )
    )
    for w in range(1, m + 1):
        assert traces[w] == H.count(w) // 4 + P.count(w - 1)
    U0 = 4 * (60 ** (b - inc)) * (65**inc)
    for c in alphabet:
        assert totals[c] == (sum(freq) - freq[c]) * 5 ** (b + 1)
        assert totals[c] >= U0 - bounds[P][1]
    assert sum(freq) == 12 ** (b - inc) * 13**inc


def phase_check(r, t, b, z, inc, connected=None, couple=True):
    """Group all phases in a coset. Connected uses the two-triangle mark."""
    h = 9 if r == 8 else 11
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
            rows.append(((u, v), L, kh * K(5, m - width, v, 0) // 4, u + v < 6))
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
        s, Y = W[key]
        assert type(s) == int and s > 0
        assert len({x[0] for x in rows}) == len(rows)
        assert Y.keys() <= {x[0] for x in rows}
        residual = [-s * x for x in ob]
        value = s * U
        for name, L, b, eq in rows:
            y = Y.get(name, 0)
            assert type(y) == int and (eq or y >= 0)
            assert len(L) == len(ob)
            if y:
                residual = [c + y * z for c, z in zip(residual, L)]
                value -= y * b
        assert min(residual) >= 0, (key, min(residual))
        V = F(value, s * Q)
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
        P = sorted(
            {tuple(sorted(i + j for i in t for j in s)) for t in P for s in block(q, kind)}
        )
    return P


def profile_system(r, h, dist, t, q, mark, wt):
    # Records of a quotient line. Compress histograms before generating rows.
    a = q - 1
    m = r + h
    b = sum(5 if z == "D" else 7 if z in "SP" else int(z) for z in mark)
    P = profiles(q, mark)
    H = P[0]
    assert H[0] == 0 and H.count(0) == 1
    types = [
        (tuple(Counter(p).items()), j) for p in P for j in range(m - b + 1) if p[0] + j >= wt
    ]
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
    assert F(1001, 1000) * (F(129, 100) * F(1026, 1000) + F(96, 1000)) + F(11, 1000) < F(
        145, 100
    )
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
    (s3, s4, s5, s6) = layers[3:7]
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
    (I, V) = normalize(A, sorted(range(len(A)), key=lambda i: (c[ds[A[i]]], ds[A[i]])))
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
                (key, ds) = descA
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
                (a, c, h) = data[0]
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
        [int(i == j) + sum(v[i] * u[j] for u, v in zip(U, V)) for j in range(3)]
        for i in range(3)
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
    assert (
        max(sum(dot(a, v) == 0 for v in V) for a in product(range(5), repeat=3) if any(a)) == 5
    )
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
    print("Two exact primal rank_ten_obstructions to weaker inequalities")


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
# Full verification, with deterministic reporting
# ========================================================================


def verify_group(name):
    log = StringIO()
    counts = (0, 0)
    with redirect_stdout(log):
        if name == "Mixed sets":
            fibres()
        elif name == "Character certificates":
            counts = certificates()
            obstructions()
        elif name == "Support certificates":
            counts = support_certificates()
            rank_ten_obstructions()
        elif name == "Field size":
            ranges()
            projection()
            large()
            effective()
        elif name == "Cut regressions":
            trace_regression5()
            contraction_regression5()
        elif name == "Grid and cut tests":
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
        "Mixed sets",
        "Character certificates",
        "Support certificates",
        "Field size",
        "Cut regressions",
        "Grid and cut tests",
        "Perturbation bounds",
    )
    print("Sharp affine hyperplane avoidance over finite fields | v1.0.0", flush=True)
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
    assert (systems, columns) == (504, 33916)
    print(
        "PASS | %d systems, %d columns | %.3f seconds" % (systems, columns, monotonic() - start)
    )


if __name__ == "__main__":
    main()
