# Sharp affine hyperplane avoidance over finite fields

**Version 1.0.0 · December 28, 2026**

Peiwei Wu ([ORCID](https://orcid.org/0009-0008-3096-1669)) and Qian Peng ([ORCID](https://orcid.org/0009-0009-2486-2485))  
Sole corresponding author [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Exact verifier](verify.py) · [Repository](https://github.com/zxcipo753/sharp-affine-hyperplane-avoidance-finite-fields)

## Results

For an invertible matrix $A$ over $\mathbb F_q$ and a shift $b$, count the vectors $x$ for which every coordinate of both $x$ and $Ax-b$ is nonzero. Minimize over $A,b$ to obtain $M_n(q)$. Independent pairs and a possible shifted singleton give the target

$$
T_n(q)=((q-1)(q-3))^{\lfloor n/2\rfloor}(q-2)^{n\bmod 2}.
$$

**Theorem A** proves equality with this target for prime powers $q\ge4$ in each of the following ranges.

| Range | Conclusion | Paper |
| --- | --- | --- |
| $q=4$, every $n\ge1$ | $M_n(4)=3^{\lfloor n/2\rfloor}2^{n\bmod2}$ | §2 |
| $1\le n\le11$, every $q\ge4$ | In dimension eleven over five the minimum is 98,304 | §§2–8 |
| $q\ge\min\{\lfloor3n/2\rfloor,n+10,\max(n,89),50n^{2/3}\}$ | $M_n(q)=T_n(q)$ | §§8–9 |

**Theorem B** treats every length over five. If the rank distance to an invertible monomial matrix is at most $d\le3$, the exact restricted minimum is $8^s3^{n-2s}$ with $s=\min(d,\lfloor n/2\rfloor)$. At distance at most four the lower bound is $T_n(5)$ through length twelve and $262144\cdot3^{n-12}$ thereafter. The latter still implies $T_n(5)$. Section 13 gives a stronger bound when the normalized rank-four perturbation has at least twenty nonzero columns.

The paper leaves open the general rank-four restricted minimum and the unrestricted minima in dimension twelve over five and eight.

## Reproduce the finite checks

Run from the release directory with Python 3.9 or later. Only the standard library is used. The verifier includes all witnesses and needs no solver, network access or input files.

~~~sh
python3 -I -B verify.py
~~~

A complete run exits with status 0 and ends with `PASS | 504 systems, 33916 columns` followed by elapsed time. Keep assertions enabled. Use the following command for the same checks in a single process.

~~~sh
python3 -I -B verify.py --serial
~~~

| Calculation | Coverage |
| --- | --- |
| Projective weight and phase certificates | 283 systems, 25,650 columns. Includes the joint split and coset equations in §7.3. |
| Additional checks from row and column supports | 221 systems, 8,266 columns. The verifier reconstructs 212 bounds and checks nine contradictions. Some hypotheses overlap the first family. |
| Field arithmetic and grids | Every shift on representatives over four through dimension four, and over eight and sixteen in dimension two. Checks of order-nine arithmetic and the pair construction. |
| Cuts and contraction | 52 partitions, 291 forests, both trace rules and 11,687 nonempty nonspanning subsets in the rank-seven quotient regression. |
| Field size | Integer forward differences, exact endpoint comparisons, rational enclosures for exponential terms and logarithmic cutoffs. |
| Restricted rank | Scalar and projective sum counts, 4,664 nine-set representatives, 196 low minima, 43 final extensions and a direct count on all $4^9$ inputs of a rank-three example. |

Section 14 describes what is certified. The geometric reductions, induction and bounds uniform in the parameters are given in the paper. The script also tests explicit feasible points for weaker inequalities and examples that distinguish spanning deletions from nonspanning dense sets.

## Build and check the release

The bibliography is embedded in the LaTeX source. A current TeX Live installation with pdfLaTeX, Latin Modern, the AMS packages, mathtools, geometry, booktabs, enumitem, needspace, microtype, fancyhdr, titlesec, hyperref and xurl suffices. Build in a separate directory to keep the release intact.

~~~sh
mkdir -p build
for pass in 1 2 3
do
  pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build main.tex || exit 1
done
~~~

Check the distributed files before rebuilding. The manifest covers the paper, source, verifier, README and citation file. It excludes itself and the Zenodo metadata. PDF timestamps, font subsets and compression can change a rebuilt file's digest.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
~~~

## Citation

Peiwei Wu and Qian Peng (2026). *Sharp affine hyperplane avoidance over finite fields*. Version 1.0.0. [Manuscript and verification data](https://github.com/zxcipo753/sharp-affine-hyperplane-avoidance-finite-fields).

[CITATION.cff](CITATION.cff) provides the dataset citation. [.zenodo.json](.zenodo.json) contains the archive metadata.
