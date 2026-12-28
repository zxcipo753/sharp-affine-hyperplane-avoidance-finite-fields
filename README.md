# Sharp affine hyperplane avoidance over finite fields

**v1.1.0 · December 28, 2026**

Peiwei Wu ([ORCID](https://orcid.org/0009-0008-3096-1669)) and Qian Peng ([ORCID](https://orcid.org/0009-0009-2486-2485))  
Sole corresponding author [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Paper](main.pdf) · [LaTeX source](main.tex) · [Exact verifier](verify.py) · [Repository](https://github.com/zxcipo753/sharp-affine-hyperplane-avoidance-finite-fields)

## Sharp counts and equality cases

For an invertible matrix $A$ over $\mathbb F_q$ and a shift $b$, count the vectors $x$ for which every coordinate of both $x$ and $Ax-b$ is nonzero. Let $M_n(q)$ be the minimum over $A,b$. Independent planes and a possible singleton give the target

$$
T_n(q)=((q-1)(q-3))^{\lfloor n/2\rfloor}(q-2)^{n\bmod 2}.
$$

**Theorem A** proves $M_n(q)=T_n(q)$ for every $n\ge1$ when $q=4$ or $q\ge2800$, and through dimension eleven for every prime power $q\ge4$. Combining the dimension-free bound with the earlier estimates gives the sufficient condition

$$
q\ge\min\{n+10,\ 50n^{2/3},\ 2800\}.
$$

The additional ranges $q\ge\lfloor3n/2\rfloor$ and $q\ge\max(n,89)$ still hold. Sections 11–12 give the dimension-dependent estimates. Sections 13–14 prove the uniform bound by projection and entropy.

For $q\ge2800$ in every dimension and throughout the four ranges below, Proposition 3.4 classifies **all minimizers**. Even dimensions split into planes with four concurrent forbidden lines. In odd dimensions the extra block can be a shifted singleton, a singleton attached to one plane, or a centred three-variable arrangement. The equality classification excludes order four.

| Field order | Classified dimensions | Minimum at the endpoint |
| ---: | :--- | ---: |
| 5 | 1–11 | 98,304 |
| 7 | 1–13 | 955,514,880 |
| 8 | 1–14 | 64,339,296,875 |
| 9 | 1–16 | 28,179,280,429,056 |

## Strict excess and rank twelve

A pair of bases is strict if every proper nonempty sublist has size less than twice its rank. A consistent triangle is a minimally dependent triple whose forbidden equations have a common solution. For a strict pair with $c$ consistent triangles, **Theorem C** proves $N>T_n(q)$ whenever $c\ge n-D$ and $n\ge n_0$ for any listed pair $(D,n_0)$. There is no upper cutoff in dimension.

| $q$ | $(D,n_0)$ |
| ---: | --- |
| 5 | (4,4), (5,5), (6,12) |
| 7 | (4,4), (5,5), (6,6), (7,8), (8,18), (9,34), (10,74) |
| 8 | (4,4), (5,5), (6,6), (7,7), (8,10), (9,22), (10,36), (11,64) |
| 9 | (4,4), (5,5), (6,6), (7,7), (8,8), (9,14), (10,26) |

**Theorem D** leaves $M_{12}(5)$ open. Every nonstrict pair has at least $T_{12}(5)=262144$ survivors. A strict pair has more unless its minimum nonzero evaluation weight is exactly six and one of the following holds. Here $k$ is the largest rank of a nonspanning set of $2k-1$ labels of rank $k$, and $t$ counts all triangles.

- $k=3$ and $c\le5$. Each triangle component has at most two triangles.
- $k\le2$ and $t\le2$.

**Theorem B** concerns a different distance, the minimum rank of $A-P$ over invertible monomial matrices $P$. Over five, at distance at most $d\le3$ the exact restricted minimum is $8^s3^{n-2s}$ with $s=\min(d,\lfloor n/2\rfloor)$. At distance at most four the lower bound is $T_n(5)$ through length twelve and $262144\cdot3^{n-12}$ thereafter. The latter also implies $T_n(5)$. Sections 15–18 give the proof and a stronger bound with at least twenty nonzero perturbation columns. The general rank-four restricted minimum remains open.

## Reproduce the checks

Use Python 3.9 or later with assertions enabled. The verifier contains its integer witnesses and uses only the standard library. It needs no solver, network access or input files.

~~~sh
OMP_NUM_THREADS=1 python3 -I -B verify.py
~~~

A successful run exits with status 0 and ends with `PASS | 639 systems, 157107 columns | 25 triangle bounds` followed by elapsed time. Append `--serial` to run the same checks in a single process.

| Calculation | Checks |
| --- | --- |
| Projective weights and phases | 283 systems and 25,650 columns, including the joint weight equations in §7.3 |
| Additional support certificates | 221 systems and 8,266 columns, including 212 reconstructed bounds and nine contradictions |
| Strict counts and rank twelve | 135 systems and 123,191 columns, including seven quotient and nineteen joint or row systems for rank twelve |
| Consistent triangles | 25 exact moment bounds and four direct comparisons in kernel dimension three |
| Projection and entropy | Rational endpoint estimates at 2800, both signed expansions on 15 roots, 993 conditional comparisons and 457 cancelled classes |
| Cuts, fields and perturbations | 291 forests, both trace rules, all 625 plane level lists in §10.1, finite-field grid counts and the restricted-rank enumerations |

The totals count checks, including overlapping systems used for different comparisons. Section 19 describes the verification. The induction, geometric reductions and estimates uniform in the parameters are proved in the paper.

## Integrity and build

Check the distributed files before rebuilding. The manifest covers the six other files, including the archive metadata.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
~~~

The source includes the bibliography. Use a current TeX Live installation with pdfLaTeX, Latin Modern, the AMS packages, mathtools, geometry, booktabs, enumitem, needspace, microtype, fancyhdr, titlesec, hyperref and xurl. Build outside the release directory to keep its contents unchanged.

~~~sh
mkdir -p ../build
for pass in 1 2
do
  pdflatex -halt-on-error -interaction=nonstopmode -output-directory=../build main.tex || exit 1
done
~~~

PDF timestamps, engine versions and font subsets can change the digest of a local build.

## Citation

Peiwei Wu and Qian Peng (2026). *Sharp affine hyperplane avoidance over finite fields*. v1.1.0. [Repository](https://github.com/zxcipo753/sharp-affine-hyperplane-avoidance-finite-fields).

[CITATION.cff](CITATION.cff) provides the software citation. [.zenodo.json](.zenodo.json) contains the archive metadata. The [original paper and verification data](https://zenodo.org/records/25710904) correspond to v1.0.0.
