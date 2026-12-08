# The Airy edge of Fourier sign uncertainty and of the large-c modular bootstrap: companion repository

Antony Lewis · [ORCID](https://orcid.org/0000-0001-5927-6667)

This repository accompanies two articles:

* **Soft-edge extremal theory for Fourier sign uncertainty and the Cohn–Elkies bound**,
  [hexagon:2612.00838](https://hexagonmath.org/2612.00838)
  (`sign_uncertainty/paper/sign_uncertainty_core.tex`, supplement `sign_uncertainty_supplement.tex`);
* **Spin does not close the gap: the Airy edge of the large-c modular bootstrap**,
  [hexagon:2612.00849](https://hexagonmath.org/2612.00849)
  (`modular_bootstrap/paper/airy_scale_core.tex`, supplement `modular_bootstrap_supplement.tex`).

The shared Airy and two-edge machinery is in the common directory. The second article cites the first as a
separate work and recalls its Airy quadrature, Clark quadrature and two-edge results without proof.

## Supplements

The supplements are published only here. Compiled PDFs:

* [Supplement to the first article](sign_uncertainty/paper/sign_uncertainty_supplement.pdf)
  (source `sign_uncertainty/paper/sign_uncertainty_supplement.tex`);
* [Supplement to the second article](modular_bootstrap/paper/modular_bootstrap_supplement.pdf)
  (source `modular_bootstrap/paper/modular_bootstrap_supplement.tex`).

The articles themselves are also included as compiled PDFs:
[first article](sign_uncertainty/paper/sign_uncertainty_core.pdf),
[second article](modular_bootstrap/paper/airy_scale_core.pdf).

## Verification programs

The verifiers directory holds the programs behind the exact-arithmetic and interval certificates of both
articles, with their recorded output in verifiers/logs. verifiers/MAP.md lists, for each program, its output
and the results that cite it. Install the packages in verifiers/requirements.txt and run a program from the
verifiers directory.

## Lean formalisation

The lean directory is a Lake project (Lean 4 with Mathlib, versions pinned in `lean-toolchain` and
`lake-manifest.json`). The modules `FormalResearch.SignUncertainty` formalise results of the first article
and `FormalResearch.ModularBootstrap` results of the second; the shared modules they use, under
`FormalResearch`, are shipped once. The fold-tip theorem of the first article (`ft:FT`, with `ft:L1`, `ft:L2`,
`ft:riesz`, `ft:WR` and `fto1:sub`) is formalised under `FormalResearch.ModularBootstrap.FoldTip`
(`TheoremFT.ft_FT_paper`), where the second article uses it. Each formalised result names its article label in its
docstring, and each headline result carries a check that it depends only on the standard axioms `propext`,
`Classical.choice` and `Quot.sound`. To build:

    cd lean
    lake exe cache get
    lake build

For the fixed-weight five-term expansion (Paper II), see `lean/FormalResearch/ModularBootstrap/FiveTerm/UpperGWUncond.lean`, theorem `ctu_main_gw_uncond`, which is unconditional; its Virasoro case, in the form stated in the article, is `spinless_expansion_paper` (`FiveTerm/UpperFiveTermPaper.lean`; physical normalisation `spinless_expansion_physical`). The module names in the supplement refer to this same project.

Not every result of the articles is formalised; the docstrings state the scope of each formal statement.
The integer-spin results of the second article (`isl:main`, `isl:finite`, the integer-spin cone of `sd:R`, the
lattice reserve `int:lat-reserve` and Theorem INT-6, `int:int-spin`) are formalised conditionally on two structures, `SpinZEnclosures` and `SpinZAuxEnclosure`, which record the numerical
enclosures certified by the interval programs in the verifiers directory; their docstrings name the program behind
each field. These certificates are taken as hypotheses and are not themselves checked in Lean.

Scope of the first article's formalisation. The three introduction theorems (the bounded remainder at every
fixed Hermite--Biehler level, the Cohn--Elkies thresholds at prescribed shells, and the five-term radii) are
proved without hypotheses, in integer dimension for the shell results (the remark that they hold for real c is
not formalised). The bound `eq:ce-log-density` on the packing density is proved only conditionally: Lean has no
definition of the sphere-packing density, and the classical Cohn--Elkies bound `[CE2003]` is taken as an explicit
hypothesis on a sequence of densities. Not formalised: the terminal shell jump (`thm:terminal-shell-jump`), contact
duality (`thm:al-endpoint-dual`), the inactive-shell corollary (`cor:hb-inactive-shells`), the canonical site gap
(`prop:ce-canonical-site-gap`), the Laplace-positive odd shell families of `thm:ce-odd-family`, the Euclidean
`L^1(R^d)` form of the compactness clause and the Schwartz remark of `prop:ce-finite-attainment` (attainment of the
finite-dimensional threshold and the radial lift are proved), the computer-assisted enclosure of
`cor:ce-rayleigh-bound`, and `thm:ce-airy-transfer` beyond the upper bound for the shells of the canonical criterion.

Scope of the second article's formalisation. The fixed-weight five-term expansion (`thm:fixed-weight-expansion`, with
`thm:spinless-expansion` at Virasoro and the closed forms of `ctu:table`) is proved without hypotheses, for every fixed
integer chiral weight and vacuum null factor, as are the continuous-spin gap (`s4:S4`, `spinnotes:S3`), the
attainment, atomicity and infinite-order limit of the extremal measures (`ds:primal`, `ds:LP`), the Airy clusters and
their first-atom asymptotics (`sr:cor`, `sr:single-level`), the Clark two-level curve (`gt:2.1`, `gt:2.4`--`gt:2.6`),
the universality results at fixed weight and for `N = 1` (`n1:T5`, `n1:T3`), and the integrality bounds `int:main`
and `int:cont-spin`. The same extremal-spectrum, rigidity and integrality statements are proved for positive finite
mixtures of shifted vacuum products and for Laplace-positive signed sources (`pmix:main`, `pmix:dominated`;
`pmix_main_complete`, `pmix_dominated_complete`), with the quantitative rigidity rates. The integer-spin results are
proved under the enclosure hypotheses above (`isl_main_paper`; the premise of `sd:R` for the integer-spin cone uses
the same hypotheses), and so are the lattice reserve and integer spin with integer degeneracies (`int5_lat_reserve`,
`int6_int_spin`); the band inversion `int:lat-repair` is proved for seeds given by densities. Not formalised: the joint Gaussian law of `sd:spinmoment` (only the second moment and the
cluster ratios are proved), `int:lat-repair` for general finite signed seeds (only densities are treated), the `N = 1` reduction `n1:P1`, the shrinking-window refinement of `pmix:D1` (a clause of
`pmix:rigidity`), the positive-vacuum-slack form of the bounded-offset lower bound `wone:ftlfw`, the design-escape
clause of `sr:Sigma` for non-extremal sequences, the operator form of `int:cos2d-repair` and `int:cheb2d`, the
real-weight versions of `int:repair` and `int:sonine` (Lean has integer weights), and the numerical decimals quoted
in the paper, which are checked by scripts and not in Lean.

## Building the articles

Build each article, then its supplement, then rebuild both to resolve the references between them, starting
with the first article. For example, in the sign_uncertainty/paper directory:

    latexmk -pdf sign_uncertainty_core.tex
    latexmk -pdf sign_uncertainty_supplement.tex
    latexmk -pdf sign_uncertainty_core.tex
    latexmk -pdf sign_uncertainty_supplement.tex

and likewise for `airy_scale_core.tex` and `modular_bootstrap_supplement.tex` in modular_bootstrap/paper.
