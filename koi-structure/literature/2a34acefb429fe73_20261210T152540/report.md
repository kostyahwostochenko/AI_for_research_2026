# What criteria justify the quasi-steady-state approximation for the radicals O, OH, and HO₂ when reducing hydrogen combustion mechanisms? Over which temperature ranges, in which flame regions, and at which mixture compositions does this approximation lose accuracy? What methods can account for coupling among the quasi-steady-state radical balances and quantify errors in the reconstructed radical concentrations?

10 December 2026 · Query hash `2a34acefb429fe73` · 12 papers · 4 extraction workers · Independent Related Work score 98/100

## Findings at a glance

A radical can be eliminated where its chemical production and loss nearly cancel and the coupled balances recover from a perturbation faster than the local flame or ignition state changes. The clearest tests in this collection compare radical profiles at the same temperature and retained composition. They support O, OH and HO₂ closure in the main reaction layer of specific established flames. The cold edge, the upstream HO₂ peak and the initial radical buildup during ignition require separate checks.

| Where to test | Evidence from the selected papers |
|---|---|
| Established premixed reaction layer | At 1 atm and 300 K inlet, O, OH and HO₂ transport was small at φ = 0.30 and 0.50. At 0.50 the H balance already needed transport. Around stoichiometry, a separate atmospheric H₂–air calculation traced some burning-velocity error to O/OH closure. [5, 8] |
| Cold edge and upstream preheat region | Near crossover, diffusion carries O and OH across the cutoff in the algebraic solution. Upstream, HO₂ can survive where H and OH have become scarce. Its conversion to H₂O₂ affects its individual profile. A one-dimensional manifold also missed the cold-side HO₂ maximum when a second chemical mode became as slow as transport. [2, 5] |
| Nonpremixed flame | Once the radical pool is established, the reaction layer can support O and OH closure. For counterflow ignition and extinction strain rates, OH alone was a better approximation than O. Imposing both introduced errors of about 20% in critical strain rate. [7, 9] |
| Induction above or below crossover | During hot induction, forcing O and OH into steady state gives premature ignition, with increasing error toward lean mixtures. HO₂ accumulates. Sufficiently below crossover, HO₂ can relax during the later induction stage while H₂O₂ continues to build up. Immediately below crossover, both may need to be evolved. [7–9] |

Eight papers were available as full articles or author manuscripts. For He and Clavin and for Seshadri et al., the findings use the published abstracts. For Lu and Law and for Gubernov et al. (2016), they use the abstracts and accessible publisher excerpts. The report draws its numerical concentration evidence from the full-text sources.

## Clusters

### Identifying radical balances that can relax

Computational singular perturbation and low-dimensional manifolds identify rapidly damped combinations of concentrations. Their application to flat flames tests whether transport leaves enough time for relaxation.

#### A criterion based on computational singular perturbation for the identification of quasi steady state species: A reduced mechanism for methane oxidation with NO chemistry

2008 · Tianfeng Lu, Chung K. Law · [Article](https://doi.org/10.1016/j.combustflame.2008.04.025)

**TLDR.** Uses computational singular perturbation (CSP) to distinguish a QSS species from a species made fast by partial equilibrium.

**Answer to the question.** The species test asks whether the decaying fast dynamics justify eliminating that species. It led the authors to retain O in their methane mechanism. They used a graph of the QSS dependencies to obtain analytical solutions. Their reported validation error below 10% concerns that methane reduction and supplies no O, OH or HO₂ concentration bound for hydrogen flames.

**Quotes.**

> effectively excludes the PE-induced fast species from being selected as QSS
>
> — States the distinction that governs selection of species for algebraic elimination. Concluding remarks, publisher article preview

[Evidence and locator — Abstract, introduction and concluding remarks](https://www.sciencedirect.com/science/article/pii/S0010218008002009)

#### Mathematically reduced reaction mechanisms applied to adiabatic flat hydrogen/air flames

1995 · R.L.G.M. Eggels, L.P.H. De Goey · [Article](https://doi.org/10.1016/0010-2180(94)00108-5)

**TLDR.** Compares coupled chemical relaxation, convection and diffusion with full flat-flame profiles.

**Answer to the question.** In System II the one-dimensional manifold misses the HO₂ peak on the cool side, where the slowest eliminated mode relaxes more slowly than transport. The affected interval with appreciable source is about 0.10–0.22 in normalized water content. Projecting the source onto fast Jacobian modes gives a coupled nonlinear system. Species-by-species comparisons with the parent solution reveal where a second retained mode is needed.

**Quotes.**

> large deviations in HO2 mole fractions between reduced and full scheme calculations
>
> — The authors identify the HO₂ discrepancy from a direct species comparison. p. 559, abstract. Profile comparisons appear in §4.2, especially Figs. 2, 3, and 8.

[Evidence and locator — §§2, 4.2 and 5, especially Figs. 2, 8 and 10](https://pure.tue.nl/ws/portalfiles/portal/3087857/605305.pdf)

#### The CSP method for simplifying kinetics

1994 · S. H. Lam, D. A. Goussis · [Article](https://doi.org/10.1002/kin.550260408)

**TLDR.** Projects the chemical source onto fast and slow modes and corrects concentrations after removing the fast modes.

**Answer to the question.** A discarded mode must have decayed enough that its remaining effect meets the tolerance for each affected component. Refining the fast basis and applying the radical correction retains coupling among constraints. The paper derives an asymptotic error estimate using the fast-to-slow time-scale ratio in a generic kinetic example.

**Quotes.**

> the production and destruction rates of a particular species are in approximate balance
>
> — Defines the species-level balance underlying the approximation. Authors’ draft, Appendix IV, §3, p. 108.

> which must be satisfied component by component
>
> — Specifies how to apply the error tolerance when discarding a fast mode. Authors’ draft, Appendix IV, §7.4, p. 131, Eq. (7.29).

[Evidence and locator — Author draft, §§6.5–6.6 and 7.4, especially Eq. (7.29)](https://ntrs.nasa.gov/api/citations/19930010670/downloads/19930010670.pdf#page=105)

### Choosing the retained radicals from flame structure

Premixed-flame reductions use the competition between branching and recombination to determine which radical equations can be replaced locally. Lean-limit chemistry and the choice of oxidizer change that decision.

#### Asymptotic analyses of stoichiometric and lean hydrogen-air flames

1994 · K. Seshadri, N. Peters, F.A. Williams · [Article](https://doi.org/10.1016/0010-2180(94)90108-2)

**TLDR.** Derives inner and oxidation layers for premixed stoichiometric and lean H₂–air with H as the retained intermediate.

**Answer to the question.** Both global steps have finite rates in the inner layer. In the oxidation layer H + O₂ ⇌ O + OH approaches partial equilibrium, a constraint on that reaction. The 300–800 K range quoted in the paper concerns fresh-gas temperatures used in burning-velocity comparisons over 0.2–64 atm.

**Quotes.**

> In the inner layer finite rates of both overall steps are considered
>
> — Locates the finite-rate treatment that precedes the partial-equilibrium approximation in the oxidation layer. p. 407, abstract.

[Evidence and locator — Published abstract, p. 407](https://www.sciencedirect.com/science/article/pii/0010218094901082/pdf?md5=be8c928882744bb7d45a621f8747b448&pid=1-s2.0-0010218094901082-main.pdf)

#### One-step reduced kinetics for lean hydrogen–air deflagration

2009 · D. Fernández-Galisteo, A.L. Sánchez, A. Liñán, F.A. Williams · [Article](https://doi.org/10.1016/j.combustflame.2008.10.009)

**TLDR.** Compares local radical budgets and reconstructs all four radical profiles from coupled algebraic balances.

**Answer to the question.** At 1 atm and 300 K inlet, O, OH and HO₂ transport is small in the reaction layer at φ = 0.30 and 0.50. Diffusion smooths the algebraic cutoff of O, OH and H near crossover. At φ = 0.30, restoring O + H₂O ⇌ 2OH corrects much of the seven-step mechanism’s O excess and OH deficit. Figs. A.1 and A.2 separate reaction omission from the QSS error. The detailed HO₂ comparison in Fig. A.1 uses HO₂ + H₂O₂.

**Quotes.**

> The corresponding transport rates of O, OH and HO2 are still negligible
>
> — Identifies the three radicals that retain chemical balance at φ = 0.5. §3, p. 988, discussion of Fig. 5

> a smooth corner-layer profile replaces the abrupt change
>
> — Diffusion changes the local profile at crossover. §8, p. 993, discussion of Fig. 2.

[Evidence and locator — Figs. 3–6, §8 and Appendix A, Figs. A.1–A.2](https://oa.upm.es/1970/1/INVE_2008_MEM_53172.pdf)

#### Premixed hydrogen–oxygen flames. Part I: Flame structure near the flammability limits

1993 · Longting He, Paul Clavin · [Article](https://doi.org/10.1016/0010-2180(93)90140-X)

**TLDR.** Determines which radicals a reduced model must retain near the two flammability limits of H₂–O₂.

**Answer to the question.** In adiabatic planar H₂–O₂ flames close to the rich limit the authors could retain H as the sole radical. Their lean-limit model needed an additional OH balance. The published abstract identifies the compositional distinction without giving numerical temperature limits or individual reconstruction errors.

**Quotes.**

> the lean flame requires a reduced scheme of three steps involving two radicals H and OH
>
> — Identifies OH as the additional radical required in the lean-limit reduction. Published abstract, p. 391, final sentence.

[Evidence and locator — Published abstract, p. 391](https://www.sciencedirect.com/science/article/pii/001021809390140X)

### Changing the radical closure between flames and ignition

These studies follow the buildup of the radical pool and peroxide intermediates across crossover. They retain the intermediate that accumulates or correct the rate of radical growth.

#### An explicit reduced mechanism for H₂–air combustion

2011 · P. Boivin, C. Jiménez, A.L. Sánchez, F.A. Williams · [Article](https://doi.org/10.1016/j.proci.2010.05.002)

**TLDR.** Solves the O/OH balances explicitly and corrects the radical growth rate during above-crossover induction.

**Answer to the question.** A developed radical pool supports O and OH QSS in the main reaction layer. Uncorrected induction is too short, especially in lean mixtures, in calculations at 1200 K/1 atm, 1500 K/10 atm and 1800 K/50 atm. The authors retain HO₂ and use its local fractional production–loss imbalance to activate a correction based on the coupled H/O/OH growth mode.

**Quotes.**

> in the initial period of radical branching
>
> — Identifies when the O and OH closures cause ignition-delay error. Author manuscript, §4, discussion of Figs. 3–4

> when a sufficient radical pool has formed
>
> — States the local condition under which the authors recover accurate O and OH steady-state balances. Author manuscript, §4, discussion of the premixed and nonpremixed reaction layers

[Evidence and locator — §§2–5, Eqs. (3)–(9) and Figs. 3–5](https://files01.core.ac.uk/download/pdf/29403075.pdf)

#### Four-step and three-step systematically reduced chemistry for wide-range H₂–air combustion problems

2013 · Pierre Boivin, Antonio L. Sánchez, Forman A. Williams · [Article](https://doi.org/10.1016/j.combustflame.2012.09.014)

**TLDR.** Evolves H, HO₂ and H₂O₂ with a coupled O/OH closure and tests a further reduction that switches the peroxide represented.

**Answer to the question.** In stoichiometric H₂–air initially at 800 K and 1 atm, HO₂ builds up before its balance closes during the second induction stage. Near crossover both peroxides can depart from steady state. Fig. 5 reports roughly 20% errors in peak radical concentrations in a high-temperature wave, without resolving that percentage by species. The 25–30% discrepancy discussed around Fig. 4 concerns ignition delay.

**Quotes.**

> Errors in peak radical concentrations in Fig. 5 are on the order of 20%
>
> — Directly identifies the measured quantity and the scale of the discrepancy. Section 5, paragraph discussing Figure 5

[Evidence and locator — §§2–5, Figs. 2–5](https://e-archivo.uc3m.es/bitstreams/f30546cb-342b-4bb7-a289-18c0d70015f5/download)

#### Recent advances in understanding of flammability characteristics of hydrogen

2014 · Antonio L. Sánchez, Forman A. Williams · [Article](https://doi.org/10.1016/j.pecs.2013.10.002)

**TLDR.** Compares radical relaxation times with local accumulation and transport times across flame and ignition regimes.

**Answer to the question.** Representative ignition crossover temperatures rise from about 950 K at 1 atm to 1250 K at 20 atm. During above-crossover branching, H₂ must consume O and OH rapidly compared with H + O₂ branching for their balances to hold. The review describes iterating the OH and HO₂ balances together and then recovering O. Its counterflow comparison places the effect of imposing O and OH steady states at about 20% in critical strain rate.

**Quotes.**

> especially as the mixture becomes leaner
>
> — Qualifies the reported loss of O and OH accuracy during above-crossover ignition. Section 3.4, discussion preceding the four-step reduction

[Evidence and locator — §§3.3–3.4 and 5.1–5.2, Eqs. (3), (9), (11), (14) and (31)](https://www.academia.edu/8835401/Recent_advances_in_understanding_of_flammability_characteristics_of_hydrogen)

### Testing two-step chemistry in rich flames

The two studies compare the dynamics of fuel-rich premixed flames under two-step branching and recombination chemistry. Their observables include stability and propagation.

#### Analysing the stability of premixed rich hydrogen–air flame with the use of two-step models

2013 · Vladimir V. Gubernov, Andrei V. Kolobov, Andrei A. Polezhaev, Harvinder S. Sidhu · [Article](https://doi.org/10.1016/j.combustflame.2013.01.021)

**TLDR.** Reduces rich-flame chemistry to branching and recombination with a coefficient derived from the radical balances.

**Answer to the question.** The OH/H ratio enters the effective contribution of the HO₂ pathway. The branching coefficient changes only from 0.837 at φ = 5 to 0.846 at φ = 9 for the reported conditions. Comparisons at φ = 5.57 include an H-atom profile. O, OH and HO₂ are eliminated, and the reported H profile cannot establish their individual errors.

**Quotes.**

> using the steady-state equations for O, OH, and HO2
>
> — Identifies the three balances from which the branching coefficient was derived. Authors’ manuscript, §2, p. 6, discussion following Eq. (1).

[Evidence and locator — §§2–3, branching coefficient and Figs. 4 and 7](https://www.academia.edu/79104992/Analysing_the_stability_of_premixed_rich_hydrogen_air_flame_with_the_use_of_two_step_models)

#### Investigation of rich hydrogen–air deflagrations in models with detailed and reduced kinetic mechanisms

2016 · V.V. Gubernov, A.V. Kolobov, V. Bykov, U. Maas · [Article](https://doi.org/10.1016/j.combustflame.2016.03.017)

**TLDR.** Compares two-step and detailed chemistry through propagation and pulsating instability in rich H₂–air.

**Answer to the question.** The variable-density model reproduced the tested rich-flame dynamics quantitatively, while the constant-density model reproduced qualitative behavior. The fresh gas was at 298 K in the 1 and 6 atm comparisons in Fig. 1. These comparisons constrain two-step dynamics but give no threshold or concentration error for an individual eliminated radical.

**Quotes.**

> The flame speed is calculated with respect to the fresh mixture.
>
> — Identifies the observable and reference frame for the comparison at 298 K. Results, discussion of Fig. 1. The reference mechanism is specified in “Detailed models, numerics.”

[Evidence and locator — Abstract and Fig. 1 discussion in the publisher preview](https://www.sciencedirect.com/science/article/abs/pii/S0010218016300256)

### Detailed kinetics and measured radical profiles

Burke and colleagues assess the parent mechanism against measurements and examine how uncertainties in rates, bath gases and flame temperature affect the reference used to evaluate a reduction.

#### Comprehensive H₂/O₂ kinetic model for high-pressure combustion

2012 · Michael P. Burke, Marcos Chaos, Yiguang Ju, Frederick L. Dryer, Stephen J. Klippenstein · [Article](https://doi.org/10.1002/kin.20603)

**TLDR.** Checks detailed H₂/O₂ kinetics against measured radical profiles and tests the influence of boundary conditions.

**Answer to the question.** Measured O and OH profiles can anchor a reconstruction test. In the Ar-diluted burner flame in Fig. 30, changing the prescribed temperature profile affected calculated speciation more than the tested changes in kinetics or transport. The paper also identifies uncertain HO₂ formation and loss rates at high pressure and low temperature. It tests detailed kinetics and supplies no QSS concentration bound.

**Quotes.**

> Predictions of the present model and Li et al. [12] are indistinguishable except for OH mole fraction.
>
> — Identifies the one plotted species for which the two detailed mechanisms can be distinguished. Figure 30 caption, accepted manuscript

[Evidence and locator — Figs. 12b and 30 and discussion of burner-stabilized flame profiles](https://burke.me.columbia.edu/sites/burke.me.columbia.edu/files/content/Burke_et_al-H2_Model_Revised_Manuscript_Submitted_7-25-11.pdf)

## Paper assignments

| Reference | Paper | Primary cluster | Additional membership |
|---|---|---|---|
| [1] | Tianfeng Lu et al. (2008) | Identifying radical balances that can relax | — |
| [2] | R.L.G.M. Eggels et al. (1995) | Identifying radical balances that can relax | Choosing the retained radicals from flame structure |
| [3] | S. H. Lam et al. (1994) | Identifying radical balances that can relax | — |
| [4] | K. Seshadri et al. (1994) | Choosing the retained radicals from flame structure | — |
| [5] | D. Fernández-Galisteo et al. (2009) | Choosing the retained radicals from flame structure | Identifying radical balances that can relax |
| [6] | Longting He et al. (1993) | Choosing the retained radicals from flame structure | Testing two-step chemistry in rich flames |
| [7] | P. Boivin et al. (2011) | Changing the radical closure between flames and ignition | Choosing the retained radicals from flame structure |
| [8] | Pierre Boivin et al. (2013) | Changing the radical closure between flames and ignition | — |
| [9] | Antonio L. Sánchez et al. (2014) | Changing the radical closure between flames and ignition | Choosing the retained radicals from flame structure |
| [10] | Vladimir V. Gubernov et al. (2013) | Testing two-step chemistry in rich flames | Choosing the retained radicals from flame structure |
| [11] | V.V. Gubernov et al. (2016) | Testing two-step chemistry in rich flames | — |
| [12] | Michael P. Burke et al. (2012) | Detailed kinetics and measured radical profiles | — |

## Related Work

O, OH and HO₂ can be placed in quasi-steady state (QSS) where production and consumption nearly balance and a perturbation of their coupled concentrations relaxes before transport, temperature or the retained species appreciably change. A low mole fraction or a large forward and reverse flux is insufficient evidence. Computational singular perturbation tests whether a fast mode has decayed enough to discard within a specified tolerance and whether it constrains the candidate species. Partial equilibrium constrains a reversible reaction and can leave the species participating in slow evolution [1, 3]. This distinction matters in a flame. Finite branching and recombination in the thin inner layer can give way to partial equilibrium of H + O₂ ⇌ O + OH farther downstream [4]. In an established reaction layer with a substantial radical pool, O and OH can adjust rapidly and H and OH can consume HO₂ fast enough for all three balances to close [5, 7, 9].

At 1 atm and an inlet temperature of 300 K, detailed planar H₂-air calculations show small transport terms for O, OH and HO₂ at both φ = 0.30 and 0.50, where φ is the actual fuel/oxidizer ratio divided by its stoichiometric value. H already requires transport at 0.50 [5]. At the cold edge of the reaction layer, the algebraic solution cuts O and OH off abruptly at crossover, while diffusion smooths the profile. The predicted lean-limit crossover is 1080 K at φ = 0.251 (1 atm, inlet 300 K) and 1380 K at φ = 0.279 (10 atm, inlet 580 K) [5]. A second failure occurs where HO₂ peaks on the cold side. In one flat-flame calculation the eliminated mode relaxes more slowly than transport over the relevant interval, 0.10–0.22 in normalized water content [2]. The elementary reaction set introduces a separate error. At φ = 0.30, omitting O + H₂O ⇌ 2OH from the seven-step mechanism gives excess O and too little OH downstream, and omitting HO₂ self-reaction distorts the upstream partition between HO₂ and H₂O₂ [5]. Mixture composition matters beyond φ alone. In near-limit H₂-O₂ flames the lean case required an evolved OH balance alongside H, while H alone sufficed in the rich case [6]. Two-step rich H₂-air models reproduce aspects of propagation and stability, with little direct evidence there for errors in the three reconstructed radicals [10, 11].

Ignition introduces a different clock. The competition between H + O₂ → O + OH and H + O₂ + M → HO₂ + M places the ignition crossover near 950 K at 1 atm and 1250 K at 20 atm in representative cases [9]. Above it, during initial radical multiplication, HO₂ accumulates. Each reaction frequency is the forward rate coefficient at the local temperature multiplied by the molar concentration of the radical’s collision partner at the same state. O and OH relax sufficiently rapidly in hydrogen-rich mixtures when the frequencies for O + H₂ and OH + H₂, respectively k₂f[H₂] and k₃f[H₂], each greatly exceed the frequency k₁f[O₂] for H + O₂. These inequalities weaken as the mixture becomes leaner. Figure 3 of [7] varies φ at three fixed pairs of initial temperature and pressure (1200 K and 1 atm, 1500 K and 10 atm, and 1800 K and 50 atm). At each pair, imposing O and OH steady states predicts ignition too early on the lean side, with the largest discrepancies in the leanest mixtures tested. Below crossover, in stoichiometric H₂-air initially at 800 K and 1 atm, HO₂ first builds up and later approaches steady state while H₂O₂ accumulates. Just below crossover both peroxide species may need transport or time integration [8, 9]. These initial temperatures and the local crossover temperatures in a propagating flame describe different states.

Coupling can be retained explicitly by eliminating one radical algebraically from the others' balances. In one H₂-air reduction the OH concentration follows from a quadratic and determines O. When HO₂ is also eliminated, OH and HO₂ can be iterated together before recovering O [7–9]. Projection onto fast modes gives an alternative when the fast variables are combinations of species [1–3]. During early ignition the growing eigenmode of the H/O/OH system gives a correction to the branching rate. One model switches on the correction when |P − L|/P exceeds 0.05, where P and L are the local HO₂ production and loss rates [7]. The threshold measures how closely those rates balance. Estimating the error in HO₂ concentration requires a separate comparison with a reference profile.

To measure reconstruction error, hold temperature and retained concentrations at their parent-mechanism values, solve the coupled balances, and compare each reconstructed profile at the same position or time. Figure A.2 of [5] uses temperature and major-species concentrations from the eight-step flame calculation at φ = 0.30. The reconstructed O, OH, HO₂ and H profiles each show reasonable graphical agreement with their eight-step counterparts. Differences between those paired profiles isolate the QSS approximation within the eight-step chemistry. The downstream O and OH biases and the upstream peroxide discrepancy described above arise from reaction omissions in the seven-step chemistry. A separate reduced-flame calculation includes changes in the retained state. Report the signed profile error, the difference in peak height and location, and the maximum absolute difference normalized by the reference peak where it is resolved. For the stoichiometric H₂-air detonation tested in [8], imposing QSS on O and OH produced errors of roughly 20% in peak radical concentrations. That estimate describes the profiles in this case and supplies no common error bound for O, OH and HO₂. The roughly 50% peak error sometimes cited for a lean flame at φ = 0.35 concerns H [5]. Measured radical profiles can test the parent chemistry too, provided the temperature profile and boundary conditions are characterized [12].

### References

1. [A criterion based on computational singular perturbation for the identification of quasi steady state species: A reduced mechanism for methane oxidation with NO chemistry](https://doi.org/10.1016/j.combustflame.2008.04.025)
2. [Mathematically reduced reaction mechanisms applied to adiabatic flat hydrogen/air flames](https://doi.org/10.1016/0010-2180(94)00108-5)
3. [The CSP method for simplifying kinetics](https://doi.org/10.1002/kin.550260408)
4. [Asymptotic analyses of stoichiometric and lean hydrogen-air flames](https://doi.org/10.1016/0010-2180(94)90108-2)
5. [One-step reduced kinetics for lean hydrogen–air deflagration](https://doi.org/10.1016/j.combustflame.2008.10.009)
6. [Premixed hydrogen–oxygen flames. Part I: Flame structure near the flammability limits](https://doi.org/10.1016/0010-2180(93)90140-X)
7. [An explicit reduced mechanism for H₂–air combustion](https://doi.org/10.1016/j.proci.2010.05.002)
8. [Four-step and three-step systematically reduced chemistry for wide-range H₂–air combustion problems](https://doi.org/10.1016/j.combustflame.2012.09.014)
9. [Recent advances in understanding of flammability characteristics of hydrogen](https://doi.org/10.1016/j.pecs.2013.10.002)
10. [Analysing the stability of premixed rich hydrogen–air flame with the use of two-step models](https://doi.org/10.1016/j.combustflame.2013.01.021)
11. [Investigation of rich hydrogen–air deflagrations in models with detailed and reduced kinetic mechanisms](https://doi.org/10.1016/j.combustflame.2016.03.017)
12. [Comprehensive H₂/O₂ kinetic model for high-pressure combustion](https://doi.org/10.1002/kin.20603)

## How to measure the concentration error

1. **Use a reference solution at the conditions of interest.** For a flame, record position, local temperature, pressure, composition, and the reaction and transport terms from the parent mechanism. For ignition, record the same chemical state versus time. In a steady flame a radical can still have a large diffusive flux divergence. In a homogeneous reactor transport vanishes, but radical accumulation during induction can dominate. Use the same concentration units and transport model throughout.
2. **Screen the balance on the reference profile.** Let each elementary forward and reverse direction contribute separately to the nonnegative gross production and loss rates, $P_i$ and $L_i$. For a resolved concentration $C_i$, the gross formation and loss times are $C_i/P_i$ and $C_i/L_i$. Compare both with the shortest relevant local time for transport or changes in the retained state. Where turnover is measurable, compare $|P_i-L_i|/(P_i+L_i)$ with a tolerance appropriate to the target, and inspect accumulation, convection and diffusion separately. Fast forward and reverse fluxes near partial equilibrium can make this ratio small. Confirm that perturbations of the proposed radical block decay well before changes in temperature, reactants and transport move its algebraic solution. A slow or growing mode that controls the target requires an evolved variable. Report absolute errors in regions where both gross rates vanish.
3. **Reconstruct the radicals together at each reference state.** With the retained composition and temperature fixed at their reference values, solve $F(q)=P(q)-L(q)=0$ for the nonnegative radical vector $q$. Use analytical elimination when available or a damped Newton solve with the full radical Jacobian $J_{ij}=\partial F_i/\partial q_j$. The off-diagonal entries account for changes in another radical’s production or loss. A dependency graph makes the order of solution explicit. Collect mutually dependent radicals into a block, solve the block simultaneously, then substitute its concentrations into downstream blocks. Lu and Law discuss this graph-based approach in their methane reduction. For a nonsingular, well-conditioned Jacobian, $J\,\Delta q=-F(q_{\rm ref})$ estimates $q_{\rm QSS}-q_{\rm ref}$ to first order. It estimates the displacement to the nearby algebraic root, conditional on the retained state. Near crossover or an ill-conditioned root, compare with the nonlinear solution directly.
4. **Report an error for each species and region.** For a reference mole-fraction profile $X_i(s)$, report the signed difference $\widehat X_i-X_i$, its maximum absolute value, the error in peak height, and the shift in peak position or time. A profile-wide measure that remains interpretable in dilute tails is $\max_s|\widehat X_i-X_i|/\max_s X_i$ when the reference peak is resolved. Use pointwise percentages only above a stated concentration floor. Evaluate first on frozen reference states, then along a separately integrated reduced solution to capture feedback. Compare the parent skeletal solution with detailed chemistry as a third check when reactions were removed. Report HO₂ individually whenever the target is HO₂. A curve for HO₂ + H₂O₂ validates a different quantity.

This procedure extends the fixed-state profile comparison in Fernández-Galisteo et al. (Fig. A.2) and the fast-mode tests of Lam and Goussis and Lu and Law. The Jacobian estimate and error metrics above are proposed diagnostics. The selected papers do not supply a common numerical error tolerance or a set of error percentages for all three radicals. [Profile comparison](https://oa.upm.es/1970/1/INVE_2008_MEM_53172.pdf#page=11) · [Computational singular perturbation](https://doi.org/10.1002/kin.550260408) · [Species selection](https://doi.org/10.1016/j.combustflame.2008.04.025)

## Similarity evidence

Four workers each compared the other nine findings with their own three papers. The 36 directional judgments include 8 pairs judged similar in both directions. The table shows those pairs. Confidence records the workers’ assessment of methodological similarity. It does not measure scientific accuracy.

| References | Positive votes | Mean confidence | Shared method |
|---|---:|---:|---|
| [3] and [2] | 2 | 0.99 | Both project the chemical source onto fast modes of the kinetic Jacobian and solve the resulting algebraic constraints jointly. |
| [8] and [7] | 2 | 0.99 | Both solve coupled algebraic balances for O and OH and retain HO₂ as a dynamic species during above-crossover ignition. |
| [1] and [3] | 2 | 0.98 | Both use computational singular perturbation to judge whether a species can be eliminated, and reference [1] specifically screens out fast relaxation caused by partial equilibrium. |
| [10] and [11] | 2 | 0.98 | Both compare two-step models with detailed chemistry to assess flame behavior and stability in rich premixed hydrogen–air mixtures. |
| [5] and [2] | 2 | 0.97 | Both test whether chemistry relaxes faster than transport and compare reconstructed radical profiles with transported profiles across a planar flame. |
| [9] and [10] | 2 | 0.96 | Both use coupled steady-state balances for O, OH, and HO₂, with reference [9] solving for OH and HO₂ together before recovering O. |
| [10] and [5] | 2 | 0.94 | Both use coupled steady-state balances for O, OH, and HO₂, and reference [5] also checks the reconstructed concentrations against transported radical profiles. |
| [9] and [2] | 2 | 0.94 | Both test whether chemistry relaxes faster than local transport before imposing algebraic constraints, using species times in reference [9] and mode times in reference [2]. |

## RW critique

98/100. The review explains when O, OH and HO₂ relax fast enough for QSS, identifies where accuracy deteriorates across temperatures, flame regions and mixture compositions, and shows how to solve and test their coupled balances.
