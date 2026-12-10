Use the skill `literature-cluster-orchestrator` (.cursor/skills/literature-cluster-orchestrator/SKILL.md).

Run the full multi-agent protocol (partition → worker findings → cross-judgments → orchestrator clusters + Related Work) for this staged literature job.

## Research question
What criteria justify the quasi-steady-state approximation for the radicals O, OH, and HO₂ when reducing hydrogen combustion mechanisms? Over which temperature ranges, in which flame regions, and at which mixture compositions does this approximation lose accuracy? What methods can account for coupling among the quasi-steady-state radical balances and quantify errors in the reconstructed radical concentrations?

## Staged inputs (already selected by the user)
- Papers JSON: `C:\Users\user\Documents\tree\AI_for_research_2026\koi-structure\literature\2a34acefb429fe73_20261210T152540\input.json`
- Output directory: `C:\Users\user\Documents\tree\AI_for_research_2026\koi-structure\literature\2a34acefb429fe73_20261210T152540/`
- run_id: `2a34acefb429fe73_20261210T152540`
- query_hash: `2a34acefb429fe73` (question fingerprint only — not the directory name)

## Selected papers (12)
1. Comprehensive H<sub>2</sub> /O<sub>2</sub> kinetic model for high‐pressure combustion
   2012 · Michael P. Burke, Marcos Chaos, Yiguang Ju, Frederick L. Dryer, Stephen J. Klippenstein
   https://doi.org/10.1002/kin.20603
2. A criterion based on computational singular perturbation for the identification of quasi steady state species: A reduced mechanism for methane oxidation with NO chemistry
   2008 · Tianfeng Lu, Chung K. Law
   https://doi.org/10.1016/j.combustflame.2008.04.025
3. The CSP method for simplifying kinetics
   1994 · S. H. Lam, D. A. Goussis
   https://doi.org/10.1002/kin.550260408
4. Recent advances in understanding of flammability characteristics of hydrogen
   2014 · Antonio L. Sánchez, Forman A. Williams
   https://doi.org/10.1016/j.pecs.2013.10.002
5. Analysing the stability of premixed rich hydrogen–air flame with the use of two-step models
   2013 · Vladimir V. Gubernov, Andrei V. Kolobov, Andrei A. Polezhaev, Harvinder S. Sidhu
   https://doi.org/10.1016/j.combustflame.2013.01.021
6. Investigation of rich hydrogen–air deflagrations in models with detailed and reduced kinetic mechanisms
   2016 · V.V. Gubernov, A.V. Kolobov, V. Bykov, U. Maas
   https://doi.org/10.1016/j.combustflame.2016.03.017
7. Premixed hydrogenoxygen flames. Part I: Flame structure near the flammability limits
   1993 · Longting He, Paul Clavin
   https://doi.org/10.1016/0010-2180(93)90140-X
8. Asymptotic analyses of stoichiometric and lean hydrogen-air flames
   1994 · K. Seshadri, N. Peters, F.A. Williams
   https://doi.org/10.1016/0010-2180(94)90108-2
9. One-step reduced kinetics for lean hydrogen–air deflagration
   2009 · D. Fernández-Galisteo, A.L. Sánchez, A. Liñán, F.A. Williams
   https://doi.org/10.1016/j.combustflame.2008.10.009
10. Four-step and three-step systematically reduced chemistry for wide-range H2–air combustion problems
   2013 · Pierre Boivin, Antonio L. Sánchez, Forman A. Williams
   https://doi.org/10.1016/j.combustflame.2012.09.014
11. An explicit reduced mechanism for H 2 –air combustion
   2011 · P. Boivin, C. Jiménez, A.L. Sánchez, F.A. Williams
   https://doi.org/10.1016/j.proci.2010.05.002
12. Mathematically reduced reaction mechanisms applied to adiabatic flat hydrogen/air flames
   1995 · R.L.G.M. Eggels, L.P.H. De Goey
   https://doi.org/10.1016/0010-2180(94)00108-5

## Required outputs (write under the output directory)
Follow the skill storage contract exactly:
- `input.json` is already written — read papers + abstracts from it (fetch PDF/HTML text when useful)
- `workers/wXX_findings.json`, `workers/wXX_judgments.json`
- `findings.json`, `similarity.json`
- `related_work.draft.md`, then critic→revise → `related_work.md`, `rw_critique.json`, `report.md`
- In `report.md` / cluster UI: each paper under a cluster must show **TLDR**, **answer to the question**, and **quotes** (from findings)
- `index.json` (machine-readable manifest for the UI; include both `run_id` and `query_hash`)
- Upsert this run into `../index.json` keyed by **`run_id` only** (never replace other history rows that share the same question / query_hash)

Do not invent paper titles. Every selected paper must land in a primary cluster.
Related Work must be continuous survey prose with contrast across groups
(`[1, 2, 3]` vs `[4, 5]`), never one paragraph/heading per cluster.
After the draft Related Work, run the RW Critic (does it answer the research question?)
and revise from the comments (up to 2 rounds) before finalizing `report.md`.
When finished, leave `report.md` ready for the Literature page to poll and render.
