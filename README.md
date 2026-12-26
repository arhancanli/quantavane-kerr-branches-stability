# Stability and thermodynamics of black holes that branch off Kerr in quadratic gravity

**Arhan Canli** (Quantavane). Preprint, 26 December 2026, version 1.2: `paper/main.tex`, `paper/main.pdf`. Not peer reviewed.

## The question
Quadratic gravity, γR − αC² + βR², contains a massive spin-2 field of mass m besides the graviton. At a certain value of mM, the threshold, a second family of rotating black holes branches off the Kerr family ([first paper](https://github.com/arhancanli/quantavane-black-holes-branching-off-kerr)). Which of the two holes has more entropy, and which one is stable?

## What was known
- **Without rotation, in numbers.** **H. Lü, A. Perkins, C. N. Pope, K. S. Stelle** ([arXiv:1502.01028](https://arxiv.org/abs/1502.01028)) compared entropy and free energy of the second static family with Schwarzschild below the crossing mass, **K. Goldstein, J. J. Mashiyane** ([arXiv:1703.02803](https://arxiv.org/abs/1703.02803)) on both sides. **Lü, Perkins, Pope, Stelle** ([arXiv:1704.05493](https://arxiv.org/abs/1704.05493)) suggested that the two families exchange their stability, and **A. Held, J. Zhang** ([arXiv:2209.01867](https://arxiv.org/abs/2209.01867)) found this for the spherical mode. **A. Bonanno, S. Silveravalle** ([arXiv:2409.16690](https://arxiv.org/abs/2409.16690)) followed the mode in time on both families.
- **Kerr.** **R. Monteiro, M. J. Perry, J. E. Santos** ([arXiv:0903.3256](https://arxiv.org/abs/0903.3256), [arXiv:0905.2334](https://arxiv.org/abs/0905.2334)) related the negative mode of the Kerr instanton to the heat capacity at fixed angular velocity. **O. J. C. Dias, G. Lingetti, P. Pani, J. E. Santos** ([arXiv:2304.01265](https://arxiv.org/abs/2304.01265)) described thresholds as places where other holes begin. **R. Brito, V. Cardoso, P. Pani** ([arXiv:1304.6725](https://arxiv.org/abs/1304.6725)) studied the instability of Schwarzschild and Kerr for a massive spin-2 field. **W. E. East, N. Siemonsen** ([arXiv:2309.05096](https://arxiv.org/abs/2309.05096)) computed the axisymmetric instability of Kerr and followed it in the full equations.
- **Methods.** Entropy and stability: **S. Hollands, R. M. Wald** ([arXiv:1201.0463](https://arxiv.org/abs/1201.0463)). Modes that are smooth at the horizon: **A. Vasy** ([arXiv:1012.4391](https://arxiv.org/abs/1012.4391)), **C. M. Warnick** ([arXiv:1306.5760](https://arxiv.org/abs/1306.5760)).

## The result
All statements about the second family, except number 5, are for holes close to the threshold.
1. **One threshold.** For |a|/M ≤ 1 − 1/24000 Kerr has exactly one threshold with the symmetries of the Kerr metric (by our [paper on the number of thresholds](https://github.com/arhancanli/quantavane-kerr-number-of-thresholds); above 2/5 with computer assistance). For small spin the branch crosses it, and up to 1 − 1/24000 it does so at all but finitely many spins: then there are holes of the branch on both sides.
2. **Free energy and entropy.** At the same temperature and angular velocity the branch hole has the lower free energy if it is heavier than the hole at the threshold, and the higher one if it is lighter. This holds at every spin on the analytic curve of simple thresholds that begins at Schwarzschild. The curve reaches beyond |a|/M = 1 − 1/24000. How close to the threshold one has to be depends on the spin. Where the branch crosses, it has more entropy than Kerr at the same mass and spin above the threshold mass, and less below it.
3. **Kerr at every spin.** If mM is below the smallest threshold, Kerr has a growing axisymmetric mode with a real rate. In numbers this instability was known (Brito, Cardoso, Pani; East, Siemonsen); this is a proof. The smallest threshold is above mM = 2/11 at every spin, so this holds in particular for mM ≤ 2/11.
4. **Exchange of stability.** For spins up to a first exceptional one, which is not known explicitly, exactly one of the two holes with the same mass and spin has a growing axisymmetric, reflection symmetric mode with a small real rate. **It is the hole with the larger entropy.** In general relativity one expects the opposite. It is no contradiction here: the massive field is a ghost, its kinetic term has the wrong sign. The other hole is not shown to be stable; it may have other growing modes. At all but finitely many spins up to 1 − 1/24000 we show less: Kerr has such a mode on exactly one side of the threshold, and the branch hole has none on this side and at most one on the other.
5. **Slow rotation.** The static second holes remain unstable if they are set into slow rotation. How slow depends on the radius, and a discrete set of radii is left out.
6. **In numbers only:** the direction of the branch reverses at a/M = 0.75631(1), mM = 0.6275. Two independent programs, no error bounds.

Parts of 1 and 2, and all of 4 and 5, use computer-assisted theorems of our other preprints. The paper says where. The Fredholm theory for modes that are smooth at the future horizon is written out with proof.

## What is not shown
- Anything about the further thresholds, which exist for 0 < 1 − |a|/M ≤ 1/25000 ([paper on the number of thresholds](https://github.com/arhancanli/quantavane-kerr-number-of-thresholds)). The results above on free energy and entropy belong to the curve of thresholds that begins at Schwarzschild, not to the further ones.
- Explicit bounds for "small" and "close".
- Exchange of stability at large spin. The proof ends at the first spin at which one of two functions vanishes. In numbers this is not later than a/M = 0.7563, where the branch reverses.
- Which spins are the finitely many exceptions, and how many there are.
- Modes that are not axisymmetric, in particular superradiant ones.
- What an unstable hole turns into.
- That nature uses this theory.
- The search for earlier work has gaps; they are listed in the paper. There is no statement of priority.

## Changes in version 1.2
Theorems 1 to 5 of the paper and their proofs are unchanged. Added: Theorem 6 on spins up to 1 − 1/24000, the explicit range mM ≤ 2/11, and a remark that the size of the neighbourhoods is not uniform in the spin. Version 1.1 gave the range with exactly one threshold as |a|/M ≤ 1/2.

## Programs
Python 3 with NumPy, floating point, no error bounds; about two minutes, one minute, and ten seconds:

    cd programs
    ./run_and_check.sh python3 branch_direction.py
    ./run_and_check.sh python3 branch_direction_second.py
    ./run_and_check.sh python3 kerr_thresholds.py

| a/M | 0 | 0.1980 | 0.5505 | 0.8000 | 0.8824 | 0.9396 | 0.9756 |
|---|---|---|---|---|---|---|---|
| m M at the threshold | 0.438081 | 0.446156 | 0.514171 | 0.670246 | 0.795524 | 0.966504 | 1.203008 |
| c₃/N^(3/2) | −0.3576 | −0.3474 | −0.2441 | +0.1171 | +0.5482 | +1.3765 | +3.097 |

c₃/N^(3/2) decides the direction of the branch. The two programs share no code, basis, frame or formula for c₃. At spin 0 both are tested against rigorous values. Each has a control with a deliberate mistake that has to be rejected. Two earlier settings of a basis parameter in the second program failed checks at spin 0; the paper gives the reason and the test of the present setting. The third program is the one of the first paper; `branch_direction.py` uses it. The theorems do not use the programs.

## How it was made
AI tools were used for assistance in all parts of this work: finding and writing the proofs, the programs, the literature search, the internal checks and the text. The author takes responsibility for the content. Nobody outside the project has checked it.

## License
Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
