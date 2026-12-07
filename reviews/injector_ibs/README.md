# Injector IBS review

The runner measures matched IBS-off/on injector beams at a fixed laboratory screen plane for
[Slipstream issue #24](https://github.com/astec-stfc/slipstream/issues/24). It uses Slipstream's public
`Injector` and collision settings, without the private workbench or an external tracking executable.
The real CLARA machine, source and field files are supplied locally; they are not bundled here.

## Run one numerical setting

Set `SSV_SLIPSTREAM` to the checkout under test and put this repository's `src` on `PYTHONPATH`.
On Windows set `CXX=clang-cl` before compiled tracking. For example, with paths supplied locally:

```bash
python reviews/injector_ibs/ibs_study.py injector.yaml --output results/ibs-study/line-base \
  --particles 2048 --plane-m 3.37147 --generator generator.in --sequence sobol \
  --cell-size-m 1e-4 1e-4 1e-4 --max-impact-parameter-m 2.5e-5 \
  --mesh fixed --nr 32 --nz 64 --slice-half-width-m 1.5e-3 --n-slices 21 \
  --seeds 17 18 19 --model nanbu --backend warp --device cuda --compile
```

CPU tracking uses `--device cpu --backend torch` without `--compile`. `--backend` selects the
collision pair kernel independently of the field pusher. Compiled CUDA tracking uses the optional
Warp field/space-charge kernels when available, otherwise compiled Torch; CPU tracking is eager.
The recorded field backend and each on-run's collision backend identify those paths separately.
`--coulomb-log 0` gives a zero-collision control: enabling IBS should then retain the off-run
transport within floating-point precision. A supplied fixed log overrides the automatic impact
cutoff calculation and must be reported as a separate model setting.
The CUDA CLI caps the Torch allocator at 60% and rejects a run with less than 1 GiB free before
tracking. This cap excludes Warp/driver allocations: start with the bounded pilot and keep particle
counts and mesh sizes within the host's memory budget.

Each invocation creates a **new** directory, with `study.json` and one compressed screen-particle
file per off/on run. An existing directory is rejected. JSON records source/field hashes, source
and collision seeds, actual initial-particle hashes, code revisions/dirty flags, worker hash,
package versions, settings, actual time-step extrema, endpoints and collision diagnostics.
File identities use basenames and hashes rather than host paths. Keep raw arrays in `results/`;
only compact evidence from a named campaign is archived for review.

## Definitions and checks

All measurements use the first forward crossing of the same plane, without drifting snapshots
from different stopping positions. Neutral reference probes are excluded; the study requires
equal signed macro charges and rejects an incomplete screen. It records surviving populations,
charge and particles outside the slice window instead of silently dropping them from the account.
The exact same initial particle/charge/emission-time hash is required for off and every on run.

Slices use fixed, symmetric, late-positive `c*(t - mean(t_off))` edges. The off-run clock is shared
by every on run, so a centroid shift is retained. Raw population RMS energy spread and residual
RMS after a within-slice linear energy/time fit are distinct outputs. Sparse bins return missing
values, not zero spreads. Normalized transverse emittances use kinetic `u_x/c` and `u_y/c`, in
metres; they are not canonical emittances inside a solenoid and must be labelled accordingly.

On-minus-off means and sample standard errors vary only the collision seed. They condition on
one source realization and are not uncertainties of the source model or an external measurement.
One collision seed has no estimated standard error. Actual CPU screen-array and moment replay,
shared-clock binning, analytic population moments, missing-bin behavior and source-mismatch
rejection are exercised by `tests/test_injector_ibs_study.py` (marker `slipstream`).

## Resolution and model sensitivity

`--nr` and `--nz` overrides require **cylindrical fixed meshes**; adaptive meshes select dimensions
from other controls and would ignore these values. In a fixed mesh `nr` changes radial resolution,
while `nz` changes the region without cathode images. Image-region longitudinal dimensions use
Slipstream's internal image-resolution reference and buckets, which are recorded separately.
A scan of `nz` alone does not establish image-region longitudinal convergence.

`--time-scale 0.5` halves the initial and adaptive time steps and doubles emission-window steps;
it also halves adaptive floor, ceiling and safety settings. Record the resulting step extrema.
For numerical cell refinement, keep the maximum physical impact parameter fixed and no larger
than the smallest transverse collision cell. Scan the cutoff separately as a model sensitivity,
checking its consistency with the field solver's unresolved spatial scale.

The first full-line CLARA screening campaign uses the example setting above and seeds 17, 18, 19.
It changes one setting at a time: 4096 particles; half-sized collision cells; half time steps;
or a 64 by 128 field mesh. Model/backend checks use Takizuka-Abe and Torch pairs at the base
setting. The cutoff check halves `bmax` and is reported separately from numerical convergence.

Before these scans, the exploratory targets are 1% changes in each central-slice dechirped total
spread and 10% changes in its IBS-induced increment. Compare matched collision-seed differences;
the absolute mean difference plus three sample standard errors must fit inside the relevant
target, so high noise cannot count as convergence. Missing slices, fewer than three seeds or
an unresolved increment do not pass that assessment. Both compared increments must have mean
magnitude greater than three collision-seed standard errors to count as resolved. These are
screening rules and do not assign a formal confidence level with three seeds.
These are numerical study targets, not
external-reference tolerances or a claim that the whole machine is converged. Further joint
refinement, independent source realizations and the image-region resolution still need checking.

The portable assessor reads the named `line-base`, `line-particles`, `line-cells`, `line-time`,
`line-mesh`, `line-model`, `line-backend`, `line-cutoff` and `line-joint` directories:

```bash
python reviews/injector_ibs/ibs_screening.py results/ibs-study
```

It rejects changed physical inputs/cutoffs as numerical refinement and marks the matrix
incomplete if any required case lacks finite central measurements or three seeds. Its
`numerical_targets_met` flag concerns the declared screening targets; `convergence_state`
remains `not_established` because source-realization, image-grid and external-reference
checks remain open. `--output NEW.json` writes a new assessment file without overwriting
evidence. The assessment records its own source hash. Its independent uncertainty and
incomplete-data checks run under the `tier0` marker in `tests/test_injector_ibs_screening.py`.

## External reference status

No matched E-XFEL input deck or 21 m ASTRA distribution from
[FEL2022 WEP14](https://epaper.kek.jp/fel2022/pdf/WEP14.pdf) is available in this repository.
CLARA is a separate machine and its settings are not tuned to the paper's energy spread.
`validation_state` remains `not_assessed`: neither a completed run nor the synthetic tests
establish external agreement or real-machine convergence.

A further independent comparison is described by Lucas et al.,
[Scientific Reports 16, 2629 (2026)](https://doi.org/10.1038/s41598-026-36558-3).
Its supporting data are available from the authors on request; no matched input dataset
from that study is included here either.

[Desire et al., IPAC2025 WEPS042](https://proceedings.jacow.org/ipac2025/pdf/WEPS042.pdf)
also compare RF-Track with the WEP14 drift using the same supplied particle distribution.
They identify differences in slice-spread definitions and use spline dechirping plus the
central 10% of particles for their own observable. The fixed-bin linear residual RMS here
is a different definition and cannot be substituted in that numerical comparison.

The model remains limited to equal-weight, weakly coupled classical particles with
nonrelativistic thermal pair motion. Maximum angular variance, pair thermal speed and the
unpaired-particle fraction must accompany results. Strong coupling, cathode disorder-induced
heating, quantum corrections and relativistic thermal collision rates remain outside its scope.

## Screening campaign: 2026-12-07_R1

The [archived assessment](evidence/2026-12-07_R1/assessment.json) records all nine settings and 36 full-line runs.
All requested charged particles crossed the 3.37147 m observation plane. The source is the 20 pC CLARA
generator, Sobol sequence with source seed 0, and collision seeds 17, 18, 19. Tracking uses CUDA float64
with Warp fields; the `backend` row changes only the pair kernel to Torch. The tested Slipstream commit
is `85cb634`; the frozen worker is validation commit `af332c8` (hash recorded in every case).

Central slice: fixed relative arrival coordinate within approximately +/-71.4 micrometres.
All spreads below are population residual RMS after a within-slice linear energy/time fit, in eV.
Errors are sample standard errors over collision seeds, conditional on one source realization.
The unpaired fraction is the maximum across seeds of accumulated unpaired/eligible particle calls.

| Setting | Particles | Off | Mean on | On-minus-off | Maximum unpaired fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 2048 | 209.79 | 370.72 | 160.93 +/- 9.27 | 32.7% |
| Double particles | 4096 | 204.96 | 347.20 | 142.24 +/- 1.84 | 19.0% |
| Half collision-cell lengths | 2048 | 209.79 | 467.93 | 258.14 +/- 17.96 | 75.2% |
| Half time steps | 2048 | 206.81 | 362.29 | 155.47 +/- 9.65 | 32.7% |
| Field mesh 64 by 128 | 2048 | 240.93 | 375.54 | 134.61 +/- 4.33 | 34.4% |
| Takizuka-Abe | 2048 | 209.79 | 371.90 | 162.11 +/- 2.60 | 32.7% |
| Torch pairs | 2048 | 209.79 | 370.72 | 160.93 +/- 9.27 | 32.7% |
| Half physical cutoff | 2048 | 209.79 | 369.29 | 159.49 +/- 2.74 | 32.7% |
| Joint finer setting | 4096 | 216.32 | 415.18 | 198.8596 +/- 0.0046 | 66.5% |

None of the numerical refinement comparisons meets both declared screening targets.
The cell and field-mesh sensitivities remain substantial; a completed run is not a converged prediction.
The cutoff row changes the physical model and is not judged as numerical refinement.
Takizuka-Abe and Nanbu agree at the base setting within the collision-seed spread.
Torch and Warp pair kernels give the same mean increment to 2e-9 eV at the base setting;
the [particle comparison](evidence/2026-12-07_R1/backend-parity.json) records absolute differences
and raw snapshot hashes. Maximum transverse position differences are 2.1e-15 m.

The [zero-collision control](evidence/2026-12-07_R1/null-control/study.json) uses the joint settings
with `--coulomb-log 0` and collision seed 17. Its central spread differs from IBS off by
4.78e-09 eV, with zero selected collision pairs.
This control uses the CLI at the validation commit recorded in its provenance.

The next numerical study needs more particles together with smaller collision cells and finer fields,
an image-region longitudinal refinement and independent source draws. Matched external inputs and
observable definitions are still required for the external comparison. Slipstream issue #24 remains open.
