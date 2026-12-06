# alignment review

Do the `DX`, `DY` and `TILT` errors of quadrupoles, sextupoles, octupoles and bends move the beam as in elegant? A drift, one
element with an alignment error, and a drift: five particles through Slipstream's `LinacTracker`, compared with elegant's WATCH
output after the element and after the last drift. Slipstream's issue 22 asked for this comparison; it found the displaced-bend
error of Slipstream issue 84.

```bash
SSV_SLIPSTREAM=../slipstream pytest reviews/alignment          # about 20 s on a CPU; needs no elegant
python reviews/alignment/generate.py TAG                       # needs elegant: writes evidence/TAG/elegant.json
```

The gate compares Slipstream with a frozen table, `evidence/2026-12-06_A1/elegant.json` (elegant 2026.3.0), so it runs in CI
without elegant. One more test runs two of the cases through an installed elegant and checks that the table is what it gives; it
skips with a message when elegant is not found (`BENCH_ELEGANT_EXE` or the PATH). A different elegant that gives different numbers
fails that test, and the new numbers get a new `TAG`: the files of a tag are never edited.

## Cases

Seven elements, each with `DX = 1 mm`, `DY = -0.5 mm`, `TILT = 0.02`, and `DX` with `DY`, and without an error as the baseline:
quadrupole, sextupole, octupole, a sector bend, a rectangular bend with edge focusing, a combined-function bend (`K1 = 1.5`) and a
0.4 rad bend. 100 MeV/c, 200 kicks, float64 on the CPU. The elegant lattice carries the errors as element attributes. Slipstream's
lattice importer does not read them for these elements (it warns), so they are added as `SampledError` values, as in an error
study.

## Gates

Largest absolute difference over the five particles. All limits are ratchets, set on 6 December 2026 at 3 times the largest
difference measured for the family.

| Quantity | Straight elements | Bends | Measured, straight | Measured, bends |
| --- | --- | --- | --- | --- |
| x and y [m] | 1e-9 | 2.5e-7 | 2.7e-10 | 8.0e-8 |
| x' and y' | 1e-9 | 2.5e-7 | 3.4e-10 | 8.4e-8 |
| delta | 1e-12 | 1e-12 | 2.2e-16 | 2.2e-16 |
| arrival times relative to the first particle [s] | 1e-18 | 1e-18 | 1.6e-21 | 6.1e-20 |
| change of the mean arrival time made by the alignment [s] | 1e-15 | 1e-15 | 4.1e-22 | 6.1e-20 |

The last row is the one that sees the time of flight of a displaced bend. The limit is far above round-off and below the error of
Slipstream issue 84 (3e-13 s for `DX = 1 mm` at 0.1 rad).

For bends, elegant and Slipstream also differ by 5e-9 m and 2e-8 in slope at 0.1 rad and by 2e-8 m and 8e-8 at 0.4 rad with no
alignment error. This is not an alignment effect and has no explanation yet. A lab-frame calculation (uniform field in a
rigid-body-moved wedge, `tests/test_bend_alignment.py` in Slipstream) agrees with Slipstream's sector bend to 1e-15.

## Limits

- A bend that is displaced and rolled is not compared. For it elegant's default method (`MALIGN_METHOD = 0`) adds the offset to the
  exit frame without the roll, and differs from the rigid-body geometry by about `DX * angle**2 / 2` (6e-6 m for `DX = 1 mm`,
  0.2 rad, roll 0.3). Slipstream agrees with the lab-frame calculation there; that test is in the Slipstream repository.
- `TILT` of a bend rolls the downstream frame too, in both codes. A dipole roll error in the sense of elegant's `ETILT`, which keeps
  the downstream frame, is not modelled by Slipstream and is not compared.
- Pitch, yaw and `DZ` are not modelled by Slipstream.

## Known failures

For a Slipstream without the fix of [slipstream#84](https://github.com/astec-stfc/slipstream/issues/84) the bend rows with `DX`
are strict `xfail`: x is off by `DX * angle**2 / 2` and the time of flight by `DX * sin(angle)`. The mark follows the code under
test (it looks for `elements._bend_exit_drift`), because the nightly runs `develop` and `main`. Remove it once `main` has the fix.
