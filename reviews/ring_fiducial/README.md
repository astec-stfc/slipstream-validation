# ring fiducial review

Does the RF of Slipstream's ring tracker refer its phase to the bunch as elegant does, and do RF phase and voltage errors move the
bunch as in elegant? A ring of eight FODO cells with sector bends and one RF cavity at the end of the line, a bunch of 400
particles, 60 turns. elegant tracks it with `RFCA` and `FIDUCIAL="tmean"` (the phase is fixed to the mean arrival time of the bunch
at the cavity on the first pass). Slipstream's `NativeTracker` does the same with `fiducialize()` and `fiducial=`, once with the RF
as one kick per turn (`rf="lumped"`, the default) and once with the cavity in the line (`rf="per_element"`). Slipstream's issue 22
asked for this comparison; it found the lumped-kick error of Slipstream issue 86.

```bash
SSV_SLIPSTREAM=../slipstream pytest reviews/ring_fiducial       # about 2 minutes on a CPU; needs no elegant
python reviews/ring_fiducial/ring_generate.py TAG               # needs elegant: writes evidence/TAG/elegant.json
```

The gate compares Slipstream with a frozen table, `evidence/2026-12-06_R1/elegant.json` (elegant 2026.3.0), so it runs in CI
without elegant. The table holds the 400 particles of each bunch (so numpy's random stream does not matter) and, per case and turn,
the mean and standard deviation of the arrival time and of delta. One more test runs one case through an installed elegant and
checks that the table is what it gives; it skips with a message when elegant is not found (`BENCH_ELEGANT_EXE` or the PATH). A
different elegant that gives different numbers fails that test, and the new numbers get a new `TAG`: the files of a tag are never
edited.

## Cases

Ring: 41.6 m, 100 MeV/c, momentum compaction 0.24, harmonic 10, 100 kV, phase 180 degrees (above transition, no energy gain for the
reference particle), no radiation, float64 on the CPU. Slipstream's lattice importer has no repeat count yet (slipstream issue 32),
so its lattice file lists the eight cells.

| Bunch | mean delta | mean arrival time |
| --- | --- | --- |
| momentum offset | 1.5e-3 | 0 |
| time offset | 0 | 30 ps |
| both | 1.5e-3 | 30 ps |

Each bunch with no RF error, with a phase error of +3 degrees, and with a voltage error of -10 kV (as `SampledError` values in
Slipstream, as element attributes in elegant), in both RF models: 18 gates. The bunch starts with its offset, and the fiducial
pass is made with that bunch: the cavity then sees the centroid at the phase it is set to, and oscillates around the synchronous
phase from there.

## Gates

Largest absolute difference over the 60 turns. All limits are ratchets, set on 6 December 2026 at about 3 times the largest
difference measured.

| Quantity | Limit | Measured, lumped | Measured, per element |
| --- | --- | --- | --- |
| mean arrival time [s] | 1.6e-12 | 5.4e-13 | 5.3e-13 |
| mean delta | 4e-6 | 1.2e-6 | 1.0e-6 |
| standard deviation of the arrival time [s] | 4e-13 | 1.4e-13 | 1.4e-13 |
| standard deviation of delta | 1e-6 | 2.8e-7 | 2.4e-7 |

What is left is the transport alone. With a negligible voltage the mean arrival time of the bunch differs by 8e-13 s after 60 turns
(a path length of 0.2 mm), which the cavity turns into energy. It is the same unexplained difference as in the alignment review
(5e-9 m and 2e-8 in slope for a bend with no error) and not an RF effect. Without a fiducial the differences are 1.8e-4 in mean
delta and 1e-10 s, 40 to 60 times the limits: elegant fiducialises and Slipstream's default does not, which is a convention and
not a fault.

## Known failures

For a Slipstream without the fix of [slipstream#86](https://github.com/astec-stfc/slipstream/issues/86) the nine lumped rows are
strict `xfail`: the lumped kick subtracts a radiation-loss baseline that follows the fiducial and the RF errors, so a fiducial has
almost no effect and a phase error is cancelled (delta off by 2e-4 to 3e-4 after 60 turns). The mark follows the code under test
(a probe of the kick of a phase error), because the nightly runs `develop` and `main`. Remove it once `main` has the fix.

## Not compared

- A cavity in the middle of the ring: the lumped model applies the RF at the end of the turn, and so does the cavity of this
  lattice.
- Radiation and the loss per turn `U0`: Slipstream's unit test (`tests/test_ring_rf_reference.py`) checks the closed form with a
  loss; elegant has no ring-average loss to compare with.
- A frequency error, and `CHANGE_P0`.
