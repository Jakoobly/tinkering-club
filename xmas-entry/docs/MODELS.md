# Development experiments

The released labels were stratified into 360 development cases and 120 reserved cases using seed `20261210`. The two sets of five folds are recorded in [the fixed split](../data/validation_split.csv). Each prediction used for model comparison was made without its label in training. Tuning was repeated inside each outer training set. These comparisons preceded the holdout evaluation and the refit on all 480 labels.

| Forecast | Primary Brier ↓ | Repeat Brier ↓ |
| --- | ---: | ---: |
| Straight-line reference | 0.98316 | 0.98316 |
| Position only | 0.29801 | 0.29640 |
| Motion only | 0.72466 | 0.72437 |
| Geometry with straight-line features | 0.28660 | 0.28020 |
| Local position and heading | 0.26153 | 0.26270 |
| Local position, heading and curved routes | 0.23995 | 0.24223 |
| Selected fixed settings | **0.23849** | **0.23760** |

With the selected settings, neighbours are weighted with scales of 2 km for position, 0.45 for heading and 0.65 for simulated outcome frequencies. The prior has the weight of three fully matching neighbours. A separate travel-time term in the neighbour weights gave nearly identical results, and mixing in straight-line probabilities increased error.

### Additional candidates

| Model | Primary Brier ↓ | Repeat Brier ↓ |
| --- | ---: | ---: |
| Current spatial model | 0.23849 | 0.23760 |
| `graph` · propagation across radar neighbours | 0.24447 | 0.24499 |
| `boosted` · shallow correction trees | 0.25576 | 0.25262 |
| `transport` · stochastic curved paths | **0.23542** | **0.23597** |

These are nested development comparisons. The graph spreads known outcomes through neighbouring radar points while retaining a multinomial prior. The boosted model learns threshold-based corrections to the prior. The transport model traces 64 curved paths per sleigh with varying speed and wind offsets, using paired draws with seed `20261211`. It uses the resulting contact probabilities, travel times and clearances in the local forecast. With the fixed command-line settings, transport scored 0.23427 and 0.23492. Its nested paired difference from the spatial model was −0.00307, with a 95% bootstrap interval of [−0.00904, 0.00250]. The spatial model remains the default.

## Reproduce the final evaluation

Run these commands from the repository root with NumPy and SciPy installed. To redraw the submission map, install Matplotlib and run the last command inside `xmas-entry`.

```powershell
python -B xmas-entry/predict.py --data aidaho_xmas26/data --model straight --output straight-holdout.csv
python -B xmas-entry/predict.py --data aidaho_xmas26/data --development-only --output spatial-holdout.csv
Push-Location xmas-entry
python -B -m validation.holdout --straight ../straight-holdout.csv --spatial ../spatial-holdout.csv
python -B -m validation.forecast_map --straight ../straight-holdout.csv
Pop-Location
```

The map uses the refitted `predictions.csv` in the entry folder. Its three examples are selected from sleighs without released outcomes.

## Trajectory and arrival refinements

| Model | Primary development Brier ↓ | Repeat development Brier ↓ |
| --- | ---: | ---: |
| Submitted spatial model, fixed | 0.23849 | 0.23760 |
| Stochastic transport, fixed | 0.23427 | 0.23492 |
| Projected trajectories, nested | 0.23324 | 0.23450 |
| Separate arrival and destination, nested | 0.23476 | 0.23292 |

`track` adds the positions predicted after three and seven minutes to the neighbour comparison. `split-arrival` estimates whether a sleigh will arrive, then estimates its destination conditional on arrival. Run `python -B -m validation.refinements` from `xmas-entry` to reproduce the comparison. Both models are available via `predict.py --model`.

The paired primary-development difference for the nested trajectory candidate versus the submitted model is −0.00525 with a 95% bootstrap interval of [−0.01014, −0.00096]. The two fold assignments reuse the same 360 cases. The separate replacement candidate freezes `track` with a 5 km scale for projected positions before scoring it on the previously used 120-case benchmark. Its fixed development scores were 0.23251 and 0.23398.

The frozen trajectory model scored 0.22379722 on the reused benchmark, compared with 0.22344928 for the first entry. The candidate ZIP uses the model refitted on all 480 labels and passed the official offline checker. [Archived submissions](../submissions/README.md)

## Echo-conditioned motion ensemble

`echo-ensemble` estimates per-sleigh speed and persistent turning from its measured echo. It simulates 32 paths in each of three fleet velocity fields. These are a kernel average, a locally affine fit, and a locally affine fit with a correction for the echo lag. The model combines route summaries with a multinomial forecast and route-weighted neighbours.

The candidate was frozen before scoring the reused 120-case benchmark. It uses seed `20261212`, a multinomial penalty of 0.15, a 1.5 km neighbour bandwidth, and a prior weight of one fully matching neighbour. With these settings the development Brier scores were **0.22527 and 0.22830**, compared with **0.23849 and 0.23760** for v1. The paired differences (candidate minus v1) were −0.01322 [−0.02451, −0.00229] and −0.00930 [−0.02007, 0.00122]. The intervals use a paired 95% bootstrap. The fold assignments reuse the same 360 labels and the settings were chosen from development comparisons.

Run `python -B -m validation.latent` from `xmas-entry` to reproduce the comparison. The script also compares local changes in the speed and turn prior, persistent wind, direct Brier calibration, and residual correction.

The frozen echo ensemble scored **0.23773389** on the reused benchmark. The result did not agree with the advantage on development data, so it remains experimental.

## Time-varying motion and shared destination model

`spline-competing` fits a globally smooth bicubic velocity field. It simulates time-varying speed and turn deviations, then fits a model that shares coefficients across the three zones. The chosen configuration uses seed `20261213`, mean-reversion times of 14 and 8 minutes, penalty 0.10, and a 1.5 km neighbour bandwidth. The heading used for neighbour selection is 25% radar measurement and 75% spline velocity.

The configuration was fixed before scoring the reused benchmark. The fixed development scores were **0.22685 and 0.23029**. Nested tuning across the denoised-heading variants scored 0.22726 and 0.23077. Run `python -B -m validation.dynamic` from `xmas-entry` to reproduce the development comparisons.

The frozen spline model scored **0.22092177** on the reused benchmark versus **0.22344928** for v1. The paired difference was −0.00253 with a 95% bootstrap interval of [−0.01718, 0.01101]. The fixed development improvements were 0.01164 and 0.00731. This is the first candidate in this round with lower observed loss in all three comparisons. [Archived submissions](../submissions/README.md)
