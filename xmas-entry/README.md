# Lost in the Snow · Spatial forecast

The bright dot marks the sleigh's current position. I fitted a shared radar lag of **1.33179 minutes** to the bright-minus-echo displacement and the known velocities of 24 test flights. Dividing the displacement by this lag estimates velocity. The median two-dimensional residual on the test flights was 0.53778 km.

The spatial model smooths the estimated velocity field across all 6,000 radar positions. It traces seven plausible curved paths per sleigh in half-minute steps, varying smoothing bandwidth, echo-lag correction, and how much of the measured initial motion persists. Each segment is checked for first contact with a delivery circle. Contact fractions, travel times, clearances, and deviations from local motion feed a regularized multinomial model. Its forecast is combined with labelled outcomes from nearby sleighs, weighted by position, heading, and similarity of simulated routes. Starts inside a delivery circle are certain arrivals at minute zero.

The straight-line reference instead extrapolates constant velocity for 30 minutes. It estimates uncertainty using 2,048 Gaussian velocity draws in antithetic pairs, with four times the test-flight residual standard deviations and seed `20261210`. The spatial model uses fixed route settings and needs no random draws.

## Held-out validation

The 480 released labels were stratified into 360 development cases and 120 holdout cases with seed `20261210`. After freezing the settings on development data, I used the official scorer on both forecasts over the same 120 reserved sleighs.

| Model | Holdout Brier ↓ |
| --- | ---: |
| Straight-line reference | 0.99785506 |
| Spatial forecast | **0.22344928** |

The paired change was **−0.77441**, with a 95% bootstrap interval of [−0.94359, −0.59947]. The straight-line reference assigned an average probability of 84.5% to no contact. The spatial forecast assigned 34.7%, close to the observed 32.5%. The curve simulations allow sleighs to reach zones outside their initial heading.

After evaluating the holdout, I refitted the frozen spatial model with all 480 labels. The included CSV and illustration use that refit. The offline runner supplies the four input files in `data/` and runs `python predict.py`. Use `--development-only` to reproduce the pre-refit spatial forecast and `--model straight` for the straight-line reference.
