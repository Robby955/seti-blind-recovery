# Can a learned detector recover more hidden radio signals?

**Yes against the standard drift search. A fixed template bank recovered the most overall.** We hid 1,792 artificial signals in real Breakthrough Listen observations of seven stars. Each method was allowed **17 false alerts in the same 1,792 untouched windows**. The learned reranker found **156 more signals** than the turboSETI kernel. The fixed templates found **64 more** than the learned model.

![Recovery of artificial signals at equal false-alarm counts, with gains by held-out target](results/blind-recovery.png)

The overall recovery rates were **54.2% for turboSETI** (971 signals), **62.9% for the learned reranker** (1,127) and **66.5% for the fixed templates** (1,191). Each signal family contributed 896 trials.

The fixed search added two choices of signal width and multiple integration windows. That mattered most when the transmitter was on for only half a scan. On steady tones, the learned model recovered the most. The learned model beat the standard kernel on all seven held-out stars. Across the paired test windows, it recovered 194 signals missed by the standard search and missed 38 that the standard search recovered.

[Executed notebook with example tracks](analysis.ipynb) · [Shareable plot](results/blind-recovery.png) · [Machine-readable results](results/summary.json)

## What was blind

The telescope backgrounds are measured data from the Green Bank Telescope. A script inserted drifting signals and randomized their IDs. It saved the test labels, tracks and seed separately. We trained on 18 stars and calibrated thresholds on ten others from June 30, 2017. The final seven stars came from a later July 6–7 session, in frequency slices withheld from training. Every background appeared once. The predictor received the same anonymized spectra for all three methods.

We pushed the scores, predicted tracks, calibration thresholds, protocol and SHA-256 commitment to the answer key before opening that key. One team designed and ran the challenge. The two frozen and revealed states are available for inspection. [Prediction freeze](https://github.com/Robby955/seti-blind-recovery/commit/de7b4718cc875299a0db2f987a446371cbf0d5ad) · [Frozen predictions](results/test-predictions.csv) · [Released key](results/test-key.csv) · [Protocol](PROTOCOL.md)

## What counts as a find

Each search returns one track per roughly five-minute by 358 Hz window. A recovery requires an alert **and** both track endpoints within three channels (8.4 Hz) of the injected endpoints. Alerts pointing to another feature in a window with an injection receive zero recovery credit. A false alert is an alert in an untouched control window. This is a per-window rate.

The primary comparison matches methods at **17/1,792 = 0.95%** false alerts using the frozen scores and test controls. As a separate check, we set thresholds permitting 25/2,560 alerts on calibration controls and applied them unchanged to the test. The standard search then had **19 false alerts and 979 recoveries**, the learned search **14 and 1,117**, and the fixed templates **11 and 1,154**.

A paired bootstrap over the seven test stars, recomputing the matched thresholds, gives a 95% interval of **+3.7 to +15.4 percentage points** for learned minus standard (observed **+8.7**). For learned minus fixed templates the interval is **−8.1 to +0.2** (observed **−3.6**). Seven targets in a single test session limit generalization. These artificial tracks span a narrow drift range and two signal families. The experiment measures recovery on telescope backgrounds. An astronomical detection requires its own interference checks and follow-up.

## Reproduce

Tested with CPython 3.12. The repo contains everything needed to rescore the frozen predictions offline after installing the dependencies. From a clean checkout:

```sh
git clone https://github.com/Robby955/seti-blind-recovery.git
cd seti-blind-recovery
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python score.py
```

For a full replay from the telescope archive, run the following from the same checkout. The download uses byte ranges for about 140 MiB of spectra. Each extracted array is checked against a published SHA-256 digest. The predictor uses four CPU workers by default. Set `SETI_WORKERS=1` to reduce parallel memory use.

```sh
python fetch.py
python generate.py --seed "$(cat results/test-seed.txt)"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python predict.py
python score.py
git diff --exit-code -- results/test-predictions.csv results/cal-predictions.csv results/key-commitments.json
```

The scoring code verifies the key and prediction hashes before joining. The notebook opens on GitHub with its outputs already visible. Its first two results cells independently recalculate the table and plot. The three example spectra in `results/examples.npz` are the first opaque ID in each displayed disagreement category. You can recover them by ID from the replayed `cache/test.npz`.

For a new blind round, use fresh pointings, have a second person hold the key, and publish the new predictions before opening it. Anyone improving a detector on the released test set should treat these seven stars as development data.

## Data and methods

Each input manifest entry identifies the observatory, source file and timestamp through its archive record and file header. The receipts give frequency endpoints through the first frequency, number of channels and channel spacing, plus observation time, cadence and checksum. Source observations are from the Breakthrough Listen public archive. The standard comparator runs the upstream turboSETI 2.3.2 CPU Taylor-tree kernel and clipped spectral statistics over this experiment’s drift and frequency grid. All three searches share the one-alert rule. This benchmark covers single-scan detection. Multi-pointing interference vetoes from full survey pipelines fall outside its scope.

[Breakthrough Listen archive](https://breakthroughinitiatives.org/opendatasearch) · [Archive entries from the test session](https://breakthroughinitiatives.org/opendatasearch?file_type=all&mjd=57941.2&mjd_range=.3&project=GBT&search=Search) · [Scan manifest](data/scans.json) · [Input receipts](data/receipts.json) · [Berkeley turboSETI](https://github.com/UCBerkeleySETI/turbo_seti)
