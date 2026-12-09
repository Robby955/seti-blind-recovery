# Blind recovery protocol

## Question and score

On previously unseen Green Bank scans, which search locates more planted narrowband tracks when both flag the same number of unmodified patches? One alert per 16-time-bin by 128-channel patch. Rank patches by each detector’s best track. Count an injected signal only when its score passes the threshold and both its predicted start and end are within three frequency bins of truth. This tolerance is about 8.4 Hz at each end. The primary comparison allows exactly floor(1% × number of held-out controls) false alerts for each method, with opaque sample ID as the deterministic score tie-break. A control is an untouched telescope window and can contain real interference.

For the independent operating-point check, set a second threshold on calibration controls alone at the same 1% target. Report its actual held-out false-alert rate and recovery. The matched-budget result uses test control labels only after scores are frozen, as for evaluating an ROC curve. It is descriptive of this sample. The calibration result measures threshold transfer. No sky-pointing or repeat-observation veto is applied in this single-scan benchmark.

## Sample

Use the earliest qualifying fine-resolution backend file for each HIP target in the archived ETZ sample near a file center of 2307.7 MHz. The manifest lists all 35 pointings. Take the first 16 native integrations and two 32,768-channel blocks per file. Each block yields 256 nonoverlapping patches. Eighteen first-session stars are for training, ten first-session stars for calibration and seven stars from the later session for testing. The first-session targets are ordered by SHA-256 of the target name. Each split uses a distinct part of each coarse channel, so test skies, observation times and exact frequencies are held out. This is a convenience sample from one telescope, receiver setting and two observing sessions.

In each target and block, randomly assign half of patches to untouched controls and one quarter each to steady and intermittent tracks. Each background appears once. For an injected track, draw its total drift uniformly from −14 to +14 channels, choose a uniform start that keeps both endpoints on the patch, and apply a Gaussian frequency profile (sigma 0.4–1.1 channels) with peak amplitude 0.8–3.2 times the patch’s robust pixel scatter. Average seven sub-exposure offsets. Intermittent tracks are visible for eight consecutive time bins beginning at a uniformly drawn allowed offset. These artificial signals specify the benchmark population.

## Detectors

- **turboSETI kernel** uses the CPU Taylor tree and clipped spectral statistics from turboSETI 2.3.2 on the full 16 integrations. Search integer displacements from −15 to +15 channels including zero. Retain the best single-channel track. The patch boundaries and empirical alarm threshold are specific to this test. The full survey pipeline and its follow-up filters are outside this comparison.
- **Fixed template bank** uses the same tree, integrates over one or three channels, and uses either all 16 time bins or eight starting at index 0, 4 or 8. Score by the maximum sum divided by the square root of the number of contributing pixels. This control checks the benefit of a broader set of templates without training.
- **Learned reranker** uses a histogram gradient-boosted tree. Its proposals are the top seven spatially separated tracks from each of the other two detectors. Train on endpoint matches in training windows. Inputs are the template scores, median, maximum, standard deviation and fraction of bright samples along the track. The model cannot use target, frequency, scan identity or injection parameters. All three detectors return a single track per patch and search both drift signs. The learned detector is one supervised model, with access to training injections from the same signal family as the test.

## Blind procedure and uncertainty

A script generates a random 128-bit test seed, opaque sample IDs, anonymous arrays and a separate answer key. The predictor reads training labels, calibration labels and anonymous test spectra. It has no input for the test key. Commit the hash of the key and the predictions publicly before scoring or releasing the seed. This is a single-team, procedurally blinded experiment. Another team can hold the key for a stronger independent replication.

Report per-family yields, paired wins/losses, the untrained template control and a paired target-cluster bootstrap interval (2,000 draws, recomputing the matched-budget thresholds in each draw). Inspect consistency star by star. Seven test targets limit the precision of extrapolation. No hyperparameter tuning or repeat test draws after unblinding.
