# Methods

This document describes what `configs/default.yaml` runs. Every number below comes from that
file or from the code, and `results/<run>/run.json` records the exact configuration and package
versions of each run.

## Question

Meta's Universal Brain Model (UBM) is a foundation model for brain recordings (Banville et al.
2026). Its blog shows, as "an example where it succeeds", 79 % balanced accuracy for five-stage
sleep scoring over 31 nights of the HMC database, against 69 % "for the same read-out of band
powers", and states that "the model never saw these people in training". It does not describe
the read-out. The model card rules out clinical use "without validation on the target
population, device and task".

This study asks whether that result holds when the model is evaluated the way a clinical
deployment would be. The aims are to:

0. Reproduce the published comparison on the same 31 nights, with stronger baselines.
1. Compare the frozen embeddings with a strong hand-crafted EEG baseline on all HMC nights,
   using subject-level cross-validation, with and without the context and sequence modelling
   that real sleep scorers use.
2. Measure agreement on the **clinical summary measures** a sleep physician reads (total sleep
   time, efficiency, latencies, stage percentages), not only epoch accuracy.
3. Check the **calibration** of the stage probabilities.
4. Measure **label efficiency**: how many scored nights a new clinic would need.
5. Test **robustness** to a failing EEG electrode, the most common recording problem.
6. Run an **external validation** on Sleep-EDF. It differs from HMC in lab, decade, montage,
   population (healthy people aged 25–101) and scoring rules (R&K). It is also not in the
   model's pretraining configuration, so the UBM's advantages on HMC (linear probe, few
   labelled nights) are tested again there.

## Data

**HMC: Haaglanden Medisch Centrum sleep staging database v1.1** (PhysioNet, CC BY 4.0)
- 151 clinical polysomnograms of patients referred to the HMC sleep centre (The Hague, the
  Netherlands) for a range of sleep disorders.
- Each recording has its own ID; recordings are treated as independent participants. Only
  aggregated demographics are published.
- Channels used, all at 256 Hz:
  - EEG F4–M1, C4–M1, O2–M1, C3–M2;
  - EOG E1–M2, E2–M2;
  - chin EMG.
- One hypnogram per recording: 30-s epochs scored by the centre's sleep technicians following
  the AASM rules.
- Evaluation covers the epochs from the one containing *Lights off* to the one containing
  *Lights on* (the time in bed). If the markers are missing or span fewer than 20 epochs, the
  whole recording is used.
- Epochs without one of the five stage labels are excluded from training and from the agreement
  metrics. They count as wake in the clinical measures.

**Sleep-EDF Expanded, sleep-cassette part** (PhysioNet, ODC-By 1.0)
- 153 recordings from 78 healthy participants aged 25–101, mostly two nights each, made at home
  in 1987–1991.
- EEG Fpz–Cz and Pz–Oz at 100 Hz.
- Scored with the Rechtschaffen & Kales rules:
  - stages 3 and 4 are merged into N3;
  - "movement time" and "?" epochs are treated as unscored.
- The recordings last about 20 h, mostly wake. Evaluation therefore covers the sleep period
  plus 30 min on each side: from 60 epochs before the first sleep epoch to 60 after the last.

Each recording's channels are matched by name; the patterns are in `src/sleep_ubm/datasets.py`.
A night with a missing required channel fails with the list of its channels, and is reported
in `raw/qc/features.csv` and `tables/excluded_nights.csv`.

## Was HMC in the pretraining data?

Three public facts, as of `universal-brain` 0.1.1 (December 2026):

1. The package's EEG pretraining configuration (`configs/eeg.yaml`) lists `Alvarez2022Haaglanden`,
   the HMC database, among its "EEG corpus-scaling additions" (overnight sleep).
2. Its NeuralBench hold-out (`neuralbench_holdout.py`) removes the test participants of each
   benchmark task's *primary* dataset from pretraining, "not its `datasets/` variants". HMC is a
   variant of the sleep-staging and sleep-onset tasks; their primary dataset is Sleep-EDF
   (`Kemp2000Analysis`), which the configuration does not list.
3. The model card says the released checkpoints were "trained on a subset of the pretraining
   studies", and their `config.json` does not say which.

So the released encoder may have seen, without labels, the signals of some or all HMC nights,
including the 31 test nights, although the blog says it did not see those people. This study
cannot settle the question, and it does not assume either answer:
- **The replication** uses the 31 nights the authors present as unseen.
- **The external validation** uses Sleep-EDF, which is not in the configuration: the cleaner
  test of whether the embeddings generalise.
- **`sleep-ubm check-ubm`** prints, and every run logs, what the installed package's
  configuration lists.

Self-supervised exposure involves no labels, so it is not label leakage. It can still make
embeddings fit a recording site's signals better than they would fit an unseen site's.

## Inputs

### Band-power features (the baseline)

Every channel goes through the same steps:
- resampled to 100 Hz;
- band-pass filtered with a zero-phase FIR filter (MNE): EEG and EOG 0.3–45 Hz, EMG 10–45 Hz;
- cut into 30-s epochs.

Each channel and epoch gets 19 features from a Welch spectrum (4-s windows, 50 % overlap):
- log absolute power and relative power in seven bands: 0.5–2, 2–4, 4–8, 8–12, 12–16, 16–30
  and 30–45 Hz;
- the 95 % spectral edge frequency;
- normalised spectral entropy;
- the log standard deviation;
- Hjorth mobility and complexity.

This feature set resembles those of established feature-based scorers such as YASA. It is
deliberately strong: it is the baseline a foundation model has to beat to be worth its cost.

### Universal Brain Model embeddings

- **Input signals.** Only the EEG channels are used: four for HMC, two for Sleep-EDF. They are
  cropped to the evaluated epochs plus 4 s on each side, resampled to 200 Hz, and written as a
  FIF file with template 10-05 electrode positions.
- **Channel naming.** Each mastoid-referenced derivation is named after its active electrode
  (F4–M1 becomes F4). For Sleep-EDF's bipolar Fpz–Cz and Pz–Oz this is a coarser
  approximation; that is part of what the external validation tests.
- **Model.** The file goes through the model's own processor (`load_processor(model,
  device="eeg")`) and the frozen encoder (`load_encoder`), exactly as the package's README shows.
  Nothing is fine-tuned.
- **Windows.** Each 30-s epoch is covered by four 8-s windows starting at 0, 7.3, 14.7 and
  22 s, so no window crosses an epoch boundary.
- **Pooling.** The encoder returns one token per channel and 0.5-s patch. Tokens are averaged
  within each window, then the four windows are averaged, giving one vector per epoch: 768
  values for the `base` model.

## Models

| Model | Inputs | Per epoch | Classifier | Context | HMM |
|---|---|---|---|---|---|
| Band powers · linear | 4 EEG | 76 features | logistic regression | – | – |
| UBM · linear probe | 4 EEG | 768 | logistic regression | – | – |
| Band powers · context + HMM | 4 EEG | 76 | gradient boosting | ± 2 epochs | ✓ |
| UBM · context + HMM | 4 EEG | 768 → PCA 128 | logistic regression | ± 2 epochs | ✓ |
| Band powers + EOG/EMG · context + HMM | 4 EEG, 2 EOG, EMG | 133 | gradient boosting | ± 2 epochs | ✓ |
| UBM + EOG/EMG · context + HMM | 4 EEG, 2 EOG, EMG | 128 + 57 | logistic regression | ± 2 epochs | ✓ |
| Band powers (channel mean) · linear | any EEG | 19 | logistic regression | – | – |
| Band powers (channel mean) · context + HMM | any EEG | 19 | gradient boosting | ± 2 epochs | ✓ |
| YASA (pre-trained, reference) | C4, E1, EMG | – | YASA's LightGBM | its own | – |

The common steps are:
- **Per-night normalisation.** Each feature is robustly standardised within its night (median
  and IQR, clipped at ±10). This uses no labels and removes between-night amplitude
  differences.
- **Scaling and PCA.** A standard scaler is fitted on the training nights. Context models also
  reduce the UBM block to 128 principal components (fitted on the training nights) before
  stacking ± 2 neighbouring epochs, with edges padded.
- **Classifiers.**
  - Multinomial logistic regression with class-balanced weights. C ∈ {0.01, 0.1, 1} is chosen
    on an inner hold-out of 20 % of the training participants, by κ, then refitted on all
    training nights.
  - Histogram gradient boosting with class-balanced weights: at most 300 iterations, early
    stopping on a stratified 10 % of the training epochs, 31 leaves, L2 1.0.
- **HMM smoothing.**
  - The stage-transition matrix and initial distribution are estimated from the training
    hypnograms, with add-one smoothing and without counting across unscored epochs.
  - The classifier's probabilities act as emission likelihoods: with class-balanced training,
    they are proportional to likelihoods.
  - The forward–backward algorithm then gives each epoch's posterior.
  - The report also shows every sequence model without the HMM (the ablation table).
- **YASA** (Vallat & Walker 2021) is applied as published: its pre-trained classifier on C4–M1,
  E1–M2 and chin EMG, not retrained. HMC was not part of its training data, so it is a
  ready-made reference, not a competitor trained on the same data.

## Evaluation

**Replication on the published split.**
- NeuralBench splits HMC by participant with NeuralSet's `SklearnSplit`: the string-sorted IDs
  go through scikit-learn's `train_test_split` with random state 33, 20 % for test, then 20 %
  of all participants for validation.
- This study rebuilds that split from NeuralSet's code. A unit test checks it against a
  line-by-line copy of that code, and `sleep-ubm check-ubm` compares it with the installed
  NeuralSet itself. For HMC v1.1 it gives 90 training, 30 validation and 31 test participants,
  which matches the published 31 nights.
- Every model is trained on the 120 training and validation nights; logistic-regression C is
  chosen by κ on the 30 validation nights. Each model is tested on the 31 test nights, with
  95 % CIs from bootstrapping test nights.
- The epoch window differs from NeuralBench's: here the time in bed; there, the recording with
  leading and trailing wake cut to 30 min. Balanced accuracy is therefore comparable, not
  identical.

**Cross-validation.**
- 5 folds over participants: no participant's nights appear in both training and test.
- Every number in the report comes from nights the model never saw, including during the choice
  of C.
- Folds are fixed by the seed, so every model sees the same splits.

**Agreement.**
- All held-out epochs are pooled into one confusion matrix. From it come Cohen's κ, balanced
  accuracy (mean recall over the five stages), accuracy, macro-F1, and per-stage F1 and recall.
- 95 % confidence intervals come from 2000 bootstrap resamples of whole nights, which keeps the
  correlation between epochs of one night.
- The report also gives the median and IQR of per-night κ.

**Paired comparisons.**
- Five planned comparisons:
  - UBM vs band powers, linear;
  - UBM vs band powers, context + HMM;
  - UBM vs band powers, EOG/EMG added;
  - UBM with vs without EOG/EMG;
  - best UBM model vs YASA.
- Each uses a Wilcoxon signed-rank test on per-night κ, with Holm correction across the five.

**Clinical measures.**
- Computed per night from each hypnogram over the time in bed:
  - total sleep time;
  - sleep efficiency;
  - sleep onset latency (lights off to the first sleep epoch);
  - wake after sleep onset (time in bed − latency − total sleep time);
  - REM latency (from sleep onset);
  - N1, N2, N3 and REM as % of sleep.
- Agreement with the technician is reported as:
  - bias, with 95 % limits of agreement (Bland–Altman);
  - mean absolute error;
  - ICC(A,1): two-way, absolute agreement, single measures;
  - Pearson r.

**Calibration.** Expected calibration error of the top-class probability (15 equal-width
bins) and the multi-class Brier score.

**Label efficiency.**
- In each outer fold, the two sequence models are trained on 1, 2, 5, 10, 20 or 50 randomly
  drawn training nights (3 draws each), and on all training nights.
- Each model is scored on the same held-out fold.
- C is the value selected inside that fold in the main benchmark.

**Electrode faults.**
- 40 nights are drawn at random with a fixed seed. One EEG channel per night (also random,
  fixed) is corrupted for the whole night in three ways:
  - **flat**: a disconnected electrode, replaced by 0.1 µV noise;
  - **noise**: a loose electrode, with broadband noise of 3× the channel's robust SD added
    (about −10 dB SNR);
  - **drop**: the channel is missing. The UBM gets three channels; band-power models get the
    missing channel's features imputed as the mean of the remaining EEG channels.
- The band-power and UBM inputs are computed from the identical corrupted signals.
- Each night is scored by the benchmark fold model that did not train on it, and Δκ = κ(fault) −
  κ(clean) is computed for that night.
- The report gives the mean Δκ with a bootstrap CI, and compares UBM with band powers by
  Wilcoxon test with Holm correction.

**External validation on Sleep-EDF.**
- Only montage-independent models are used: band powers averaged over the available EEG
  channels, and the UBM, which accepts any channel set. Each has a linear read-out and a
  context + HMM read-out, as on HMC.
- C is the value chosen most often in the HMC benchmark (for the channel-mean band powers, the
  value chosen for the per-channel band powers): nothing is tuned on Sleep-EDF.
- Two settings:
  - **within**: 5-fold cross-validation over Sleep-EDF participants;
  - **transfer**: trained on all HMC nights and applied to Sleep-EDF without any retraining or
    recalibration, which also tests the R&K-to-AASM shift.
- UBM vs band powers with the same read-out, in both settings: most participants have two
  nights, so each participant's κ is averaged over their nights and the Wilcoxon test pairs
  participants (Holm correction across the four comparisons).
- Label efficiency within Sleep-EDF: the two context + HMM models, with the same training-set
  sizes and draws as on HMC, in the Sleep-EDF folds.
- Age effects: Spearman correlation between per-night κ and age, and κ in the age groups < 40,
  40–59, 60–79 and ≥ 80.

## Reproducibility

- Every random choice uses a seed derived from the configuration's seed and the name of what
  it is for: folds, inner splits, faults and bootstraps.
- Each night's features and embeddings are cached once (`data/cache/`), so analyses can be
  re-run without recomputing them.
- `run.json` stores the configuration, package versions and time per stage.
- Unit and end-to-end tests (`pytest`) run on synthetic recordings in the HMC and Sleep-EDF
  formats.

## Limitations

- **The reference is one technician per night.** Two human scorers agree at about κ = 0.76
  (Danker-Hopfe et al. 2009) and 83 % of epochs (Rosenberg & Van Hout 2013). Differences
  between models smaller than that noise need care.
- **The UBM is frozen.** Fine-tuning could change the comparison, in either direction for
  robustness.
- **HMC demographics are aggregated**, so results cannot be broken down by age, sex or
  diagnosis on HMC. Sleep-EDF gives age, but only for healthy participants.
- **Research use only.** The UBM weights are CC BY-NC 4.0 (non-commercial). Nothing here is a
  medical device or clinical advice.
