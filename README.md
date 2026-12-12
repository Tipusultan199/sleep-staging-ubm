# Does a brain foundation model score sleep like a technician?

[![CI](https://github.com/Tipusultan199/sleep-staging-ubm/actions/workflows/ci.yml/badge.svg)](https://github.com/Tipusultan199/sleep-staging-ubm/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

An independent clinical validation of Meta's
[Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/) (UBM) for five-stage
sleep scoring from EEG. It is not affiliated with or endorsed by Meta.

Its authors show 79 % balanced accuracy over 31 nights of a hospital sleep database, on people
the model never saw in training, against 69 % for band powers with the same read-out. The model
card itself rules out clinical use "without validation on the target population, device and
task". This repository is that validation for clinical sleep scoring:
- the published comparison on the same 31 nights, then on every night of that database (151
  patients), split by patient;
- strong baselines with the context and sequence modelling that real sleep scorers use;
- the clinical summary measures a sleep physician actually reads;
- calibration, label efficiency and failing electrodes;
- a second dataset from another lab, decade, montage and population, which is not in the
  model's pretraining configuration.

Sleep stages are still scored by hand, 30 seconds at a time. Two trained technicians agree on
only about 83 % of epochs (Rosenberg & Van Hout 2013), so the bar is human agreement, not
perfection.

## What the study measures

| Question | Analysis |
|---|---|
| Does the published number hold? | The authors' 31 test nights (NeuralBench's split, rebuilt from its code); every model trained on the other 120 |
| Are frozen UBM embeddings better than hand-crafted EEG features? | 7 models × 5-fold cross-validation over patients, paired per-night tests |
| Does that survive context, sequence smoothing and EOG/EMG? | The same comparison with ± 2 epochs of context, an HMM, and eye/chin channels added |
| Would a physician get the same report? | Total sleep time, efficiency, latencies, WASO and stage percentages: Bland–Altman and ICC |
| Can the probabilities be trusted? | Expected calibration error and Brier score |
| How many scored nights does a new clinic need? | Learning curves from 1 to all training nights |
| What if an electrode fails? | Flat, noisy or missing EEG channel on 40 nights; change in κ |
| Does it travel? | Sleep-EDF: within-dataset CV and HMC-trained models applied unchanged, by age group |
| Do the UBM's advantages hold on data it has not seen? | Sleep-EDF (not in its pretraining configuration): linear probes, paired tests by participant, learning curves |

The reference model is YASA (Vallat & Walker 2021), a published, pre-trained sleep scorer,
applied without retraining.

## Data

| | HMC sleep staging database v1.1 | Sleep-EDF Expanded (sleep cassette) |
|---|---|---|
| Nights | 151 patients (85 men, 66 women, mean age 54) | 153 nights, 78 healthy participants aged 25–101 |
| Setting | Hospital sleep centre, the Netherlands, 2018 | Home recordings, 1987–1991 |
| EEG | F4, C4, O2, C3 (mastoid reference), 256 Hz | Fpz–Cz, Pz–Oz, 100 Hz |
| Also used | EOG E1/E2, chin EMG | — |
| Scoring | AASM, sleep technicians | Rechtschaffen & Kales (stages 3+4 → N3) |
| Licence | CC BY 4.0 | ODC-By 1.0 |

Both are open access on [PhysioNet](https://physionet.org/). `sleep-ubm prepare` downloads them
and checks every file against PhysioNet's SHA-256 list. This repository contains no data.

**Was HMC in the pretraining data?** Public material does not settle it:
- The authors write that the model never saw the people of its 31 evaluation nights.
- The pretraining configuration shipped with `universal-brain` 0.1.1 lists the HMC database
  among its EEG studies. Its benchmark hold-out removes test participants only from each task's
  primary dataset, which for sleep staging is Sleep-EDF.
- The model card says the released checkpoints were trained on "a subset of the pretraining
  studies", without naming them.

So the released encoder may have seen some or all HMC nights without their labels. Sleep-EDF is
not in that configuration, which makes it the cleaner test of generalisation. Details are in
[docs/METHODS.md](docs/METHODS.md#was-hmc-in-the-pretraining-data).

## Results

<!-- RESULTS:START -->
_Run `default`: 151 held-out HMC nights, 137,076 scored epochs. Full report: [results/default/RESULTS.md](results/default/RESULTS.md)._

| Model | Inputs | Cohen's κ [95% CI] | Balanced accuracy | Accuracy | Macro F1 | κ per night, median [IQR] |
|---|---|---|---|---|---|---|
| UBM · context + HMM | EEG | 0.71 [0.69–0.73] | 75.1% | 77.6% | 0.75 | 0.74 [0.65–0.78] |
| Band powers · context + HMM | EEG | 0.70 [0.68–0.72] | 73.2% | 77.3% | 0.73 | 0.72 [0.64–0.78] |
| UBM · linear probe | EEG | 0.68 [0.66–0.70] | 74.4% | 75.1% | 0.74 | 0.70 [0.62–0.75] |
| Band powers · linear | EEG | 0.57 [0.55–0.59] | 66.0% | 67.0% | 0.65 | 0.59 [0.52–0.65] |
| Band powers + EOG/EMG · context + HMM | EEG + EOG + EMG | 0.71 [0.69–0.73] | 74.2% | 78.3% | 0.74 | 0.74 [0.65–0.78] |
| UBM + EOG/EMG · context + HMM | EEG + EOG + EMG | 0.71 [0.69–0.73] | 75.5% | 77.9% | 0.75 | 0.73 [0.66–0.78] |
| YASA · pre-trained, not re-trained | EEG + EOG + EMG | 0.65 [0.63–0.67] | 69.5% | 73.6% | 0.69 | 0.67 [0.57–0.73] |

On the authors' 31 test nights (published: 79 % for the UBM, 69 % for band powers), balanced accuracy is 75.8 % for the UBM linear probe and 68.4 % for band powers with the same read-out; the best model here, UBM + EOG/EMG · context + HMM, reaches 76.9 %.

On Sleep-EDF, which is not in the model's pretraining configuration, Cohen's κ cross-validated over its participants is 0.67 for the UBM and 0.56 for band powers with a linear read-out; 0.70 for the UBM and 0.71 for band powers with context + HMM. Trained on HMC and applied unchanged (with context + HMM), κ is 0.26 for the UBM and 0.61 for band powers.

![Benchmark](results/default/figures/benchmark.png)
<!-- RESULTS:END -->

## What this shows

- **The published comparison largely reproduces.** The 31 test nights rebuilt here match the
  authors' split night for night (checked with the NeuralSet library that their benchmark
  uses). On them the UBM's
  linear probe reaches 75.8 % balanced accuracy [95 % CI 73.1–78.3] against the published
  79 %, and band powers 68.4 % against 69 %. The UBM's lead is 7 points rather than 10.
- **Frozen UBM embeddings are better linear features, on unseen data too.** With a linear
  read-out the UBM beats band powers on HMC (κ 0.68 vs 0.57, better on 93 % of nights) and by
  the same margin on Sleep-EDF, which is not in its pretraining configuration (κ 0.67 vs 0.56,
  better for 95 % of participants, Holm p < 0.001). This advantage does not depend on having
  seen HMC.
- **Standard sleep-scoring practice closes the gap.** With ± 2 epochs of context and HMM
  smoothing, band powers catch up: κ 0.71 for the UBM vs 0.70 on HMC (Holm p = 0.088), and on
  Sleep-EDF band powers are slightly ahead (0.71 vs 0.70; median −0.015 per participant, Holm
  p = 0.023). Adding eye and chin channels gives 0.71 for both. These models beat YASA applied
  without retraining (κ 0.65) but stay below the agreement between two human scorers
  (κ ≈ 0.76).
- **The few-label advantage did not hold on the clean test.** Trained on a single night, the
  UBM reaches κ 0.45 on HMC against 0.36 for band powers. On Sleep-EDF the two are level at one
  night (0.40 vs 0.41), the UBM leads only at two (0.52 vs 0.47), and from five nights on band
  powers match or lead. Exposure to HMC during pretraining, or Sleep-EDF's different montage
  and population, could explain the difference; this study cannot tell which.
- **A UBM read-out does not carry over to another recording setup.** Trained on HMC (four
  referential channels at 256 Hz) and applied unchanged to Sleep-EDF (two bipolar channels at
  100 Hz), the UBM falls to κ 0.26 while band powers keep 0.61; the UBM is better for only 1 %
  of participants. A clinic with a different setup would likely need its own scored nights to
  retrain.
- **One failing electrode hurts the UBM less.** With one EEG electrode flat, κ drops by 0.03
  for the UBM and 0.09 for band powers (Holm p = 0.008). A noisy electrode gives the UBM no
  advantage.
- **Clinical summaries are close; probabilities are not calibrated.** With eye and chin
  channels, the UBM and band-power models estimate total sleep time within 3 min of the
  technician on average (ICC 0.94 and 0.95), though single nights can be off by up to an hour;
  YASA underestimates it by 33 min. The probabilities of the models trained here are poorly
  calibrated (expected calibration error 0.15, against 0.04 for YASA, at similar Brier scores),
  most likely because class-balanced training pushes them towards the rare stages; they would
  need recalibration before being shown to clinicians. N1 is the hardest stage for every model
  (F1 0.34–0.46), and on Sleep-EDF agreement falls with age for both feature sets (Spearman
  ρ ≈ −0.4).

**In short:** the UBM is a strong off-the-shelf feature extractor: the better choice for a
simple linear read-out, and more tolerant of a dead electrode. A conventional band-power
pipeline with temporal context matches it, though, and a UBM-based scorer trained on one
recording setup failed on another. Neither replaces validation on the target clinic's own
recordings.

## Design in brief

- **Baseline features:** 19 per channel per 30-s epoch:
  - log and relative power in 7 bands;
  - spectral edge and entropy;
  - Hjorth parameters.
- **UBM embeddings:**
  - the frozen encoder is applied to the EEG channels in four 8-s windows per epoch;
  - tokens are averaged over channels, patches and windows, giving 768 values per epoch;
  - nothing is fine-tuned.
- **Models:**
  - logistic regression or gradient boosting, with class-balanced weights;
  - optional ± 2 epochs of context;
  - optional HMM smoothing with transitions learned from the training hypnograms.
- **Validation:**
  - the published split: train on 120 nights (C chosen on 30 of them), test on the authors' 31;
  - 5-fold cross-validation over patients; hyperparameters chosen on an inner split of the
    training patients only;
  - 95 % CIs from bootstrapping whole nights;
  - Wilcoxon tests with Holm correction.

Full details, including what the design does not do, are in [docs/METHODS.md](docs/METHODS.md).

## Run it

Python ≥ 3.12 is needed for the UBM. The synthetic smoke test also runs on Python 3.10 without
it.

```bash
pip install -e ".[ubm,dev]"                       # add ,yasa for the YASA reference
sleep-ubm run --config configs/smoke.yaml         # synthetic data, stand-in encoder: ~2 min
sleep-ubm check-ubm --model tiny                  # real model on synthetic EEG: interface check
sleep-ubm prepare --config configs/quick.yaml     # 12 HMC + 8 Sleep-EDF nights (~1.8 GB)
sleep-ubm run --config configs/quick.yaml         # every stage on real data, tiny model
sleep-ubm prepare --config configs/default.yaml   # everything (~25 GB)
sleep-ubm run --config configs/default.yaml --update-readme
```

The full study embeds about 1.6 million 8-s windows. On the cluster used here that took 42 min
on one GPU, and the rest of the study another 42 min on 32 CPU cores; on CPUs alone the
embeddings take about a day. [docs/HPC.md](docs/HPC.md) gives SLURM scripts for setup,
download, smoke, quick and full runs, and a job array that splits the embedding stage.

| Command | What it does |
|---|---|
| `sleep-ubm info` | Python, package versions and the GPU PyTorch sees |
| `sleep-ubm check-ubm` | Loads the model and embeds synthetic 4- and 2-channel EEG |
| `sleep-ubm prepare --config C` | Downloads the data and weights a configuration needs |
| `sleep-ubm run --config C [--stages ...]` | Runs the stages: features, embed, yasa, benchmark, replication, label_efficiency, robustness, external, report |
| `sleep-ubm report --config C` | Rebuilds figures, tables and `RESULTS.md` from saved results |

Each run writes `results/<name>/`:
- `RESULTS.md` (the report) and `figures/`;
- `tables/` (CSV);
- `run.json`, with the configuration, package versions and timings.

Per-night features and embeddings are cached in `data/cache/`, so an interrupted run resumes
where it stopped.

## Repository layout

```
configs/      smoke (synthetic), quick (small real run), default (full study)
docs/         HPC.md (cluster guide), METHODS.md (full methods)
hpc/          setup, download and SLURM job scripts
src/sleep_ubm/
  datasets.py     HMC / Sleep-EDF listing, channel matching, hypnogram parsing
  download.py     checksum-verified, resumable PhysioNet downloads
  features.py     band-power features          embed.py      UBM embeddings
  models.py       classifiers, context, HMM    evaluation.py cross-validation and analyses
  metrics.py      agreement, clinical measures, calibration, statistics
  pipeline.py     stages and caching           reporting.py  RESULTS.md and figures
tests/        unit and end-to-end tests on synthetic recordings
```

## Limitations

- The reference is one technician's scoring per night. Differences smaller than inter-scorer
  noise (κ ≈ 0.76; Danker-Hopfe et al. 2009) need care.
- The UBM is evaluated frozen, and only its `base` checkpoint; fine-tuning is out of scope.
- The encoder may have seen HMC recordings, without labels, during pretraining (see Data).
- Sleep-EDF differs from HMC in montage, sampling rate, decade, population and scoring rules
  all at once, so a difference between the two cannot be pinned on any one of them.
- HMC publishes only aggregated demographics, so HMC results cannot be broken down by age, sex
  or diagnosis.
- This is research code, not a medical device.

## Licences

- **Code:** MIT.
- **UBM weights:** CC BY-NC 4.0 (non-commercial). They are downloaded from the authors' release
  at run time and not redistributed here.
- **Data:** HMC (CC BY 4.0) and Sleep-EDF (ODC-By 1.0), downloaded from PhysioNet at run time.
  Please cite them as below.

## References

- Alvarez-Estevez D, Rijsman RM (2021). Inter-database validation of a deep learning approach for automatic sleep scoring. *PLoS ONE* 16, e0256111.
- Alvarez-Estevez D, Rijsman RM. Haaglanden Medisch Centrum sleep staging database (version 1.1). *PhysioNet*. https://doi.org/10.13026/t79q-fr32
- Banville H, d'Ascoli S, Dahan S, et al. (2026). Universal Brain Model: a unified architecture to scale with human brain activity. Meta FAIR. https://github.com/facebookresearch/universal-brain
- Danker-Hopfe H, et al. (2009). Interrater reliability for sleep scoring according to the Rechtschaffen & Kales and the new AASM standard. *Journal of Sleep Research* 18, 74–84.
- Goldberger AL, et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. *Circulation* 101, e215–e220.
- Kemp B, et al. (2000). Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. *IEEE Transactions on Biomedical Engineering* 47, 1185–1194.
- McGraw KO, Wong SP (1996). Forming inferences about some intraclass correlation coefficients. *Psychological Methods* 1, 30–46.
- Rosenberg RS, Van Hout S (2013). The American Academy of Sleep Medicine inter-scorer reliability program: sleep stage scoring. *Journal of Clinical Sleep Medicine* 9, 81–87.
- Vallat R, Walker MP (2021). An open-source, high-performance tool for automated sleep staging. *eLife* 10, e70092.

---

Author: Tipu Sultan ([website](https://tipusultan199.github.io))
