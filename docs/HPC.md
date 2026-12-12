# Running the study on a SLURM cluster

Computing the Universal Brain Model (UBM) embeddings is the expensive part. The full study
embeds about 1.6 million 8-s windows: 151 HMC nights, 153 Sleep-EDF nights and 120 copies of
HMC nights with a simulated electrode fault. With the `base` model this took 42 min on one GPU
(about 6 s per night); on 32 CPU cores alone it takes about a day. Everything below runs from
the project folder, here `~/Brain`.

| Step | Where | Command | Time |
|---|---|---|---|
| 1. Get the code | your computer → cluster | upload and unzip | 2 min |
| 2. Python environment | login node or ml01 | `bash hpc/setup_env.sh` | 5–15 min |
| 3. Check the model | login node or ml01 | `sleep-ubm check-ubm --model tiny` | 2 min |
| 4. Download the data | node with internet | `bash hpc/prepare.sh` | 20–60 min |
| 5. Synthetic smoke test | compute node | `sbatch hpc/smoke.sbatch` | 3 min |
| 6. Quick real-data run | compute node | `sbatch hpc/quick.sbatch` | about 10 min (8 CPUs) |
| 7. Full study | GPU, then compute node | see step 7 | 42 min (GPU) + 42 min (32 CPUs) |

Measured on this project's cluster; queue waiting time comes on top. Without a GPU, step 7
takes about a day. Step 3 also prints a time per window, but from only 4 windows, so it is
dominated by start-up costs and overstates the real cost: the embedding step logs its own
estimate ("Embeddings: 5/424 nights (6 s per night, about 42 min left)") within minutes.

**Order matters.** Start steps 5–7 only after step 4 has finished (`Data ready` at the end of
its log). A run started during a download stops with a message instead of analysing whichever
nights are already there.

## 1. Get the code

Upload `sleep-staging-ubm.zip` to your home folder, either with the OnDemand file manager or
with `scp sleep-staging-ubm.zip <user>@<cluster>:~/`. Then:

```bash
sha256sum ~/sleep-staging-ubm.zip     # must match the checksum you were given
mkdir -p ~/Brain && cd ~/Brain
unzip -o ~/sleep-staging-ubm.zip      # README.md, hpc/, src/, ... land directly in ~/Brain
```

## 2. Python environment

```bash
bash hpc/setup_env.sh
```

The script does five things:
- loads a Python ≥ 3.12 environment module (3.13 preferred), because `universal-brain` needs
  Python ≥ 3.12;
- creates `.venv/`;
- installs this package with the UBM (`pip install -e ".[ubm,dev]"`);
- adds YASA only if it fits the versions already installed, so it can never change what the UBM
  runs with;
- creates `logs/` and `data/`.

Every job script then runs `source hpc/activate.sh`, which reloads the same module, activates
`.venv` and keeps the model weights in `.hf_cache/` inside the project folder.

PyTorch comes in as a dependency. The default Linux build includes the CUDA libraries (several
GB) and also works on CPU-only nodes. If you will never use a GPU, `TORCH=cpu bash
hpc/setup_env.sh` installs the small CPU-only build instead.

If the cluster has no Python ≥ 3.12 module, install
[Miniforge](https://github.com/conda-forge/miniforge) in your home folder, then run:

```bash
PYTHON=~/miniforge3/bin/python3 bash hpc/setup_env.sh
```

## 3. Check the model (please send this output)

```bash
source hpc/activate.sh
sleep-ubm info                    # Python, package versions, the GPU PyTorch sees
sleep-ubm check-ubm --model tiny  # downloads the tiny model and embeds synthetic EEG
```

`check-ubm` writes 4-channel (HMC montage) and 2-channel (Sleep-EDF montage) test recordings
in the same format the pipeline uses. It then prints:
- the processor's output shapes;
- the embedding size;
- the time per window;
- whether each night gets a fresh copy of the processor. The model's processor keeps every
  recording it reads in memory; the copies keep memory flat over hundreds of nights;
- which of HMC and Sleep-EDF the package's pretraining configuration lists (see
  [METHODS](METHODS.md#was-hmc-in-the-pretraining-data));
- whether the published HMC test split rebuilt here (31 nights) matches the one NeuralSet's
  own code produces (see [METHODS](METHODS.md#evaluation)).

It ends with `UBM check passed.` If it fails, send the whole output: the package is young, and
this is where an interface change would show up. On a GPU node, also try
`sleep-ubm check-ubm --model base --device cuda`.

## 4. Download the data (needs internet)

```bash
bash hpc/prepare.sh
# or, so that closing the terminal does not stop it:
nohup bash hpc/prepare.sh > logs/prepare.log 2>&1 &
tail -f logs/prepare.log
```

This downloads:
- the HMC database v1.1, 151 nights, about 17 GB;
- the Sleep-EDF sleep-cassette nights, 153 nights, about 7.6 GB;
- the `base` and `tiny` model weights. Each model then embeds a few synthetic windows (the
  same check as `check-ubm`), so anything else it fetches on first use is cached as well and
  compute nodes without internet need nothing more.

Files come from PhysioNet's open-data bucket and are checked against PhysioNet's SHA-256 list.
Running it again skips verified files and resumes partial ones. Both datasets are open access:
no PhysioNet account or data-use agreement is needed.

Wait for `Data ready` (`tail -n 2 logs/prepare.log`) before going on. While the download runs,
`data/.download-in-progress` exists and every analysis refuses to start. If the download was
interrupted, that file stays behind: run `bash hpc/prepare.sh` again to finish the download.

**Disk space.** You need about 35 GB in total:
- data, about 25 GB;
- `.venv` with CUDA PyTorch, about 6 GB;
- feature and embedding caches, about 3 GB;
- results, under 1 GB.

`prepare.sh` prints the free space first. If your home quota is too small and the cluster has a
larger scratch or project space, keep the data there and link it:

```bash
mkdir -p /path/to/scratch/sleep-data && ln -s /path/to/scratch/sleep-data data
```

## 5. Synthetic smoke test

```bash
sbatch hpc/smoke.sbatch
squeue -u $USER
cat logs/sleep-smoke-<jobid>.out
```

It runs the unit tests and every stage of the pipeline on synthetic recordings, with a
stand-in encoder. Its numbers mean nothing; it only checks the environment.

## 6. Quick real-data run

```bash
sbatch hpc/quick.sbatch
```

This uses 12 HMC and 8 Sleep-EDF nights with the `tiny` model and 3 folds. It checks the data,
the channel matching and the model on real recordings. Read `results/quick/RESULTS.md` and
`results/quick/raw/qc/` (one row per night: status, epochs, errors) before the full run.

## 7. Full study

**With a GPU in your OnDemand session** (how this study was run): compute the embeddings
there, then submit the rest, which needs only CPUs:

```bash
source hpc/activate.sh
nohup sleep-ubm run --config configs/default.yaml --stages embed --set ubm.device=cuda \
  > logs/embed.log 2>&1 &
grep "Embeddings:" logs/embed.log | tail -n 1   # 424/424 nights when done (about 42 min)
sbatch hpc/full.sbatch                           # then: features, YASA and every analysis
```

The embeddings are saved per night, so the batch job finds them all and only computes the
rest. The session has to stay open until the embedding step ends; closing the browser tab is
fine.

**With a GPU in batch jobs:** uncomment `#SBATCH --gres=gpu:1` (and the partition line, if
needed) in `hpc/full.sbatch`, then `sbatch hpc/full.sbatch`. The code uses the GPU
automatically when PyTorch sees one; `sleep-ubm info` shows whether it does.

**CPUs only:** `sbatch hpc/full.sbatch` takes about a day.

On CPUs only, you can spread the embeddings over 8 jobs first:

```bash
jid=$(sbatch --parsable hpc/embed_array.sbatch)
sbatch --dependency=afterok:$jid hpc/full.sbatch
```

**Resuming.** Each night's features and embeddings are written to `data/cache/` as soon as
they are done, and every file is complete or absent, never half-written. If a job stops at its
time limit, submit the same script again: it skips everything that is finished. To rerun only
some stages:

```bash
sleep-ubm run --config configs/default.yaml --stages benchmark replication \
  label_efficiency robustness external report --update-readme
```

**After a code update** (a new zip unzipped over the project folder), submit
`sbatch hpc/full.sbatch` again: it reuses every cached night, recomputes all analyses and
figures (under an hour on 32 CPUs), and rewrites `results/default/` and the README results.

## Interactive route (OnDemand JupyterLab terminal)

If batch jobs wait long in the queue, you can run the steps in a JupyterLab terminal on ml01
(from the project folder). The run needs as many CPUs as the session has:

```bash
source hpc/activate.sh
sleep-ubm run --config configs/smoke.yaml
nohup sleep-ubm run --config configs/quick.yaml > logs/quick.log 2>&1 &
tail -f logs/quick.log
```

A process started there stops when the OnDemand session ends. Use interactive runs for the
smoke and quick runs, and `sbatch` for the full study unless the session is long enough.

## What to copy back

The report is in `results/<run>/`: `RESULTS.md`, `figures/`, `tables/` and `run.json` (the
configuration, package versions and stage timings). `results/<run>/raw/` holds the per-night
predictions and the fitted models. They are large and not needed for the report, so leave them
on the cluster.

## Troubleshooting

| Symptom | What to do |
|---|---|
| `Python >= 3.12 is required` | `module avail python`; load one ≥ 3.12, or use Miniforge (step 2) |
| `check-ubm` fails | Send the full output (step 3) |
| `A download into data has not finished` | Wait for `Data ready` in `logs/prepare.log`; if no download runs any more, `bash hpc/prepare.sh` again (step 4) |
| CUDA out of memory | Add `--set ubm.batch_size=64` to the `sleep-ubm run` line |
| A night is missing from the results | `results/<run>/raw/qc/` and `tables/excluded_nights.csv` give the reason |
| `YASA is not installed` warning | Expected if YASA did not fit; the YASA row is simply absent |
| Job killed at the time limit | Submit it again; finished nights are cached |
| `Disk quota exceeded` | Move `data/` to scratch and link it (step 4) |
