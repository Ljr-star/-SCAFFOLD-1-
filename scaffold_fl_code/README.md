# Resource-Aware SCAFFOLD — reference implementation

Code accompanying the manuscript *"A Resource-Aware SCAFFOLD Framework for
Communication-Efficient Federated Learning Across Heterogeneous Mobile Devices"*.
It implements the complete framework of Section 2 (resource-aware grouping,
SCAFFOLD control variates, bandwidth-adaptive Top-k sparsity with 8-bit
quantisation and error feedback, time-windowed semi-synchronous aggregation)
together with the accounting, statistics and evaluation conventions used in
Sections 3–5 and in the Supplementary Material.

All code and comments are in English. The package is deliberately small and
dependency-light: the NumPy engine runs everywhere (synthetic Non-IID data, no
download, CPU only) and the PyTorch engine reproduces the CIFAR-10 / ResNet-18
setting of the paper.

## 1. Files

| File | Content | Paper section / table |
|---|---|---|
| `config.py` | every hyper-parameter, the 10 seeds, the 80-round budget, tier profiles, power model | 4.2, 5.5, 5.9, 5.10.2 |
| `resource_traces.py` | device population (CPU / memory / bandwidth), K-Means grouping, re-clustering trigger, round traces (latency, dropout, RTT), energy model | 2.1, 4.1, 4.2, 5.9 |
| `compression.py` | Formula (5), Equation (5a) helpers, Top-k + 8-bit quantiser, error feedback (Formula (6)), independent buffer for the control stream (kc = 0.8), payload accounting | 2.3, 3.1, 3.2, 5.5 |
| `engines.py` | NumPy MLP + synthetic Dirichlet data; PyTorch ResNet-18 + CIFAR-10 Dirichlet partition; local SCAFFOLD / FedProx / FedAvg updates | 4.1, 4.2 |
| `federated.py` | round loop, time-window admission, aggregation weights W1–W5 (Formula (7)), global control update (Formula (8)) and the W5 bias-corrected term, FedBuff-style buffered aggregation | 2.4, 5.4, 5.8, 5.10.3 |
| `accounting.py` | per-stream payload accounting, downlink broadcast, Table 15 reference computation, Table 2 / Table 4 style aggregation | 3.1, 5.10.2 |
| `stats.py` | paired two-sided t-test, Holm–Bonferroni, Cliff's delta, bootstrap CI | 5.1, Table 3 |
| `run_experiments.py` | command-line entry point | Tables 2, 3, 15 |

## 2. Install

```
python -m pip install -r requirements.txt
```

Only `numpy` is required for the NumPy engine; `scipy` is needed for the
statistics; `torch` + `torchvision` are needed only for `--engine torch`.

## 3. Run

```bash
# (a) stream-by-stream traffic accounting, no training (Table 15)
python run_experiments.py --accounting

# (b) quick end-to-end check of the whole pipeline (a few seconds)
python run_experiments.py --smoke

# (c) main comparison with the NumPy engine, 10 seeds, 80 rounds
python run_experiments.py --engine numpy --seeds 10 --rounds 80

# (d) paper setting: CIFAR-10 / ResNet-18 (needs torch, torchvision, data download)
python run_experiments.py --engine torch --seeds 10 --rounds 80

# (e) single method / custom subset
python run_experiments.py --methods ours no_grouping scaffold --seeds 3
```

Outputs are written to `results/`: `table15_accounting.md`, `main_table.md`,
`statistics.md` and `metrics.json` (per-seed accuracies included).

## 4. Methods implemented

| `--methods` key | Configuration | Corresponding row |
|---|---|---|
| `fedavg` | no control variates, no compression, synchronous, uniform local workload | FedAvg |
| `fedprox` | FedAvg + proximal term `mu = 0.01` | FedProx |
| `scaffold` | SCAFFOLD control variates, full precision, synchronous | SCAFFOLD (full-precision) |
| `scaffold_topk` | SCAFFOLD + fixed `k = 0.05`, 8-bit, error feedback | SCAFFOLD + Top-k + Q |
| `no_grouping` | identical CV compression (`kc = 0.8`, 8-bit, separate buffer), identical Top-k/8-bit model compression, identical window, but **no** resource grouping and **no** differentiated training | CV-comp control row of Table 2 |
| `ours` | full framework, W4 weighting | Ours (W4) |
| `ours_w5` | full framework, W5 bias-corrected weighting | Ours (W5) |
| `fedbuff` | buffered asynchronous aggregator, staleness bound `S = 4`, decay `0.5^s`, no window | FedBuff reference |

## 5. What the code reproduces exactly, and what it approximates

Reproduced exactly (identical formulas, identical constants):

* Formula (2) scoring with `alpha, beta, gamma = 0.5, 0.2, 0.3` and the K-Means
  grouping of Section 2.1, initialised on the 33rd/67th percentiles of `R_i`;
* Formula (5) with `k_base = 0.10`, `lambda = 2.0`, `k_min = 0.035`,
  `k_max = 0.10`, and its derivation (Equation (5a)) in
  `compression.energy_floor_retention`;
* Top-k selection priced at 24 bits per index, 8-bit values with per-block
  scaling, and the two independent error-feedback buffers (Formula (6));
* Formula (7) weights (W1–W4) and Formula (8) global control update, including
  the cached increments of dropped clients with the bias correction of W5;
* the unified traffic scope of Table 15: 80 rounds, 30 sampled clients per
  round, uplink = model update (values + scales + indices + header) +
  control-variable increment, downlink = broadcast, end-to-end total;
* paired t-test + Holm–Bonferroni + Cliff's delta of Table 3.

Deliberately approximate:

* **Data.** The NumPy engine uses a synthetic 10-class Gaussian dataset with a
  Dirichlet(`alpha = 0.3`) client partition, generated on the fly, so the code
  runs without downloading CIFAR-10. Absolute accuracies are therefore not
  those of the paper; `--engine torch` uses the real CIFAR-10 / ResNet-18
  pipeline instead.
* **Latency.** The per-round window is the adaptive 85th percentile of the
  observed group upload latency (Algorithm 1, line 4) instead of the fixed
  `Tw = 6 s` value used for reporting; the fixed value is kept in
  `config.window_tw` and the tier shares are in `config.group_share`.
* **Energy.** The per-round energy is the modelled training plus transmission
  energy using the two board profiles of Table 17 (Raspberry Pi 4: 4.1 W /
  1.6 W; Jetson Xavier NX: 9.8 W / 1.9 W).
* **FedBuff.** Staleness is simulated by training on a snapshot of the global
  model up to `S` rounds old, and stale updates are weighted by `0.5^s`; the
  control-variate recursion is not affected (FedBuff carries none).
* **Participation semantics.** `Result.participation` counts admitted clients
  over sampled clients; the synchronous baselines admit every non-dropped
  client, so the advantage of the time window appears in the per-round waiting
  time (about 37 s for the proposed framework against about 219 s for FedAvg
  and 435 s for full-precision SCAFFOLD in the default setting) rather than in
  the participation rate. The participation / blocking figures of Table 5 need
  the stricter blocking semantics of Section 5.4 (a round counts as blocked when
  fewer than half of the sampled clients arrive), which this simulator reports
  through `Result.blockage`.

## 6. Expected order of magnitude

Running `--accounting` reproduces Table 15 to within a few per cent:
full-precision SCAFFOLD ≈ 429 GB end to end, the proposed framework ≈ 55.6 GB
(ratio ≈ 7.7×), because the retention ratios are averaged per client over the
truncated log-normal bandwidth draw (the paper reports the group-mean
barycentre of the same curve). The main comparison, run with the paper
hyper-parameters, reproduces the qualitative ordering of Table 2: SCAFFOLD-type
methods clearly above FedAvg/FedProx/FedDyn on Non-IID data, the compressed
variants lowering the uplink by an order of magnitude, and the proposed
framework matching full-precision SCAFFOLD accuracy at a fraction of the
communication.

## 7. Note on the Code availability statement

The manuscript's Code availability statement points to a Zenodo DOI
(`10.5281/zenodo.14218573`). This folder is the code that should be archived
there; update the DOI in the manuscript once the record is created.
