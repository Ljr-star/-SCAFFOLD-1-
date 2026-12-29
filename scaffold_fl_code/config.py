"""Central configuration of the Resource-Aware SCAFFOLD framework.

Every constant below is taken from the manuscript
"A Resource-Aware SCAFFOLD Framework for Communication-Efficient Federated
Learning Across Heterogeneous Mobile Devices" (Section 4.2, Section 5.5,
Section 5.10.2) so that the simulator reproduces the reported setting.
"""
from dataclasses import dataclass, field
from typing import Dict, Tuple

# Parameter count of ResNet-18 for CIFAR-10 (3x32x32 input, 10 classes).
RESNET18_CIFAR_PARAMS = 11_173_962


@dataclass
class Config:
    # ---------------- global training protocol (Section 4.2) ----------------
    rounds: int = 80                      # common round budget of every table
    n_clients: int = 100                  # virtual terminal nodes
    clients_per_round: int = 30           # |S_t| in Algorithm S1
    seeds: Tuple[int, ...] = tuple(range(10))
    n_classes: int = 10
    dirichlet_alpha: float = 0.3          # Non-IID level of the main experiments

    # ---------------- local training (Section 2.1 / 4.2) --------------------
    epochs_by_group: Dict[str, int] = field(
        default_factory=lambda: {"high": 5, "medium": 3, "low": 2})
    batch_by_group: Dict[str, int] = field(
        default_factory=lambda: {"high": 64, "medium": 48, "low": 32})
    lr: float = 0.01                      # eta_0, decayed by 0.98 per round
    lr_decay: float = 0.98
    momentum: float = 0.9
    weight_decay: float = 5e-4
    mu_prox: float = 0.01                 # FedProx proximal coefficient

    # ---------------- resource model (Section 2.1 / 4.1) --------------------
    cpu_mean_ghz: float = 2.1
    cpu_std_ghz: float = 0.55             # N(2.1, 0.55^2), truncated to [0.8, 3.4]
    cpu_range_ghz: Tuple[float, float] = (0.8, 3.4)
    mem_range_gb: Tuple[float, float] = (1.0, 8.0)
    bw_lognormal_mu: float = 1.80         # ln B ~ N(1.80, 0.60^2), truncated to [1, 20] Mbps
    bw_lognormal_sigma: float = 0.60
    bw_range_mbps: Tuple[float, float] = (1.0, 20.0)
    score_w_cpu: float = 0.5              # alpha, beta, gamma of Formula (2)
    score_w_mem: float = 0.2
    score_w_bw: float = 0.3
    re_cluster_threshold: float = 0.15    # Section 2.1 re-clustering trigger

    # ---------------- bandwidth-adaptive compression (Section 2.3) ----------
    k_base: float = 0.10                  # Formula (5)
    lam: float = 2.0
    k_min: float = 0.035
    k_max: float = 0.10
    rho_energy: float = 10.0              # energy-capture curve S(k) = rho k / (1 + rho k)
    gamma0_floor: float = 0.5
    value_bits: int = 8                   # 8-bit quantisation of retained values
    index_bits: int = 24                  # ceil(log2 d) bits per retained index
    scale_block: int = 512                # per-block scaling factors of the 8-bit code
    header_bytes: int = 32                # version id, timestamps, resource id
    kc: float = 0.8                       # retention ratio of the control-variate stream
    control_bits: int = 8

    # ---------------- semi-synchronous window (Section 2.4) -----------------
    window_tw: float = 6.0                # default round window (simulation), seconds
    window_ema_alpha: float = 0.7         # alpha_w of the scheduling rule
    window_priority_offset: float = 0.2   # 0.2 x W_g for the high-resource tier
    deadline_extension: float = 0.10      # +10% for above-average upload latency
    group_share: Dict[str, float] = field(
        default_factory=lambda: {"high": 0.45, "medium": 0.70, "low": 1.00})
    dropout_p: float = 0.10               # nominal disconnection rate
    rtt_range: Tuple[float, float] = (0.05, 0.15)

    # ---------------- simulated latency / energy model (Section 5.9) --------
    # simulated per-round training time per tier (Table 13, simulator column)
    train_time_by_group: Dict[str, float] = field(
        default_factory=lambda: {"high": 0.6, "medium": 1.6, "low": 3.4})
    # power profiles calibrated on the two prototyping boards (Table 12/17 note)
    power_train_w: Dict[str, float] = field(
        default_factory=lambda: {"high": 9.8, "medium": 5.2, "low": 4.1})
    power_tx_w: Dict[str, float] = field(
        default_factory=lambda: {"high": 1.9, "medium": 1.8, "low": 1.6})

    # ---------------- aggregation weights (Formula (7), Section 5.8) --------
    scheme: str = "W4"                    # W1 | W2 | W3 | W4 | W5
    w5_participation_hat: float = 0.91    # p-hat used by the bias-corrected W5

    # ---------------- model size for accounting ------------------------------
    model_params: int = RESNET18_CIFAR_PARAMS

    # ---------------- experiment engine --------------------------------------
    engine: str = "numpy"                 # "numpy" (synthetic data) or "torch" (CIFAR-10)
    synthetic_dim: int = 64               # feature dimension of the synthetic dataset
    synthetic_hidden: int = 32
    synthetic_samples: int = 6000
    synthetic_noise: float = 2.4          # within-class noise of the synthetic dataset
    synthetic_train_time: float = 0.0     # >0 overrides the per-tier training time
