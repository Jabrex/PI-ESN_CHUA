"""One master seed -> every random stream of the experiment.

An experiment is entered with ONE integer, ``base_seed``
(``CONFIG["base_seed"]``, overridable with ``run_experiment.py --seed``).
Every random quantity of the run is drawn from a generator whose
``SeedSequence`` is a node of the spawn tree rooted at
``np.random.SeedSequence(base_seed)``::

    SeedSequence(base_seed)
    |-- (0,)                    Chua trajectories (every repeat, every window)
    `-- (1, r)                  repeat r
        |-- (1, r, 0)           pilot: training bits, [own FIR], pilot noise,
        |                       noise-augmentation draws
        |-- (1, r, 1)           test: test bits, [own FIR], test noise
        |-- (1, r, 2)           reservoir weights W_in, W (torch.Generator seed)
        |-- (1, r, 3)           readout initialization (torch.Generator seed)
        |-- (1, r, 4, crc(ch))  shared block-fading FIR of channel `ch`
        `-- (1, r, 5)           validation transmission
    `-- (2, crc(name), ...)     named auxiliary streams (`aux_seq`): the demo,
                                standalone measurements, the Optuna sampler,
                                bootstraps, plot jitter, and the master seeds
                                of confirmation families (`family_seed`)

Changing ``base_seed`` therefore changes every one of these streams at
once; keeping it fixed reproduces all of them. Before 2026-11-21 only the
trajectories and the shared FIR followed ``base_seed``; the bits, the
noise and the reservoir came from the hard-coded integers ``10_000 + repeat``
and ``+ 5000`` and did not move with it.

Addressing. A node is built directly from its path,
``SeedSequence(base_seed, spawn_key=path)``. numpy defines ``spawn`` as
appending the child index to the parent's ``spawn_key``, so this is
bit-identical to reaching the node by repeated ``.spawn()`` from the root
(tests/test_seeding.py checks it). Addressing by path instead of by
spawning in order means a node never depends on how many siblings were
spawned before it: a resumed run, a joblib worker and the reference path
reach the same stream. Stream ids are FIXED -- never renumber, only append.

Design choice: common random numbers across SNR (and channel)
-------------------------------------------------------------
No node depends on ``snr_db``, and only the FIR node depends on the
channel type. Within one repeat, therefore, every SNR point of a BER curve
transmits the SAME test bits and the SAME pilot bits, through the SAME
standard-normal noise sequence -- ``channel.awgn`` draws ``N(0, sigma^2)``
as ``sigma * z`` from the stream, so only the scale ``sigma`` changes with
the SNR -- and, for multipath, through the SAME FIR. AWGN and multipath
cells of one repeat share the bits as well, and under the default
channel_realization = "shared" also the noise base. (Under "independent"
each multipath transmission draws its own FIR from the pilot / test stream
before the noise, so its noise sequence is offset from the AWGN cell's --
still identical across the SNR points of the multipath channel.)

Why: this is the classical common-random-numbers variance reduction. The
difference between two SNR points of one curve (or two channels of one
repeat) is not confounded with a different bit / noise / fading draw, so a
BER curve is smooth and monotone within a repeat and paired comparisons
across SNR are sharper. It does not bias any single point: each SNR point
on its own is still an unbiased estimate drawn from an independent stream
per repeat.

What it costs and how to report it: the points of one curve are NOT
independent samples of each other. Confidence intervals and tests must
treat the REPEAT as the unit of replication (repeats use independent
streams), never pool the error counts of different SNR points of one
repeat as if they were independent. A thesis statement to this effect:
"Within each repeat all SNR points (and both channel types) reuse the same
pilot and test bit sequences, the same unit-variance noise sequence
(scaled per SNR) and the same multipath realization (common random
numbers); repeats use independent streams derived from one master seed,
and all uncertainty is computed across repeats."

Determinism on the device
-------------------------
Seeding makes the INPUTS reproducible; ``enable_determinism`` makes the
arithmetic on them reproducible: ``torch.use_deterministic_algorithms(True)``
(raises on an op with no deterministic implementation rather than drifting
silently), deterministic cuDNN without autotuning, TF32 off and the cuBLAS
workspace pinned (``CUBLAS_WORKSPACE_CONFIG``, which cuBLAS reads when its
handle is created -- hence it is set when this module is imported, before
any CUDA work). The guarantee is "same code, same seed, same hardware and
software stack -> identical results". It is not CPU == GPU, nor across
GPU models or torch/CUDA versions: those use different kernels.
``determinism_report`` records the stack in every results manifest.
"""
from __future__ import annotations

import os
import sys
import zlib
from dataclasses import dataclass

import numpy as np

SEED_SCHEME = "seedsequence-tree-v1"

# THE master seed of the package -- the single place it is written down.
# run_experiment.CONFIG["base_seed"] is this value, and the scripts that do
# not import run_experiment (demo_text_pipeline.py, measure_undecimated_ber.py)
# read it from here, so every generator is locked to the same seed unless a
# --seed is given explicitly.
DEFAULT_BASE_SEED = 42

# root-level stream ids
STREAM_TRAJECTORY = 0
STREAM_REPEAT = 1
STREAM_AUX = 2
# per-repeat stream ids (third element of the path)
SUB_PILOT = 0
SUB_TEST = 1
SUB_RESERVOIR = 2
SUB_READOUT = 3
SUB_CHANNEL = 4
SUB_VALIDATION = 5

# cuBLAS reads this when its handle is created, i.e. at the first CUDA
# matmul of the process; set it as early as possible (importing this module
# is early enough for run_experiment.py and the test suite's conftest).
CUBLAS_WORKSPACE_CONFIG = ":4096:8"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)


def _cuda_initialized_now() -> bool:
    torch = sys.modules.get("torch")   # looked up, not imported: seeding stays torch-free
    try:
        return bool(torch is not None and torch.cuda.is_initialized())
    except Exception:
        return False


# True when the variable was in place before any CUDA context existed, i.e.
# before cuBLAS could have created its handle with another setting
_ENV_SET_AT_IMPORT = not _cuda_initialized_now()


def _check_seed(base_seed) -> int:
    if isinstance(base_seed, (bool, np.bool_)) or not isinstance(base_seed, (int, np.integer)):
        raise TypeError(f"base_seed must be an integer, got {base_seed!r}")
    if int(base_seed) < 0:
        raise ValueError(f"base_seed must be >= 0, got {base_seed}")
    return int(base_seed)


def node(base_seed: int, *path: int) -> np.random.SeedSequence:
    """The SeedSequence at `path` in the tree rooted at SeedSequence(base_seed)."""
    return np.random.SeedSequence(_check_seed(base_seed), spawn_key=tuple(int(p) for p in path))


def root(base_seed: int) -> np.random.SeedSequence:
    return node(base_seed)


def label_tag(label: str) -> int:
    """Stable integer of a text label (a channel type, an auxiliary stream
    name). CRC-32, not hash(): str hashing is salted per process."""
    return zlib.crc32(str(label).encode("utf-8"))


channel_tag = label_tag


def torch_seed(seq: np.random.SeedSequence) -> int:
    """A non-negative 63-bit integer for torch.Generator.manual_seed, drawn
    from `seq` (deterministic in `seq`)."""
    return int(seq.generate_state(1, dtype=np.uint64)[0] >> np.uint64(1))


def int_seed(seq: np.random.SeedSequence, bits: int = 63) -> int:
    """A non-negative integer of at most `bits` bits drawn from `seq`, for
    libraries that take an int seed (torch: 63, optuna / legacy numpy: 32)."""
    if not 1 <= int(bits) <= 63:
        raise ValueError(f"bits must be in 1..63, got {bits}")
    return int(seq.generate_state(1, dtype=np.uint64)[0] >> np.uint64(64 - int(bits)))


# --------------------------------------------------------------------------
# auxiliary streams: everything that is not a repeat of the experiment grid
# --------------------------------------------------------------------------
#
# (2, crc(name), ...) -- one named subtree per consumer that needs randomness
# outside the per-repeat streams: a demo, a standalone measurement, a
# hyperparameter sampler, a bootstrap, a plotting jitter, a confirmation
# family. Named, so adding a consumer never shifts another one's stream.

def aux_seq(base_seed: int, name: str, *path: int) -> np.random.SeedSequence:
    return node(base_seed, STREAM_AUX, label_tag(name), *path)


def aux_rng(base_seed: int, name: str, *path: int) -> np.random.Generator:
    return np.random.default_rng(aux_seq(base_seed, name, *path))


def aux_int(base_seed: int, name: str, *path: int, bits: int = 63) -> int:
    return int_seed(aux_seq(base_seed, name, *path), bits=bits)


def family_seed(base_seed: int, family: str) -> int:
    """The master seed of a named confirmation FAMILY of repeats (fresh
    trajectories, pilots, noise and reservoirs for a confirmation run on
    data the selection never saw), itself derived from `base_seed`. A
    family is used exactly like `base_seed`: cfg["base_seed"] =
    family_seed(...), and every stream follows from it. 31 bits, so the
    value stays readable in configs and manifests."""
    return aux_int(base_seed, f"family:{family}", bits=31)


def trajectory_seq(base_seed: int) -> np.random.SeedSequence:
    """Seed of the one `chua.simulate_batch` call that integrates every
    window of every repeat (initial-condition jitter)."""
    return node(base_seed, STREAM_TRAJECTORY)


@dataclass(frozen=True)
class RepeatSeeds:
    """All random streams of one repeat, derived from (base_seed, repeat).

    Every accessor returns a FRESH generator / the same integer on each
    call, so two consumers that must see the same draws (the cached
    harness path and the reference path, the pilot of every lambda) simply
    ask again. Nothing here depends on snr_db, by design (module docstring).
    """
    base_seed: int
    repeat: int

    def __post_init__(self):
        _check_seed(self.base_seed)
        if int(self.repeat) < 0:
            raise ValueError(f"repeat must be >= 0, got {self.repeat}")

    def seq(self, *sub: int) -> np.random.SeedSequence:
        return node(self.base_seed, STREAM_REPEAT, int(self.repeat), *sub)

    def pilot_rng(self) -> np.random.Generator:
        """Pilot transmission, draw order bits -> [own FIR] -> noise ->
        augmentation noise 1..K (pipeline.train_receiver)."""
        return np.random.default_rng(self.seq(SUB_PILOT))

    def test_rng(self) -> np.random.Generator:
        """Test transmission, draw order bits -> [own FIR] -> noise."""
        return np.random.default_rng(self.seq(SUB_TEST))

    def validation_rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seq(SUB_VALIDATION))

    def channel_rng(self, channel_type: str) -> np.random.Generator:
        """The shared block-fading FIR of `channel_type` in this repeat
        (channel_realization = "shared"). Independent of snr_db."""
        return np.random.default_rng(self.seq(SUB_CHANNEL, channel_tag(channel_type)))

    @property
    def reservoir_seed(self) -> int:
        """esn.ESNCore(seed=...): identical for every receiver, lambda,
        reservoir size, train_bits, channel and SNR of the repeat."""
        return torch_seed(self.seq(SUB_RESERVOIR))

    @property
    def readout_seed(self) -> int:
        """esn.train_readout(seed=...): the readout's random initialization
        (used only when ridge_init is off)."""
        return torch_seed(self.seq(SUB_READOUT))


def repeat_seeds(base_seed: int, repeat: int) -> RepeatSeeds:
    return RepeatSeeds(_check_seed(base_seed), int(repeat))


# --------------------------------------------------------------------------
# device determinism
# --------------------------------------------------------------------------

def enable_determinism(enabled: bool = True) -> dict:
    """Make torch's arithmetic reproducible run to run (module docstring).
    Returns `determinism_report()` so the caller can log what was set."""
    import warnings

    import torch

    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
        if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in (":4096:8", ":16:8"):
            raise RuntimeError(f"CUBLAS_WORKSPACE_CONFIG={os.environ['CUBLAS_WORKSPACE_CONFIG']!r} does not "
                               "make cuBLAS deterministic; unset it or use ':4096:8' / ':16:8'")
        if torch.cuda.is_available() and torch.cuda.is_initialized() and not _ENV_SET_AT_IMPORT:
            warnings.warn("CUDA was initialized before seeding set CUBLAS_WORKSPACE_CONFIG; import seeding "
                          "(or run_experiment) before any CUDA work, or export the variable in the shell",
                          RuntimeWarning, stacklevel=2)
    torch.use_deterministic_algorithms(bool(enabled))
    torch.backends.cudnn.deterministic = bool(enabled)
    torch.backends.cudnn.benchmark = False
    if enabled:
        # TF32 is deterministic but changes the rounding of float32 matmuls
        # by GPU generation; keep full float32 so results are comparable.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    return determinism_report()


def determinism_report() -> dict:
    """The settings and the software/hardware stack the determinism
    guarantee is conditional on; written into every results manifest."""
    import torch

    cuda = torch.cuda.is_available()
    return {
        "seed_scheme": SEED_SCHEME,
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": (torch.backends.cudnn.version() if cuda else None),
        "device_name": (torch.cuda.get_device_name(0) if cuda else "cpu"),
        "torch_num_threads": int(torch.get_num_threads()),
    }
