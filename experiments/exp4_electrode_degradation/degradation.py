from dataclasses import dataclass
import numpy as np

N_ELECTRODES = 256
N_PER_ARRAY = 64
N_ARRAYS = 4

"""
Simulated electrode degradation for the frozen Brain-to-text '25 decoder.

"""

@dataclass(frozen=True)
class DegradationSpec:
    n_affected: int = 0
    selection: str = "random" 
    failure: str = "kill"
    attenuate: float = 0.3
    noise_sigma: float = 0.5
    array_id: int | None = None
    seed: int = 0

    
def select_electrodes(spec):
    """
    Which electrodes fail. Fixed through the seed, so the same HARDWARE is broken
    on every trial.

    """

    rng = np.random.default_rng(spec.seed)
    if spec.n_affected <= 0:
        return np.array([], dtype = int)
    if spec.selection == "random":
        return np.sort(rng.choice(N_ELECTRODES, size = spec.n_affected, replace=False))
    if spec.selection == "clustered":
        start = spec.array_id if spec.array_id is not None else int (rng.integers(N_ARRAYS))
        order = [((start + i) % N_ARRAYS) * N_PER_ARRAY + j
                    for i in range(N_ARRAYS) for j in range(N_PER_ARRAY)]

        return np.sort(np.array(order[:spec.n_affected], dtype = int))
    raise ValueError(f"unknown selection: {spec.selection}")

def feature_columns(electrodes):
    """Electrode k owns column k (threshold crossings) and k+256 (spike band power)."""
    e = np.asarray(electrodes, dtype=int)
    return np.concatenate([e, e + N_ELECTRODES])


def degrade(features, electrodes, spec, rng):
    """features: (T, 512). Returns a degraded copy. rng supplies fresh noise per trial."""
    out = np.asarray(features, dtype=np.float32).copy()
    if electrodes.size == 0:
        return out
    cols = feature_columns(electrodes)
    if spec.failure == "kill":
        out[:, cols] = 0.0
    elif spec.failure == "corrupt":
        out[:, cols] *= spec.attenuate
        if spec.noise_sigma > 0:
            out[:, cols] += rng.normal(
                0.0, spec.noise_sigma, size=out[:, cols].shape
            ).astype(np.float32)
    else:
        raise ValueError(f"unknown failure: {spec.failure}")
    return out

