"""Sanity checks for degradation.py. Run: python test_degradation.py"""
import numpy as np
from degradation import DegradationSpec, select_electrodes, degrade, feature_columns


def test_same_seed_same_hardware():
    a = select_electrodes(DegradationSpec(n_affected=32, seed=7))
    b = select_electrodes(DegradationSpec(n_affected=32, seed=7))
    assert np.array_equal(a, b)


def test_clustered_stays_in_one_array():
    e = select_electrodes(DegradationSpec(n_affected=64, selection="clustered", array_id=2))
    assert e.min() == 128 and e.max() == 191


def test_kills_both_columns():
    spec = DegradationSpec(n_affected=8, seed=1)
    e = select_electrodes(spec)
    x = np.random.randn(50, 512).astype(np.float32)
    y = degrade(x, e, spec, np.random.default_rng(0))
    assert np.all(y[:, e] == 0) and np.all(y[:, e + 256] == 0)


def test_survivors_untouched():
    spec = DegradationSpec(n_affected=8, seed=1)
    e = select_electrodes(spec)
    alive = np.setdiff1d(np.arange(512), feature_columns(e))
    x = np.random.randn(50, 512).astype(np.float32)
    y = degrade(x, e, spec, np.random.default_rng(0))
    assert np.array_equal(x[:, alive], y[:, alive])


def test_original_not_modified():
    spec = DegradationSpec(n_affected=8, seed=1)
    x = np.random.randn(50, 512).astype(np.float32)
    before = x.copy()
    degrade(x, select_electrodes(spec), spec, np.random.default_rng(0))
    assert np.array_equal(x, before)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"pass  {name}")
