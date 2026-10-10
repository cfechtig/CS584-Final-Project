"""Inference with the frozen pretrained RNN (upstream GRUDecoder), mirroring upstream evaluate_model.py."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

from . import paths
from .data import Trial

# Upstream model code is not a package; import it from the submodule.
_MODEL_TRAINING = str(paths.UPSTREAM_DIR / "model_training")
if _MODEL_TRAINING not in sys.path:
    sys.path.insert(0, _MODEL_TRAINING)

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from rnn_model import GRUDecoder  # noqa: E402
from data_augmentations import gauss_smooth  # noqa: E402


class PretrainedRNN:
    def __init__(self, model_dir: Path = paths.RNN_MODEL_DIR, device: Optional[str] = None):
        self.args = OmegaConf.load(Path(model_dir) / "checkpoint" / "args.yaml")
        self.sessions = list(self.args["dataset"]["sessions"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        a = self.args
        self.model = GRUDecoder(
            neural_dim=a["model"]["n_input_features"],
            n_units=a["model"]["n_units"],
            n_days=len(self.sessions),
            n_classes=a["dataset"]["n_classes"],
            rnn_dropout=a["model"]["rnn_dropout"],
            input_dropout=a["model"]["input_network"]["input_layer_dropout"],
            n_layers=a["model"]["n_layers"],
            patch_size=a["model"]["patch_size"],
            patch_stride=a["model"]["patch_stride"],
        )
        ckpt = torch.load(Path(model_dir) / "checkpoint" / "best_checkpoint", map_location="cpu", weights_only=False)
        state = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def logits(self, features: np.ndarray, session: str) -> np.ndarray:
        """Frame-level logits (T', 41) for one trial; T' ~= (T - 14) / 4 + 1 after patching."""
        a = self.args
        # Upstream runs in bfloat16 autocast on GPU; fall back to float32 on CPU.
        use_amp = bool(a["use_amp"]) and self.device.type == "cuda"
        dtype = torch.bfloat16 if use_amp else torch.float32
        x = torch.tensor(features[None], device=self.device, dtype=dtype)
        day_idx = torch.tensor([self.sessions.index(session)], device=self.device)
        with torch.autocast(device_type=self.device.type, enabled=use_amp, dtype=torch.bfloat16):
            x = gauss_smooth(
                inputs=x,
                device=self.device,
                smooth_kernel_std=a["dataset"]["data_transforms"]["smooth_kernel_std"],
                smooth_kernel_size=a["dataset"]["data_transforms"]["smooth_kernel_size"],
                padding="valid",
            )
            out = self.model(x=x, day_idx=day_idx, states=None, return_state=False)
        return out[0].float().cpu().numpy()

    def run(
        self,
        trials: Iterable[Trial],
        transform: Optional[Callable[[Trial], np.ndarray]] = None,
        progress: bool = True,
    ) -> list[np.ndarray]:
        """Logits for each trial. `transform(trial) -> features` lets experiments (e.g. electrode
        degradation) modify the neural input without touching the model code."""
        trials = list(trials)
        it = trials
        if progress:
            from tqdm import tqdm
            it = tqdm(trials, desc="RNN inference", unit="trial")
        return [self.logits(transform(t) if transform else t.features, t.session) for t in it]
