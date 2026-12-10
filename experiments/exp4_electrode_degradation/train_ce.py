"""
Retrain the GRU decoder with CTC (control) or cross-entropy on forced-alignment frame labels.
Reuses the repo's trainer unchanged; only the dataset and the loss are swapped.

"""
import argparse
import sys
from pathlib import Path
import h5py
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from omegaconf import OmegaConf

REPO = Path.home() / "b2t" / "nejm-brain-to-text"
ALIGN = Path.home() / "b2t" / "alignments"
sys.path.insert(0, str(REPO / "model_training"))

import rnn_trainer
from dataset import BrainToTextDataset

class AlignedDataset(BrainToTextDataset):
    """Same batches as the repo's dataset, plus per-frame labels padded with -100 (ignored by the loss)."""

    def __getitem__(self, idx):
        batch = super().__getitem__(idx)
        labels = []
        for d, trials in self.batch_index[idx].items():
            src = Path(self.trial_indicies[d]["session_path"])
            with h5py.File(ALIGN / src.parent.name / src.name, "r") as f:
                for t in trials:
                    labels.append(torch.from_numpy(f[f"trial_{t:04d}/frame_labels"][:].astype("int64")))
        assert len(labels) == len(batch["n_time_steps"]), "frame labels out of step with the batch"
        batch["frame_labels"] = pad_sequence(labels, batch_first=True, padding_value=-100)
        return batch

class FrameCE:
    """Drop-in for the trainer's CTCLoss: same call, same per-trial output,
    but scores each frame against its forced-alignment label."""

    def __init__(self):
        self.frame_labels = None          # set for every batch by FeedLabels below

    def __call__(self, log_probs, targets, input_lengths, target_lengths):
        lp = log_probs.permute(1, 0, 2).float()          # (time, batch, class) -> (batch, time, class)
        y = self.frame_labels.to(lp.device)[:, : lp.shape[1]]
        if y.shape[1] < lp.shape[1]:
            y = F.pad(y, (0, lp.shape[1] - y.shape[1]), value=-100)
        nll = F.nll_loss(lp.transpose(1, 2), y, ignore_index=-100, reduction="none")
        return nll.sum(1)                 # summed over frames, like CTC's per-trial loss


class FeedLabels:
    """Wraps a data loader: before the trainer sees each batch, hand its frame labels to the loss."""

    def __init__(self, loader, loss):
        self.loader, self.loss = loader, loss

    def __iter__(self):
        for batch in self.loader:
            self.loss.frame_labels = batch["frame_labels"]
            yield batch

    def __len__(self):
        return len(self.loader)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--loss", choices=["ctc", "ce"], required=True)
    p.add_argument("--out", default="trained_models")
    p.add_argument("--batches", type=int, default=None)   # short test run, e.g. --batches 400
    a = p.parse_args()

    args = OmegaConf.load(REPO / "model_training" / "rnn_args.yaml")
    args.gpu_number = "0"                                   # one-GPU jobs only have GPU 0
    args.dataset.dataset_dir = str(REPO / "data" / "hdf5_data_final")
    args.dataset.data_transforms.random_cut = 0            # trimming would shift the fixed frame labels
    out = Path(a.out).resolve() / a.loss
    args.output_dir = str(out)
    args.checkpoint_dir = str(out / "checkpoint")
    if a.batches:
        args.num_training_batches = a.batches
        args.batches_per_val_step = a.batches // 2         # make sure a short run also validates

    if a.loss == "ce":
        rnn_trainer.BrainToTextDataset = AlignedDataset    # trainer now builds our dataset
    trainer = rnn_trainer.BrainToTextDecoder_Trainer(args)
    if a.loss == "ce":
        trainer.ctc_loss = FrameCE()
        trainer.train_loader = FeedLabels(trainer.train_loader, trainer.ctc_loss)
        trainer.val_loader = FeedLabels(trainer.val_loader, trainer.ctc_loss)
    trainer.train()


if __name__ == "__main__":
    main()
