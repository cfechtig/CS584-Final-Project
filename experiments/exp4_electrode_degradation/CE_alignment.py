"""Per-frame phoneme labels from the frozen CTC decoder, for cross-entropy training."""
import numpy as np
import argparse
import os
import h5py
import torch

from smoke import REPO, load_model      # also puts the repo's model code on the path
from data_augmentations import gauss_smooth



def ctc_force_align(log_probs, labels, blank=0):
    """Most likely frame-by-frame path that spells `labels` exactly.
    log_probs: (T, C) log-softmax; labels: (L,) phoneme ids without blanks.
    Returns (T,) per-frame class ids, or None if the labels can't fit in T frames."""

    T = log_probs.shape[0]
    ext = np.full(2 * len(labels) + 1, blank, dtype=int)
    ext[1::2] = labels                          # blank, p1, blank, p2, ..., blank
    S = len(ext)
    # a state may jump over the blank before it only if it's a different phoneme
    skip = np.zeros(S, dtype=bool)
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    score = np.full(S, -np.inf)
    score[0] = log_probs[0, ext[0]]
    if S > 1:
        score[1] = log_probs[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)      # 0 = stay, 1 = from previous, 2 = skip
    for t in range(1, T):
        stay = score
        prev = np.concatenate([[-np.inf], score[:-1]])
        jump = np.full(S, -np.inf)
        jump[2:] = np.where(skip[2:], score[:-2], -np.inf)

        cand = np.stack([stay, prev, jump])
        back[t] = cand.argmax(0)
        score = cand.max(0) + log_probs[t, ext]

    end = S - 1 if S == 1 or score[S - 1] >= score[S - 2] else S - 2
    if not np.isfinite(score[end]):
        return None
    path = np.empty(T, dtype=int)
    s = end
    for t in range(T - 1, -1, -1):
        path[t] = ext[s]
        s -= int(back[t, s])
    return path

def frame_log_probs(model, margs, feats, day_idx, device):
    """Log-probabilities per output frame, smoothed exactly as in training ('same' padding),
    so the frame count matches the trainer's adjusted_lens."""
    t = margs["dataset"]["data_transforms"]
    x = torch.from_numpy(feats[None]).to(device, torch.float32)
    with torch.no_grad():
        x = gauss_smooth(inputs=x, device=device,
                        smooth_kernel_std=t["smooth_kernel_std"],
                        smooth_kernel_size=t["smooth_kernel_size"])
        logits = model(x, torch.tensor([day_idx], device=device))
    return logits[0].float().log_softmax(-1).cpu().numpy()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=os.path.expanduser("~/b2t/alignments"))
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, margs = load_model(device)
    sessions = margs["dataset"]["sessions"]
    patch, stride = margs["model"]["patch_size"], margs["model"]["patch_stride"]

    done = failed = 0
    for day_idx, session in enumerate(sessions):
        for split in ("train", "val"):
            src = REPO / "data" / "hdf5_data_final" / session / f"data_{split}.hdf5"
            if not src.exists():
                continue
            dst = os.path.join(a.out_dir, session, f"data_{split}.hdf5")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with h5py.File(src, "r") as fin, h5py.File(dst, "w") as fout:
                for key in fin:
                    g = fin[key]
                    feats = g["input_features"][:]
                    labels = g["seq_class_ids"][: g.attrs["seq_len"]]
                    lp = frame_log_probs(model, margs, feats, day_idx, device)
                    expected = (g.attrs["n_time_steps"] - patch) // stride + 1
                    assert lp.shape[0] == expected, (session, key, lp.shape[0], expected)
                    path = ctc_force_align(lp, labels)
                    if path is None:
                        failed += 1
                        continue
                    fout.create_dataset(f"{key}/frame_labels", data=path.astype(np.int8))
                    done += 1
        print(f"{session}: {done} aligned, {failed} could not fit", flush=True)


if __name__ == "__main__":
    main()
