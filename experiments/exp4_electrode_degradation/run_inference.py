"""Run the frozen RNN over every validation trial at one degradation level; save logits."""
import argparse
import numpy as np
import pandas as pd
import torch
import os

from smoke import REPO, load_model      # importing smoke also puts the repo's model code on the path
from evaluate_model_helpers import load_h5py_file, runSingleDecodingStep
from degradation import DegradationSpec, select_electrodes, degrade

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)          # e.g. cache/clean.npy
    p.add_argument("--split", default="val")
    p.add_argument("--n_affected", type=int, default=0)
    p.add_argument("--selection", default="random")
    p.add_argument("--failure", default="kill")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--array_id", type=int, default=None)

    return p.parse_args()

def main():
    a = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, margs = load_model(device)
    sessions = margs["dataset"]["sessions"]
    csv = pd.read_csv(REPO / "data" / "t15_copyTaskData_description.csv")

    spec = DegradationSpec(n_affected=a.n_affected, selection=a.selection,
                           failure=a.failure, seed=a.seed, array_id=a.array_id)
    electrodes = select_electrodes(spec)
    rng = np.random.default_rng(spec.seed + 10_000)
    print(f"device: {device}   dead electrodes ({len(electrodes)}): {electrodes.tolist()}")
    records = []
    for session in sessions:
        h5 = REPO / "data" / "hdf5_data_final" / session / f"data_{a.split}.hdf5"
        if not h5.exists():
            continue                     # train-only session
        d = load_h5py_file(str(h5), csv)
        for i in range(len(d["neural_features"])):
            x = degrade(d["neural_features"][i], electrodes, spec, rng)
            x = torch.from_numpy(x[None]).to(device, dtype=torch.bfloat16)
            logits = runSingleDecodingStep(x, sessions.index(session), model, margs, device)
            records.append({
                "session": session,
                "corpus": d["corpus"][i],
                "sentence": d["sentence_label"][i],
                "logits": logits[0].astype(np.float16),
                "true_phonemes": np.asarray(d["seq_class_ids"][i][: d["seq_len"][i]]),
            })
        print(f"{session}: {len(records)} trials so far", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.save(a.out, np.array(records, dtype=object), allow_pickle=True)
    print(f"wrote {len(records)} trials -> {a.out}")


if __name__ == "__main__":
    main()
