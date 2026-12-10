"""
Load the frozen RNN, decode one trial, print phonemes.

"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml

REPO = Path.home() / "b2t" / "nejm-brain-to-text"
sys.path.insert(0, str(REPO / "model_training"))

from rnn_model import GRUDecoder
from evaluate_model_helpers import load_h5py_file, runSingleDecodingStep, LOGIT_TO_PHONEME


def load_model(device):
    ckpt_dir = REPO / "data" / "t15_pretrained_rnn_baseline" / "checkpoint"
    args = yaml.safe_load(open(ckpt_dir / "args.yaml"))
    m = args["model"]
    model = GRUDecoder(
        neural_dim = m["n_input_features"],
        n_units = m["n_units"],
        n_days = len(args["dataset"]["sessions"]),
        n_classes = args["dataset"]["n_classes"],
        rnn_dropout = m["rnn_dropout"],
        input_dropout = m["input_network"]["input_layer_dropout"],
        n_layers = m["n_layers"],
        patch_size = m["patch_size"],
        patch_stride = m["patch_stride"],
    )

    ckpt = torch.load(ckpt_dir / "best_checkpoint", map_location="cpu", weights_only=False)
    state = {k.replace("module.", "").replace("_orig_mod.", ""): v
             for k, v in ckpt["model_state_dict"].items()}

    model.load_state_dict(state)
    return model.to(device).eval(), args


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model,margs = load_model(device)
    sessions = margs["dataset"]["sessions"]

    csv = pd.read_csv(REPO / "data" / "t15_copyTaskData_description.csv")
    session = next(s for s in sessions
                   if (REPO / "data" / "hdf5_data_final" / s / "data_val.hdf5").exists())
    h5 = REPO / "data" / "hdf5_data_final" / session / "data_val.hdf5"
    print(f"session: {session}")

    d = load_h5py_file(str(h5), csv)
    feats = d["neural_features"][0]
    print(f"features: {feats.shape}  corpus: {d['corpus'][0]}")
    print(f"Sentence: {d['sentence_label'][0]}")

    x = torch.from_numpy(feats[None]).to(device, dtype=torch.bfloat16)
    logits = runSingleDecodingStep(x, sessions.index(session), model, margs, device)
    print(f"logits: {logits.shape}")

    ids, out, prev = logits[0].argmax(-1), [], -1
    for i in ids:
        if i != prev and i != 0:
            out.append(LOGIT_TO_PHONEME[int(i)])

        prev = i

    print("Predicted:", " ".join(out))
    print("truth:    ", " ".join(LOGIT_TO_PHONEME[int(p)]
                                 for p in d["seq_class_ids"][0][: d["seq_len"][0]]))


if __name__ == "__main__":
    main()            



