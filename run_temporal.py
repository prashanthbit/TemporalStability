"""Stage 4: temporal models (LSTM and a small Transformer encoder) over the weekly
sequence of weeks t-7..t, predicting the week-t+1 label.

Same protocol as run_tabular.py: same instances, same splits, same labels, same
standardisation. Static covariates are concatenated to the pooled sequence
representation. Early stopping on the validation split (2013 students only).

Run (full):  python run_temporal.py --targets all --models lstm,transformer --seeds 5
Run (smoke): python run_temporal.py --targets active_reflective --models lstm --seeds 1 \
                 --epochs 2 --limit-train 20000
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from dataset import TARGETS, load_task, standardise
from harness import SEEDS, Timer, record, splits

torch.set_num_threads(4)
DEV = torch.device("cpu")


class SeqClassifier(nn.Module):
    def __init__(self, n_feat, n_static, kind="lstm", hidden=64, layers=1, heads=4,
                 dropout=0.2, n_classes=3):
        super().__init__()
        self.kind = kind
        if kind == "lstm":
            self.enc = nn.LSTM(n_feat, hidden, num_layers=layers, batch_first=True)
        else:
            self.inp = nn.Linear(n_feat, hidden)
            self.pos = nn.Parameter(torch.zeros(1, 64, hidden))
            layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, dropout,
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, num_layers=layers)
        self.head = nn.Sequential(nn.Linear(hidden + n_static, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, n_classes))

    def forward(self, xs, xstat):
        if self.kind == "lstm":
            out, _ = self.enc(xs)
            h = out[:, -1]
        else:
            h = self.enc(self.inp(xs) + self.pos[:, :xs.shape[1]])
            h = h.mean(1)
        return self.head(torch.cat([h, xstat], dim=1))


def train_one(task, kind, seed, epochs, batch=512, lr=1e-3, patience=3, limit_train=0):
    torch.manual_seed(seed); np.random.seed(seed % (2 ** 31))
    tr, va, te = splits(task)
    if limit_train:
        idx = np.where(tr)[0]
        keep = np.random.default_rng(seed).choice(idx, min(limit_train, len(idx)),
                                                  replace=False)
        tr = np.zeros_like(tr); tr[keep] = True
    Xs, Xst, y = task["Xs"], task["Xstat"], task["y"]
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    Xtr, Str, ytr = to(Xs[tr]), to(Xst[tr]), to(y[tr]).long()
    Xva, Sva, yva = to(Xs[va]), to(Xst[va]), to(y[va]).long()
    Xte, Ste = to(Xs[te]), to(Xst[te])

    model = SeqClassifier(Xs.shape[2], Xst.shape[1], kind=kind).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # class weights from TRAIN only: the 2014 test set is imbalanced, the train tertiles
    # are balanced by construction, so weighting keeps the loss comparable across targets
    cnt = np.bincount(y[tr], minlength=3).astype(float)
    wts = torch.tensor((cnt.sum() / (3 * np.maximum(cnt, 1))), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=wts)

    n = len(ytr)
    best, best_state, bad = -np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = lossf(model(Xtr[b], Str[b]), ytr[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.cat([model(Xva[i:i + 4096], Sva[i:i + 4096]).argmax(1)
                            for i in range(0, len(yva), 4096)]).numpy()
        from sklearn.metrics import f1_score
        f1 = f1_score(yva.numpy(), pv, average="macro", zero_division=0)
        print(f"    epoch {ep} val_macroF1={f1:.4f}", flush=True)
        if f1 > best + 1e-4:
            best, bad = f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p = torch.cat([model(Xte[i:i + 4096], Ste[i:i + 4096]).argmax(1)
                       for i in range(0, len(Xte), 4096)]).numpy()
    return p, best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="all")
    ap.add_argument("--models", default="lstm,transformer")
    ap.add_argument("--modes", default="full")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--smoke", action="store_true",
                    help="suffix method names with _smoke so timing runs never pollute "
                         "the reported results")
    a = ap.parse_args()
    tgts = TARGETS if a.targets == "all" else a.targets.split(",")
    for mode in a.modes.split(","):
        for t in tgts:
            task = standardise(load_task(t, mode=mode))
            tr, va, te = splits(task)
            print(f"\n=== {t} [{mode}] train={tr.sum()} val={va.sum()} test={te.sum()}")
            for kind in a.models.split(","):
                for seed in SEEDS[:a.seeds]:
                    with Timer() as tm:
                        p, bv = train_one(task, kind, seed, a.epochs,
                                          limit_train=a.limit_train)
                    name = kind + ("_smoke" if a.smoke else "")
                    record(task, name, seed, p, tm.dt,
                           notes=f"val_macro_f1={bv:.4f};epochs_max={a.epochs};"
                                 f"limit_train={a.limit_train}")
