"""Bootstrap NNUE weights by distilling FastFlatMC-lin move rankings.

Collects pairwise within-state action comparisons from Rust `FastFlatMC-lin`,
trains the dual-branch NNUE (`544×32 + 21×32 -> H1(32)` feeding separate
`H2(16) -> 1` rank and value heads) in PyTorch, and writes `src/nnue_weights.rs`.

Usage:
    python3 python/bootstrap_nnue.py --version edge -n 2000 --epochs 12
"""

from __future__ import annotations

import argparse
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sim_core
from sim_presets import CURRENT_VERSION, get_preset, overrides_for

HERE = os.path.dirname(os.path.abspath(__file__))
N_CARDS = 68
N_ZONES = 8
N_SPARSE = N_ZONES * N_CARDS
N_DENSE = 21
H1 = 32
H2 = 16


class NnueModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.EmbeddingBag(N_SPARSE, H1, mode="sum")
        nn.init.normal_(self.emb.weight, std=0.05)
        self.dense1 = nn.Linear(N_DENSE, H1, bias=True)
        nn.init.normal_(self.dense1.weight, std=0.05)
        nn.init.zeros_(self.dense1.bias)
        self.fc2 = nn.Linear(H1, H2)
        self.fc3 = nn.Linear(H2, 1)
        self.fc2_val = nn.Linear(H1, H2)
        self.fc_val = nn.Linear(H2, 1)

    def encode_h1(self, sp: torch.Tensor, off: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
        return (self.emb(sp, off) + self.dense1(den)).clamp(0.0, 1.0)

    def forward_rank(self, sp: torch.Tensor, off: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
        h1 = self.encode_h1(sp, off, den)
        h2 = self.fc2(h1).clamp(0.0, 1.0)
        return self.fc3(h2).squeeze(-1)

    def forward_val(self, sp: torch.Tensor, off: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
        h1 = self.encode_h1(sp, off, den)
        h2_val = self.fc2_val(h1).clamp(0.0, 1.0)
        return self.fc_val(h2_val).squeeze(-1)

    def forward(self, sp: torch.Tensor, off: torch.Tensor, den: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h1 = self.encode_h1(sp, off, den)
        h2 = self.fc2(h1).clamp(0.0, 1.0)
        rank = self.fc3(h2).squeeze(-1)
        h2_val = self.fc2_val(h1).clamp(0.0, 1.0)
        val = self.fc_val(h2_val).squeeze(-1)
        return rank, val


def slice_batch(sp_arr, off_arr, den_arr, extra_arr, idx, dev):
    """Extract ragged sparse slices plus dense and scalar `extra_arr` onto `dev`."""
    sp_parts = []
    offs = []
    cur = 0
    n_tot = len(off_arr)
    for i in idx:
        a = int(off_arr[i])
        b = int(off_arr[i + 1]) if i + 1 < n_tot else len(sp_arr)
        offs.append(cur)
        if b > a:
            sp_parts.append(sp_arr[a:b])
            cur += b - a
    sp_np = np.concatenate(sp_parts) if sp_parts else np.zeros(0, dtype=np.int64)
    return (
        torch.as_tensor(sp_np.astype(np.int64), device=dev),
        torch.as_tensor(np.asarray(offs, dtype=np.int64), device=dev),
        torch.as_tensor(den_arr[idx], device=dev),
        torch.as_tensor(extra_arr[idx], device=dev),
    )


def pack_nnue_f32(model: NnueModel) -> np.ndarray:
    """Pack `NnueModel` weights in the exact `nnue_from_f32_slice` float order."""
    sd = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
    return np.concatenate([
        sd["emb.weight"].reshape(-1),
        sd["dense1.weight"].T.reshape(-1),
        sd["dense1.bias"].reshape(-1),
        sd["fc2.weight"].reshape(-1),
        sd["fc2.bias"].reshape(-1),
        sd["fc3.weight"][0].reshape(-1),
        sd["fc3.bias"].reshape(-1),
        sd["fc2_val.weight"].reshape(-1),
        sd["fc2_val.bias"].reshape(-1),
        sd["fc_val.weight"][0].reshape(-1),
        sd["fc_val.bias"].reshape(-1),
    ]).astype(np.float32)


def load_from_rust(path: str, model: NnueModel) -> None:
    """Populate `model` directly from an existing `src/nnue_weights.rs` file."""
    txt = open(path).read()
    body = txt.split("pub static DEFAULT_NNUE:", 1)[1]
    nums = [float(x) for x in re.findall(r"-?\d+\.\d+(?:[eE][+-]?\d+)?", body)]
    arr = np.asarray(nums, dtype=np.float32)
    off = 0
    emb = arr[off:off + N_SPARSE * H1].reshape(N_SPARSE, H1); off += N_SPARSE * H1
    dense1 = arr[off:off + N_DENSE * H1].reshape(N_DENSE, H1); off += N_DENSE * H1
    b1 = arr[off:off + H1]; off += H1
    w2 = arr[off:off + H2 * H1].reshape(H2, H1); off += H2 * H1
    b2 = arr[off:off + H2]; off += H2
    w3 = arr[off:off + H2].reshape(1, H2); off += H2
    b3 = arr[off:off + 1]; off += 1
    w2_val = arr[off:off + H2 * H1].reshape(H2, H1); off += H2 * H1
    b2_val = arr[off:off + H2]; off += H2
    w_val = arr[off:off + H2].reshape(1, H2); off += H2
    b_val = arr[off:off + 1]; off += 1
    if off != len(arr):
        raise ValueError(f"Expected {off} floats in {path}, got {len(arr)}")
    sd = {
        "emb.weight": torch.from_numpy(emb.copy()),
        "dense1.weight": torch.from_numpy(dense1.T.copy()),
        "dense1.bias": torch.from_numpy(b1.copy()),
        "fc2.weight": torch.from_numpy(w2.copy()),
        "fc2.bias": torch.from_numpy(b2.copy()),
        "fc3.weight": torch.from_numpy(w3.copy()),
        "fc3.bias": torch.from_numpy(b3.copy()),
        "fc2_val.weight": torch.from_numpy(w2_val.copy()),
        "fc2_val.bias": torch.from_numpy(b2_val.copy()),
        "fc_val.weight": torch.from_numpy(w_val.copy()),
        "fc_val.bias": torch.from_numpy(b_val.copy()),
    }
    model.load_state_dict(sd)


def format_f32_row(vals) -> str:
    return "[" + ", ".join(f"{float(v):.6f}" for v in vals) + "]"


def write_rust(path: str, model: NnueModel, header: str) -> None:
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    emb = sd["emb.weight"]
    d1 = sd["dense1.weight"].T
    b1 = sd["dense1.bias"]
    w2 = sd["fc2.weight"]
    b2 = sd["fc2.bias"]
    w3 = sd["fc3.weight"][0]
    b3 = float(sd["fc3.bias"][0])
    w2_val = sd["fc2_val.weight"]
    b2_val = sd["fc2_val.bias"]
    w_val = sd["fc_val.weight"][0]
    b_val = float(sd["fc_val.bias"][0])

    with open(path, "w") as f:
        f.write(f"//! NNUE evaluator weights. {header}\n\n")
        f.write(f"pub const N_CARDS: usize = {N_CARDS};\n")
        f.write(f"pub const N_ZONES: usize = {N_ZONES};\n")
        f.write(f"pub const N_SPARSE: usize = {N_SPARSE};\n")
        f.write(f"pub const N_DENSE: usize = {N_DENSE};\n")
        f.write(f"pub const H1: usize = {H1};\n")
        f.write(f"pub const H2: usize = {H2};\n\n")
        f.write(
            "#[derive(Clone)]\n"
            "pub struct NnueWeights {\n"
            "    pub emb: [[f32; H1]; N_SPARSE],\n"
            "    pub dense1: [[f32; H1]; N_DENSE],\n"
            "    pub b1: [f32; H1],\n"
            "    pub w2: [[f32; H1]; H2],\n"
            "    pub b2: [f32; H2],\n"
            "    pub w3: [f32; H2],\n"
            "    pub b3: f32,\n"
            "    pub w2_val: [[f32; H1]; H2],\n"
            "    pub b2_val: [f32; H2],\n"
            "    pub w_val: [f32; H2],\n"
            "    pub b_val: f32,\n"
            "}\n\n"
        )
        f.write("pub static DEFAULT_NNUE: NnueWeights = NnueWeights {\n")
        f.write("    emb: [\n")
        for row in emb:
            f.write(f"        {format_f32_row(row)},\n")
        f.write("    ],\n    dense1: [\n")
        for row in d1:
            f.write(f"        {format_f32_row(row)},\n")
        f.write("    ],\n")
        f.write(f"    b1: {format_f32_row(b1)},\n")
        f.write("    w2: [\n")
        for row in w2:
            f.write(f"        {format_f32_row(row)},\n")
        f.write("    ],\n")
        f.write(f"    b2: {format_f32_row(b2)},\n")
        f.write(f"    w3: {format_f32_row(w3)},\n")
        f.write(f"    b3: {b3:.6f},\n")
        f.write("    w2_val: [\n")
        for row in w2_val:
            f.write(f"        {format_f32_row(row)},\n")
        f.write("    ],\n")
        f.write(f"    b2_val: {format_f32_row(b2_val)},\n")
        f.write(f"    w_val: {format_f32_row(w_val)},\n")
        f.write(f"    b_val: {b_val:.6f},\n")
        f.write("};\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=CURRENT_VERSION)
    ap.add_argument("-n", "--games", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "src", "nnue_weights.rs"))
    ap.add_argument("--ckpt", default=os.path.join(HERE, "..", "nnue_bootstrap.pt"))
    args = ap.parse_args()

    p = get_preset(args.version)
    decks = [(p.decks[n]["cards"], p.decks[n]["color"]) for n in p.names]
    t0 = time.time()
    print(f"Bootstrapping NNUE from {args.games} FastFlatMC-lin games ({args.version})...")
    raw = sim_core.collect_nnue_rankings(decks, args.games, 1, p.rule_flags, overrides_for(p.version))
    n = raw["n_pairs"]
    print(f"  {n:,} pairs in {time.time() - t0:.1f}s")

    sp_b = np.frombuffer(raw["sp_best"], dtype=np.uint16)
    off_b = np.frombuffer(raw["off_best"], dtype=np.uint32)
    den_b = np.frombuffer(raw["den_best"], dtype=np.float32).reshape(n, N_DENSE).copy()
    pr_b = np.frombuffer(raw["prior_best"], dtype=np.float32).copy()

    sp_o = np.frombuffer(raw["sp_other"], dtype=np.uint16)
    off_o = np.frombuffer(raw["off_other"], dtype=np.uint32)
    den_o = np.frombuffer(raw["den_other"], dtype=np.float32).reshape(n, N_DENSE).copy()
    pr_o = np.frombuffer(raw["prior_other"], dtype=np.float32).copy()
    won_arr = np.frombuffer(raw["won"], dtype=np.uint8).astype(np.float32)

    rng = np.random.default_rng(0)
    split = int(0.9 * n)
    train_idx = np.arange(0, split)
    val_idx = np.arange(split, n)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NnueModel().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_sd = None

    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_idx)
        tr_loss = tr_ok = 0
        for s in range(0, len(train_idx), args.batch):
            b_idx = train_idx[s:s + args.batch]
            sb, ob, db, pb = slice_batch(sp_b, off_b, den_b, pr_b, b_idx, dev)
            so, oo, do, po = slice_batch(sp_o, off_o, den_o, pr_o, b_idx, dev)
            wt = torch.as_tensor(won_arr[b_idx], device=dev)
            rb, vb = model(sb, ob, db)
            ro = model.forward_rank(so, oo, do)
            logit = (rb + pb) - (ro + po)
            rank_loss = F.softplus(-logit).mean()
            val_loss = F.binary_cross_entropy_with_logits(vb, wt)
            loss = rank_loss + 0.5 * val_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += float(rank_loss.item()) * len(b_idx)
            tr_ok += int((logit > 0).sum().item())

        model.eval()
        va_loss = va_ok = va_vloss = va_vok = 0
        with torch.no_grad():
            for s in range(0, len(val_idx), args.batch * 2):
                b_idx = val_idx[s:s + args.batch * 2]
                sb, ob, db, pb = slice_batch(sp_b, off_b, den_b, pr_b, b_idx, dev)
                so, oo, do, po = slice_batch(sp_o, off_o, den_o, pr_o, b_idx, dev)
                wt = torch.as_tensor(won_arr[b_idx], device=dev)
                rb, vb = model(sb, ob, db)
                ro = model.forward_rank(so, oo, do)
                logit = (rb + pb) - (ro + po)
                va_loss += float(F.softplus(-logit).sum().item())
                va_ok += int((logit > 0).sum().item())
                va_vloss += float(F.binary_cross_entropy_with_logits(vb, wt, reduction="sum").item())
                va_vok += int(((vb > 0) == (wt > 0.5)).sum().item())
        va_loss /= len(val_idx)
        va_acc = va_ok / len(val_idx)
        va_vloss /= len(val_idx)
        va_vacc = va_vok / len(val_idx)
        if va_loss + 0.5 * va_vloss < best_val_loss:
            best_val_loss = va_loss + 0.5 * va_vloss
            best_val_acc = va_acc
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 3 == 0 or ep == args.epochs:
            print(
                f"  ep {ep:2d} | tr {tr_loss/len(train_idx):.4f} ({100*tr_ok/len(train_idx):.1f}%) "
                f"| val rank {va_loss:.4f} ({100*va_acc:.1f}%) | val outcome {va_vloss:.4f} ({100*va_vacc:.1f}%)"
            )

    if best_sd is not None:
        model.load_state_dict(best_sd)
    torch.save({"state_dict": model.state_dict()}, args.ckpt)
    out = os.path.abspath(args.out)
    write_rust(
        out,
        model,
        f"GENERATED by python/bootstrap_nnue.py ({args.version}, {args.games}g FastFlatMC-lin, val_acc={best_val_acc*100:.1f}%).",
    )
    print(f"\nWrote {out} and {args.ckpt} (best val acc {100*best_val_acc:.1f}%)")


if __name__ == "__main__":
    main()
