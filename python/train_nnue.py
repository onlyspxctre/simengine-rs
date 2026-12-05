"""AlphaZero-style iterative ISMCTS-NNUE self-play trainer.

Generates trajectories in pure Rust via `sim_core.collect_ismcts_selfplay`
(with runtime NNUE weights — no recompile between iterations), trains the
policy head against MCTS root visit distributions and the value head against
actual root state outcomes, evaluates against Linear and FastFlatMC-lin, and
writes the best weights to `src/nnue_weights.rs`.

Usage:
    python3 python/train_nnue.py --version edge --iters 8 --games 600
"""

from __future__ import annotations

import argparse
from collections import deque
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import sim_core
from bootstrap_nnue import (
    HERE,
    N_DENSE,
    NnueModel,
    load_from_rust,
    pack_nnue_f32,
    slice_batch,
    write_rust,
)
from sim_presets import CURRENT_VERSION, get_preset, overrides_for

_A = sim_core.agent_codes()
LINEAR, FFMC_LIN, NNUE, ISMCTS = _A["Linear"], _A["FastFlatMC-lin"], _A["NNUE"], _A["ISMCTS-NNUE"]


def eval_vs(w_list: list[float], p_preset, ovr, agent_code: int, opp_code: int, n_per_pair: int = 20, seed_base: int = 70_000) -> float:
    """Evaluate `agent_code` (with dynamic `w_list`) vs `opp_code` across all ordered deck pairs."""
    names = p_preset.names
    half = max(1, n_per_pair // 2)
    s0 = list(range(seed_base, seed_base + half))
    s1 = list(range(seed_base + half, seed_base + 2 * half))
    wins = tot = 0
    for nA in names:
        for nB in names:
            dA, dB = p_preset.decks[nA], p_preset.decks[nB]
            r0 = sim_core.play_batch(dA["cards"], dA["color"], agent_code, dB["cards"], dB["color"], opp_code, s0, p_preset.rule_flags, ovr, None, None, w_list)
            r1 = sim_core.play_batch(dB["cards"], dB["color"], opp_code, dA["cards"], dA["color"], agent_code, s1, p_preset.rule_flags, ovr, None, None, w_list)
            wins += r0.count(0) + r1.count(1)
            tot += len(r0) + len(r1)
    return wins / max(1, tot)


def unpack_selfplay(raw: dict) -> dict[str, np.ndarray]:
    n_dec = int(raw["n_decisions"])
    n_cands = int(raw["n_cands"])
    cnt = np.frombuffer(raw["cand_counts"], dtype=np.uint32).astype(np.int64)
    starts = np.zeros(n_dec, dtype=np.int64)
    if n_dec > 1:
        starts[1:] = np.cumsum(cnt[:-1])
    return {
        "n_dec": n_dec,
        "n_cands": n_cands,
        "root_sp": np.frombuffer(raw["root_sp"], dtype=np.uint16).copy(),
        "root_off": np.frombuffer(raw["root_off"], dtype=np.uint32).copy(),
        "root_den": np.frombuffer(raw["root_den"], dtype=np.float32).reshape(n_dec, N_DENSE).copy(),
        "root_won": np.frombuffer(raw["root_won"], dtype=np.uint8).astype(np.float32),
        "cand_counts": cnt,
        "cand_starts": starts,
        "cand_sp": np.frombuffer(raw["cand_sp"], dtype=np.uint16).copy(),
        "cand_off": np.frombuffer(raw["cand_off"], dtype=np.uint32).copy(),
        "cand_den": np.frombuffer(raw["cand_den"], dtype=np.float32).reshape(n_cands, N_DENSE).copy(),
        "cand_prior": np.frombuffer(raw["cand_prior"], dtype=np.float32).copy(),
        "cand_pi": np.frombuffer(raw["cand_pi"], dtype=np.float32).copy(),
    }


def merge_replay(bufs: deque[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if len(bufs) == 1:
        return bufs[0]
    root_sp, root_off, root_den, root_won = [], [], [], []
    cand_sp, cand_off, cand_den, cand_prior, cand_pi = [], [], [], [], []
    cand_counts = []
    r_sp_base = c_sp_base = 0
    for b in bufs:
        root_sp.append(b["root_sp"])
        root_off.append(b["root_off"] + r_sp_base)
        r_sp_base += len(b["root_sp"])
        root_den.append(b["root_den"])
        root_won.append(b["root_won"])
        cand_counts.append(b["cand_counts"])
        cand_sp.append(b["cand_sp"])
        cand_off.append(b["cand_off"] + c_sp_base)
        c_sp_base += len(b["cand_sp"])
        cand_den.append(b["cand_den"])
        cand_prior.append(b["cand_prior"])
        cand_pi.append(b["cand_pi"])

    cnt = np.concatenate(cand_counts)
    n_dec = len(cnt)
    starts = np.zeros(n_dec, dtype=np.int64)
    if n_dec > 1:
        starts[1:] = np.cumsum(cnt[:-1])
    return {
        "n_dec": n_dec,
        "n_cands": int(cnt.sum()),
        "root_sp": np.concatenate(root_sp),
        "root_off": np.concatenate(root_off),
        "root_den": np.concatenate(root_den),
        "root_won": np.concatenate(root_won),
        "cand_counts": cnt,
        "cand_starts": starts,
        "cand_sp": np.concatenate(cand_sp),
        "cand_off": np.concatenate(cand_off),
        "cand_den": np.concatenate(cand_den),
        "cand_prior": np.concatenate(cand_prior),
        "cand_pi": np.concatenate(cand_pi),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=CURRENT_VERSION)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--games", type=int, default=800, help="self-play games per iteration")
    ap.add_argument("--worlds", type=int, default=12)
    ap.add_argument("--sims", type=int, default=12)
    ap.add_argument("--temp-turns", type=int, default=6)
    ap.add_argument("--replay-iters", type=int, default=4, help="sliding replay window (iterations)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=512, help="decisions per mini-batch")
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--val-weight", type=float, default=0.5)
    ap.add_argument("--val-smooth", type=float, default=0.05, help="label smoothing for value BCE targets")
    ap.add_argument("--eval-pair", type=int, default=50, help="games per deck pair for FastFlatMC-lin eval")
    ap.add_argument("--init-ckpt", default=os.path.join(HERE, "..", "nnue_bootstrap.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "src", "nnue_weights.rs"))
    ap.add_argument("--ckpt", default=os.path.join(HERE, "..", "nnue_selfplay.pt"))
    args = ap.parse_args()

    p = get_preset(args.version)
    decks = [(p.decks[n]["cards"], p.decks[n]["color"]) for n in p.names]
    ovr = overrides_for(p.version)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = NnueModel().to(dev)
    if args.init_ckpt and os.path.exists(args.init_ckpt):
        ckpt = torch.load(args.init_ckpt, map_location=dev, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        print(f"Loaded bootstrap weights from {args.init_ckpt}", flush=True)
    else:
        load_from_rust(args.out, model)
        print(f"Loaded initial weights from {args.out}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    w_init = pack_nnue_f32(model).tolist()
    base_nnue_lin = eval_vs(w_init, p, ovr, NNUE, LINEAR, n_per_pair=50, seed_base=50_000)
    base_is_lin = eval_vs(w_init, p, ovr, ISMCTS, LINEAR, n_per_pair=50, seed_base=51_000)
    base_is_ff = eval_vs(w_init, p, ovr, ISMCTS, FFMC_LIN, n_per_pair=args.eval_pair, seed_base=60_000)
    print(
        f"Baseline | NNUE vs Lin={base_nnue_lin*100:.2f}% | "
        f"ISMCTS vs Lin={base_is_lin*100:.2f}% | ISMCTS vs FFMC-lin={base_is_ff*100:.2f}%",
        flush=True,
    )

    best_score = 0.7 * base_is_ff + 0.3 * base_is_lin
    best_is_ff = base_is_ff
    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    replay: deque[dict[str, np.ndarray]] = deque(maxlen=max(1, args.replay_iters))
    rng = np.random.default_rng(42)

    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        cur_w = pack_nnue_f32(model).tolist()
        # Mix 80% pure ISMCTS-NNUE self-play with 20% FastFlatMC-lin anchor games.
        n_sp = int(round(args.games * 0.8))
        n_anchor = max(0, args.games - n_sp)
        raw_sp = sim_core.collect_ismcts_selfplay(
            cur_w, decks, n_sp, ISMCTS, args.worlds, args.sims, args.temp_turns,
            it * 100_000, p.rule_flags, ovr,
        )
        cur_parts = [unpack_selfplay(raw_sp)]
        if n_anchor > 0:
            raw_anc = sim_core.collect_ismcts_selfplay(
                cur_w, decks, n_anchor, FFMC_LIN, args.worlds, args.sims, args.temp_turns,
                it * 100_000 + 50_000, p.rule_flags, ovr,
            )
            cur_parts.append(unpack_selfplay(raw_anc))
        replay.append(merge_replay(cur_parts))

        data = merge_replay(list(replay))
        n_dec = data["n_dec"]
        t_col = time.perf_counter() - t0

        r_sp, r_off, r_den, r_won = data["root_sp"], data["root_off"], data["root_den"], data["root_won"]
        c_cnt, c_starts = data["cand_counts"], data["cand_starts"]
        c_sp, c_off, c_den, c_pr, c_pi = (
            data["cand_sp"], data["cand_off"], data["cand_den"], data["cand_prior"], data["cand_pi"]
        )

        order = np.arange(n_dec)
        t1 = time.perf_counter()
        for ep in range(args.epochs):
            model.train()
            rng.shuffle(order)
            tot_p = tot_v = 0.0
            for s in range(0, n_dec, args.batch):
                b_idx = order[s:s + args.batch]
                bs = len(b_idx)
                cnt_mb = c_cnt[b_idx]
                max_m = int(cnt_mb.max())
                tot_mb_c = int(cnt_mb.sum())
                mb_starts = np.zeros(bs, dtype=np.int64)
                if bs > 1:
                    mb_starts[1:] = np.cumsum(cnt_mb[:-1])
                col_np = np.arange(tot_mb_c, dtype=np.int64) - np.repeat(mb_starts, cnt_mb)
                c_gather = np.repeat(c_starts[b_idx], cnt_mb) + col_np
                flat_pos = np.repeat(np.arange(bs, dtype=np.int64), cnt_mb) * max_m + col_np

                rsp, roff, rden, rwon = slice_batch(r_sp, r_off, r_den, r_won, b_idx, dev)
                csp, coff, cden, cpr = slice_batch(c_sp, c_off, c_den, c_pr, c_gather, dev)
                cpi = torch.as_tensor(c_pi[c_gather], device=dev)
                pos_t = torch.as_tensor(flat_pos, device=dev)

                v_logit = model.forward_val(rsp, roff, rden)
                c_logits = model.forward_rank(csp, coff, cden) + cpr

                logits_pad = torch.full((bs * max_m,), -1e9, device=dev, dtype=torch.float32)
                logits_pad = logits_pad.scatter(0, pos_t, c_logits).view(bs, max_m)
                pi_pad = torch.zeros((bs * max_m,), device=dev, dtype=torch.float32).scatter(0, pos_t, cpi).view(bs, max_m)

                log_p = F.log_softmax(logits_pad, dim=-1)
                p_loss = -(pi_pad * log_p.clamp(min=-30.0)).sum(dim=-1).mean()
                rwon_smooth = rwon * (1.0 - 2.0 * args.val_smooth) + args.val_smooth
                v_loss = F.binary_cross_entropy_with_logits(v_logit, rwon_smooth)
                loss = p_loss + args.val_weight * v_loss

                opt.zero_grad()
                loss.backward()
                opt.step()
                tot_p += float(p_loss.item()) * bs
                tot_v += float(v_loss.item()) * bs

        t_tr = time.perf_counter() - t1
        new_w = pack_nnue_f32(model).tolist()
        wr_nnue_lin = eval_vs(new_w, p, ovr, NNUE, LINEAR, n_per_pair=50, seed_base=50_000)
        wr_is_lin = eval_vs(new_w, p, ovr, ISMCTS, LINEAR, n_per_pair=50, seed_base=51_000)
        wr_is_ff = eval_vs(new_w, p, ovr, ISMCTS, FFMC_LIN, n_per_pair=args.eval_pair, seed_base=60_000)
        combo = 0.7 * wr_is_ff + 0.3 * wr_is_lin
        tag = ""
        if combo >= best_score:
            best_score = combo
            best_is_ff = wr_is_ff
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            tag = " *"
        print(
            f"it {it:2d}/{args.iters} | {n_dec:,} dec ({t_col:.1f}s col, {t_tr:.1f}s tr) "
            f"| p {tot_p/n_dec:.4f} v {tot_v/n_dec:.4f} "
            f"| NNUE/Lin {wr_nnue_lin*100:.2f}% | IS/Lin {wr_is_lin*100:.2f}% | IS/FF {wr_is_ff*100:.2f}%{tag}",
            flush=True,
        )

    model.load_state_dict(best_sd)
    torch.save({"state_dict": model.state_dict()}, args.ckpt)
    out = os.path.abspath(args.out)
    write_rust(
        out,
        model,
        f"GENERATED by python/train_nnue.py ({args.version}, {args.iters} iters ISMCTS self-play, IS/FF={best_is_ff*100:.1f}%).",
    )
    print(f"\nWrote best NNUE weights to {out} (best ISMCTS vs FastFlatMC-lin={best_is_ff*100:.2f}%)")


if __name__ == "__main__":
    main()
