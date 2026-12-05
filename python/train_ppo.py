"""Train CardNet with pure-Rust rayon rollouts + GPU PPO backprop.

Rollout games run end-to-end in Rust (`sim_core.collect_ppo_rollout`) using the
current CardNet weights, and only the finished batch is uploaded once per update
to the RX 6800 XT (or CPU) for 4 epochs of PPO gradient updates.

Usage:
    .venv-rl/bin/python python/train_ppo.py --updates 120 --games-per-update 400
"""

from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sim_core

_A = sim_core.agent_codes()
HEURISTIC, LINEAR, NEURAL = _A["Heuristic"], _A["Linear"], _A["Neural"]
from sim_presets import CURRENT_VERSION, get_preset, overrides_for

STATE_TOKS_LEN = 53


def masked_mean_max(x: torch.Tensor, toks: torch.Tensor) -> torch.Tensor:
    mask = (toks > 0).unsqueeze(-1)
    cnt = mask.sum(dim=1).clamp(min=1.0)
    mean = (x * mask).sum(dim=1) / cnt
    x_neg = x.masked_fill(~mask, -1e9)
    mx = x_neg.max(dim=1).values
    mx = mx.masked_fill((toks > 0).sum(dim=1, keepdim=True) == 0, 0.0)
    return torch.cat([mean, mx], dim=-1)


def masked_mean(x: torch.Tensor, toks: torch.Tensor) -> torch.Tensor:
    mask = (toks > 0).unsqueeze(-1)
    cnt = mask.sum(dim=1).clamp(min=1.0)
    return (x * mask).sum(dim=1) / cnt


class CardNet(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 32, hidden: int = 128):
        super().__init__()
        self.card_emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.kind_emb = nn.Embedding(8, 8)
        self.hand_enc = nn.Sequential(nn.Linear(emb_dim + 4, 32), nn.SiLU())
        self.board_enc = nn.Sequential(nn.Linear(emb_dim + 9, 32), nn.SiLU())

        state_in = 20 + emb_dim * 3 + 64 * 3 + emb_dim * 3
        self.state_mlp = nn.Sequential(
            nn.Linear(state_in, 192),
            nn.SiLU(),
            nn.Linear(192, hidden),
            nn.SiLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.act_mlp = nn.Sequential(
            nn.Linear(8 + emb_dim * 3 + 12, hidden),
            nn.SiLU(),
        )
        self.act_bias = nn.Linear(hidden, 1)
        self.scale = 1.0 / math.sqrt(hidden)

    def encode_states(self, scalars, toks, hand_feats, my_board_feats, opp_board_feats):
        w_me = self.card_emb(toks[:, 0])
        w_op = self.card_emb(toks[:, 1])
        arena = self.card_emb(toks[:, 2])

        h_toks = toks[:, 3:15]
        mb_toks = toks[:, 15:23]
        ob_toks = toks[:, 23:31]
        ex_toks = toks[:, 31:37]
        gy_toks = toks[:, 37:49]
        nd_toks = toks[:, 49:53]

        hand_x = self.hand_enc(torch.cat([self.card_emb(h_toks), hand_feats], dim=-1))
        mb_x = self.board_enc(torch.cat([self.card_emb(mb_toks), my_board_feats], dim=-1))
        ob_x = self.board_enc(torch.cat([self.card_emb(ob_toks), opp_board_feats], dim=-1))

        hand_pool = masked_mean_max(hand_x, h_toks)
        mb_pool = masked_mean_max(mb_x, mb_toks)
        ob_pool = masked_mean_max(ob_x, ob_toks)
        ex_pool = masked_mean(self.card_emb(ex_toks), ex_toks)
        gy_pool = masked_mean(self.card_emb(gy_toks), gy_toks)
        nd_pool = masked_mean(self.card_emb(nd_toks), nd_toks)

        cat = torch.cat(
            [scalars, w_me, w_op, arena, hand_pool, mb_pool, ob_pool, ex_pool, gy_pool, nd_pool],
            dim=-1,
        )
        s_vec = self.state_mlp(cat)
        val = self.value_head(s_vec).squeeze(-1)
        return s_vec, val

    def score_actions(self, s_vec, act_toks, act_feats, env_idx_per_act):
        a_in = torch.cat(
            [
                self.kind_emb(act_toks[:, 0]),
                self.card_emb(act_toks[:, 1]),
                self.card_emb(act_toks[:, 2]),
                self.card_emb(act_toks[:, 3]),
                act_feats,
            ],
            dim=-1,
        )
        a_vec = self.act_mlp(a_in)
        s_exp = s_vec[env_idx_per_act]
        return (a_vec * s_exp).sum(dim=-1) * self.scale + self.act_bias(a_vec).squeeze(-1)


def pack_weights_f32(net: CardNet) -> np.ndarray:
    with torch.no_grad():
        return torch.cat([p.detach().float().cpu().reshape(-1) for p in net.parameters()]).numpy()


def eval_rust_vs(w_list: list[float], p_preset, ovr, opp_code: int, n_games: int) -> float:
    names = list(p_preset.names)
    d0 = p_preset.decks[names[0]]
    d1 = p_preset.decks[names[1]]
    q = max(1, n_games // 4)
    s0 = list(range(80_000, 80_000 + q))
    s1 = list(range(90_000, 90_000 + q))
    # Swap both seat AND deck so deck asymmetry cancels out cleanly
    r0 = sim_core.play_batch(d0["cards"], d0["color"], NEURAL, d1["cards"], d1["color"], opp_code, s0, p_preset.rule_flags, ovr, None, w_list)
    r1 = sim_core.play_batch(d0["cards"], d0["color"], opp_code, d1["cards"], d1["color"], NEURAL, s0, p_preset.rule_flags, ovr, None, w_list)
    r2 = sim_core.play_batch(d1["cards"], d1["color"], NEURAL, d0["cards"], d0["color"], opp_code, s1, p_preset.rule_flags, ovr, None, w_list)
    r3 = sim_core.play_batch(d1["cards"], d1["color"], opp_code, d0["cards"], d0["color"], NEURAL, s1, p_preset.rule_flags, ovr, None, w_list)
    wins = r0.count(0) + r1.count(1) + r2.count(0) + r3.count(1)
    tot = len(r0) + len(r1) + len(r2) + len(r3)
    return wins / max(1, tot)


def compute_mb_loss(
    net: CardNet,
    sc_mb: torch.Tensor,
    tk_mb: torch.Tensor,
    hf_mb: torch.Tensor,
    mb_mb: torch.Tensor,
    ob_mb: torch.Tensor,
    at_mb: torch.Tensor,
    af_mb: torch.Tensor,
    env_idx: torch.Tensor,
    flat_pos: torch.Tensor,
    ch_mb: torch.Tensor,
    old_lp_mb: torch.Tensor,
    ret_mb: torch.Tensor,
    adv_mb: torch.Tensor,
    bs: int,
    max_a_mb: int,
    clip: float,
    ent_coef: torch.Tensor,
):
    s_vec, v_pred = net.encode_states(sc_mb, tk_mb, hf_mb, mb_mb, ob_mb)
    flat_logits = net.score_actions(s_vec, at_mb, af_mb, env_idx)
    logits = torch.full((bs * max_a_mb,), -1e9, device=flat_logits.device, dtype=flat_logits.dtype)
    logits = logits.scatter(0, flat_pos, flat_logits).view(bs, max_a_mb)
    log_probs = F.log_softmax(logits, dim=-1)
    new_lp = log_probs.gather(1, ch_mb.unsqueeze(1)).squeeze(1)
    ent_mean = -(log_probs.exp() * log_probs.clamp(min=-30.0)).sum(dim=-1).mean()

    ratio = torch.exp(new_lp - old_lp_mb)
    surr1 = ratio * adv_mb
    surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv_mb
    p_loss = -torch.min(surr1, surr2).mean()
    v_loss = F.mse_loss(v_pred, ret_mb)
    loss = p_loss + 0.5 * v_loss - ent_coef * ent_mean
    return loss, p_loss.detach(), v_loss.detach(), ent_mean.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=CURRENT_VERSION)
    ap.add_argument("--games-per-update", type=int, default=400)
    ap.add_argument("--updates", type=int, default=120)
    ap.add_argument("--warmup-updates", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--mb-size", type=int, default=2048)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.02)
    ap.add_argument("--ent-min", type=float, default=0.003)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lam", type=float, default=0.95)
    ap.add_argument("--opp-mode", type=int, default=sim_core.PPO_SELF_PLAY,
                    help=f"opponent agent code, or {sim_core.PPO_SELF_PLAY} for self-play; codes: {_A}")
    ap.add_argument("--resume", default="")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ppo_ckpt.pt"))
    ap.add_argument("--out-bin", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ppo_weights.bin"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    p = get_preset(args.version)
    decks = [(p.decks[n]["cards"], p.decks[n]["color"]) for n in p.names]
    ovr = overrides_for(p.version)
    vocab = sim_core.nn_vocab_size()
    print(f"Preset: {args.version}, vocab_size={vocab}, games/update={args.games_per_update}, mb_size={args.mb_size}", flush=True)

    net = CardNet(vocab).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        net.load_state_dict(ckpt["state_dict"])
        print(f"Resumed from {args.resume}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = torch.compile(compute_mb_loss, dynamic=True) if args.compile else compute_mb_loss

    best_lin_wr = -1.0
    if args.resume:
        wl0 = pack_weights_f32(net).tolist()
        wr_h0 = eval_rust_vs(wl0, p, ovr, HEURISTIC, 200)
        wr_l0 = eval_rust_vs(wl0, p, ovr, LINEAR, 200)
        best_lin_wr = wr_l0
        print(f"Resumed baseline eval: vs Heur={wr_h0*100:.1f}% vs Lin={wr_l0*100:.1f}%", flush=True)
    for upd in range(1, args.updates + 1):
        cur_mode = args.opp_mode
        if args.warmup_updates > 0 and upd <= max(1, args.warmup_updates // 4):
            cur_mode = HEURISTIC
        elif args.warmup_updates > 0 and upd <= args.warmup_updates:
            cur_mode = LINEAR
        elif upd % 5 == 0:
            # Periodic Linear anchor inside self-play to prevent drift
            cur_mode = LINEAR

        t0 = time.perf_counter()
        w_arr = pack_weights_f32(net)
        raw = sim_core.collect_ppo_rollout(
            w_arr.tobytes(),
            decks,
            args.games_per_update,
            cur_mode,
            upd * 10_000,
            args.gamma,
            args.gae_lam,
            p.rule_flags,
            ovr,
        )
        t_roll = time.perf_counter() - t0
        n_s = int(raw["n_steps"])
        if n_s < 64:
            continue

        sc = np.frombuffer(raw["scalars"], dtype=np.float32).reshape(n_s, 20).copy()
        tk = np.frombuffer(raw["toks"], dtype=np.uint16).reshape(n_s, STATE_TOKS_LEN).astype(np.int64)
        hf = np.frombuffer(raw["hand_feats"], dtype=np.float32).reshape(n_s, 12, 4).copy()
        mb = np.frombuffer(raw["my_board_feats"], dtype=np.float32).reshape(n_s, 8, 9).copy()
        ob = np.frombuffer(raw["opp_board_feats"], dtype=np.float32).reshape(n_s, 8, 9).copy()
        cnt = np.frombuffer(raw["act_counts"], dtype=np.uint32).astype(np.int64)
        at = np.frombuffer(raw["act_toks"], dtype=np.uint16).reshape(-1, 4).astype(np.int64)
        af = np.frombuffer(raw["act_feats"], dtype=np.float32).reshape(-1, 12).copy()
        ch = np.frombuffer(raw["chosen"], dtype=np.uint32).astype(np.int64)
        old_lp = np.frombuffer(raw["old_logp"], dtype=np.float32).copy()
        rets = np.frombuffer(raw["rets"], dtype=np.float32).copy()
        advs = np.frombuffer(raw["advs"], dtype=np.float32).copy()
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        starts = np.zeros(n_s, dtype=np.int64)
        if n_s > 1:
            starts[1:] = np.cumsum(cnt[:-1])

        g_sc = torch.from_numpy(sc).to(device)
        g_tk = torch.from_numpy(tk).to(device)
        g_hf = torch.from_numpy(hf).to(device)
        g_mb = torch.from_numpy(mb).to(device)
        g_ob = torch.from_numpy(ob).to(device)
        g_at = torch.from_numpy(at).to(device)
        g_af = torch.from_numpy(af).to(device)
        g_ch = torch.from_numpy(ch).to(device)
        g_old_lp = torch.from_numpy(old_lp).to(device)
        g_ret = torch.from_numpy(rets).to(device)
        g_adv = torch.from_numpy(advs).to(device)

        frac = (upd - 1) / max(1, args.updates - 1)
        cur_ent_coef = args.ent_coef + (args.ent_min - args.ent_coef) * frac
        ent_coef_t = torch.tensor(cur_ent_coef, device=device, dtype=torch.float32)
        tot_pl = torch.zeros((), device=device)
        tot_vl = torch.zeros((), device=device)
        tot_ent = torch.zeros((), device=device)
        n_mb = 0

        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(args.ppo_epochs):
            perm_np = np.random.permutation(n_s)
            for start in range(0, n_s, args.mb_size):
                idx_np = perm_np[start:start + args.mb_size]
                bs = len(idx_np)
                cnt_mb = cnt[idx_np]
                max_a_mb = int(cnt_mb.max())
                total_mb_a = int(cnt_mb.sum())
                mb_starts = np.zeros(bs, dtype=np.int64)
                if bs > 1:
                    mb_starts[1:] = np.cumsum(cnt_mb[:-1])
                col_idx_np = np.arange(total_mb_a, dtype=np.int64) - np.repeat(mb_starts, cnt_mb)
                act_gather_np = np.repeat(starts[idx_np], cnt_mb) + col_idx_np
                env_idx_np = np.repeat(np.arange(bs, dtype=np.int64), cnt_mb)
                flat_pos_np = env_idx_np * max_a_mb + col_idx_np

                idx = torch.from_numpy(idx_np).to(device, non_blocking=True)
                act_gather = torch.from_numpy(act_gather_np).to(device, non_blocking=True)
                env_idx = torch.from_numpy(env_idx_np).to(device, non_blocking=True)
                flat_pos = torch.from_numpy(flat_pos_np).to(device, non_blocking=True)

                loss, pl_d, vl_d, ent_d = loss_fn(
                    net,
                    g_sc[idx],
                    g_tk[idx],
                    g_hf[idx],
                    g_mb[idx],
                    g_ob[idx],
                    g_at[act_gather],
                    g_af[act_gather],
                    env_idx,
                    flat_pos,
                    g_ch[idx],
                    g_old_lp[idx],
                    g_ret[idx],
                    g_adv[idx],
                    bs,
                    max_a_mb,
                    args.clip,
                    ent_coef_t,
                )

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

                tot_pl += pl_d
                tot_vl += vl_d
                tot_ent += ent_d
                n_mb += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_gpu = time.perf_counter() - t1

        if upd % 5 == 0 or upd == 1:
            msg = (
                f"upd {upd:3d} (mode={cur_mode:2d}) | games={raw['n_games']:3d} steps={n_s:5d} "
                f"| pl={tot_pl.item()/n_mb:+.4f} vl={tot_vl.item()/n_mb:.4f} ent={tot_ent.item()/n_mb:.3f} "
                f"| rust={t_roll:.2f}s gpu={t_gpu:.2f}s"
            )
            if upd % 15 == 0 or upd == args.updates:
                wl = pack_weights_f32(net).tolist()
                wr_h = eval_rust_vs(wl, p, ovr, HEURISTIC, 200)
                wr_l = eval_rust_vs(wl, p, ovr, LINEAR, 200)
                msg += f" || vs Heur={wr_h*100:.1f}% vs Lin={wr_l*100:.1f}%"
                if wr_l > best_lin_wr:
                    best_lin_wr = wr_l
                    torch.save({"state_dict": net.state_dict(), "vocab": vocab, "vs_lin": wr_l}, args.out)
                    pack_weights_f32(net).tofile(args.out_bin)
                    msg += " *BEST*"
            print(msg, flush=True)

    print(f"Done. Best vs Lin={best_lin_wr*100:.1f}% saved to {args.out} and {args.out_bin}", flush=True)


if __name__ == "__main__":
    main()
