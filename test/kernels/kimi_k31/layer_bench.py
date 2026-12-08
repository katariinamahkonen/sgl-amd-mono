# SPDX-License-Identifier: Apache-2.0
"""One wide-row KDA layer launch (``kimi_k31/gfx950/layer.py``) at TP8: check and time.

MoE tail -> attention AttnRes -> in_proj -> KDA (ring) -> o_proj -> RS + residual
-> MLP AttnRes -> MoE front, one launch. Checks the prefix after the MoE tail and
after the attention add, core_out, and the MoE front output against the f32
reference in SGLang's op order (``pre_attn_bench`` / ``chain_bench``); times it
against the sum of the two half launches it replaces (``pre_attn`` with KDA +
``chain.post_attn``).

    torchrun --nproc-per-node 8 test/kernels/kimi_k31/layer_bench.py --rows 16,128 [--nvb-a 2 --write-a --nvb-m 3]
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from chain_bench import EPS, attn_res_ref
from gemm_coll_bench import graph_us
from pre_attn_bench import kda_ref, win_bufs, win_ref

TP = 8
SETS = 3
BF = torch.bfloat16
H, LAT, KO = 7168, 3584, 1536
E, TOPK, SI = 896, 16, 768


def situ(g, u):
    g, u = g.float(), u.float()
    return (
        (2.0 * torch.tanh(g * 0.25))
        * (1.0 + torch.tanh(g * 0.5))
        * (25.0 * torch.tanh(u * 0.04))
    ).to(BF)


def mixed_ref(prefix, bank, nvb, w_s, w_p):
    """SGLang's ``aggregate_stream`` (the pre-norm mixture DSpark captures)."""
    if nvb == 0:
        return prefix
    rows = torch.cat([bank[..., :nvb, :], prefix.unsqueeze(-2)], dim=-2)
    normed = F.rms_norm(rows.float(), (H,), w_s.float(), EPS).to(BF)
    probs = torch.softmax((normed.float() @ w_p.float()).to(BF).float(), dim=-1)
    return (probs.unsqueeze(-1) * rows.float()).sum(dim=-2).to(BF)


NCAP, CAP_SLOT = (
    5,
    2,
)  # DSpark's 5 captured layers; this launch's block of the packed buffer


def rel(a, b):
    e = ((a.float() - b.float()).norm() / b.float().norm()).item()
    return e if e == e else float("inf")


def timeline(pl, scratch, m, rank):
    """The last replayed launch's marks over every rank's CTAs: first / median / last, us from that rank's
    earliest CTA start (the GPUs' clocks are not aligned)."""
    from sgl_amd_mono.common.plan import BLOCKS
    from sgl_amd_mono.kimi_k31.gfx950 import layer as lay

    o = pl.scratch_offsets[0]["tl"]
    tl = (
        scratch[o : o + BLOCKS * lay.TL_POINTS * 8]
        .view(torch.int64)
        .view(BLOCKS, lay.TL_POINTS)
        .clone()
    )
    every = [torch.empty_like(tl) for _ in range(TP)]
    dist.all_gather(every, tl)
    if rank != 0:
        return
    t = torch.stack(every).cpu()
    t0 = torch.stack([t[r, :, 0][t[r, :, 0] > 0].min() for r in range(TP)]).view(
        TP, 1, 1
    )
    t = torch.where(t > 0, t - t0, torch.full_like(t, -1))
    print(f"timeline m {m}: mark  CTAs  first  median  last (us)", flush=True)
    for k, name in enumerate(lay.MARKS):
        v = t[..., k]
        v = v[v >= 0].double() / 100.0
        if v.numel():
            print(
                f"  {k:2d} {name:11s} {v.numel():5d} {v.min():7.1f} {v.median():7.1f} {v.max():7.1f}",
                flush=True,
            )
    end_k = lay.MARKS.index("end")
    ends = [t[r, :, end_k].max().item() / 100.0 for r in range(TP)]
    print("  end by rank: " + " ".join(f"{e:5.1f}" for e in ends), flush=True)


def sort_check(m, nl, tk_ids, tk_w, lat_out, moe_out, sortb, rank):
    """The launch's sort + quant (``--sort``) vs SGLang's small-sort Triton kernel on the launch's own ids /
    weights / latent, bit for bit: num_valid, sorted ids / weights / expert ids up to num_valid, every fp8 byte,
    the e8m0 codes of the real sorted rows (padding rows are never read), and the MoE output zeroed."""
    from sglang.kernels.ops.moe.moe_sorting_small import _run_small_sort

    from sgl_amd_mono.kimi_k31.wide import _sort_views

    bad = 0
    pad = (TOPK << 24) | m
    for i in range(nl):
        v = _sort_views(sortb[i], m)
        ids, w = tk_ids[i].contiguous(), tk_w[i].contiguous()
        maxp = v["ids"].numel()
        r_ids = torch.empty(maxp, dtype=torch.int32, device=ids.device)
        r_w = torch.empty(maxp, dtype=torch.float32, device=ids.device)
        r_e = torch.empty(v["eids"].numel(), dtype=torch.int32, device=ids.device)
        r_nv = torch.empty(2, dtype=torch.int32, device=ids.device)
        r_buf = torch.ones(m, LAT, dtype=BF, device=ids.device)
        r_q, r_qs = _run_small_sort(
            ids, w, r_ids, r_w, r_e, r_nv, r_buf, 32, lat_out[i], E
        )
        nv = int(r_nv[0])
        e = dict(
            nv=int((v["nv"] != r_nv).sum()),
            ids=int((v["ids"][:nv] != r_ids[:nv]).sum()),
            w=int((v["w"][:nv].view(torch.int32) != r_w[:nv].view(torch.int32)).sum()),
            eids=int((v["eids"][: nv // 32] != r_e[: nv // 32]).sum()),
            q=int((v["q"].view(torch.uint8) != r_q.view(torch.uint8)).sum()),
            out=int((moe_out[i] != 0).sum()),
        )
        d = torch.nonzero(r_ids[:nv] != pad).flatten()
        y = torch.arange(112, device=ids.device)
        base = (d // 32) * (112 * 32) + (d % 16) * 4 + (d % 32) // 16
        sw = (
            base[:, None]
            + ((y // 8) * 256 + (y % 4) * 64 + ((y % 8) // 4) * 2)[None, :]
        )
        e["qs"] = int(
            (v["qs"].flatten()[sw] != r_qs.view(torch.uint8).flatten()[sw]).sum()
        )
        n_bad = sum(e.values())
        bad += n_bad
        if rank == 0 and (i == 0 or n_bad):
            print(
                f"sort check m {m} launch {i}: num_valid {nv} rows {d.numel()} mismatches {e}"
                + (" PASS" if n_bad == 0 else " FAIL"),
                flush=True,
            )
    return bad


def sort_check_aux16(m, nl, tk_ids, tk_w, moe_out, sortb, rank):
    """The launch's aux16 sort (``--sort aux16``) vs aiter's own BM16 aux sort on the launch's ids / weights,
    bit for bit below num_valid (``presort.check_aux16``), and the MoE output zeroed."""
    from sgl_amd_mono.kimi_k31.presort import check_aux16
    from sgl_amd_mono.kimi_k31.wide import _sort_views

    bad = 0
    for i in range(nl):
        v = _sort_views(sortb[i], m, "aux16")
        e = check_aux16(v, tk_ids[i], tk_w[i])
        nv = e.pop("nv")
        e["out"] = int((moe_out[i] != 0).sum())
        n_bad = sum(e.values())
        bad += n_bad
        if rank == 0 and (i == 0 or n_bad):
            print(
                f"sort check aux16 m {m} launch {i}: num_valid {nv} mismatches {e}"
                + (" PASS" if n_bad == 0 else " FAIL"),
                flush=True,
            )
    return bad


def post_chain(cr, mid, bk, *, wo, wf, bias, w_sd, ln, wp, restart, wa, nva, nvm):
    """The reference of a layer's post half from the o_proj input ``cr`` [nl, m, KO] and the full-width prefix
    ``mid`` [nl, m, H] after the MoE tail: (h, latent, shared partial, sorted top-k ids, their weights)."""
    y = torch.einsum("lmk,nk->lmn", cr.float(), wo.float())
    dist.all_reduce(y)
    h = (y if restart else y + mid.float()).to(BF)
    bk2 = bk.clone()
    if wa:
        bk2[:, :, nva] = mid
    xm = attn_res_ref(h, bk2, nvm, ln["sm"], wp["m"], ln["post"])
    front = xm.float() @ wf.float().T
    logits = [torch.empty_like(front[..., :112]) for _ in range(TP)]
    dist.all_gather(logits, front[..., :112].contiguous())
    logits = torch.cat(logits, dim=-1)
    sc_ = torch.sigmoid(logits)
    ids = torch.topk(sc_ + bias, TOPK, dim=-1).indices
    wts = sc_.gather(-1, ids)
    wts = wts / wts.sum(-1, keepdim=True)
    lats = [torch.empty_like(front[..., 112:560]) for _ in range(TP)]
    dist.all_gather(lats, front[..., 112:560].contiguous())
    latent = torch.cat(lats, dim=-1).to(BF)
    gu_ = front[..., 560:].to(BF)
    shp = situ(gu_[..., :SI], gu_[..., SI:]).float() @ w_sd.float().T
    return h, latent, shp, ids, wts


def run(args, m, rank, dev, cpu):
    from sgl_amd_mono.common import guard
    from sgl_amd_mono.common.peer import PeerBuffer
    from sgl_amd_mono.kimi_k3.gfx950.attention import kda as k1
    from sgl_amd_mono.kimi_k31.gfx950 import layer as lay
    from sgl_amd_mono.kimi_k31.gfx950 import pre_attn as pa
    from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm

    L, nl, step, nf, nbk = args.L, args.launches, args.step, args.nf, args.nbk
    nva, nvm, wa = args.nvb_a, args.nvb_m, args.write_a
    sl = H // TP
    cols = slice(rank * sl, (rank + 1) * sl)
    from sgl_amd_mono.kimi_k31.wide import cfg_rows

    cfg = lay.LayerCfg(*(Gemm(*(int(v) for v in c.split(":"))) for c in cfg_rows(m, L)))
    for st in ("up", "inp", "oproj", "front", "sdown"):
        ovr = (
            dict(kv.split("=") for kv in getattr(args, st).split(","))
            if getattr(args, st)
            else {}
        )
        if str(m) in ovr:
            setattr(cfg, st, Gemm(*(int(v) for v in ovr[str(m)].split(":"))))
    if args.dsa_pre and not args.oproj:  # the o_proj config slot is stage 2's: ks 1, 64-column tiles
        cfg.oproj = Gemm(cfg.inp.bm, 64, cfg.inp.wm, cfg.inp.wn, 1)
    cap = args.capture
    from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf

    # --front-map: wf rows from a buffer laid out as SGLang's merged front weight
    # [shared gate_up | router (all experts) | latent down (all)], as serving reads it
    n_sgu = nf - mf.E_R - mf.L_R
    front_rows = (
        (n_sgu + rank * mf.E_R, n_sgu + mf.E + rank * mf.L_R, 0)
        if args.front_map
        else None
    )
    launch, pl = lay.kda_layer(
        m,
        cfg,
        L,
        nf,
        nvb_a=nva,
        nvb_m=nvm,
        write_a=wa,
        nbk=nbk,
        launches=step,
        eps=EPS,
        eps_n=1e-5,
        capture=cap,
        t1=not args.no_t1,
        restart=args.restart,
        timeline=args.timeline,
        front_rows=front_rows,
        up_norm=args.up_norm,
        sort=args.sort,
        post_only=args.post_only,
        dsa_pre=args.dsa_pre,
        nin_rows=lay.DP_N1 if args.dsa_pre else None,
        vup=args.vup,
        vcfg=args.vup_cfg,
        gate_ld=args.vup_gate_ld,
    )
    if rank == 0 and args.plan:
        print(pl.describe(), flush=True)
    peers = PeerBuffer(pl.peer_bytes(), cpu, rank, TP, dev)
    peers.bytes.zero_()
    epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=dev)
    ticks = guard.deadline_ticks(10.0)
    lo = ticks & 0xFFFFFFFF
    epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    g = torch.Generator(device=dev).manual_seed(5 + rank)
    gs = torch.Generator(device=dev).manual_seed(11)
    w_up = (torch.randn(H, LAT, generator=gs, device=dev) / LAT**0.5).to(BF)
    w_n = (1.0 + 0.1 * torch.randn(LAT, generator=gs, device=dev)).to(BF)
    ln = {
        k: (1.0 + 0.1 * torch.randn(H, generator=gs, device=dev)).to(BF)
        for k in ("in", "post", "sa", "sm")
    }
    wp = {
        k: (torch.randn(H, generator=gs, device=dev) / H**0.5 * 4).to(BF)
        for k in ("a", "m")
    }
    cw_a = (ln["sa"].float() * wp["a"].float()).contiguous()
    cw_m = (ln["sm"].float() * wp["m"].float()).contiguous()
    w_ip = (torch.randn(k1.NPROJ, H, generator=g, device=dev) / H**0.5).to(BF)
    wo = (torch.randn(H, KO, generator=g, device=dev) / KO**0.5).to(BF)
    assert not args.vup or args.post_only
    if args.vup:  # the V up-projection's weights: rows head * 128 + j, K = kv_lora_rank
        w_vc = (torch.randn(k1.NH * k1.HD, 512, generator=g, device=dev) / 512**0.5).to(BF)
    if args.dsa_pre:  # stage 1: the stacked MLA projections; stage 2: q_b | wq_b; the q | kv norm weights
        w_ip = (torch.randn(lay.DP_N1, H, generator=g, device=dev) / H**0.5).to(BF)
        wo = (torch.randn(lay.DP_N2, 1536, generator=g, device=dev) / 1536**0.5).to(BF)
        qkn = (1.0 + 0.1 * torch.randn(2048, generator=g, device=dev)).to(BF)
    wf = (torch.randn(nf, H, generator=g, device=dev) / H**0.5).to(BF)
    wf_dev = wf
    if front_rows is not None:
        wf_dev = torch.randn(n_sgu + mf.E + mf.LAT, H, generator=g, device=dev).to(BF)
        wf_dev[front_rows[0] : front_rows[0] + mf.E_R] = wf[: mf.E_R]
        wf_dev[front_rows[1] : front_rows[1] + mf.L_R] = wf[mf.E_R : mf.E_R + mf.L_R]
        wf_dev[:n_sgu] = wf[mf.E_R + mf.L_R :]
    w_sd = (torch.randn(H, SI, generator=g, device=dev) / SI**0.5).to(BF)
    bias = (torch.randn(E, generator=gs, device=dev) * 0.05).contiguous()
    w_up_r = pa.fold_up(w_up, w_n, rank)
    bias_dev = bias
    if args.up_norm:
        # serving's layout: SGLang's up rows as is, the norm weight after the bias
        w_up_r = w_up[rank * (H // TP) : (rank + 1) * (H // TP)]
        bias_dev = torch.cat([bias, w_n.float()])
    # KDA state (ring): conv state per launch (written), committed state shared (read only)
    r_n = m // L
    gk = torch.Generator(device=dev).manual_seed(70 + rank)
    dim = 3 * k1.PROJ
    state_len = L + k1.CONV_W - 1
    w_fb = (torch.randn(k1.NH * k1.HD, k1.HD, generator=gk, device=dev) * 0.02).to(BF)
    conv_w = torch.randn(dim, k1.CONV_W, generator=gk, device=dev) * 0.3
    a_log = torch.randn(k1.NH, generator=gk, device=dev) * 0.1
    dt_bias = torch.randn(k1.NH * k1.HD, generator=gk, device=dev) * 0.1
    on_w = (1 + 0.1 * torch.randn(k1.HD, generator=gk, device=dev)).to(BF)
    st_idx = torch.arange(m, dtype=torch.int32, device=dev).view(r_n, L).contiguous()
    num_acc = (torch.arange(r_n, dtype=torch.int32, device=dev) % L) + 1
    conv0 = (torch.randn(m, dim, state_len, generator=gk, device=dev) * 0.5).to(BF)
    conv = conv0.unsqueeze(0).repeat(nl, 1, 1, 1)
    rstate = torch.randn(m, k1.NH, k1.HD, k1.HD, generator=gk, device=dev) * 0.05
    ring = (
        torch.zeros(m, k1.NH, 16, k1.HD, dtype=BF, device=dev),
        torch.zeros(m, k1.NH, 16, k1.HD, dtype=BF, device=dev),
        torch.zeros(m, k1.NH, 16, k1.HD, device=dev),
        torch.zeros(m, k1.NH, 16, device=dev),
    )
    core = torch.zeros(nl, m, k1.PROJ, dtype=BF, device=dev)
    conv_win, win_row = win_bufs(nl, r_n, L, k1, dev)
    tabs = torch.stack(
        [
            pa.kda_table(
                dev,
                w_fb=w_fb,
                conv_w=conv_w,
                conv_state=conv[i],
                a_log=a_log,
                dt_bias=dt_bias,
                on_w=on_w,
                rstate=rstate,
                st_idx=st_idx,
                num_acc=num_acc,
                core_out=core[i],
                conv_win=conv_win[i],
                win_row=win_row,
                ring=ring,
            )
            for i in range(nl)
        ]
    )
    sc, s0 = (
        st_idx[:, 0].tolist(),
        [int(st_idx[r, int(num_acc[r]) - 1]) for r in range(r_n)],
    )
    ai = (num_acc - 1).tolist()
    vup_rows = args.vup_rows if args.vup else 0
    assert vup_rows <= m

    sets = []
    for s in range(SETS):
        gb = torch.Generator(device=dev).manual_seed(300 + s)
        lat_p = (torch.randn(nl, m, LAT, generator=g, device=dev) * 0.3).to(BF)
        sh_p = (torch.randn(nl, m, H, generator=g, device=dev) * 0.3).to(BF)
        prefix = torch.randn(nl, m, H, generator=gb, device=dev).to(BF)
        prefix_l = prefix
        if args.pfx_short:  # rows past the prefix tensor's: NaN in memory, 0 to the launch (the descriptor bound)
            prefix[:, m - args.pfx_short :] = 0
            prefix_l = prefix.clone()
            prefix_l[:, m - args.pfx_short :] = float("nan")
        bk = torch.randn(nl, m, nbk, H, generator=gb, device=dev).to(BF)
        lat = lat_p.float()
        dist.all_reduce(lat)
        lat_n = F.rms_norm(lat.to(BF).float(), (LAT,), w_n.float(), 1e-5).to(BF)
        sh = sh_p.float()
        dist.all_reduce(sh)
        mid = (
            (sh + lat_n.float() @ w_up.float().T).to(BF).float() + prefix.float()
        ).to(BF)
        xa = attn_res_ref(mid, bk, nva, ln["sa"], wp["a"], ln["in"])
        ip = (xa.float() @ w_ip.float().T).to(BF)
        if args.dsa_pre:

            def rms_(x, w, eps):
                x = x.float()
                return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()

            qn_ = rms_(ip[..., :1536], qkn[:1536], 1e-6).to(BF)
            kn_ = rms_(ip[..., 1536:2048], qkn[1536:], 1e-6).to(BF)
            sets.append(
                dict(
                    lat_p=lat_p,
                    sh_p=sh_p,
                    prefix=prefix_l,
                    bank=bk.view(nl, m, nbk, TP, sl)[:, :, :, rank].contiguous(),
                    ref=dict(
                        mid=mid[..., cols],
                        d1=ip,
                        qlora=qn_,
                        knope=kn_,
                        s2=(qn_.float() @ wo.float().T).to(BF),
                    ),
                )
            )
            continue
        if args.vup:  # attn / gate per launch; the reference core is bf16(bf16(attn @ w_vc) * bf16(sigmoid(gate)))
            attn_s = (torch.randn(nl, m, k1.NH * 512, generator=g, device=dev) * 0.5).to(BF)
            attn_r = attn_s
            if vup_rows:  # the launch repeats the last valid row past them; the memory holds NaN
                attn_r = attn_s.clone()
                attn_r[:, vup_rows:] = attn_s[:, vup_rows - 1 : vup_rows]
                attn_s[:, vup_rows:] = float("nan")
            gw_ = args.vup_gate_ld or k1.NH * k1.HD
            gate_s = torch.randn(nl, m, gw_, generator=g, device=dev).to(BF)
            gate_v = gate_s[..., 2112 : 2112 + k1.NH * k1.HD] if args.vup_gate_ld else gate_s
            bm_ = torch.einsum(
                "lmhk,hjk->lmhj",
                attn_r.float().view(nl, m, k1.NH, 512),
                w_vc.float().view(k1.NH, k1.HD, 512),
            ).to(BF)
            cr = (bm_.float().reshape(nl, m, -1) * torch.sigmoid(gate_v.float()).to(BF).float()).to(BF)
        else:
            cr = torch.stack(
                [
                    kda_ref(
                        ip[i],
                        conv_w,
                        conv0,
                        sc,
                        rstate,
                        s0,
                        ai,
                        w_fb,
                        dt_bias,
                        a_log,
                        on_w,
                        k1,
                        L,
                        1e-5,
                    )
                    for i in range(nl)
                ]
            )
        h, latent, shp, ids, wts = post_chain(
            cr, mid, bk, wo=wo, wf=wf, bias=bias, w_sd=w_sd, ln=ln, wp=wp,
            restart=args.restart, wa=wa, nva=nva, nvm=nvm,
        )
        sets.append(
            dict(
                lat_p=lat_p,
                sh_p=sh_p,
                prefix=prefix_l,  # full rows: the launch reads its columns by stride H
                **(dict(attn=attn_s, gate=gate_s) if args.vup else {}),
                bank=bk.view(nl, m, nbk, TP, sl)[:, :, :, rank].contiguous(),
                ref=dict(
                    mid=mid[..., cols],
                    h=h[..., cols],
                    core=cr,
                    latent=latent,
                    sh=shp,
                    win=torch.stack(
                        [win_ref(ip[i], conv0, sc, ai, k1, L) for i in range(nl)]
                    ),
                    cap=mixed_ref(mid, bk, nva, ln["sa"], wp["a"]),
                ),
                ids=ids.sort(-1).values,
                wts=wts.gather(-1, ids.sort(-1).indices),
            )
        )
    cur = {
        k: sets[0][k].clone()
        for k in ("lat_p", "sh_p", "prefix", "bank") + (("attn", "gate") if args.vup else ())
    }
    mid = torch.zeros(nl, m, sl, dtype=BF, device=dev)
    pout = torch.zeros(
        nl, m, H, dtype=BF, device=dev
    )  # the launch writes its columns of full rows
    col0 = 2 * rank * sl
    pfx_rows = (
        m - args.pfx_short
    )  # rows of the prefix tensor (SGLang's step rows <= the bucket's)
    ip_buf = torch.zeros(nl, m, k1.NPROJ, dtype=BF, device=dev)
    unc = set(
        filter(None, os.environ.get("K31_UNCACHED", "scratch").split(","))
    )  # as wide.py: scratch uncached
    keep = []

    def zeros(name, shape, dtype):
        if name not in unc:
            return torch.zeros(*shape, dtype=dtype, device=dev)
        n = 1
        for d in shape:
            n *= d
        pb = PeerBuffer(
            n * torch.tensor([], dtype=dtype).element_size(), cpu, rank, 1, dev
        )
        keep.append(pb)
        t = pb.bytes.view(dtype).view(*shape)
        t.zero_()
        return t

    acc_u = zeros("acc_u", (nl, m, sl), BF)
    acc_o = zeros("acc_o", (nl, m * H * 2), torch.uint8)
    lat_out = torch.zeros(nl, m, 3584, dtype=BF, device=dev)
    tk_ids = torch.zeros(nl, m, TOPK, dtype=torch.int32, device=dev)
    tk_w = torch.zeros(nl, m, TOPK, device=dev)
    if args.sort:
        # wide's flat ping: the MoE output [m, 3584] right before sh_out (the launch zeroes it: filled with 1 here)
        moe_sh = torch.zeros(nl, m * (LAT + H), dtype=BF, device=dev)
        moe_out = moe_sh[:, : m * LAT].view(nl, m, LAT)
        sh_out = moe_sh[:, m * LAT :].view(nl, m, H)
        moe_out.fill_(1.0)
        sort_lay = mf.sort_layout(m, args.sort)
        sortb = torch.zeros(nl, sort_lay["nbytes"], dtype=torch.uint8, device=dev)
        for i in range(nl):
            mf.sort_init(sortb[i], m, args.sort)
    else:
        sh_out = torch.zeros(nl, m, H, dtype=BF, device=dev)
        sortb = torch.zeros(nl, 256, dtype=torch.uint8, device=dev)
    if args.dsa_pre:  # the pre half's outputs: SGLang's _mono_pre tensors in one arena a launch
        arena_offs, arena_n = lay.arena_layout(m)
        arena = torch.zeros(nl, arena_n, dtype=torch.uint8, device=dev)
    aux = torch.zeros(nl, m, NCAP * H, dtype=BF, device=dev)
    logits_out = torch.zeros(nl, m, E, device=dev)
    cap_view = aux[..., CAP_SLOT * H : (CAP_SLOT + 1) * H]
    cnt = zeros("cnt", (lay.counters(m, cfg, nf),), torch.int32)
    scratch = zeros("scratch", (pl.scratch_bytes(),), torch.uint8)
    pa_ = peers.addresses.data_ptr()
    assert nl % step == 0
    if args.post_only:  # the launch takes the o_proj input (--vup: makes it) and the prefix after the MoE tail as given
        if not args.vup:
            core.copy_(sets[0]["ref"]["core"])
        mid.copy_(sets[0]["ref"]["mid"])

    def one(i, sb=None):
        if i % step == 0:
            epoch[0].add_(1)
        launch(
            cur["attn" if args.vup else "lat_p"][i].data_ptr(),
            cur["gate" if args.vup else "sh_p"][i].data_ptr() + (2 * 2112 if args.vup_gate_ld else 0),
            w_up_r.data_ptr(),
            cur["prefix"][i].data_ptr() + col0,
            mid[i].data_ptr(),
            pout[i].data_ptr() + col0,
            cur["bank"][i].data_ptr(),
            cw_a.data_ptr(),
            ln["in"].data_ptr(),
            (w_vc if args.vup else w_ip).data_ptr(),
            ip_buf[i].data_ptr(),
            acc_u[i].data_ptr(),
            tabs[i].data_ptr(),
            core[i].data_ptr(),
            wo.data_ptr(),
            cw_m.data_ptr(),
            (qkn if args.dsa_pre else ln["post"]).data_ptr(),
            wf_dev.data_ptr(),
            acc_o[i].data_ptr(),
            bias_dev.data_ptr(),
            lat_out[i].data_ptr(),
            tk_ids[i].data_ptr(),
            tk_w[i].data_ptr(),
            w_sd.data_ptr(),
            (arena if args.dsa_pre else sh_out)[i].data_ptr(),
            cap_view[i].data_ptr(),
            (vup_rows or m) if args.vup else NCAP * H,
            logits_out[i].data_ptr(),
            cnt.data_ptr(),
            scratch.data_ptr(),
            pa_,
            rank,
            epoch.data_ptr(),
            i % step,
            pfx_rows * H * 2 - col0,
            sortb[i if sb is None else sb].data_ptr(),
            stream=torch.cuda.current_stream(),
        )

    for i in range(nl):
        one(i)
    torch.cuda.synchronize()
    if args.dsa_pre:
        graph, us = graph_us(one, nl)
        worst = dict(mid=0.0, d1=0.0, qlora=0.0, knope=0.0, s2=0.0)
        for r in range(max(args.reps_check, SETS)):
            s = sets[r % SETS]
            for k in cur:
                cur[k].copy_(s[k])
            graph.replay()

            def reg(name, w):
                o = arena_offs[name]
                return arena[:, o : o + m * w * 2].view(BF).view(nl, m, w)

            ref = s["ref"]
            worst["mid"] = max(worst["mid"], rel(mid, ref["mid"]))
            worst["d1"] = max(
                worst["d1"],
                *(
                    rel(reg(n_, w_), ref["d1"][..., c0 : c0 + w_])
                    for n_, w_, c0 in (("lat", 576, 1536), ("gate", 1536, 2112), ("idxk", 128, 3648), ("idxw", 32, 3776))
                ),
            )
            worst["qlora"] = max(worst["qlora"], rel(reg("qlora", 1536), ref["qlora"]))
            worst["knope"] = max(worst["knope"], rel(reg("knope", 512), ref["knope"]))
            worst["s2"] = max(
                worst["s2"],
                rel(reg("q", 2304), ref["s2"][..., :2304]),
                rel(reg("idxq", 4096), ref["s2"][..., 2304:]),
            )
            torch.cuda.synchronize()
            dist.barrier(group=cpu)
        stats = torch.tensor([worst[k_] for k_ in worst] + [us], device=dev)
        every = [torch.empty_like(stats) for _ in range(TP)]
        dist.all_gather(every, stats)
        if rank == 0:
            e = torch.stack(every).max(0).values.tolist()
            ok = all(v < 1e-2 for v in e[:4]) and e[4] < 3e-2
            print(
                f"dsa-pre m {m:3d} nvb a{nva} m{nvm}  rel_l2 mid {e[0]:.2e} stage1 {e[1]:.2e} q_lora {e[2]:.2e} "
                f"k_nope {e[3]:.2e} stage2 {e[4]:.2e}  us: layer {e[5]:6.1f}  {'PASS' if ok else 'FAIL'}",
                flush=True,
            )
        if args.timeline:
            timeline(pl, scratch, m, rank)
        torch.cuda.synchronize()
        dist.barrier()
        peers.close()
        dist.barrier()
        return

    def check(sb):
        if args.sort == "aux16":
            return sort_check_aux16(m, nl, tk_ids, tk_w, moe_out, sb, rank)
        return sort_check(m, nl, tk_ids, tk_w, lat_out, moe_out, sb, rank)

    sort_bad = check(sortb) if args.sort else 0
    if args.sort and nl > 1:
        # again with each sort buffer holding another launch's rows (the reset-to-pad path serving runs: one
        # buffer a bucket, a different routing every layer)
        moe_out.fill_(1.0)
        for i in range(nl):
            one(i, (i + 1) % nl)
        torch.cuda.synchronize()
        rot = torch.stack([sortb[(i + 1) % nl] for i in range(nl)])
        sort_bad += check(rot)
        # back to each launch's own buffer for the timing loop
        for i in range(nl):
            one(i)
        torch.cuda.synchronize()
    graph, us = graph_us(one, nl)
    worst = dict(
        mid=0.0, h=0.0, core=0.0, latent=0.0, sh=0.0, w=0.0, w_own=0.0, cap=0.0, win=0.0
    )
    id_bad, id_rows, own_bad = 0, 0, 0
    for r in range(max(args.reps_check, SETS)):
        s = sets[r % SETS]
        for k in cur:
            cur[k].copy_(s[k])
        if args.post_only:
            if not args.vup:
                core.copy_(s["ref"]["core"])
            mid.copy_(s["ref"]["mid"])
        conv.copy_(conv0.unsqueeze(0).expand_as(conv))
        graph.replay()
        for k, got in (
            ("mid", mid),
            ("h", pout[..., cols]),
            ("core", core),
            ("latent", lat_out),
            ("sh", sh_out),
        ):
            worst[k] = max(worst[k], rel(got, s["ref"][k]))
        others = torch.cat(
            [pout[..., : rank * sl], pout[..., (rank + 1) * sl :]], dim=-1
        )
        worst["h"] = max(
            worst["h"], float(others.abs().max().item() > 0) * 9.0
        )  # wrote outside its columns
        if not args.post_only:  # KDA does not run in a post-only build
            worst["win"] = max(
                worst["win"],
                rel(conv_win[:, win_row.long()], s["ref"]["win"]),
                float(conv_win[:, -1].count_nonzero().item() > 0) * 9.0,
            )  # the unused row
        if cap:
            worst["cap"] = max(worst["cap"], rel(cap_view, s["ref"]["cap"]))
            others = torch.cat(
                [aux[..., : CAP_SLOT * H], aux[..., (CAP_SLOT + 1) * H :]], dim=-1
            )
            worst["cap"] = max(
                worst["cap"], float(others.abs().max().item() > 0) * 9.0
            )  # wrote outside its block
        got_ids, order = tk_ids.long().sort(-1)
        same = (got_ids == s["ids"]).all(-1)
        id_bad += int((~same).sum())
        id_rows += same.numel()
        if same.any():
            worst["w"] = max(
                worst["w"], rel(tk_w.gather(-1, order)[same], s["wts"][same])
            )
        # the routing alone: the last launch's own gathered logits (its half of the peer buffer)
        offs, half = pl.peer_offsets
        par = (int(epoch[0]) * step + (nl - 1) % step) % 2
        o = par * half + offs["rgat"]
        lg = peers.bytes[o : o + m * E * 4].view(torch.float32).view(m, E)
        sc_ = torch.sigmoid(lg)
        own_ids = torch.topk(sc_ + bias, TOPK, dim=-1).indices
        own_w = sc_.gather(-1, own_ids)
        own_w = own_w / own_w.sum(-1, keepdim=True)
        oi, oo = own_ids.sort(-1)
        gi_, go_ = tk_ids[-1].long().sort(-1)
        # a row differs only by a swap of keys closer than the kernel sigmoid's error (v_exp + v_rcp, ~1-3 ulp
        # off torch.sigmoid) is a near-tie, not a routing error
        key_ = sc_ + bias
        for r_ in (~(gi_ == oi).all(-1)).nonzero().flatten().tolist():
            k_got = key_[r_, gi_[r_]].sort().values
            k_ref = key_[r_, oi[r_]].sort().values
            own_bad += int(float((k_got - k_ref).abs().max()) >= 1e-6)
        same_own = (gi_ == oi).all(-1)
        if same_own.any():
            worst["w_own"] = max(
                worst["w_own"],
                rel(tk_w[-1].gather(-1, go_)[same_own], own_w.gather(-1, oo)[same_own]),
            )
        # a peer must not start the next replay (whose pushes land in this rank's buffer)
        # before this rank has read the logits it checks
        torch.cuda.synchronize()
        dist.barrier(group=cpu)
    torch.cuda.synchronize()

    stats = torch.tensor(
        [
            worst["mid"],
            worst["h"],
            worst["core"],
            worst["latent"],
            worst["sh"],
            worst["w"],
            id_bad / max(id_rows, 1),
            us,
            float(own_bad),
            worst["w_own"],
            worst["cap"],
            worst["win"],
        ],
        device=dev,
    )
    every = [torch.empty_like(stats) for _ in range(TP)]
    dist.all_gather(every, stats)
    if rank == 0:
        e = torch.stack(every).max(0).values.tolist()
        # end to end a top-16 flips where the 16th / 17th keys are closer than the
        # upstream rounding; the routing itself must match on its own logits exactly
        # restart: h is the attention output alone (no prefix), so it carries core's error undiluted
        rs = args.restart
        ok = (
            e[0] < 1e-2
            and e[1] < (3e-2 if rs else 1e-2)
            and e[2] < 3e-2
            and e[3] < 3e-2
            and e[4] < 3e-2
            and e[5] < (2e-3 if rs else 1e-3)
            and e[8] == 0
            and e[9] < 1e-5
            and e[10] < 1e-2
            and e[11] < 1e-2
        )
        print(
            f"layer m {m:3d} L {L} nvb a{nva}{'w' if wa else ''} m{nvm}  rel_l2 mid {e[0]:.2e} h {e[1]:.2e} core "
            f"{e[2]:.2e} windows {e[11]:.2e} latent {e[3]:.2e} shared {e[4]:.2e} topk_w {e[5]:.1e} topk rows differing {e[6]:.2%} "
            f"(own logits: {int(e[8])} rows, w {e[9]:.1e}){f' capture {e[10]:.2e}' if cap else ''}  "
            f"us: layer {e[7]:6.1f}  {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    if args.timeline:
        timeline(pl, scratch, m, rank)
    torch.cuda.synchronize()
    dist.barrier()
    peers.close()
    dist.barrier()


def run_pair(args, m, rank, dev, cpu):
    """A DSA layer as the wide launch would run it: P (``dsa_pre``) -> a stand-in for SGLang's attention (a torch kernel
    making attn_out [m, 12 * 512] from the arena's q / latent regions) -> Q (``post_only`` + ``vup``: V up + gate from the
    arena, o_proj .. shared down), ``--launches`` layers back to back in one graph, P and Q at consecutive slots of one
    epoch, sharing one peer buffer, scratch, ``mid``, bank and the arena. The stand-in's rounding differs from a
    reference's, so Q is checked on what it was given: the reference of Q's half is computed from the attn_out, gate
    (arena) and ``mid`` the launches actually produced; P is checked against the independent reference. ``--chain``: a
    KDA layer launch (its own buffers, random inputs, outputs unchecked) before every P, three launches a layer in one
    epoch (KDA -> P -> Q -> the next KDA): the variants then share the peer buffer, scratch and guard as in the wide run."""
    import dataclasses

    from sgl_amd_mono.common import guard
    from sgl_amd_mono.common.peer import PeerBuffer
    from sgl_amd_mono.kimi_k3.gfx950.attention import kda as k1
    from sgl_amd_mono.kimi_k31.gfx950 import layer as lay
    from sgl_amd_mono.kimi_k31.gfx950 import pre_attn as pa
    from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm
    from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf
    from sgl_amd_mono.kimi_k31.wide import cfg_rows

    L, nl, step, nf, nbk = args.L, args.launches, args.step, args.nf, args.nbk
    nva, nvm = args.nvb_a, args.nvb_m
    sl = H // TP
    cols = slice(rank * sl, (rank + 1) * sl)
    rows = args.vup_rows or m
    assert nl % step == 0 and not args.write_a and not args.restart
    cfg_q = lay.LayerCfg(*(Gemm(*(int(v) for v in c.split(":"))) for c in cfg_rows(m, L)))
    for st in ("up", "inp", "oproj", "front", "sdown"):
        ovr = dict(kv.split("=") for kv in getattr(args, st).split(",")) if getattr(args, st) else {}
        if str(m) in ovr:
            setattr(cfg_q, st, Gemm(*(int(v) for v in ovr[str(m)].split(":"))))
    # P's o_proj slot is stage 2's: ks 1, 64-column tiles
    # P's in-proj / o_proj tiles: 64 wide, 2 x 4 waves (wide.py's _cfg_p: the stage-1 cuts are tile boundaries)
    from sgl_amd_mono.kimi_k31.wide import _cfg_p

    cfg_p = _cfg_p(cfg_q)
    chain = args.chain
    npl = 3 if chain else 2  # launches a layer
    cfg_k = lay.LayerCfg(*(Gemm(*(int(v) for v in c.split(":"))) for c in cfg_rows(m, L)))
    pl_p = lay.plan(m, cfg_p, L, nva, nvm, nf, False, False, False, True, lay.DP_N1)[0]
    pl_q = lay.plan(m, cfg_q, L, nva, nvm, nf, False, False, True, False, None, True, args.vup_cfg)[0]
    pls = [pl_p, pl_q] + ([lay.plan(m, cfg_k, L, nva, nvm, nf)[0]] if chain else [])
    half = max(pl.peer_offsets[1] for pl in pls)  # one layout for every build
    common = dict(nvb_a=nva, nvb_m=nvm, write_a=False, nbk=nbk, launches=npl * step, eps=EPS, eps_n=1e-5,
                  half_bytes=half)
    if chain:
        launch_k, pl_k = lay.kda_layer(m, cfg_k, L, nf, t1=not args.no_t1, **common)
    launch_p, pl_p = lay.kda_layer(m, cfg_p, L, nf, dsa_pre=True, nin_rows=lay.DP_N1, t1=not args.no_t1, **common)
    launch_q, pl_q = lay.kda_layer(m, cfg_q, L, nf, post_only=True, vup=True, vcfg=args.vup_cfg, **common)
    if rank == 0 and args.plan:
        print("P:", pl_p.describe(), "\nQ:", pl_q.describe(), flush=True)
    peers = PeerBuffer(2 * half + guard.FLAG_BYTES, cpu, rank, TP, dev)
    peers.bytes.zero_()
    epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=dev)
    ticks = guard.deadline_ticks(10.0)
    lo = ticks & 0xFFFFFFFF
    epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    g = torch.Generator(device=dev).manual_seed(5 + rank)
    gs = torch.Generator(device=dev).manual_seed(11)
    w_up = (torch.randn(H, LAT, generator=gs, device=dev) / LAT**0.5).to(BF)
    w_n = (1.0 + 0.1 * torch.randn(LAT, generator=gs, device=dev)).to(BF)
    ln = {k: (1.0 + 0.1 * torch.randn(H, generator=gs, device=dev)).to(BF) for k in ("in", "post", "sa", "sm")}
    wp = {k: (torch.randn(H, generator=gs, device=dev) / H**0.5 * 4).to(BF) for k in ("a", "m")}
    cw_a = (ln["sa"].float() * wp["a"].float()).contiguous()
    cw_m = (ln["sm"].float() * wp["m"].float()).contiguous()
    w_s1 = (torch.randn(lay.DP_N1, H, generator=g, device=dev) / H**0.5).to(BF)
    w_s2 = (torch.randn(lay.DP_N2, 1536, generator=g, device=dev) / 1536**0.5).to(BF)
    qkn = (1.0 + 0.1 * torch.randn(2048, generator=g, device=dev)).to(BF)
    w_vc = (torch.randn(k1.NH * k1.HD, 512, generator=g, device=dev) / 512**0.5).to(BF)
    wo = (torch.randn(H, KO, generator=g, device=dev) / KO**0.5).to(BF)
    wf = (torch.randn(nf, H, generator=g, device=dev) / H**0.5).to(BF)
    w_sd = (torch.randn(H, SI, generator=g, device=dev) / SI**0.5).to(BF)
    bias = (torch.randn(E, generator=gs, device=dev) * 0.05).contiguous()
    w_up_r = pa.fold_up(w_up, w_n, rank)

    def rms_(x, w, eps):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()

    sets = []
    for s in range(SETS):
        gb = torch.Generator(device=dev).manual_seed(300 + s)
        lat_p = (torch.randn(nl, m, LAT, generator=g, device=dev) * 0.3).to(BF)
        sh_p = (torch.randn(nl, m, H, generator=g, device=dev) * 0.3).to(BF)
        prefix = torch.randn(nl, m, H, generator=gb, device=dev).to(BF)
        bk = torch.randn(nl, m, nbk, H, generator=gb, device=dev).to(BF)
        lat = lat_p.float()
        dist.all_reduce(lat)
        lat_n = F.rms_norm(lat.to(BF).float(), (LAT,), w_n.float(), 1e-5).to(BF)
        sh = sh_p.float()
        dist.all_reduce(sh)
        mid_r = ((sh + lat_n.float() @ w_up.float().T).to(BF).float() + prefix.float()).to(BF)
        xa = attn_res_ref(mid_r, bk, nva, ln["sa"], wp["a"], ln["in"])
        ip = (xa.float() @ w_s1.float().T).to(BF)
        # SGLang's q_a / kv_a layernorms: config.rms_norm_eps (1e-5 on K3.1), the launch's qk_eps default
        qn_ = rms_(ip[..., :1536], qkn[:1536], 1e-5).to(BF)
        kn_ = rms_(ip[..., 1536:2048], qkn[1536:], 1e-5).to(BF)
        sets.append(
            dict(
                lat_p=lat_p,
                sh_p=sh_p,
                prefix=prefix,
                bk=bk,
                bank=bk.view(nl, m, nbk, TP, sl)[:, :, :, rank].contiguous(),
                ref=dict(mid=mid_r[..., cols], d1=ip, qlora=qn_, knope=kn_, s2=(qn_.float() @ w_s2.float().T).to(BF)),
            )
        )
    cur = {k: sets[0][k].clone() for k in ("lat_p", "sh_p", "prefix", "bank")}
    mid = torch.zeros(nl, m, sl, dtype=BF, device=dev)
    pout = torch.zeros(nl, m, H, dtype=BF, device=dev)
    col0 = 2 * rank * sl
    ip_buf = torch.zeros(nl, m, k1.NPROJ, dtype=BF, device=dev)
    acc_u = torch.zeros(nl, m, sl, dtype=BF, device=dev)
    acc_o = torch.zeros(nl, m * H * 2, dtype=torch.uint8, device=dev)
    core = torch.zeros(nl, m, KO, dtype=BF, device=dev)
    arena_offs, arena_n = lay.arena_layout(m)
    arena = torch.zeros(nl, arena_n, dtype=torch.uint8, device=dev)
    attn = torch.zeros(nl, m, k1.NH * 512, dtype=BF, device=dev)
    lat_out = torch.zeros(nl, m, 3584, dtype=BF, device=dev)
    tk_ids = torch.zeros(nl, m, TOPK, dtype=torch.int32, device=dev)
    tk_w = torch.zeros(nl, m, TOPK, device=dev)
    sh_out = torch.zeros(nl, m, H, dtype=BF, device=dev)
    logits_out = torch.zeros(nl, m, E, device=dev)
    sortb = torch.zeros(nl, 256, dtype=torch.uint8, device=dev)
    cnt_p = torch.zeros(lay.counters(m, cfg_p, nf), dtype=torch.int32, device=dev)
    cnt_q = torch.zeros(lay.counters(m, cfg_q, nf), dtype=torch.int32, device=dev)
    # one scratch for both builds, as wide.py shares one (the mailboxes are tagged per launch); uncached as serving
    # (--shared-scratch: P, Q and KDA one scratch; builds whose region layouts differ then corrupt each other's
    # zero-invariant regions, e.g. the front's accumulators: the chain's shared partial comes out wrong)
    scr_pbs = []

    def new_scratch(*kinds):
        pb = PeerBuffer(max(pl.scratch_bytes() for pl in kinds), cpu, rank, 1, dev)
        pb.bytes.zero_()
        scr_pbs.append(pb)
        return pb.bytes

    if args.shared_scratch:
        scratch_p = scratch_q = scratch_k = new_scratch(*pls)
    else:
        scratch_p, scratch_q = new_scratch(pl_p), new_scratch(pl_q)
        scratch_k = new_scratch(pls[2]) if chain else None
    pa_ = peers.addresses.data_ptr()
    if chain:  # a KDA layer's own state and buffers: its launch only has to run in the sequence
        k_ = dict(
            mid=torch.zeros(nl, m, sl, dtype=BF, device=dev),
            pout=torch.zeros(nl, m, H, dtype=BF, device=dev),
            ip_buf=torch.zeros(nl, m, k1.NPROJ, dtype=BF, device=dev),
            acc_u=torch.zeros(nl, m, sl, dtype=BF, device=dev),
            acc_o=torch.zeros(nl, m * H * 2, dtype=torch.uint8, device=dev),
            lat_out=torch.zeros(nl, m, 3584, dtype=BF, device=dev),
            tk_ids=torch.zeros(nl, m, TOPK, dtype=torch.int32, device=dev),
            tk_w=torch.zeros(nl, m, TOPK, device=dev),
            sh_out=torch.zeros(nl, m, H, dtype=BF, device=dev),
            logits=torch.zeros(nl, m, E, device=dev),
        )
        cnt_k = torch.zeros(lay.counters(m, cfg_k, nf), dtype=torch.int32, device=dev)
        w_kda = (torch.randn(k1.NPROJ, H, generator=g, device=dev) / H**0.5).to(BF)
        r_n = m // L
        gk = torch.Generator(device=dev).manual_seed(70 + rank)
        dim, state_len = 3 * k1.PROJ, L + k1.CONV_W - 1
        w_fb = (torch.randn(k1.NH * k1.HD, k1.HD, generator=gk, device=dev) * 0.02).to(BF)
        conv_w = torch.randn(dim, k1.CONV_W, generator=gk, device=dev) * 0.3
        a_log = torch.randn(k1.NH, generator=gk, device=dev) * 0.1
        dt_bias = torch.randn(k1.NH * k1.HD, generator=gk, device=dev) * 0.1
        on_w = (1 + 0.1 * torch.randn(k1.HD, generator=gk, device=dev)).to(BF)
        st_idx = torch.arange(m, dtype=torch.int32, device=dev).view(r_n, L).contiguous()
        num_acc = (torch.arange(r_n, dtype=torch.int32, device=dev) % L) + 1
        conv0 = (torch.randn(m, dim, state_len, generator=gk, device=dev) * 0.5).to(BF)
        conv = conv0.unsqueeze(0).repeat(nl, 1, 1, 1)
        rstate = torch.randn(m, k1.NH, k1.HD, k1.HD, generator=gk, device=dev) * 0.05
        ring = (
            torch.zeros(m, k1.NH, 16, k1.HD, dtype=BF, device=dev),
            torch.zeros(m, k1.NH, 16, k1.HD, dtype=BF, device=dev),
            torch.zeros(m, k1.NH, 16, k1.HD, device=dev),
            torch.zeros(m, k1.NH, 16, device=dev),
        )
        core_k = torch.zeros(nl, m, k1.PROJ, dtype=BF, device=dev)
        conv_win, win_row = win_bufs(nl, r_n, L, k1, dev)
        tabs = torch.stack(
            [
                pa.kda_table(
                    dev, w_fb=w_fb, conv_w=conv_w, conv_state=conv[i], a_log=a_log, dt_bias=dt_bias, on_w=on_w,
                    rstate=rstate, st_idx=st_idx, num_acc=num_acc, core_out=core_k[i], conv_win=conv_win[i],
                    win_row=win_row, ring=ring,
                )
                for i in range(nl)
            ]
        )

    def reg(name, w):
        o = arena_offs[name]
        return arena[:, o : o + m * w * 2].view(BF).view(nl, m, w)

    def one_p(i, bump_=True):
        if bump_:
            bump(i)
        launch_p(
            cur["lat_p"][i].data_ptr(), cur["sh_p"][i].data_ptr(), w_up_r.data_ptr(),
            cur["prefix"][i].data_ptr() + col0, mid[i].data_ptr(), pout[i].data_ptr() + col0,
            cur["bank"][i].data_ptr(), cw_a.data_ptr(), ln["in"].data_ptr(), w_s1.data_ptr(),
            ip_buf[i].data_ptr(), acc_u[i].data_ptr(), mid[i].data_ptr(),  # kda_tab: unused
            core[i].data_ptr(), w_s2.data_ptr(), cw_m.data_ptr(), qkn.data_ptr(), wf.data_ptr(),
            acc_o[i].data_ptr(), bias.data_ptr(), lat_out[i].data_ptr(), tk_ids[i].data_ptr(),
            tk_w[i].data_ptr(), w_sd.data_ptr(), arena[i].data_ptr(), lat_out[i].data_ptr(), 0,
            logits_out[i].data_ptr(), cnt_p.data_ptr(), scratch_p.data_ptr(), pa_, rank,
            epoch.data_ptr(), npl * (i % step) + chain, m * H * 2 - col0, sortb[i].data_ptr(),
            stream=torch.cuda.current_stream(),
        )  # fmt: skip

    def standin(i):
        qv = reg("q", 2304)[i].view(m, k1.NH, 192)[:, :, :128].float()
        lv = reg("lat", 576)[i][:, :512].float()
        attn[i].view(m, k1.NH, 512).copy_((qv.repeat(1, 1, 4) + lv[:, None, :]).to(BF))
        if rows < m:
            attn[i, rows:] = float("nan")

    def one_q(i):
        launch_q(
            attn[i].data_ptr(), reg("gate", 1536)[i].data_ptr(), w_up_r.data_ptr(),
            cur["prefix"][i].data_ptr() + col0, mid[i].data_ptr(), pout[i].data_ptr() + col0,
            cur["bank"][i].data_ptr(), cw_a.data_ptr(), ln["in"].data_ptr(), w_vc.data_ptr(),
            ip_buf[i].data_ptr(), acc_u[i].data_ptr(), mid[i].data_ptr(),
            core[i].data_ptr(), wo.data_ptr(), cw_m.data_ptr(), ln["post"].data_ptr(), wf.data_ptr(),
            acc_o[i].data_ptr(), bias.data_ptr(), lat_out[i].data_ptr(), tk_ids[i].data_ptr(),
            tk_w[i].data_ptr(), w_sd.data_ptr(), sh_out[i].data_ptr(), lat_out[i].data_ptr(), rows,
            logits_out[i].data_ptr(), cnt_q.data_ptr(), scratch_q.data_ptr(), pa_, rank,
            epoch.data_ptr(), npl * (i % step) + chain + 1, m * H * 2 - col0, sortb[i].data_ptr(),
            stream=torch.cuda.current_stream(),
        )  # fmt: skip

    def one_k(i):
        bump(i)
        launch_k(
            cur["lat_p"][i].data_ptr(), cur["sh_p"][i].data_ptr(), w_up_r.data_ptr(),
            cur["prefix"][i].data_ptr() + col0, k_["mid"][i].data_ptr(), k_["pout"][i].data_ptr() + col0,
            cur["bank"][i].data_ptr(), cw_a.data_ptr(), ln["in"].data_ptr(), w_kda.data_ptr(),
            k_["ip_buf"][i].data_ptr(), k_["acc_u"][i].data_ptr(), tabs[i].data_ptr(),
            core_k[i].data_ptr(), wo.data_ptr(), cw_m.data_ptr(), ln["post"].data_ptr(), wf.data_ptr(),
            k_["acc_o"][i].data_ptr(), bias.data_ptr(), k_["lat_out"][i].data_ptr(), k_["tk_ids"][i].data_ptr(),
            k_["tk_w"][i].data_ptr(), w_sd.data_ptr(), k_["sh_out"][i].data_ptr(), k_["lat_out"][i].data_ptr(), 0,
            k_["logits"][i].data_ptr(), cnt_k.data_ptr(), scratch_k.data_ptr(), pa_, rank,
            epoch.data_ptr(), npl * (i % step), m * H * 2 - col0, sortb[i].data_ptr(),
            stream=torch.cuda.current_stream(),
        )  # fmt: skip

    def bump(i):
        if i % step == 0:
            epoch[0].add_(1)

    def one(i):
        if chain:
            one_k(i)
        one_p(i, not chain)
        standin(i)
        one_q(i)

    for i in range(nl):
        one(i)
    torch.cuda.synchronize()
    graph, us = graph_us(one, nl)
    _, us_p = graph_us(one_p, nl)
    us_k = graph_us(one_k, nl)[1] if chain else 0.0
    _, us_q = graph_us(lambda i: (bump(i), one_q(i)), nl)
    _, us_s = graph_us(standin, nl)
    keys = ("p_mid", "p_s1", "p_qlora", "p_knope", "p_s2", "q_core", "q_h", "q_latent", "q_sh", "q_w")
    worst = dict.fromkeys(keys, 0.0)
    id_bad = id_rows = 0
    for r in range(max(args.reps_check, SETS)):
        s = sets[r % SETS]
        for k in cur:
            cur[k].copy_(s[k])
        if chain:
            conv.copy_(conv0.unsqueeze(0).expand_as(conv))
        graph.replay()
        ref = s["ref"]
        w_ = worst
        w_["p_mid"] = max(w_["p_mid"], rel(mid, ref["mid"]))
        w_["p_s1"] = max(
            w_["p_s1"],
            *(
                rel(reg(n_, wd), ref["d1"][..., c0 : c0 + wd])
                for n_, wd, c0 in (("lat", 576, 1536), ("gate", 1536, 2112), ("idxk", 128, 3648), ("idxw", 32, 3776))
            ),
        )
        w_["p_qlora"] = max(w_["p_qlora"], rel(reg("qlora", 1536), ref["qlora"]))
        w_["p_knope"] = max(w_["p_knope"], rel(reg("knope", 512), ref["knope"]))
        w_["p_s2"] = max(w_["p_s2"], rel(reg("q", 2304), ref["s2"][..., :2304]), rel(reg("idxq", 4096), ref["s2"][..., 2304:]))
        # Q on what it was given
        a_r = attn.clone()
        if rows < m:
            a_r[:, rows:] = attn[:, rows - 1 : rows]
        bm_ = torch.einsum(
            "lmhk,hjk->lmhj", a_r.float().view(nl, m, k1.NH, 512), w_vc.float().view(k1.NH, k1.HD, 512)
        ).to(BF)
        cr = (bm_.float().reshape(nl, m, -1) * torch.sigmoid(reg("gate", 1536).float()).to(BF).float()).to(BF)
        mids = [torch.empty_like(mid) for _ in range(TP)]
        dist.all_gather(mids, mid)
        h, latent, shp, ids, wts = post_chain(
            cr, torch.cat(mids, dim=-1), s["bk"], wo=wo, wf=wf, bias=bias, w_sd=w_sd, ln=ln, wp=wp,
            restart=False, wa=False, nva=nva, nvm=nvm,
        )  # fmt: skip
        w_["q_core"] = max(w_["q_core"], rel(core, cr))
        w_["q_h"] = max(w_["q_h"], rel(pout[..., cols], h[..., cols]))
        others = torch.cat([pout[..., : rank * sl], pout[..., (rank + 1) * sl :]], dim=-1)
        w_["q_h"] = max(w_["q_h"], float(others.abs().max().item() > 0) * 9.0)  # wrote outside its columns
        w_["q_latent"] = max(w_["q_latent"], rel(lat_out, latent))
        w_["q_sh"] = max(w_["q_sh"], rel(sh_out, shp))
        ids_s, wts_s = ids.sort(-1).values, wts.gather(-1, ids.sort(-1).indices)
        got_ids, order = tk_ids.long().sort(-1)
        same = (got_ids == ids_s).all(-1)
        id_bad += int((~same).sum())
        id_rows += same.numel()
        if same.any():
            w_["q_w"] = max(w_["q_w"], rel(tk_w.gather(-1, order)[same], wts_s[same]))
        torch.cuda.synchronize()
        dist.barrier(group=cpu)
    stats = torch.tensor([worst[k] for k in keys] + [id_bad / max(id_rows, 1), us, us_p, us_q, us_s, us_k], device=dev)
    every = [torch.empty_like(stats) for _ in range(TP)]
    dist.all_gather(every, stats)
    if rank == 0:
        e = torch.stack(every).max(0).values.tolist()
        ok = all(v < 1e-2 for v in e[:4]) and e[4] < 3e-2 and e[5] < 3e-2 and e[6] < 1e-2 and e[7] < 3e-2 and e[8] < 3e-2 and e[9] < 1e-3
        print(
            f"dsa-pair m {m:3d} nvb a{nva} m{nvm} rows {rows}  P: mid {e[0]:.2e} s1 {e[1]:.2e} q_lora {e[2]:.2e} "
            f"k_nope {e[3]:.2e} s2 {e[4]:.2e}  Q: core {e[5]:.2e} h {e[6]:.2e} latent {e[7]:.2e} shared {e[8]:.2e} "
            f"topk_w {e[9]:.1e} (rows differing {e[10]:.2%})  us/layer: {'chain' if chain else 'pair'} {e[11]:6.1f} = P {e[12]:5.1f} + Q {e[13]:5.1f} "
            f"+ stand-in {e[14]:4.1f}{f' + KDA {e[15]:5.1f}' if chain else ''} + gap {e[11] - e[12] - e[13] - e[14] - e[15]:5.1f}  {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    torch.cuda.synchronize()
    dist.barrier()
    peers.close()
    dist.barrier()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", default="16,128")
    p.add_argument("--L", type=int, default=8)
    p.add_argument("--nf", type=int, default=2096)
    p.add_argument("--nbk", type=int, default=8)
    p.add_argument("--nvb-a", type=int, default=0)
    p.add_argument("--nvb-m", type=int, default=0)
    p.add_argument("--write-a", action="store_true")
    p.add_argument("--launches", type=int, default=8)
    p.add_argument("--step", type=int, default=4)
    p.add_argument("--reps-check", type=int, default=6)
    p.add_argument("--plan", action="store_true")
    p.add_argument(
        "--capture", action="store_true", help="DSpark capture of the previous layer"
    )
    p.add_argument(
        "--no-t1", action="store_true", help="no MoE tail (a run's first layer)"
    )
    p.add_argument(
        "--pfx-short",
        type=int,
        default=0,
        help="the prefix holds this many rows fewer than m (they read 0)",
    )
    p.add_argument(
        "--restart",
        action="store_true",
        help="block-write layer: the prefix restarts at the attention output",
    )
    p.add_argument(
        "--timeline", action="store_true", help="per-stage CTA marks of the last launch"
    )
    p.add_argument(
        "--vup",
        action="store_true",
        help="with --post-only: a DSA layer's post half from the sparse MLA output (V up-projection + output gate first)",
    )
    p.add_argument(
        "--vup-gate-ld",
        type=int,
        default=0,
        help="--vup: the gate is columns 2112 .. 3647 of a [m, N] tensor (the pre half's merged rows, N = 3808)",
    )
    p.add_argument("--vup-cfg", default="", help="--vup tile as bm:wm:wn (default: o_proj's)")
    p.add_argument(
        "--vup-rows",
        type=int,
        default=0,
        help="--vup: valid attn rows (default m); rows past it are NaN in memory and replicate the last valid row",
    )
    p.add_argument(
        "--dsa-pre",
        action="store_true",
        help="prototype: a DSA layer's pre half (tail, seam, MLA stage 1, q / kv norm, stage 2); no sort, no KDA",
    )
    p.add_argument(
        "--dsa-pair",
        action="store_true",
        help="a DSA layer as wide.py would run it: P (--dsa-pre) -> attention stand-in -> Q (--post-only --vup), back to back",
    )
    p.add_argument(
        "--shared-scratch",
        action="store_true",
        help="--dsa-pair: one scratch for P, Q and KDA (default: one each; sharing breaks the chain)",
    )
    p.add_argument(
        "--chain",
        action="store_true",
        help="--dsa-pair: a KDA layer launch before every P (KDA -> P -> Q -> KDA in one epoch)",
    )
    p.add_argument(
        "--post-only",
        action="store_true",
        help="build only the post half (o_proj .. shared down); core and mid are filled from the reference",
    )
    p.add_argument(
        "--sort",
        nargs="?",
        const="sgl",
        default=None,
        choices=("sgl", "aux16"),
        help="the launch makes the routed experts' sort + output zeroing; sgl (default): + mxfp8 quant, checked "
        "bit for bit against SGLang's small-sort kernel; aux16: aiter's BM16 aux sort, checked against aiter's",
    )
    p.add_argument(
        "--inp",
        default="",
        help="in_proj config by rows, e.g. 192=96:128:2:4:2,288=144:128:1:8:2",
    )
    p.add_argument("--up", default="", help="latent up config by rows (as --inp)")
    p.add_argument("--oproj", default="", help="o_proj config by rows (as --inp)")
    p.add_argument("--front", default="", help="MoE front config by rows (as --inp)")
    p.add_argument("--sdown", default="", help="shared down config by rows (as --inp)")
    p.add_argument(
        "--front-map",
        action="store_true",
        help="front weight rows read in place from a merged buffer",
    )
    p.add_argument(
        "--up-norm",
        action="store_true",
        help="up projection rows as is, the latent scaled by the norm weight",
    )
    args = p.parse_args()
    if os.environ.get("SGLANG_AMD_MONO_ROCM_LLVM"):
        from sgl_amd_mono.common import rocm_codegen

        rocm_codegen.install(os.environ["SGLANG_AMD_MONO_ROCM_LLVM"])
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    cpu = dist.new_group(backend="gloo")
    dev = torch.device("cuda", rank)
    for m in (int(v) for v in args.rows.split(",")):
        (run_pair if args.dsa_pair else run)(args, m, rank, dev, cpu)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
