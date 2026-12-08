#!/usr/bin/env bash
# Runs inside the image (no GPU needed). Does the overlay import against this image's SGLang, does the image define every
# SGLang symbol the overlay reads (SGLANG_READS), are the two SGLang files the image's (so the hook overlays cleanly),
# and does the overlay's wide.py carry the DSA path? Ends with "PRECHECK OK" or "PRECHECK FAILED: <reason>".
cd /
fail=0
SGL_ROOT="$(python3 -c 'import os, sglang; print(os.path.dirname(sglang.__file__))')"
for f in srt/models/kimi_k3.py srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py; do
  if cmp -s "${SGL_ROOT}/${f}" "/workdir/sglang_orig/${f}"; then echo "  image ${f}: as expected"; else echo "  image ${f}: DIFFERS"; fail=1; fi
  python3 -m py_compile "/workdir/sglang_overlay/${f}" || fail=1
done
echo "== overlay_dsa"
PYTHONPATH="/workdir/overlay_dsa" python3 - <<'PY' || fail=1
import os, sys
import sglang
try:
    import sgl_amd_mono.kimi_k31.spec as s
    from sgl_amd_mono.kimi_k31 import wide
except Exception as e:
    print("  import failed:", type(e).__name__, e)
    sys.exit(1)
assert wide.__file__.startswith("/workdir/overlay_dsa/"), wide.__file__
print("  wide              :", wide.__file__)
print("  SUPPORTED_L       :", wide.SUPPORTED_L, " NARROW:", wide.NARROW, " REQ_BUCKETS:", wide.REQ_BUCKETS)
root = os.path.dirname(sglang.__file__)
missing = []
for paths, names in s.SGLANG_READS.items():
    files = [os.path.join(root, p) for p in paths.split("|") if os.path.exists(os.path.join(root, p))]
    if not files:
        missing.append(f"{paths}: no such file")
        continue
    src = "".join(open(f).read() for f in files)
    missing += [f"{paths}: {n}" for n in names if n not in src]
print("  SGLANG_READS      :", "all present" if not missing else f"MISSING {missing}")
ok = not missing
has = all(hasattr(wide, n) for n in ("_kind", "_DsaLayer", "_cfg_p")) and hasattr(wide.Wide, "_dsa_attention")
print("  DSA path          :", has)
ok = ok and has
sys.exit(0 if ok else 1)
PY
[[ ${fail} -eq 0 ]] || { echo "PRECHECK FAILED: overlay or SGLang files"; exit 1; }
echo "== launch builds (no GPU): K, P, Q for every bucket"
PYTHONPATH="/workdir/overlay_dsa" python3 - <<'PY' || fail=1
import sys
from sgl_amd_mono.kimi_k31 import wide
from sgl_amd_mono.kimi_k31.gfx950 import layer as lay
from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm
from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf
L = 6
bad = []
for b in wide.buckets(L):
    cfg = lay.LayerCfg(*(Gemm(*(int(v) for v in c.split(":"))) for c in wide.cfg_rows(b, L)))
    # one peer layout for every kind of the bucket (wide.py's _ensure: the largest plan's half)
    half = max(
        lay.plan(b, cfg, L, na, nm, mf.NF, False)[0].peer_offsets[1]
        for na in range(9) for nm in (na, na + 1) if nm <= 8
    )
    half = max(
        half,
        max(lay.plan(b, wide._cfg_p(cfg), L, na, na, mf.NF, False, False, False, True, lay.DP_N1)[0].peer_offsets[1] for na in range(9)),
        max(lay.plan(b, cfg, L, na, nm, mf.NF, False, False, True, False, None, True, "")[0].peer_offsets[1] for na in range(9) for nm in (na, na + 1) if nm <= 8),
    )
    # tile_mma's rules for P's gemms (8 waves; each wave's tile a multiple of 16 in both dimensions)
    def tiles_ok(g):
        tm, tn = g.bm // g.wm, g.bn // g.wn
        return g.wm * g.wn == 8 and tm * g.wm == g.bm and tn * g.wn == g.bn and tm % 16 == 0 and tn % 16 == 0
    pc = wide._cfg_p(cfg)
    for name, g in (("p.inp", pc.inp), ("p.oproj", pc.oproj)):
        if not tiles_ok(g):
            bad.append(f"bucket {b} {name}: wave tiles {g}")
    builds = {
        "k": lambda: lay.kda_layer(b, cfg, L, mf.NF, nvb_a=1, nvb_m=1, launches=2, half_bytes=half),
        "p": lambda: lay.kda_layer(b, wide._cfg_p(cfg), L, mf.NF, nvb_a=1, nvb_m=1, launches=2, half_bytes=half,
                                   t1=True, dsa_pre=True, nin_rows=lay.DP_N1, qk_eps=1e-5),
        "q": lambda: lay.kda_layer(b, cfg, L, mf.NF, nvb_a=1, nvb_m=1, launches=2, half_bytes=half,
                                   t1=False, post_only=True, vup=True, vcfg=""),
    }
    for k, f in builds.items():
        try:
            f()
            print(f"  bucket {b:4d} {k}: built")
        except Exception as e:
            bad.append(f"bucket {b} {k}: {type(e).__name__} {e}")
            print(f"  bucket {b:4d} {k}: FAILED {type(e).__name__} {e}")
if bad:
    print("  builds failed:", bad)
    sys.exit(1)
PY
[[ ${fail} -eq 0 ]] || { echo "PRECHECK FAILED: launch builds"; exit 1; }
[[ ${fail} -eq 0 ]] || { echo "PRECHECK FAILED: overlay or SGLang files"; exit 1; }
HELP="$(python3 -m sglang.launch_server --help 2>&1)"
for flag in --enable-amd-monokernel --speculative-dflash-block-size --enable-linear-replayssm-spec --admin-api-key --speculative-draft-kv-cache-dtype; do
  if grep -q -- "${flag}" <<<"${HELP}"; then echo "flag ${flag}: present"; else echo "flag ${flag}: MISSING"; echo "PRECHECK FAILED: ${flag}"; exit 1; fi
done
echo "PRECHECK OK"
