"""Checks the GPU producer (rfiall) against the CPU path (prepare.run_series, rfi variant) on the same clock:
code histograms in clean and RFI channels, masked fraction, decoded per-channel mean/variance, and the
correlation between beams (common RFI, independent noise).

    ~/venv-frb/bin/python validar_rfiall.py [--mc 24]
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from common import F, M0, MC, NB, global_mask, iq, make_rfi
from prepare import run_series
from producer_gpu import Generator


def unpack(blocks):
    """[n][F][128] uint8 -> codes [n*256][F] int8."""
    b = np.asarray(blocks)
    lo = (b & 0x0F).astype(np.int8)
    hi = ((b >> 4) & 0x0F).astype(np.int8)
    lo[lo > 7] -= 16
    hi[hi > 7] -= 16
    c = np.empty(b.shape[:2] + (MC,), np.int8)
    c[..., 0::2], c[..., 1::2] = lo, hi
    return c.transpose(0, 2, 1).reshape(-1, F)


def summary(name, codes, clean, rfi_ch):
    out = [name]
    for lab, sel in (("limpios", clean), ("con RFI", rfi_ch)):
        c = codes[:, sel]
        v = c[c != -8].astype(np.float32)
        h = np.bincount((c.ravel() + 8).astype(np.int64), minlength=16) / c.size
        out.append(f"  {lab:8s}: -8 {h[0]:.4f}  media {v.mean():+.4f}  var {v.var():.4f}  "
                   f"|q|=7 {(np.abs(v) == 7).mean():.5f}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=24)
    a = ap.parse_args()
    shard = 0
    rfi = make_rfi()
    g = shard * F + np.arange(F)
    rp = np.asarray(rfi.rp)[21503 - g]
    mask = iq.shard_flags(global_mask("rfi"), shard)
    rfi_ch = (rp > 0.5) & ~mask          # channels with clear persistent RFI, not masked
    clean = (rp < 1e-3) & ~mask
    print(f"canales shard 0: {clean.sum()} limpios, {rfi_ch.sum()} con RFI persistente sin máscara, "
          f"{mask.sum()} enmascarados (m1)")

    gen = Generator(shard, 7, 0.0, M0 * MC)
    blocks = [gen.next_minichunk().get() for _ in range(a.mc)]          # each [B][F][128]
    gpu = {b: unpack(np.stack([blk[b] for blk in blocks])) for b in (0, 1, 100)}

    with tempfile.TemporaryDirectory(dir="/dev/shm") as d:
        paths = [Path(d) / f"cpu.s{s}.npy" for s in (0, 1)]
        for p in paths:
            np.lib.format.open_memmap(p, "w+", np.uint8, (a.mc, F, MC // 2)).flush()
        run_series("rfi", paths, a.mc, M0 * MC, lambda x, y: None, 12345)
        cpu = unpack(np.load(paths[0]))

    print(summary("CPU (prepare.py, rfi)", cpu, clean, rfi_ch))
    print(summary("GPU beam 0 (rfiall)", gpu[0], clean, rfi_ch))
    print(summary("GPU beam 100 (rfiall)", gpu[100], clean, rfi_ch))

    # correlation between beams of the per-sample band sum (what dedispersion at DM 0 sees)
    def band(c, sel):
        x = np.where(c[:, sel] == -8, 0, c[:, sel]).astype(np.float32)
        return x.sum(1)
    for lab, sel in (("limpios", clean), ("con RFI", rfi_ch)):
        r01 = np.corrcoef(band(gpu[0], sel), band(gpu[1], sel))[0, 1]
        r0c = np.corrcoef(band(gpu[0], sel), band(cpu, sel))[0, 1]
        print(f"correlación de la suma de banda ({lab}): GPU beam 0 vs beam 1 {r01:+.3f}; "
              f"GPU beam 0 vs CPU (otra realización, misma RFI) {r0c:+.3f}")


if __name__ == "__main__":
    main()
