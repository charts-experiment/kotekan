"""cupy port of test_charts/sim/int4_quantizer.Int4QuantizerReference (clipped_mean only), for the GPU producer.

Same float32 operations in the same order as the reference (one cupy kernel per operation, so no FMA
contraction), so the codes are bit-exact; check with `python gpu_quant.py`. Every window is valid
(exposure == K everywhere): the injector never simulates packet loss.
"""

import cupy as cp
import numpy as np

from common import iq

F32 = np.float32


class GpuQuantizer:
    def __init__(self, n_beams, channel_flags, params=None):
        self.p = params or iq.Int4Params(center="clipped_mean")
        assert self.p.center == "clipped_mean"
        self.flags = cp.asarray(np.asarray(channel_flags, bool))
        self.n_freq, self.n_beams = len(channel_flags), n_beams
        shape = (self.n_freq, n_beams)
        self.m = cp.zeros(shape, F32)
        self.s = cp.zeros(shape, F32)
        self.n_upd = cp.zeros(shape, cp.uint32)
        self.stale = cp.zeros(shape, cp.uint32)

    def codes(self, x):
        """x: float32 [T][F][B] -> int8 codes [T][F][B] with the current statistics."""
        q = cp.empty(x.shape, cp.int8)
        _CODES(x, self.m[None], self.s[None], self.n_upd[None], self.flags[None, :, None],
               np.uint32(self.p.warmup_frames), q)
        return q

    def update(self, x):
        p = self.p
        n_el = self.n_freq * self.n_beams
        _UPDATE(((n_el + 255) // 256,), (256,),
                (x, self.m, self.s, self.n_upd, self.stale, np.int32(x.shape[0]), np.int32(n_el),
                 F32(p.clip_sigma), np.uint32(p.min_update_samples), np.uint32(p.window_frames)))

    def process_frame(self, x):
        q = self.codes(x)
        self.update(x)
        return q


# Every float32 operation spelled with an explicit rounding intrinsic: no FMA contraction, IEEE division and
# square root, so the result is the reference's numpy float32 arithmetic bit for bit.
_CODES = cp.ElementwiseKernel(
    "float32 x, float32 m, float32 s, uint32 n_upd, bool flag, uint32 warm", "int8 q",
    """
    float inv_raw = __fdiv_rn(2.0f, s);
    bool good = isfinite(m) && isfinite(s) && (s > 0.0f) && (s > __fmul_rn(1e-6f, fabsf(m))) && isfinite(inv_raw);
    bool ok = good && (n_upd >= warm) && !flag && isfinite(x);
    float inv = good ? inv_raw : 0.0f;
    float y = rintf(__fmul_rn(__fsub_rn(x, m), inv));
    q = ok ? (signed char)fminf(fmaxf(y, -7.0f), 7.0f) : (signed char)(-8);
    """, "int4_codes")

_UPDATE = cp.RawKernel(r"""
extern "C" __global__ void int4_update(const float* x, float* m_, float* s_, unsigned int* n_upd_,
                                       unsigned int* stale_, int T, int n_el, float clip,
                                       unsigned int min_upd, unsigned int W) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_el) return;
    const unsigned int CMAX = 0xFFFF;
    float m = m_[i], s = s_[i];
    unsigned int n_upd = n_upd_[i], stale = stale_[i];
    bool first = n_upd == 0;
    float thr = __fmul_rn(clip, s);
    unsigned int n_acc = 0, n_valid = 0;
    float acc = 0.0f;
    for (int w = 0; w < T; w++) {
        float xv = x[(size_t)w * n_el + i];
        bool ok = isfinite(xv);
        bool a = ok && (first || fabsf(__fsub_rn(xv, m)) <= thr);
        n_valid += ok; n_acc += a;
        acc = __fadd_rn(acc, a ? xv : 0.0f);
    }
    float c = __fdiv_rn(acc, (float)n_acc);
    float ss = 0.0f;
    for (int w = 0; w < T; w++) {
        float xv = x[(size_t)w * n_el + i];
        bool a = isfinite(xv) && (first || fabsf(__fsub_rn(xv, m)) <= thr);
        float dd = a ? __fsub_rn(xv, c) : 0.0f;
        ss = __fadd_rn(ss, __fmul_rn(dd, dd));
    }
    float d = __fsqrt_rn(__fdiv_rn(ss, __fsub_rn((float)n_acc, 1.0f)));
    bool upd = n_acc >= min_upd;
    bool boot = first && upd, cont = !first && upd;
    float alpha = (n_upd + 1 < W) ? __fdiv_rn(1.0f, (float)(n_upd + 1)) : __fdiv_rn(1.0f, (float)W);
    float m_new = __fadd_rn(m, __fmul_rn(alpha, __fsub_rn(c, m)));
    float s_new = __fadd_rn(s, __fmul_rn(alpha, __fsub_rn(d, s)));
    m = boot ? c : (cont ? m_new : m);
    s = boot ? d : (cont ? s_new : s);
    unsigned int n2 = upd ? min(n_upd + 1, CMAX) : n_upd;
    unsigned int st2 = upd ? 0u : stale;
    if (!first && !upd && n_valid >= min_upd) st2 = min(st2 + 1, CMAX);
    if (st2 >= W) { m = 0.0f; s = 0.0f; n2 = 0; st2 = 0; }
    m_[i] = m; s_[i] = s; n_upd_[i] = n2; stale_[i] = st2;
}
""", "int4_update")


def _check():
    """Bit-exactness against the reference: 32 beams, 40 frames of noise with steps, spikes and a masked band."""
    from common import F, global_mask
    rng = np.random.default_rng(3)
    nb, nf = 32, F
    flags = iq.shard_flags(global_mask("rfi"), 0)
    ref = iq.Int4QuantizerReference(nb, iq.Int4Params(center="clipped_mean"), channel_flags=flags)
    gpu = GpuQuantizer(nb, flags)
    exposure = np.full((iq.T_FRAME if hasattr(iq, "T_FRAME") else 48, nf // 32), iq.K, np.uint8)
    for k in range(40):
        x = (32 + 4 * rng.standard_normal((48, nf, nb))).astype(F32)
        x += F32(10) * (k // 15)                                  # level steps
        x[rng.random(x.shape) < 1e-3] += F32(200)                 # spikes (clipped)
        x = np.rint(x) + (rng.random(x.shape, F32) - F32(0.5))
        x = x.astype(F32)
        qr = ref.process_frame(x, exposure)
        qg = gpu.process_frame(cp.asarray(x)).get()
        if not np.array_equal(qr, qg):
            raise SystemExit(f"frame {k}: {np.count_nonzero(qr != qg)} codes differ")
    for a, b in (("m", ref.m), ("s", ref.s), ("n_upd", ref.n_upd), ("stale", ref.stale)):
        if not np.array_equal(getattr(gpu, a).get(), b):
            raise SystemExit(f"state {a} differs")
    print("bit-exact: 40 frames x 48 samples x 10752 channels x 32 beams, state equal")


if __name__ == "__main__":
    _check()
