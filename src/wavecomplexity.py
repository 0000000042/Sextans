# -*- coding: utf-8 -*-
"""
Statistical complexity (self-organization) of images via the wavelet-domain hidden Markov tree.

Reconstructed from:
  [1] M. Milovanović, M. Rajković, "Quantifying self-organization with optimal wavelets",
      EPL 102 (2013) 40004, arXiv:1206.4893
  [2] M. Rajković, M. Milovanović, "The Artists who Forged Themselves: Detecting Creativity in Art",
      arXiv:1506.04356 (2015)
  [3] M. Crouse, R. Nowak, R. Baraniuk, "Wavelet-based statistical signal processing using
      hidden Markov models", IEEE Trans. Signal Proc. 46(4) (1998) 886-902

What the papers specify, and what this file does:
  * 2D DWT, horizontal / vertical / diagonal subbands, dyadic quad-tree (4 children), scale = time
    axis running coarse -> fine, top nine scales                                     [2]
  * each coefficient = zero-mean 2-state Gaussian mixture (yin = small, yang = large); hidden states
    linked parent -> child; parameters tied within each scale; EM estimation         [1][2][3]
  * local causal state = hidden variable S_i; global causal state = whole hidden tree S
  * local complexity C_i = H(S_i); global complexity C = H(S)  (eq. 4-6 of [1])
  * optimal wavelet = the one (of haar, db2, sym3, coif1, bior1.3, rbio1.3, dmey) that maximizes C
  * RGB channels analysed separately; orientational complexities averaged          [2]
  * self-organization time = maximal length of the interval on which the local complexity grows
    monotonically along the scale axis                                               [1][2]
Not specified in the papers (choices made here, marked RECON):
  * normalisation of C to [0,1]: H(S) / (number_of_nodes * log 2)
  * local complexity per scale is the marginal state entropy of that scale under the fitted model
  * EM initialisation, iteration count, periodic boundary extension (needed for an exact dyadic tree)
Parallelism: the (wavelet, channel) fits run in a spawn process pool sized by dfy_runtime.worker_processes()
(one per physical core, bounded by free RAM; DFY_WORKERS overrides). Results are identical to the serial run.
Shared module: canonical copy in Cetus/src; Sextans carries an identical copy (Sextans/tools/sync_shared.py).
"""
import warnings
import numpy as np

try:
    import pywt
except ImportError:  # pragma: no cover
    pywt = None

WAVELETS = ["haar", "db2", "sym3", "coif1", "bior1.3", "rbio1.3", "dmey"]
LN2 = np.log(2.0)
TINY = 1e-300


def _h(p):
    p = np.clip(np.asarray(p, float), 1e-15, 1.0)
    return float(-(p * np.log(p)).sum())


def decompose(img2d, wavelet, levels):
    """Return list over orientation (H, V, D) of lists of detail arrays ordered coarse -> fine."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coeffs = pywt.wavedec2(img2d, wavelet, mode="periodization", level=levels)
    details = coeffs[1:]                      # coarse -> fine, each (cH, cV, cD)
    return [[d[o] for d in details] for o in range(3)]


class HMT:
    """Two-state (or M-state) zero-mean Gaussian hidden Markov tree on a quad-tree, tied per scale."""

    def __init__(self, M=2, iters=40, tol=1e-6):
        self.M, self.iters, self.tol = M, iters, tol

    # ---- helpers --------------------------------------------------------------------------
    @staticmethod
    def _children_sum(a):
        """a: (2h, 2w, M) child messages -> (h, w, M) product over the 4 children (as sum of logs)."""
        return a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]

    @staticmethod
    def _up_to_children(a):
        """parent array (h, w, ...) -> (2h, 2w, ...) by repetition."""
        return np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)

    def _gauss(self, w, var):
        # w: (h,w); var: (M,) -> (h,w,M) densities
        w2 = (w * w)[..., None]
        return np.exp(-0.5 * w2 / var) / np.sqrt(2 * np.pi * var)

    # ---- EM -------------------------------------------------------------------------------
    def fit(self, levels):
        """levels: list of 2D arrays coarse -> fine, each twice the size of the previous."""
        M, J = self.M, len(levels)
        # RECON initialisation: small state = 0.5 x, large state = 3 x the scale's RMS
        var = []
        for w in levels:
            v = max(float(np.mean(w * w)), 1e-12)
            var.append(np.array([0.25 * v, 4.0 * v][:M] if M == 2 else np.geomspace(0.1, 4, M) * v))
        p0 = np.full(M, 1.0 / M)
        eps = [None] + [np.full((M, M), 0.2 / (M - 1)) + np.eye(M) * (0.8 - 0.2 / (M - 1)) for _ in range(1, J)]
        prev = -np.inf
        for it in range(self.iters):
            # ---- upward: normalized beta, child->parent messages (log domain for safety)
            logB = [None] * J            # log beta_i(m)   (h,w,M), normalized per node
            logBc = [None] * J           # log beta_{i->parent}(m) (h,w,M)
            ll = 0.0
            for j in range(J - 1, -1, -1):
                g = np.log(self._gauss(levels[j], var[j]) + TINY)
                if j < J - 1:
                    g = g + self._children_sum(logBc[j + 1])
                c = g.max(axis=-1, keepdims=True)
                b = np.exp(g - c); s = b.sum(-1, keepdims=True)
                logB[j] = np.log(b / s + TINY)
                ll += float((c + np.log(s)).sum())
                if j > 0:
                    # message to parent state m: sum_n eps[m,n] beta(n)
                    msg = np.einsum("hwn,mn->hwm", b / s, eps[j])
                    logBc[j] = np.log(msg + TINY)
            # root likelihood term
            root = np.exp(logB[0]) * p0
            ll += float(np.log(root.sum(-1) + TINY).sum())
            # ---- downward: alpha, posteriors
            post = [None] * J
            joint = [None] * J
            loga = np.log(p0 + TINY)[None, None, :].repeat(levels[0].shape[0], 0).repeat(levels[0].shape[1], 1)
            for j in range(J):
                q = loga + logB[j]
                q = np.exp(q - q.max(-1, keepdims=True)); q /= q.sum(-1, keepdims=True)
                post[j] = q
                if j < J - 1:
                    # parent part excluding child c: alpha_i * beta_i / beta_{c->i}
                    A = self._up_to_children(loga + logB[j]) - logBc[j + 1]           # (2h,2w,M) over parent m
                    Bc = logB[j + 1]                                                    # (2h,2w,N) child n
                    lj = A[..., :, None] + np.log(eps[j + 1] + TINY)[None, None] + Bc[..., None, :]
                    lj = np.exp(lj - lj.max(axis=(-1, -2), keepdims=True)); lj /= lj.sum(axis=(-1, -2), keepdims=True)
                    joint[j + 1] = lj
                    na = np.log(np.einsum("hwm,mn->hwn", np.exp(A - A.max(-1, keepdims=True)), eps[j + 1]) + TINY)
                    loga = na - na.max(-1, keepdims=True)
            # ---- M-step
            p0 = post[0].reshape(-1, M).mean(0)
            for j in range(J):
                w2 = (levels[j] ** 2)[..., None]
                den = post[j].sum(axis=(0, 1)) + 1e-12
                var[j] = np.maximum((post[j] * w2).sum(axis=(0, 1)) / den, 1e-12)
                if j > 0:
                    e = joint[j].sum(axis=(0, 1))
                    eps[j] = e / (e.sum(-1, keepdims=True) + 1e-12)
            if abs(ll - prev) < self.tol * abs(ll):
                break
            prev = ll
        self.p0, self.eps, self.var, self.loglik, self.n_iter = p0, eps, var, ll, it + 1
        self.sizes = [w.size for w in levels]
        return self

    # ---- complexity (eq. 4-6 of [1]) -------------------------------------------------------
    def complexities(self):
        """Return (global_C_normalized, local_C_per_scale[0..J-1] normalized to [0,1])."""
        M = self.M
        q = self.p0.copy()
        H = self.sizes[0] * _h(q)
        local = [_h(q) / np.log(M)]
        for j in range(1, len(self.sizes)):
            H += self.sizes[j] * sum(q[m] * _h(self.eps[j][m]) for m in range(M))   # chain rule H(S_c|S_parent)
            q = q @ self.eps[j]
            local.append(_h(q) / np.log(M))
        return H / (sum(self.sizes) * np.log(M)), np.array(local)


def self_org_time(local):
    """Maximal length of an interval on which local complexity increases monotonically (coarse->fine)."""
    best = run = 0
    for a, b in zip(local[:-1], local[1:]):
        run = run + 1 if b > a else 0
        best = max(best, run)
    return best


def prepare(rgb, size=512):
    """RGB uint8/float array -> float32 (size,size,3) centred crop/resize to a dyadic square (RECON)."""
    from PIL import Image
    im = Image.fromarray(np.asarray(rgb, np.uint8)) if not isinstance(rgb, Image.Image) else rgb
    im = im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    if s != size:
        im = im.resize((size, size), Image.BICUBIC)
    return np.asarray(im, np.float32) / 255.0


def _fit_one(args):
    chan2d, wname, levels, iters = args
    res = []
    for lv in decompose(chan2d, wname, levels):
        m = HMT(iters=iters).fit(lv)
        res.append(m.complexities())
    return wname, res


_POOL = None


def get_pool(workers=None):
    """Lazily created process pool (spawn-safe: only call from code guarded by __main__)."""
    global _POOL
    if _POOL is None:
        import multiprocessing as mp
        from dfy_runtime import worker_processes
        n = workers or worker_processes()
        _POOL = mp.get_context("spawn").Pool(n) if n > 1 else False
    return _POOL


def analyse(rgb, wavelets=WAVELETS, levels=9, size=512, channels=(0, 1, 2), iters=40, parallel=True):
    """
    Full analysis of one image (or region). channels=(0,1,2) RGB as in [2]; channels="Y" uses luminance (fast).
    Returns dict: table[wavelet] (mean global complexity over channels x orientations), optimal, C, tau,
    local (per scale, coarse->fine), orient (H,V,D), per_channel.
    """
    a = prepare(rgb, size)
    levels = min(levels, int(np.log2(size)))
    if channels == "Y":
        planes = [a @ np.array([0.299, 0.587, 0.114], np.float32)]
    else:
        planes = [a[..., c] for c in channels]
    jobs = [(pl, w, levels, iters) for w in wavelets for pl in planes]
    pool = get_pool() if parallel else False
    results = pool.map(_fit_one, jobs) if pool else [_fit_one(j) for j in jobs]
    out = {"table": {}, "detail": {}}
    for wname in wavelets:
        rs = [r for wn, r in results if wn == wname]          # per plane: 3 orientations
        cs = [c for r in rs for c, _ in r]
        locs = [l for r in rs for _, l in r]
        orient = np.mean([[c for c, _ in r] for r in rs], axis=0)
        out["table"][wname] = float(np.mean(cs))
        out["detail"][wname] = {"local": np.mean(locs, 0).tolist(), "orient": orient.tolist(),
                                "per_channel": [float(np.mean([c for c, _ in r])) for r in rs]}
    opt = max(out["table"], key=out["table"].get)
    d = out["detail"][opt]
    out.update(optimal=opt, C=out["table"][opt], local=d["local"], tau=self_org_time(d["local"]),
               orient=d["orient"], per_channel=d["per_channel"])
    return out
