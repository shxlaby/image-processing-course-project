"""
restoration.py - the algorithm (NO GUI code in here)
====================================================
Degradation model (Lecture 3):   g = h * f + eta   <=>   G(u,v) = H(u,v) F(u,v) + N(u,v)

  inverse_filter(...)       F^ = G / H            (optionally x Butterworth low-pass)
  wiener_filter(...)        F^ = conj(H) / (|H|^2 + K) * G
  hist_equalize(...)        s_k = (L-1) * sum_{j<=k} p_r(r_j)
  mse / psnr / ssim         quality metrics against the original

Needs only:  numpy, pillow
"""
import numpy as np
from PIL import Image

K_LIST = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]   # candidate Wiener K values


# ---- Step 1 ----
def load_gray(path, max_side=512):
    """Step 1: read as grayscale f(x,y) in [0,1] (like imread + im2double)."""
    img = Image.open(path).convert("L")
    if max(img.size) > max_side:                      # keep FFTs fast
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    return np.asarray(img, dtype=np.float64) / 255.0


def sample_image(n=256):
    """Synthetic test image so the app can be tried without a file."""
    y, x = np.mgrid[0:n, 0:n] / n
    f = 0.25 + 0.3 * x
    f[(x - .3) ** 2 + (y - .35) ** 2 < .03] = 0.9
    f[(x - .7) ** 2 + (y - .65) ** 2 < .02] = 0.1
    f[int(.1 * n):int(.3 * n), int(.55 * n):int(.9 * n)] = 0.75
    f[int(.7 * n):int(.9 * n), int(.1 * n):int(.45 * n)] = 0.05
    f[int(.45 * n):int(.5 * n), :] = 0.95
    for i in range(6):                                # thin stripes (fine detail)
        c = int((.55 + i * .04) * n)
        f[int(.75 * n):int(.95 * n), c:c + 3] = 1.0
    return np.clip(f, 0, 1)


def gaussian_kernel(size, sigma):
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    h = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return h / h.sum()


def motion_kernel(length, angle_deg):
    h = np.zeros((length, length))
    c = length // 2
    th = np.deg2rad(angle_deg)
    for t in np.linspace(-c, c, 4 * length + 1):
        h[int(round(c - t * np.sin(th))), int(round(c + t * np.cos(th)))] = 1
    return h / h.sum()


def psf2otf(h, shape):
    """Pad h to the image size, move its centre to (0,0), take the FFT -> H(u,v)."""
    pad = np.zeros(shape)
    kh, kw = h.shape
    pad[:kh, :kw] = h
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(pad)


def blur_freq(f, H):
    """Convolution theorem: G = H . F, then inverse FFT and keep the real part."""
    return np.real(np.fft.ifft2(np.fft.fft2(f) * H))


def add_noise(b, kind, sigma, amount, randn, rand):
    """g = blurred + eta.  Gaussian and/or salt & pepper."""
    g = b.copy()
    if kind in ("Gaussian", "Both"):
        g = g + sigma * randn
    if kind in ("Salt & Pepper", "Both"):
        g[rand < amount / 2] = 0.0
        g[rand > 1 - amount / 2] = 1.0
    return g


def butterworth_lp(shape, D0, n):
    """H_B = 1 / (1 + [D/D0]^(2n)), D = distance from the zero frequency."""
    u = np.fft.fftfreq(shape[0]) * shape[0]
    v = np.fft.fftfreq(shape[1]) * shape[1]
    D = np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)
    return 1.0 / (1.0 + (D / D0) ** (2 * n))


def inverse_filter(g, H, butter=None, eps=1e-8):
    """F^ = G / H  (optionally times a Butterworth low-pass)."""
    Hs = np.where(np.abs(H) < eps, eps, H)             # avoid divide-by-zero
    F = np.fft.fft2(g) / Hs
    if butter is not None:
        F = F * butter
    return np.real(np.fft.ifft2(F))


def wiener_filter(g, H, K):
    """F^ = [conj(H) / (|H|^2 + K)] G"""
    W = np.conj(H) / (np.abs(H) ** 2 + K)
    return np.real(np.fft.ifft2(W * np.fft.fft2(g)))


def hist_equalize(img, L=256):
    """s_k = (L-1) * cumsum(p_r)  -> lookup table -> map every pixel."""
    u8 = np.clip(np.round(img * (L - 1)), 0, L - 1).astype(np.uint8)
    hist = np.bincount(u8.ravel(), minlength=L)         # imhist
    p = hist / u8.size                                  # p_r(r_k)
    lut = np.round((L - 1) * np.cumsum(p))              # CDF mapping
    return lut[u8] / (L - 1)


# ---- metrics (images in 0..1) ----------------------------------------
def mse(f, fh):
    return float(np.mean((f - np.clip(fh, 0, 1)) ** 2))


def psnr(f, fh):
    m = mse(f, fh)
    return 100.0 if m < 1e-10 else float(10 * np.log10(1.0 / m))


def _box(a, w):
    c = np.cumsum(np.cumsum(np.pad(a, ((1, 0), (1, 0))), 0), 1)
    return (c[w:, w:] - c[:-w, w:] - c[w:, :-w] + c[:-w, :-w]) / (w * w)


def ssim(f, fh, w=7):
    x, y = f, np.clip(fh, 0, 1)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mx, my = _box(x, w), _box(y, w)
    sxx = _box(x * x, w) - mx ** 2
    syy = _box(y * y, w) - my ** 2
    sxy = _box(x * y, w) - mx * my
    s = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))
    return float(s.mean())


# ---- helpers that combine the pieces ----------------------------------
def make_blur(f, blur, k, bsigma=3.0, angle=30):
    """Return (H, blurred).  blur is 'Gaussian', 'Motion' or 'None'."""
    if blur == "None":
        return np.ones(f.shape, dtype=complex), f.copy()
    h = gaussian_kernel(k, bsigma) if blur == "Gaussian" else motion_kernel(k, angle)
    H = psf2otf(h, f.shape)
    return H, blur_freq(f, H)


def noise_sweep(f, H, blurred, randn, sigmas, d0, order, k_list=K_LIST):
    """PSNR of every method for several Gaussian-noise levels (the Step 6 plot)."""
    B = butterworth_lp(f.shape, d0, order)
    curves = {"Degraded": [], "Inverse": [], "Inverse + Butterworth": [],
              "Wiener (best K)": [], "Hist. Equalization": []}
    for s in sigmas:
        g = blurred + s * randn
        curves["Degraded"].append(psnr(f, g))
        curves["Inverse"].append(psnr(f, inverse_filter(g, H)))
        curves["Inverse + Butterworth"].append(psnr(f, inverse_filter(g, H, butter=B)))
        curves["Wiener (best K)"].append(max(psnr(f, wiener_filter(g, H, K)) for K in k_list))
        curves["Hist. Equalization"].append(psnr(f, hist_equalize(g)))
    return curves
