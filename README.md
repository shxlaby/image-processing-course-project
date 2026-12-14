# Image Restoration from Degraded and Noisy Images

This project blurs an image, adds noise to it, and then tries to recover the original with
three methods: inverse filtering, Wiener filtering and histogram equalization. A GUI lets you
change the settings and see the results update. Results are compared with MSE, PSNR and SSIM.

## Files

| File | Purpose |
|---|---|
| `restoration.py` | The algorithms (blur, noise, restoration methods, metrics). No GUI code. |
| `gui.py` | The Tkinter interface. |
| `main.py` | Starts the program. |
| `requirements.txt` | Required packages: numpy, pillow, matplotlib. |

## Setup

Open a terminal in the project folder and create a virtual environment:

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

Install the packages and run the program:

```bash
pip install -r requirements.txt
python main.py
```

To leave the environment, run `deactivate`. Next time, only activate it and run `python main.py`.

On Linux, Tkinter may need to be installed separately: `sudo apt install python3-tk`.

## Using the program

1. **Load Image** (or **Use Sample Image**). The image is converted to grayscale.
2. Choose the blur (Gaussian, motion or none) and the noise (Gaussian, salt and pepper, both or none), then press **Degrade**. Only the sliders that apply to the selected type are shown.
3. Press **Inverse Filter**, **Inverse + Butterworth**, **Wiener Filter** or **Histogram Equalization** to run each method, or **Run ALL Methods** to run them all.
4. **Find Best K** tests several Wiener K values and keeps the one with the highest PSNR.
5. **PSNR vs Noise Level Plot** shows how each method behaves as the noise increases.
6. **Save Results** writes the images, a comparison figure and a CSV of the metrics to a folder.

With "Live update" ticked, changing a slider recomputes the degraded image and every method already run.

## Method

### Degradation model

The degraded image g is the original f blurred by a kernel h, plus noise:

```
g(x,y) = h(x,y) * f(x,y) + n(x,y)
```

Convolution in the spatial domain is multiplication in the frequency domain, so

```
G(u,v) = H(u,v) F(u,v) + N(u,v)
```

The blur is applied this way: the kernel is padded to the image size and centred at (0,0),
both the image and the kernel are transformed with the FFT, multiplied, and transformed back
(real part kept). Noise is added to the blurred image afterwards.

* Gaussian blur: `h` proportional to `exp(-(x^2 + y^2) / (2 sigma^2))`, normalized to sum 1.
* Motion blur: a line of the given length and angle, normalized to sum 1.
* Gaussian noise: `n = sigma * randn`, where sigma is the standard deviation.
* Salt and pepper noise: a fraction of the pixels is set to 0 or 1.

### Inverse filtering

```
F_hat(u,v) = G(u,v) / H(u,v)
```

Without noise, G / H equals F and the image is recovered exactly. With noise,

```
F_hat = F + N / H
```

A blur removes high frequencies, so H is close to 0 there while the noise is not. The term
N / H becomes very large and the result is dominated by amplified noise.

To limit this, the result can be multiplied by a Butterworth low-pass filter:

```
H_B(u,v) = 1 / (1 + (D(u,v) / D0)^(2n))
```

D is the distance from the zero frequency, D0 is the cutoff and n is the order. A lower D0
removes more noise but also more detail.

### Wiener filtering

```
F_hat(u,v) = conj(H(u,v)) / (|H(u,v)|^2 + K) * G(u,v)
```

K is a constant that represents the noise-to-signal power ratio. Where |H| is large the filter
behaves like 1/H. Where |H| is close to 0 the filter goes to 0 instead of growing, so the
noise is not amplified. If K is too small the result is noisy, and if it is too large the
result stays blurred.

### Histogram equalization

The intensity levels (L = 256) are remapped using the cumulative distribution of the histogram:

```
s_k = (L - 1) * sum of p_r(r_j) for j = 0..k
```

where `p_r(r_j)` is the number of pixels with level j divided by the total number of pixels.
This only changes contrast. It does not remove blur or noise, so it is included as a baseline.

### Metrics

Images are in the range 0 to 1 and each result is clipped to that range.

* MSE = mean((f - f_hat)^2)
* PSNR = 10 log10(1 / MSE), in dB. Higher is better. It is capped at 100 dB when the error is practically zero.
* SSIM compares local mean, contrast and structure in 7x7 windows. 1 means identical.

## Example results

PSNR in dB for the built-in sample image, Gaussian blur (15x15 kernel, sigma 3), Butterworth
D0 = 40 and n = 2, Wiener K chosen by Find Best K. Values vary slightly between runs.

| Noise sigma | Inverse | Inverse + Butterworth | Wiener | Histogram eq. |
|---|---|---|---|---|
| 0 | 100 (exact) | 27.0 | 31.3 | 18.4 |
| 0.001 | 5.0 | 5.1 | 27.0 | 18.5 |
| 0.01 | 5.0 | 5.0 | 24.5 | 18.5 |
| 0.05 | 5.0 | 5.0 | 22.6 | 17.8 |

Observations:

* With no noise, inverse filtering recovers the image exactly.
* With even a small amount of noise it fails because of the division by small values of H.
* Wiener filtering remains stable at all noise levels.
* Histogram equalization changes contrast only. Blur and noise remain.
* For a strong Gaussian blur, D0 must be small (about 5 to 15) for the Butterworth filter to help once noise is present.

## Notes

* The blur kernel is assumed to be known. The same kernel is used to degrade and to restore.
* The FFT treats the image as periodic, so the blur wraps around the borders.
* The Wiener filter uses a constant K instead of the full noise and signal power spectra.
