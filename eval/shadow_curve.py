"""Compare the rendered shadow with the analytic Kerr shadow boundary (Bardeen 1973).

Why this is exact for our camera: the program does not shoot rays through a lens; it sets
the conserved quantities of every ray directly from the pixel position:
    p_t = -1 (E = 1),   p_phi = -alpha   ->  lambda = L/E = -alpha
    p_theta = -beta at theta = pi/2      ->  Carter constant eta = beta^2
(alpha, beta = screen coordinates in units of M).  A ray is captured iff (lambda, eta) lies
inside the critical curve of spherical photon orbits, parametrised by their radius r:
    lambda(r) = [r^2 (3M - r) - a^2 (r + M)] / [a (r - M)]
    eta(r)    = r^3 [4 a^2 M - r (r - 3M)^2] / [a^2 (r - M)^2]          (eta >= 0)
So the shadow edge in screen space is  alpha = -lambda(r),  beta = +-sqrt(eta(r)).

  python eval/shadow_curve.py OUT.bin [--plot fig.png]

Reports, for every analytic boundary point, the distance (in pixels and in M) to the nearest
pixel edge between shadow and sky in the image.  Expect < ~1 px for a correct integrator.
"""
import argparse

import numpy as np

from kbh import load

M, A, FOV = 1.0, 0.999, 22.0


def critical_curve(n=4000):
    r_lo, r_hi = 1.0 + 1e-6, 4.0 * M
    r = np.linspace(r_lo, r_hi, 200000)
    eta = r**3 * (4 * A**2 * M - r * (r - 3 * M) ** 2) / (A**2 * (r - M) ** 2)
    ok = eta >= 0
    r = np.linspace(r[ok].min(), r[ok].max(), n)
    lam = (r**2 * (3 * M - r) - A**2 * (r + M)) / (A * (r - M))
    eta = np.clip(r**3 * (4 * A**2 * M - r * (r - 3 * M) ** 2) / (A**2 * (r - M) ** 2), 0, None)
    alpha = -lam
    beta = np.sqrt(eta)
    return np.concatenate([alpha, alpha[::-1]]), np.concatenate([beta, -beta[::-1]])


def to_pixels(alpha, beta, W, H):
    # inverse of: alpha = (x/W - 0.5) * FOV ; beta = (y/H - 0.5) * FOV * H/W
    x = (alpha / FOV + 0.5) * W
    y = (beta / (FOV * H / W) + 0.5) * H
    return x, y


def edge_points(status):
    """Midpoints between horizontally/vertically adjacent pixels of different status."""
    s = status
    ys, xs = np.nonzero(s[:, :-1] != s[:, 1:])
    p1 = np.stack([xs + 0.5, ys], axis=1)
    ys, xs = np.nonzero(s[:-1, :] != s[1:, :])
    p2 = np.stack([xs, ys + 0.5], axis=1)
    return np.concatenate([p1, p2]).astype(float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--plot", help="write an overlay figure")
    a = ap.parse_args()
    d = load(a.file)
    W, H = d["W"], d["H"]
    ax_, bx_ = critical_curve()
    cx, cy = to_pixels(ax_, bx_, W, H)
    inside = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
    cx, cy = cx[inside], cy[inside]
    e = edge_points(d["status"])
    # nearest edge point for every curve point (chunked brute force; sizes are small)
    dist = np.empty(len(cx))
    for i in range(0, len(cx), 512):
        dx = cx[i:i + 512, None] - e[None, :, 0]
        dy = cy[i:i + 512, None] - e[None, :, 1]
        dist[i:i + 512] = np.sqrt(dx**2 + dy**2).min(axis=1)
    px_per_M = W / FOV
    print(f"{a.file}: {W}x{H}, analytic boundary points {len(cx)}, image edge points {len(e)}")
    print(f"  distance to image edge [px]: mean {dist.mean():.3f}, p95 {np.percentile(dist, 95):.3f}, max {dist.max():.3f}")
    print(f"  distance to image edge [M] : mean {dist.mean() / px_per_M:.4f}, max {dist.max() / px_per_M:.4f}")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 8 * H / W))
        ax.imshow(d["status"], cmap="gray", origin="lower", interpolation="nearest")
        ax.plot(cx, cy, color="tab:red", lw=1, label="analytic (Bardeen 1973)")
        ax.legend(loc="upper right")
        ax.set_title("Rendered shadow (black) vs analytic boundary")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=150)
        print(f"  wrote {a.plot}")


if __name__ == "__main__":
    main()
