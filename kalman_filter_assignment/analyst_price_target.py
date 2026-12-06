"""Problem 2: analyst target data, Kalman filtering and RTS smoothing."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from price_target_data import dataList
from kalman_filter import kalman_filter, rts_smoother

# Lecture Module 08, page 55: fitted EM parameters
A = np.array([[1., .466], [0., .292]])
H = np.array([[1., 0.]])
Q = np.array([[.545, -.2], [-.2, .488]])
R = np.array([[15.547]])
m0 = np.array([31.43, -2.01])
P0 = np.array([[.249, -.274], [-.274, .422]])

def main():
    y = np.asarray(dataList(), dtype=float)
    mp, pp, mf, pf = kalman_filter(y, A, H, Q, R, m0, P0)
    ms, ps = rts_smoother(A, mp, pp, mf, pf)
    np.testing.assert_allclose(ms[-1], mf[-1])
    np.testing.assert_allclose(ps[-1], pf[-1])
    assert np.min(np.linalg.eigvalsh(ps)) > -1e-8
    t = np.arange(1, len(y) + 1)
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    np.savetxt(out / "estimates.csv", np.column_stack((t, y, mf, ms)),
               delimiter=",", comments="", header=(
                   "index,observed,filtered_price,filtered_velocity,"
                   "smoothed_price,smoothed_velocity"))
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.scatter(t, y, s=9, alpha=.35, color="gray", label="Observed targets")
    ax.plot(t, mf[:, 0], label="Kalman filter", color="tab:blue")
    ax.plot(t, ms[:, 0], label="RTS smoother", color="tab:orange")
    ax.set(xlabel="Observation index", ylabel="Analyst price target",
           title="Analyst Price Targets: Filter vs. Smoother")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "price_target_comparison.png", dpi=170)
    plt.close(fig)
    print(f"Observations: {len(y)}")
    print(f"Final filtered price: {mf[-1,0]:.4f}")
    print(f"Final smoothed price: {ms[-1,0]:.4f}")

if __name__ == "__main__":
    main()
