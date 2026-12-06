# Kalman Filter and RTS Smoother — Assignment

## Problem 1
`kalman_filter.py` implements Kalman prediction and measurement update and RTS backward smoothing directly in NumPy. It returns the full sequences of state means and covariance matrices. Linear solves are used instead of explicit matrix inversion. The initial distribution is at x_0; the first observation measures x_1.

## Problem 2
`analyst_price_target.py` uses the analyst price target data in `price_target_data.py`, whose `dataList()` returns analyst targets, and the EM-estimated parameters reported on **Module 08, slide 55**:

```python
A = [[1.0, 0.466], [0.0, 0.292]]
Q = [[0.545, -0.2], [-0.2, 0.488]]
R = [[15.547]]
H = [[1.0, 0.0]]
m0 = [31.43, -2.01]
P0 = [[0.249, -0.274], [-0.274, 0.422]]
```

The latent state contains price and velocity, whereas only the price is measured.

## Run

```bash
python -m pip install -r requirements.txt
python analyst_price_target.py
```

The script saves `results/estimates.csv` and `results/price_target_comparison.png`. The plot shows raw targets (gray), filtered prices (blue), and smoothed prices (orange). The input data do not include dates, so the x-axis uses observation index.

The filter only uses present and past observations; the smoother uses the *entire series* and cannot be interpreted as a live forecast. The final filtered and smoothed states should coincide.
