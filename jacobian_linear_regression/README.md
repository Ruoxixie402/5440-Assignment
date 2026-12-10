# Multivariable Differential & Neural-Network OLS — Problems 1 and 2

This directory contains the complete solution to the two 5-point problems.

## Problem 1: Proof
Read [problem1_jacobian_proof.md](problem1_jacobian_proof.md). The argument derives \(df_x(e_j)=\partial_j f(x)\) from differentiability and identifies each standard-basis matrix column with the respective partial-derivative vector.

## Problem 2: Reproducible PyTorch example
Run a multivariate linear regression as a neural network containing **one** `nn.Linear(3,1)` layer in `nn.Sequential`. Its activation is linear (the default identity). Use mini-batch `torch.optim.SGD` and `nn.MSELoss` to minimize squared error. Compare the fitted coefficients against the known data-generating coefficients and an ordinary least-squares benchmark obtained with `numpy.linalg.lstsq`.

### Setup and run
```bash
python -m pip install numpy torch
python problem2_linear_regression.py
```

### Data generating process
With reproducible seed 5440, generate 3,000 observations from

$$y=2.0+1.5x_1-2.0x_2+0.75x_3+\epsilon,$$

where each predictor is an independent standard normal and `epsilon` is independent normal noise with standard deviation 0.10. Training uses 250 epochs, batches of 128, and SGD learning rate 0.03.

### Verified example output (CPU)
```text
                        intercept       x1       x2       x3
True coefficients:      [ 2.    1.5  -2.    0.75]
Neural-net estimates:   [ 2.0021  1.5022 -1.9979  0.748 ]
Closed-form OLS:        [ 2.0013  1.5021 -1.9982  0.7479]
Training MSE:           0.010208
Max |neural net - OLS|:  0.000825
PASS: linear model recovered; estimates agree with OLS within tolerance.
```

The small gap between neural-network coefficients and closed-form OLS coefficients confirms that SGD approximately minimizes the same MSE objective. Because the data contain noise, even exact OLS coefficients need not be identical to the population coefficients. The script includes tolerance-based assertions and fails if estimates are not sufficiently close.

### Files
- `problem1_jacobian_proof.md` — full mathematical proof (5 points).
- `problem2_linear_regression.py` — executable implementation and verification (5 points).
