"""Problem 2: multivariate OLS learned by a one-layer neural network.

Run: python problem2_linear_regression.py
Dependencies: numpy, torch
"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def main() -> None:
    # Reproducibility and an explicitly known data-generating process.
    seed = 5440
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    n, p = 3000, 3
    true_intercept = 2.0
    true_slopes = np.array([1.5, -2.0, 0.75], dtype=np.float32)
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    noise = rng.normal(0.0, 0.10, size=n).astype(np.float32)
    y = true_intercept + X @ true_slopes + noise

    # Sequential model with one Dense/Linear layer and linear activation.
    model = nn.Sequential(nn.Linear(in_features=p, out_features=1, bias=True))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
    loss_function = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(y[:, None])),
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    for epoch in range(250):
        model.train()
        for features, targets in loader:
            optimizer.zero_grad()
            predictions = model(features)
            loss = loss_function(predictions, targets)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        fitted = model(torch.from_numpy(X)).squeeze(1).numpy()
        estimated_intercept = float(model[0].bias.item())
        estimated_slopes = model[0].weight.detach().numpy().ravel()
        mse = float(np.mean((fitted - y) ** 2))

    # Standard OLS benchmark including the intercept.
    X_with_intercept = np.column_stack([np.ones(n), X])
    ols_coef, *_ = np.linalg.lstsq(X_with_intercept, y, rcond=None)
    network_coef = np.r_[estimated_intercept, estimated_slopes]
    true_coef = np.r_[true_intercept, true_slopes]

    print('                        intercept       x1       x2       x3')
    print('True coefficients:     ', np.round(true_coef, 4))
    print('Neural-net estimates:  ', np.round(network_coef, 4))
    print('Closed-form OLS:       ', np.round(ols_coef, 4))
    print(f'Training MSE:           {mse:.6f}')
    print(f'Max |neural net - OLS|:  {np.max(np.abs(network_coef - ols_coef)):.6f}')

    # Verify recovery and convergence to the least-squares optimum.
    assert np.allclose(network_coef, true_coef, atol=0.05), 'Did not recover true coefficients'
    assert np.allclose(network_coef, ols_coef, atol=0.035), 'Did not approach OLS estimates'
    assert mse < 0.02, 'MSE unexpectedly high'
    print('PASS: linear model recovered; estimates agree with OLS within tolerance.')


if __name__ == '__main__':
    main()
