"""Readouts and scores against scikit-learn. The features share one scale."""

import numpy as np
import pytest
import torch
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.metrics import balanced_accuracy_score, d2_tweedie_score, r2_score

pytest.importorskip("torch_brain")
from nlb2.bench.scoring import metrics
from nlb2.bench.scoring.readout import TOLERANCE, _newton, fit_classes, fit_poisson, fit_ridge


def features(n, d, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)) @ rng.normal(size=(d, d)) + 3
    return rng, x, (x - x.mean(0)) / np.sqrt(x.var(0).mean())


@pytest.mark.parametrize("n,d", [(400, 10), (30, 80)])
def test_ridge(n, d):
    rng, x, z = features(n, d)
    y = z[:, :2] @ rng.normal(size=(2, 3)) + rng.normal(size=(n, 3)) + 5
    for penalty, predict in fit_ridge(torch.tensor(x), torch.tensor(y), (1.0, 1e-2)):
        expected = Ridge(alpha=penalty * n).fit(z, y).predict(z)
        np.testing.assert_allclose(predict(torch.tensor(x)), expected, atol=1e-7)


def test_poisson():
    rng, x, z = features(3000, 8)
    y = rng.poisson(np.exp(z[:, :3] @ np.array([[0.8, -0.2], [0.3, 0.1], [0.0, 1.0]]) - np.array([2.0, 0.5])))
    y = np.column_stack([y, np.zeros(len(y), int)])
    for penalty, predict in fit_poisson(torch.tensor(x), torch.tensor(y), (1.0, 1e-3)):
        got = predict(torch.tensor(x)).numpy()
        for j in range(2):
            model = PoissonRegressor(alpha=penalty * y[:, j].mean(), tol=1e-10, max_iter=5000, solver="newton-cholesky").fit(z, y[:, j])
            np.testing.assert_allclose(got[:, j], np.log(model.predict(z)), atol=2e-2)
        assert (got[:, 2] < np.log(1e-3)).all()


def test_poisson_converges_for_rare_events():
    rng, x, _ = features(3000, 40)
    y = np.zeros((len(x), 3))
    y[:3, 0], y[:, 1], y[7, 2] = 1, rng.poisson(1, len(x)), 5
    x[:, 0] = y[:, 0] * 50  # One feature marks every event of the first output.
    for penalty, predict in fit_poisson(torch.tensor(x), torch.tensor(y)):
        rate = predict(torch.tensor(x)).exp().numpy()
        np.testing.assert_allclose(rate.sum(0), y.sum(0), rtol=1e-4)
    assert rate[:3, 0].min() > 0.9


def test_poisson_reaches_its_optimum_when_a_direction_has_few_events():
    """Here the covariance is far from the Hessian: a feature is large where no event occurs."""
    rng, x, _ = features(2000, 12)
    quiet = rng.random(len(x)) < 0.3
    x[quiet] *= 6
    y = rng.poisson(np.where(quiet, 0.002, np.exp(0.3 * x[:, 0] - 3)))[:, None].astype(float)
    z = (x - x.mean(0)) / np.sqrt(x.var(0).mean())

    def loss(w, penalty):
        return np.logaddexp.reduce(z @ w) - (y[:, 0] / y.sum()) @ z @ w + penalty / 2 * w @ w

    for penalty, predict in fit_poisson(torch.tensor(x), torch.tensor(y)):
        w = np.linalg.lstsq(np.c_[z, np.ones(len(z))], predict(torch.tensor(x)).numpy()[:, 0], rcond=None)[0][:-1]
        slope = torch.tensor(z.T @ y[:, 0] / y.sum())
        best = _newton(torch.tensor(z), slope, torch.zeros(12, dtype=torch.double), penalty)[0].numpy()
        assert loss(w, penalty) - loss(best, penalty) < TOLERANCE


def test_readouts_do_not_change_when_the_features_rotate():
    rng, x, z = features(300, 6)
    turn = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    y = rng.poisson(np.exp(z[:, :2] - 1)).astype(float)
    for fit in (fit_ridge, fit_poisson):
        pairs = zip(fit(torch.tensor(x), torch.tensor(y), (0.1,)), fit(torch.tensor(x @ turn), torch.tensor(y), (0.1,)))
        for (_, a), (_, b) in pairs:
            np.testing.assert_allclose(a(torch.tensor(x)), b(torch.tensor(x @ turn)), atol=5e-3)


def test_a_unit_that_is_silent_in_training_cannot_dominate():
    rng = np.random.default_rng(0)
    x = rng.poisson(1.0, (4000, 10)).astype(float)
    y = x[:, :1] + rng.normal(size=(4000, 1))
    x[:, 9] = 0
    x[5, 9] = 1
    _, predict = next(iter(fit_ridge(torch.tensor(x), torch.tensor(y), (1e-2,))))
    later = x.copy()
    later[:, 9] = 1
    change = predict(torch.tensor(later)) - predict(torch.tensor(np.where(np.arange(10) == 9, 0, x)))
    assert change.abs().max() < 0.2 * y.std()


def test_classes_have_equal_weight():
    rng = np.random.default_rng(0)
    label = np.r_[np.zeros(950, int), np.full(50, 4)]
    x = rng.normal(size=(1000, 1)) + (label[:, None] == 4) * 2
    _, predict = next(iter(fit_classes(torch.tensor(x), torch.tensor(label), (1e-6,))))
    # The boundary lies halfway between the class means, whatever the class sizes are.
    assert predict(torch.tensor([[0.7], [1.3]])).tolist() == [0, 4]


def test_scores():
    rng = np.random.default_rng(0)
    counts, log_rate = rng.poisson(0.3, (500, 4)), rng.normal(-1, 0.3, (500, 4))
    null = np.log(np.broadcast_to(counts.mean(0), counts.shape))
    assert metrics.bits_per_spike(null, counts) == pytest.approx(0)
    direct = ((counts * log_rate - np.exp(log_rate)) - (counts * null - np.exp(null))).sum() / counts.sum() / np.log(2)
    assert metrics.bits_per_spike(log_rate, counts) == pytest.approx(direct)
    d2 = np.mean([d2_tweedie_score(counts[:, i], np.exp(log_rate[:, i]), power=1) for i in range(4)])
    assert metrics.poisson_d2(log_rate, counts) == pytest.approx(d2)
    assert metrics.r2(log_rate, counts) == pytest.approx(r2_score(counts.ravel(), log_rate.ravel()))
    a, b = rng.integers(0, 3, 100), rng.integers(0, 3, 100)
    assert metrics.balanced_accuracy(a, b) == pytest.approx(balanced_accuracy_score(b, a))
