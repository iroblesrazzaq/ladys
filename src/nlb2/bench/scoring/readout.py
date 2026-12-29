"""Linear readouts with an L2 penalty. The caller chooses the penalty on validation data.

Every ``fit_*`` function takes training features (sample, feature) and yields one
``predict`` function for each penalty. Penalties do not depend on the number of samples.
"""

import torch

PENALTIES = tuple(10.0**k for k in range(2, -6, -1))  # Strongest first, so that a tie takes the simplest.
TOLERANCE = 1e-6  # Poisson fit: remaining loss, in nats per spike.
FAST_TOLERANCE = 1e-9  # The fast stage estimates that loss from the feature covariance, which can be far too low.
FAST_STEPS, NEWTON_STEPS = 100, 100


class _Scale:
    """Center the features, then divide all of them by one number: their RMS size in training.

    One scale for all features keeps the readout unchanged when a model rotates its latents.
    A scale for each feature would also give a unit that is almost silent in training, and
    active in test, a very large value.
    """

    def __init__(self, x, weight=None):
        x = x.double()
        self.mean = x.mean(0) if weight is None else weight @ x / weight.sum()
        var = ((x - self.mean) ** 2).mean()
        self.scale = var.rsqrt() if var > 1e-12 else 0.0

    def __call__(self, x):
        return (x.double() - self.mean) * self.scale


def fit_ridge(x, y, penalties=PENALTIES, weight=None):
    """Least squares for real targets of shape (sample, output)."""
    scale = _Scale(x, weight)
    weight = torch.ones(len(x), dtype=torch.float64, device=x.device) if weight is None else weight
    z, y, root = scale(x), y.double(), (weight / weight.sum()).sqrt()[:, None]
    center = (root**2 * y).sum(0)
    z, y = root * z, root * (y - center)
    # Decompose the smaller Gram matrix. This happens once for all penalties.
    wide = z.shape[1] > z.shape[0]
    values, vectors = torch.linalg.eigh(z @ z.T if wide else z.T @ z)
    values = values.clamp(min=0)
    right = vectors.T @ (y if wide else z.T @ y)
    for penalty in penalties:
        w = vectors @ (right / (values + penalty)[:, None])
        w = z.T @ w if wide else w
        yield penalty, lambda q, w=w: scale(q) @ w + center


def fit_classes(x, label, penalties=PENALTIES):
    """Ridge on one-hot labels. Every class has the same total weight."""
    classes, code, count = label.unique(return_inverse=True, return_counts=True)
    onehot = torch.nn.functional.one_hot(code, len(classes))
    for penalty, predict in fit_ridge(x, onehot, penalties, 1.0 / count[code].double()):
        yield penalty, lambda q, predict=predict: classes[predict(q).argmax(1)]


def fit_poisson(x, y, penalties=PENALTIES):
    """Poisson regression with a log link for counts of shape (sample, output).

    ``predict`` returns log rates. The loss of each output is its negative log likelihood
    per event, so one penalty suits outputs with different rates. The intercept has a
    closed form, and the feature covariance is a good approximation of every Hessian.
    """
    scale = _Scale(x)
    z, y = scale(x), y.double()
    n, rate = len(z), y.mean(0)
    values, vectors = torch.linalg.eigh(z.T @ z / n)
    values = values.clamp(min=0)
    # Single precision is enough for the products, and much faster on most GPUs.
    z = (z @ vectors).float()
    events = y.sum(0)
    active = events > 0
    slope = (z.T @ (y / events.clamp(min=1)).float()).double()
    u = torch.zeros_like(slope)

    def loss_of(u, linear, penalty):
        return torch.logsumexp(linear, 0) - (u * slope).sum(0) + penalty / 2 * (u**2).sum(0)

    for penalty in penalties:
        inverse = 1 / (values + penalty)[:, None]
        linear = (z @ u.float()).double()
        loss = loss_of(u, linear, penalty)
        step, before = torch.ones_like(loss), None
        for _ in range(FAST_STEPS):
            share = torch.exp(linear - torch.logsumexp(linear, 0))  # torch.softmax is slow along the first axis.
            grad = (z.T @ share.float()).double() - slope + penalty * u
            decrease = (grad**2 * inverse).sum(0)
            todo = active & (decrease / 2 > FAST_TOLERANCE)
            if not todo.any():
                break
            if before is not None:  # Barzilai-Borwein step in the metric of the Hessian approximation.
                du, dg = u - before[0], grad - before[1]
                curve = (du * dg).sum(0)
                step = torch.where(curve > 0, (du**2 / inverse).sum(0) / curve.clamp(min=1e-300), 1.0).clamp(1e-3, 1e3)
            before = u.clone(), grad
            step = torch.where(todo, step, 0.0)
            move = (z @ (grad * inverse).float()).double()
            for _ in range(40):
                new_u, new_linear = u - step * grad * inverse, linear - step * move
                new_loss = loss_of(new_u, new_linear, penalty)
                bad = todo & ~(new_loss <= loss - 1e-4 * step * decrease + 1e-13 * loss.abs())
                if not bad.any():
                    break
                step = torch.where(bad, step / 2, step)
            else:
                raise RuntimeError("The Poisson line search failed")
            u, linear, loss = new_u, new_linear, new_loss
        else:  # A few outputs, mostly with few events, need the exact Hessian.
            for i in torch.nonzero(todo).flatten().tolist():
                u[:, i], linear[:, i] = _newton(z.double(), slope[:, i], u[:, i], penalty)
        # Outputs without events in training get a very low constant rate.
        offset = torch.log(rate.clamp(min=1 / (2 * n))) - torch.where(active, torch.logsumexp(linear, 0) - torch.log(torch.tensor(float(n))), 0.0)
        w = vectors @ u
        yield penalty, lambda q, w=w, offset=offset: scale(q) @ w + offset


def _newton(z, slope, u, penalty):
    """Finish the fit of one output. Return its weights and its linear predictor."""
    def loss_of(u, linear):
        return torch.logsumexp(linear, 0) - u @ slope + penalty / 2 * u @ u

    linear = z @ u
    loss = loss_of(u, linear)
    for _ in range(NEWTON_STEPS):
        share = torch.exp(linear - torch.logsumexp(linear, 0))
        mean = z.T @ share
        grad = mean - slope + penalty * u
        hessian = z.T @ (z * share[:, None]) - torch.outer(mean, mean)
        hessian.diagonal().add_(penalty)
        direction = torch.linalg.solve(hessian, grad)
        decrease, step = grad @ direction, 1.0
        if decrease / 2 <= TOLERANCE:
            return u, linear
        while step > 1e-9:
            new_u = u - step * direction
            new_linear = z @ new_u
            new_loss = loss_of(new_u, new_linear)
            if new_loss <= loss - 1e-4 * step * decrease:
                break
            step /= 2
        else:
            break
        u, linear, loss = new_u, new_linear, new_loss
    raise RuntimeError(f"The Poisson fit did not converge at penalty {penalty:g}")
