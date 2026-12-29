"""Scores with the BrainWideBench definitions. All of them pool every scored bin of a split."""

import numpy as np

MIN_COUNT = 1e-9


def bits_per_spike(log_rate, counts):
    """Poisson gain over each unit's mean rate on the same bins. Arrays are (bin, unit)."""
    use = counts.mean(0) > MIN_COUNT
    log_rate, counts = log_rate[:, use].astype(float), counts[:, use].astype(float)
    total = counts.sum(0)
    null = (total * (1 - np.log(total / len(counts)))).sum()
    model = (np.exp(log_rate) - counts * log_rate).sum()
    return float((null - model) / (total.sum() * np.log(2)))


def poisson_d2(log_rate, counts):
    """Fraction of Poisson deviance explained, averaged over the units that have events."""
    use = counts.mean(0) > MIN_COUNT
    if not use.any():
        return float("nan")
    log_rate, counts = log_rate[:, use].astype(float), counts[:, use].astype(float)
    log_counts = np.log(np.where(counts > 0, counts, 1))
    saturated = (counts - counts * log_counts).sum(0)
    model = (np.exp(log_rate) - counts * log_rate).sum(0)
    null = (counts - counts * np.log(counts.mean(0))).sum(0)
    return float((1 - (model - saturated) / (null - saturated)).mean())


def r2(prediction, target):
    residual = ((target - prediction) ** 2).sum()
    return float(1 - residual / ((target - target.mean()) ** 2).sum())


def balanced_accuracy(prediction, label):
    """Mean recall over the classes that occur in ``label``."""
    return float(np.mean([(prediction[label == c] == c).mean() for c in np.unique(label)]))
