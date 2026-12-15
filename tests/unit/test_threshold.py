from __future__ import annotations

import numpy as np

from risklens.models.threshold import optimize_cost_thresholds


def test_cost_optimizer_finds_valid_ordered_thresholds() -> None:
    rng = np.random.default_rng(7)
    n = 1500
    y_true = (rng.uniform(0, 1, size=n) < 0.04).astype(np.int64)
    probs = np.where(y_true == 1, rng.beta(4, 2, size=n), rng.beta(0.6, 15, size=n))
    amounts = rng.lognormal(mean=8.0, sigma=1.0, size=n)

    res = optimize_cost_thresholds(y_true, probs, amounts)
    assert 0.0 < res.t_low < res.t_mid < res.t_high < 1.0
    assert res.total_cost_inr >= 0.0
    assert abs((res.approve_rate + res.step_up_rate + res.review_rate + res.block_rate) - 1.0) < 1e-3