"""Synthetic feature table and a stand-in model, shared by the tests of the model and the inference pipeline."""

import numpy as np
import pandas as pd


class FixedChange:
    """Predicts the same year-on-year change for every row. Needs no LightGBM."""

    def __init__(self, change: float):
        self.change = change

    def predict(self, rows):
        return np.full(len(rows), self.change)


def make_synthetic_features(n_quarters: int = 20, n_segments: int = 2, seed: int = 0) -> pd.DataFrame:
    """Minimal synthetic feature DataFrame with the same schema as the real pipeline output."""
    rng = np.random.default_rng(seed)
    quarters = pd.period_range("2011Q1", periods=n_quarters, freq="Q")
    segments = [f"seg_{i}" for i in range(n_segments)]
    rows = []
    for seg_i, seg in enumerate(segments):
        for q_i, q in enumerate(quarters):
            target_q = q + 1
            rate_t = 4.0 + seg_i + 0.3 * (q.quarter in (1, 3)) + 0.05 * q_i
            rate_t3 = 4.0 + seg_i + 0.3 * ((q - 3).quarter in (1, 3)) + 0.05 * (q_i - 3)
            y_rate = 4.0 + seg_i + 0.3 * (target_q.quarter in (1, 3)) + 0.05 * (q_i + 1)
            sake_released = q.end_time.normalize() + pd.Timedelta(days=49)
            rows.append({
                "as_of": sake_released,
                "kind": "release",
                "segment": seg,
                "quarter_t": str(q),
                "target_quarter": str(target_q),
                "gender": "Total",
                "nationality": "Total",
                "age_group": "Total",
                "target_qoy": target_q.quarter,
                "rate_t": rate_t,
                "rate_t1": rate_t - 0.1,
                "rate_t3": rate_t3,
                "yoy_t": float(rng.uniform(-0.5, 0.5)),
                "status_t": "A",
                "wea_13w": float(rng.uniform(-2, 2)),
                "wea_q1": float(rng.uniform(-2, 2)),
                "wea_q2": float(rng.uniform(-2, 2)),
                "wea_q3": float(rng.uniform(-2, 2)),
                "wea_q4": float(rng.uniform(-2, 2)),
                "lik_latest": float(rng.uniform(-1, 3)),
                "lik_q1": float(rng.uniform(-1, 3)),
                "lik_q2": float(rng.uniform(-1, 3)),
                "lik_q3": float(rng.uniform(-1, 3)),
                "lik_q4": float(rng.uniform(-1, 3)),
                "wea_last_week": sake_released - pd.Timedelta(days=25),
                "lik_last_month": str((sake_released - pd.Timedelta(days=25)).to_period("M")),
                "sake_released": sake_released,
                "days_since_release": 0,
                "y_rate": y_rate,
                "y_yoy": y_rate - rate_t3,
            })
    return pd.DataFrame(rows)
