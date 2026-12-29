"""The promotion gate: may the new model become the champion? (D21, E2)"""

from dataclasses import dataclass

TOLERANCE = 1e-6  # pp; two backtests of the same recipe on the same rows differ by less


@dataclass
class Decision:
    promote: bool
    reason: str


def decide(
    candidate_mae: float,
    naive_mae: float,
    champion_mae: float | None,
    candidate_quarters: list[str],
    champion_quarters: list[str],
) -> Decision:
    """All MAE values are measured on the same backtest rows. champion_mae is None if there is no champion.

    1. A model that does not beat the seasonal naive baseline is never promoted.
    2. A model that is worse than the champion is not promoted, a better one is.
    3. With the same error (the normal retrain: same recipe, new release), the model that knows more quarters wins.
    """
    if not candidate_mae < naive_mae:
        return Decision(False, f"MAE {candidate_mae:.4f} does not beat the seasonal naive baseline ({naive_mae:.4f})")
    if champion_mae is None:
        return Decision(True, f"no champion yet, MAE {candidate_mae:.4f} beats the seasonal naive baseline ({naive_mae:.4f})")
    compared = f"MAE {candidate_mae:.4f}, champion {champion_mae:.4f} on the same rows"
    if candidate_mae < champion_mae - TOLERANCE:
        return Decision(True, f"better: {compared}")
    if candidate_mae > champion_mae + TOLERANCE:
        return Decision(False, f"worse: {compared}")
    new = sorted(set(candidate_quarters) - set(champion_quarters))
    if new:
        return Decision(True, f"same error, trained on new quarters {', '.join(new)}: {compared}")
    return Decision(False, f"same error and no new quarter: {compared}")
