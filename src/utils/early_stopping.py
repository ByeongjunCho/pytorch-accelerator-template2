from dataclasses import dataclass


@dataclass
class EarlyStoppingState:
    best_score: float | None = None
    wait_count: int = 0


def update_early_stopping(
    state: EarlyStoppingState, score: float, mode: str, patience: int, min_delta: float
) -> bool:
    """Update state and return whether training should stop."""
    improved = state.best_score is None or (
        score > state.best_score + min_delta if mode == "max" else score < state.best_score - min_delta
    )
    if improved:
        state.best_score, state.wait_count = score, 0
        return False
    state.wait_count += 1
    return state.wait_count >= patience
