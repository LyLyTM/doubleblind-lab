"""Exact rational lab for ensemble-uncertainty double blindness."""

from .core import (  # noqa: F401
    anova,
    auroc,
    best_stacking,
    blind_spot_rate,
    disagreement,
    effective_models,
    fold_swing_tensor,
    fold_variance_stacked,
    grand_mean,
    interval_stats,
    scaffold_dataset,
    shared_bias_tensor,
    shrinkage_router,
    simplex_grid,
    uniform_weights,
)

__version__ = "0.1.0"
