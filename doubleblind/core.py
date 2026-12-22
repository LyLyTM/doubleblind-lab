"""Exact rational model of ensemble-uncertainty "double blindness".

Reconstruction note
-------------------
This lab is inspired by the abstract of arXiv:2612.34657, "Double Blindness
and Parsimony in Heterogeneous Molecular Ensembles under Scaffold Shift"
(Li et al., submitted 2026-12-21).  Only the abstract was read, so the model
below is an explicit, self-contained reconstruction, not the paper's method:

* A prediction tensor ``p[m][f]`` holds model ``m`` trained on fold ``f``.
* Uncertainty is usually read off disagreement: variance across models
  and/or folds.  Two failure modes ("blindness") are studied exactly:

  1. Shared bias: every model agrees (disagreement 0) yet all are wrong by
     the same amount, so disagreement-based uncertainty is blind.
  2. Fold cancellation: after convex stacking, fold-to-fold variance of
     the stacked prediction can vanish even when every single model swings
     wildly across folds, if the swings have opposite signs.

* The three-component ANOVA decomposition of the tensor variance is exact
  (law of total variance) and is computed with ``Fraction`` throughout.
* Stacking weights are searched on a rational simplex grid (an oracle for
  the grid), with an optional fold-sensitivity penalty in the spirit of
  the abstract's SCADA; a one-parameter shrinkage router is the baseline.

Everything is exact rational arithmetic (standard library only), so every
identity in the tests holds with residual exactly zero.
"""

from fractions import Fraction
from itertools import product

F = Fraction


# --------------------------------------------------------------------------
# basic exact statistics
# --------------------------------------------------------------------------

def mean(xs):
    xs = list(xs)
    if not xs:
        raise ValueError("mean of empty sequence")
    return sum(xs, F(0)) / len(xs)


def var(xs):
    """Population variance, exact."""
    xs = list(xs)
    mu = mean(xs)
    return mean([(x - mu) ** 2 for x in xs])


def mse(preds, ys):
    preds, ys = list(preds), list(ys)
    if len(preds) != len(ys) or not preds:
        raise ValueError("mse needs equally many non-empty preds/ys")
    return mean([(p - y) ** 2 for p, y in zip(preds, ys)])


# --------------------------------------------------------------------------
# prediction tensor: p[m][f]
# --------------------------------------------------------------------------

def check_tensor(p):
    if not p or not p[0]:
        raise ValueError("tensor must be non-empty")
    width = len(p[0])
    if any(len(row) != width for row in p):
        raise ValueError("tensor rows must share one width")
    return len(p), width


def model_means(p):
    check_tensor(p)
    return [mean(row) for row in p]


def fold_means(p):
    m, f = check_tensor(p)
    return [mean([p[i][j] for i in range(m)]) for j in range(f)]


def grand_mean(p):
    check_tensor(p)
    return mean([x for row in p for x in row])


def anova(p):
    """Exact three-component decomposition of tensor variance.

    Returns dict with
      total   = Var over all m*f entries
      between = Var_m(mean_f p[m][f])          (model disagreement)
      within  = mean_m Var_f(p[m][f])          (fold instability)
      fold    = Var_f(mean_m p[m][f])          (fold effect on the mean)
      resid   = total - between - within       (exactly 0)
    """
    check_tensor(p)
    total = var([x for row in p for x in row])
    between = var(model_means(p))
    within = mean([var(row) for row in p])
    fold = var(fold_means(p))
    return {
        "total": total,
        "between": between,
        "within": within,
        "fold": fold,
        "resid": total - between - within,
    }


def disagreement(p):
    """The usual uncertainty proxy: variance across model means."""
    return var(model_means(p))


def stacked_per_fold(p, w):
    """Stacked prediction for each fold: s[f] = sum_m w[m] * p[m][f]."""
    m, f = check_tensor(p)
    if len(w) != m:
        raise ValueError("weights must match model count")
    return [sum((w[i] * p[i][j] for i in range(m)), F(0)) for j in range(f)]


def stacked(p, w):
    return mean(stacked_per_fold(p, w))


def fold_variance_stacked(p, w):
    return var(stacked_per_fold(p, w))


def effective_models(w):
    """Participation ratio 1/sum(w^2): 1 for a single model, m for uniform."""
    return F(1) / sum((x * x for x in w), F(0))


# --------------------------------------------------------------------------
# datasets: list of (y, tensor)
# --------------------------------------------------------------------------

def ensemble_preds(data, w=None):
    if w is None:
        return [grand_mean(p) for _, p in data]
    return [stacked(p, w) for _, p in data]


def dataset_mse(data, w=None):
    return mse(ensemble_preds(data, w), [y for y, _ in data])


def single_model_mse(data, m):
    return mse([model_means(p)[m] for _, p in data], [y for y, _ in data])


def mean_disagreement(data):
    return mean([disagreement(p) for _, p in data])


def mean_fold_variance(data, w):
    return mean([fold_variance_stacked(p, w) for _, p in data])


def mean_within(data):
    return mean([anova(p)["within"] for _, p in data])


# --------------------------------------------------------------------------
# stacking: rational simplex grid oracle + fold-sensitivity penalty
# --------------------------------------------------------------------------

def simplex_grid(m, step):
    """All weight vectors on the simplex with denominator 1/step.

    ``step`` is a Fraction like 1/20; weights are multiples of it summing
    to exactly 1.  Count is C(1/step + m - 1, m - 1).
    """
    n = F(1) / step
    if n.denominator != 1:
        raise ValueError("step must be 1/k for integer k")
    n = int(n)
    out = []
    for combo in product(range(n + 1), repeat=m - 1):
        rest = n - sum(combo)
        if rest < 0:
            continue
        out.append(tuple(F(c) * step for c in combo) + (F(rest) * step,))
    return out


def stacking_objective(data, w, lam=F(0)):
    """MSE + lam * mean fold variance of the stacked prediction."""
    return dataset_mse(data, w) + lam * mean_fold_variance(data, w)


def best_stacking(data, step=F(1, 20), lam=F(0)):
    """Grid-oracle stacking weights (ties broken by larger effective count,
    then lexicographically, so the result is deterministic)."""
    m = check_tensor(data[0][1])[0]
    best_w, best_key = None, None
    for w in simplex_grid(m, step):
        key = (stacking_objective(data, w, lam), -effective_models(w), w)
        if best_key is None or key < best_key:
            best_w, best_key = w, key
    return best_w


def uniform_weights(m):
    return tuple(F(1, m) for _ in range(m))


def shrinkage_router(data, alpha):
    """One-parameter router: alpha*uniform + (1-alpha)*best single model
    (best single chosen on the same data).  alpha=1 is uniform averaging,
    alpha=0 is pure model selection."""
    m = check_tensor(data[0][1])[0]
    best = min(range(m), key=lambda i: (single_model_mse(data, i), i))
    w = [alpha / m] * m
    w[best] += (1 - alpha)
    return tuple(w)


# --------------------------------------------------------------------------
# uncertainty quality: AUROC and interval score, exact
# --------------------------------------------------------------------------

def auroc(scores, labels):
    """Exact AUROC of score predicting label 1 (ties count 1/2)."""
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        raise ValueError("auroc needs both classes")
    wins = F(0)
    for a in pos:
        for b in neg:
            wins += 1 if a > b else (F(1, 2) if a == b else 0)
    return wins / (len(pos) * len(neg))


def error_labels(data, w, threshold):
    """1 when squared error of the (stacked) ensemble exceeds threshold."""
    return [1 if (stacked(p, w) - y) ** 2 > threshold else 0
            for y, p in data]


def interval_score(lo, hi, y, alpha):
    """Winkler interval score for a (1-alpha) interval; lower is better."""
    score = hi - lo
    if y < lo:
        score += (2 / alpha) * (lo - y)
    elif y > hi:
        score += (2 / alpha) * (y - hi)
    return score


def minmax_interval(p, widen=F(1)):
    """[min, max] of all tensor entries, widened around the grand mean by
    the rational factor ``widen`` (widen=1 is the raw range)."""
    flat = [x for row in p for x in row]
    mu = mean(flat)
    return mu + widen * (min(flat) - mu), mu + widen * (max(flat) - mu)


def interval_stats(data, widen=F(1), alpha=F(1, 5)):
    scores, widths, covered = [], [], 0
    for y, p in data:
        lo, hi = minmax_interval(p, widen)
        scores.append(interval_score(lo, hi, y, alpha))
        widths.append(hi - lo)
        covered += 1 if lo <= y <= hi else 0
    return {
        "score": mean(scores),
        "width": mean(widths),
        "coverage": F(covered, len(data)),
    }


def blind_spot_rate(data, w, var_threshold, err_threshold):
    """Fraction of samples that look certain (disagreement <= threshold)
    yet are badly wrong (squared error > err_threshold)."""
    hits = sum(
        1 for y, p in data
        if disagreement(p) <= var_threshold
        and (stacked(p, w) - y) ** 2 > err_threshold
    )
    return F(hits, len(data))


# --------------------------------------------------------------------------
# deterministic scenario builders (all rational)
# --------------------------------------------------------------------------

def shared_bias_tensor(y, bias, spread=F(0), models=3, folds=4):
    """Every model is shifted by the same bias; optional symmetric spread
    keeps disagreement > 0 while the mean stays y + bias."""
    offsets = [spread * (F(i) - F(models - 1, 2)) for i in range(models)]
    return tuple(
        tuple(y + bias + offsets[m] for _ in range(folds))
        for m in range(models)
    )


def fold_swing_tensor(y, swing, signs=(1, -1, 0), folds=4):
    """Model m alternates y + signs[m]*swing, y - signs[m]*swing across
    folds.  Opposite signs cancel exactly under uniform stacking."""
    rows = []
    for s in signs:
        rows.append(tuple(
            y + s * swing if j % 2 == 0 else y - s * swing
            for j in range(folds)
        ))
    return tuple(rows)


def scaffold_dataset(n=24, bias=F(0), swing=F(1, 4), idio=F(1, 8),
                     fold_signs=(1, -1, 1)):
    """Deterministic pseudo-scaffold dataset: y cycles over a rational grid,
    each model has a fixed idiosyncratic offset plus shared bias, and fold
    swings with per-model signs.  ``bias``/``swing`` model the shift."""
    offsets = [idio, -idio, F(0)]
    data = []
    for i in range(n):
        y = F((i * 7) % 11 - 5, 4)          # deterministic spread in [-5/4, 5/4]
        rows = []
        for m in range(3):
            row = []
            for j in range(4):
                fold_term = fold_signs[m] * swing if j % 2 == 0 \
                    else -fold_signs[m] * swing
                wobble = F(((i + 1) * (m + 2) * (j + 3)) % 5 - 2, 16)
                row.append(y + bias + offsets[m] + fold_term + wobble)
            rows.append(tuple(row))
        data.append((y, tuple(rows)))
    return data
