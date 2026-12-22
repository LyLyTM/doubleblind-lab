"""Benchmark tables for doubleblind-lab (exact Fraction arithmetic).

Run:  python3 benchmarks/benchmark.py
"""

import random
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from doubleblind.core import (  # noqa: E402
    anova, auroc, best_stacking, blind_spot_rate, dataset_mse, disagreement,
    effective_models, error_labels, fold_swing_tensor, fold_variance_stacked,
    grand_mean, interval_stats, mean_disagreement, mean_fold_variance,
    mean_within, scaffold_dataset, shared_bias_tensor, shrinkage_router,
    simplex_grid, single_model_mse, uniform_weights,
)

UNI = uniform_weights(3)


def fmt(x, digits=4):
    return f"{float(x):.{digits}f}"


def table1_shared_bias():
    print("== 1. Blindness 1: shared bias (disagreement vs squared error) ==")
    print(f"{'bias':>6} {'disagreement':>13} {'total var':>10} {'sq. error':>10}")
    for bias in [F(0), F(1, 4), F(1, 2), F(1), F(2), F(4)]:
        p = shared_bias_tensor(F(0), bias)
        print(f"{fmt(bias,2):>6} {fmt(disagreement(p)):>13} "
              f"{fmt(anova(p)['total']):>10} {fmt(grand_mean(p)**2):>10}")
    print("spread=1/2 fixed, bias varies: disagreement stays 1/6")
    for bias in [F(0), F(1), F(3)]:
        p = shared_bias_tensor(F(0), bias, spread=F(1, 2))
        print(f"  bias={fmt(bias,1)} disagreement={fmt(disagreement(p))} "
              f"sq.error={fmt(grand_mean(p)**2)}")


def table2_fold_cancellation():
    print("\n== 2. Blindness 2: fold cancellation after stacking ==")
    print(f"{'swing':>6} {'within (per-model)':>19} "
          f"{'stacked fold var opp.':>22} {'same-sign':>10}")
    for swing in [F(1, 4), F(1, 2), F(1), F(2)]:
        opp = fold_swing_tensor(F(0), swing, signs=(1, -1, 0))
        same = fold_swing_tensor(F(0), swing, signs=(1, 1, 1))
        print(f"{fmt(swing,2):>6} {fmt(anova(opp)['within']):>19} "
              f"{fmt(fold_variance_stacked(opp, UNI)):>22} "
              f"{fmt(fold_variance_stacked(same, UNI)):>10}")


def table3_anova_shift():
    print("\n== 3. ANOVA components: train vs scaffold-shifted test ==")
    train = scaffold_dataset(bias=F(0), swing=F(1, 8))
    test = scaffold_dataset(bias=F(1, 2), swing=F(1, 2))
    for name, data in [("train", train), ("test ", test)]:
        print(f"{name}: MSE(uni)={fmt(dataset_mse(data, UNI),6)} "
              f"disagreement={fmt(mean_disagreement(data),6)} "
              f"within={fmt(mean_within(data),6)} "
              f"stacked fold var={fmt(mean_fold_variance(data, UNI),6)}")
    print("disagreement is identical under pure bias shift; within grows "
          f"{fmt(mean_within(test)/mean_within(train),1)}x with swing")


def table4_stacking_vs_uniform():
    print("\n== 4. Stacking (grid oracle 1/24) vs uniform vs best single ==")
    train = scaffold_dataset(bias=F(0), swing=F(1, 8))
    test = scaffold_dataset(bias=F(1, 2), swing=F(1, 2))
    w = best_stacking(train, step=F(1, 24))
    print(f"stacking weights {[str(x) for x in w]} "
          f"effective models {fmt(effective_models(w),2)}")
    for name, weights in [("uniform", UNI), ("stacking", w)]:
        print(f"  {name:>9}: train MSE {fmt(dataset_mse(train, weights),6)}"
              f"  test MSE {fmt(dataset_mse(test, weights),6)}")
    for m in range(3):
        print(f"  single {m} : train MSE {fmt(single_model_mse(train, m),6)}"
              f"  test MSE {fmt(single_model_mse(test, m),6)}")


def table5_fold_penalty():
    print("\n== 5. Fold-sensitivity penalty lambda (SCADA-style) ==")
    train = scaffold_dataset(bias=F(0), swing=F(1, 8))
    test = scaffold_dataset(bias=F(1, 2), swing=F(1, 2))
    print(f"{'lambda':>7} {'weights':>22} {'eff.':>6} "
          f"{'train MSE':>10} {'test MSE':>10} {'test fold var':>14}")
    for lam in [F(0), F(1), F(4), F(16), F(64)]:
        w = best_stacking(train, step=F(1, 24), lam=lam)
        ws = ",".join(str(x) for x in w)
        print(f"{fmt(lam,0):>7} {ws:>22} {fmt(effective_models(w),2):>6} "
              f"{fmt(dataset_mse(train, w),6):>10} "
              f"{fmt(dataset_mse(test, w),6):>10} "
              f"{fmt(mean_fold_variance(test, w),6):>14}")
    print(f"uniform test MSE {fmt(dataset_mse(test, UNI),6)} (still best: "
          "penalty only partly undoes stacking overfit)")


def table6_auroc_contamination():
    print("\n== 6. AUROC of disagreement vs blind contamination ==")
    clean = [(F(0), shared_bias_tensor(F(0), F(i, 8), spread=F(i, 4)))
             for i in range(1, 9)]
    print(f"{'blind k':>8} {'blind frac':>11} {'AUROC':>8} {'blind-spot rate':>16}")
    for k in [0, 2, 4, 6, 8, 12]:
        data = clean + [(F(0), shared_bias_tensor(F(0), F(2)))] * k
        labels = error_labels(data, UNI, F(1, 4))
        scores = [disagreement(p) for _, p in data]
        print(f"{k:>8} {fmt(F(k, 8 + k),3):>11} {fmt(auroc(scores, labels),3):>8} "
              f"{fmt(blind_spot_rate(data, UNI, F(1, 100), F(1, 4)),3):>16}")


def table7_intervals():
    print("\n== 7. Min-max interval under bias shift (alpha=1/5) ==")
    for bias in [F(0), F(1, 2), F(1)]:
        data = scaffold_dataset(bias=bias, swing=F(1, 8))
        print(f"bias={fmt(bias,1)}:")
        for widen in [F(1), F(3, 2), F(2), F(3)]:
            s = interval_stats(data, widen=widen)
            print(f"  widen {fmt(widen,1)}: coverage {fmt(s['coverage'],3)} "
                  f"width {fmt(s['width'],3)} interval score {fmt(s['score'],3)}")


def table8_parsimony_and_census():
    print("\n== 8. Parsimony frontier + random census ==")
    train = scaffold_dataset(bias=F(0), swing=F(1, 8))
    grid = simplex_grid(3, F(1, 24))
    for cap in [F(1), F(3, 2), F(2), F(5, 2), F(3)]:
        cand = [dataset_mse(train, w) for w in grid
                if effective_models(w) <= cap]
        print(f"  effective models <= {fmt(cap,1)}: best train MSE "
              f"{fmt(min(cand),6)} over {len(cand)} weight vectors")
    rng = random.Random(7)
    max_resid, blind, total, gains = F(0), 0, 0, []
    for _ in range(60):
        data = []
        for _ in range(16):
            y = F(rng.randint(-8, 8), 4)
            bias = F(rng.randint(-4, 4), 4)
            rows = tuple(tuple(y + bias + F(rng.randint(-4, 4), 8)
                               for _ in range(4)) for _ in range(3))
            data.append((y, rows))
            max_resid = max(max_resid, abs(anova(rows)["resid"]))
            total += 1
            if disagreement(rows) <= F(1, 100) and \
                    (grand_mean(rows) - y) ** 2 > F(1, 4):
                blind += 1
        w = best_stacking(data, step=F(1, 12))
        gains.append(dataset_mse(data, UNI) - dataset_mse(data, w))
    gains.sort()
    print(f"census 60 datasets x 16 samples: max ANOVA residual {max_resid}, "
          f"blind spots {blind}/{total} ({fmt(F(blind, total),3)})")
    print(f"stacking gain over uniform on own train: min {fmt(gains[0],6)}, "
          f"median {fmt(gains[30],6)}, max {fmt(gains[-1],6)}")


if __name__ == "__main__":
    table1_shared_bias()
    table2_fold_cancellation()
    table3_anova_shift()
    table4_stacking_vs_uniform()
    table5_fold_penalty()
    table6_auroc_contamination()
    table7_intervals()
    table8_parsimony_and_census()
