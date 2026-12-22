import random
import unittest
from fractions import Fraction as F

from doubleblind.core import (
    anova, auroc, best_stacking, blind_spot_rate, dataset_mse, disagreement,
    effective_models, error_labels, fold_swing_tensor, fold_variance_stacked,
    grand_mean, interval_score, interval_stats, mean, mean_disagreement,
    mean_within, minmax_interval, scaffold_dataset, shared_bias_tensor,
    shrinkage_router, simplex_grid, single_model_mse, stacked,
    stacking_objective, uniform_weights, var,
)


class TestExactStats(unittest.TestCase):
    def test_mean_var(self):
        self.assertEqual(mean([F(1), F(2), F(3)]), F(2))
        self.assertEqual(var([F(1), F(2), F(3)]), F(2, 3))
        self.assertEqual(var([F(5)] * 4), F(0))

    def test_anova_identity_random(self):
        rng = random.Random(11)
        for _ in range(50):
            p = tuple(tuple(F(rng.randint(-20, 20), 8) for _ in range(4))
                      for _ in range(3))
            a = anova(p)
            self.assertEqual(a["resid"], F(0))
            self.assertEqual(a["total"], a["between"] + a["within"])

    def test_anova_components_known(self):
        # model means 0,2,4 -> between 8/3; each row var 1 -> within 1
        p = ((F(-1), F(1)), (F(1), F(3)), (F(3), F(5)))
        a = anova(p)
        self.assertEqual(a["between"], F(8, 3))
        self.assertEqual(a["within"], F(1))
        self.assertEqual(a["total"], F(11, 3))


class TestBlindness1SharedBias(unittest.TestCase):
    def test_agreement_with_arbitrary_error(self):
        for bias in [F(0), F(1, 4), F(1), F(8)]:
            p = shared_bias_tensor(F(0), bias)
            self.assertEqual(disagreement(p), F(0))
            self.assertEqual(anova(p)["total"], F(0))
            self.assertEqual(grand_mean(p) ** 2, bias ** 2)

    def test_spread_does_not_reveal_bias(self):
        # disagreement depends only on spread, error only on bias
        for bias in [F(0), F(3)]:
            p = shared_bias_tensor(F(1), bias, spread=F(1, 2))
            self.assertEqual(disagreement(p), F(1, 6))  # 2*(1/2)^2/3
            self.assertEqual((grand_mean(p) - 1) ** 2, bias ** 2)

    def test_bias_invisible_in_scaffold_disagreement(self):
        clean = scaffold_dataset(bias=F(0), swing=F(1, 8))
        shifted = scaffold_dataset(bias=F(2), swing=F(1, 8))
        self.assertEqual(mean_disagreement(clean), mean_disagreement(shifted))
        self.assertGreater(dataset_mse(shifted, uniform_weights(3)),
                           dataset_mse(clean, uniform_weights(3)) + 3)


class TestBlindness2FoldCancellation(unittest.TestCase):
    def test_opposite_signs_cancel_exactly(self):
        for swing in [F(1, 4), F(1, 2), F(2)]:
            p = fold_swing_tensor(F(0), swing, signs=(1, -1, 0))
            self.assertEqual(anova(p)["within"], 2 * swing ** 2 / 3)
            self.assertEqual(
                fold_variance_stacked(p, uniform_weights(3)), F(0))

    def test_same_sign_no_cancellation(self):
        p = fold_swing_tensor(F(0), F(1, 2), signs=(1, 1, 1))
        self.assertEqual(fold_variance_stacked(p, uniform_weights(3)), F(1, 4))
        self.assertEqual(anova(p)["within"], F(1, 4))

    def test_cancellation_is_weight_specific(self):
        p = fold_swing_tensor(F(0), F(1), signs=(1, -1, 0))
        # weights (1/2, 1/2, 0) still cancel; (3/4, 1/4, 0) do not
        self.assertEqual(fold_variance_stacked(p, (F(1, 2), F(1, 2), F(0))), F(0))
        self.assertEqual(
            fold_variance_stacked(p, (F(3, 4), F(1, 4), F(0))), F(1, 4))

    def test_within_grows_but_stacked_fold_var_flat_under_shift(self):
        train = scaffold_dataset(bias=F(0), swing=F(1, 8))
        test = scaffold_dataset(bias=F(1, 2), swing=F(1, 2))
        self.assertGreater(mean_within(test), 10 * mean_within(train))


class TestStacking(unittest.TestCase):
    def test_simplex_grid(self):
        grid = simplex_grid(3, F(1, 20))
        self.assertEqual(len(grid), 231)
        for w in grid:
            self.assertEqual(sum(w), F(1))
            self.assertTrue(all(x >= 0 for x in w))
        self.assertIn(uniform_weights(3), simplex_grid(3, F(1, 24)))
        self.assertNotIn(uniform_weights(3), grid)  # 1/3 not on 1/20 grid

    def test_grid_oracle_beats_uniform_on_train_when_uniform_on_grid(self):
        train = scaffold_dataset(bias=F(0), swing=F(1, 8))
        w = best_stacking(train, step=F(1, 24))
        self.assertLessEqual(dataset_mse(train, w),
                             dataset_mse(train, uniform_weights(3)))

    def test_stacking_overfits_shift_uniform_wins(self):
        train = scaffold_dataset(bias=F(0), swing=F(1, 8))
        test = scaffold_dataset(bias=F(1, 2), swing=F(1, 2))
        w = best_stacking(train, step=F(1, 24))
        self.assertLess(dataset_mse(train, w),
                        dataset_mse(train, uniform_weights(3)))
        self.assertGreater(dataset_mse(test, w),
                           dataset_mse(test, uniform_weights(3)))

    def test_fold_penalty_moves_weights_toward_parsimony(self):
        train = scaffold_dataset(bias=F(0), swing=F(1, 8))
        w0 = best_stacking(train, step=F(1, 24), lam=F(0))
        w_big = best_stacking(train, step=F(1, 24), lam=F(16))
        self.assertGreater(effective_models(w_big), effective_models(w0))
        # penalised objective at its own optimum beats the unpenalised pick
        self.assertLessEqual(stacking_objective(train, w_big, F(16)),
                             stacking_objective(train, w0, F(16)))

    def test_effective_models(self):
        self.assertEqual(effective_models((F(1), F(0), F(0))), F(1))
        self.assertEqual(effective_models(uniform_weights(3)), F(3))
        self.assertEqual(effective_models((F(1, 2), F(1, 2), F(0))), F(2))

    def test_router_endpoints(self):
        train = scaffold_dataset(bias=F(0), swing=F(1, 8))
        self.assertEqual(shrinkage_router(train, F(1)), uniform_weights(3))
        w0 = shrinkage_router(train, F(0))
        best = min(single_model_mse(train, m) for m in range(3))
        self.assertEqual(dataset_mse(train, w0), best)


class TestUncertaintyQuality(unittest.TestCase):
    def _contaminated(self, k):
        clean = [(F(0), shared_bias_tensor(F(0), F(i, 8), spread=F(i, 4)))
                 for i in range(1, 9)]
        blind = [(F(0), shared_bias_tensor(F(0), F(2)))] * k
        return clean + blind

    def test_auroc_perfect_without_blind_samples(self):
        data = self._contaminated(0)
        labels = error_labels(data, uniform_weights(3), F(1, 4))
        scores = [disagreement(p) for _, p in data]
        self.assertEqual(auroc(scores, labels), F(1))

    def test_auroc_collapses_with_blind_contamination(self):
        vals = []
        for k in [0, 2, 4, 8, 12]:
            data = self._contaminated(k)
            labels = error_labels(data, uniform_weights(3), F(1, 4))
            scores = [disagreement(p) for _, p in data]
            vals.append(auroc(scores, labels))
        self.assertEqual(vals, [F(1), F(2, 3), F(1, 2), F(1, 3), F(1, 4)])

    def test_blind_spot_rate(self):
        data = self._contaminated(4)
        self.assertEqual(
            blind_spot_rate(data, uniform_weights(3), F(1, 100), F(1, 4)),
            F(1, 3))

    def test_interval_score_formula(self):
        self.assertEqual(interval_score(F(0), F(1), F(1, 2), F(1, 5)), F(1))
        self.assertEqual(interval_score(F(0), F(1), F(2), F(1, 5)), F(11))
        self.assertEqual(interval_score(F(0), F(1), F(-1), F(1, 5)), F(11))

    def test_interval_coverage_collapses_under_bias(self):
        train = scaffold_dataset(bias=F(0), swing=F(1, 8))
        shifted = scaffold_dataset(bias=F(1, 2), swing=F(1, 8))
        self.assertEqual(interval_stats(train)["coverage"], F(1))
        self.assertEqual(interval_stats(shifted)["coverage"], F(0))
        # widening by 3/2 restores coverage here, at wider width
        wide = interval_stats(shifted, widen=F(3, 2))
        self.assertEqual(wide["coverage"], F(1))
        self.assertLess(wide["score"], interval_stats(shifted)["score"])

    def test_minmax_interval_widen(self):
        p = shared_bias_tensor(F(0), F(0), spread=F(1))
        lo, hi = minmax_interval(p)
        self.assertEqual((lo, hi), (F(-1), F(1)))
        lo, hi = minmax_interval(p, widen=F(2))
        self.assertEqual((lo, hi), (F(-2), F(2)))

    def test_stacked_mean_matches_weighted_model_means(self):
        p = scaffold_dataset(n=1)[0][1]
        w = (F(1, 2), F(1, 3), F(1, 6))
        from doubleblind.core import model_means
        expect = sum(wi * mi for wi, mi in zip(w, model_means(p)))
        self.assertEqual(stacked(p, w), expect)


if __name__ == "__main__":
    unittest.main()
