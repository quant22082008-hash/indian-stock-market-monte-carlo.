import unittest

import numpy as np
import pandas as pd

from engine.monte_carlo import run_monte_carlo


class RunMonteCarloTests(unittest.TestCase):
    def test_returns_expected_gbm_paths_and_shape(self) -> None:
        initial_price = 100.0
        annual_return = 0.08
        annual_volatility = 0.2
        days = 4
        simulations = 3
        trading_days = 252
        seed = 12

        result = run_monte_carlo(
            initial_price=initial_price,
            annual_return=annual_return,
            annual_volatility=annual_volatility,
            days=days,
            simulations=simulations,
            trading_days=trading_days,
            seed=seed,
        )

        dt = 1 / trading_days
        random_values = np.random.default_rng(seed).standard_normal(
            (days, simulations)
        )
        log_returns = (
            annual_return - 0.5 * annual_volatility**2
        ) * dt + annual_volatility * np.sqrt(dt) * random_values
        expected = np.vstack(
            (
                np.full(simulations, initial_price),
                initial_price * np.cumprod(np.exp(log_returns), axis=0),
            )
        )

        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(result.shape, (days + 1, simulations))
        np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-12)

    def test_integer_seed_is_reproducible(self) -> None:
        arguments = {
            "initial_price": 2500.0,
            "annual_return": 0.12,
            "annual_volatility": 0.25,
            "days": 20,
            "simulations": 100,
            "seed": 42,
        }

        first = run_monte_carlo(**arguments)
        second = run_monte_carlo(**arguments)

        pd.testing.assert_frame_equal(first, second)

    def test_zero_volatility_has_deterministic_drift(self) -> None:
        result = run_monte_carlo(
            initial_price=100.0,
            annual_return=0.1,
            annual_volatility=0.0,
            days=4,
            simulations=2,
            trading_days=2,
            seed=5,
        )
        expected = 100.0 * np.exp(0.1 * np.arange(5) / 2)

        np.testing.assert_allclose(
            result.to_numpy(),
            np.repeat(expected[:, None], repeats=2, axis=1),
        )

    def test_rejects_non_finite_or_out_of_domain_financial_inputs(self) -> None:
        invalid_arguments = (
            {"initial_price": 0.0},
            {"initial_price": float("inf")},
            {"annual_return": float("nan")},
            {"annual_volatility": -0.1},
            {"annual_volatility": float("inf")},
        )

        for invalid in invalid_arguments:
            arguments = {
                "initial_price": 100.0,
                "annual_return": 0.05,
                "annual_volatility": 0.2,
                **invalid,
            }
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                run_monte_carlo(**arguments)

    def test_rejects_non_positive_or_non_integer_counts(self) -> None:
        for name, value in (
            ("days", 0),
            ("days", 1.5),
            ("simulations", -1),
            ("simulations", True),
            ("trading_days", 0),
            ("trading_days", 252.5),
        ):
            arguments = {
                "initial_price": 100.0,
                "annual_return": 0.05,
                "annual_volatility": 0.2,
                name: value,
            }
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                run_monte_carlo(**arguments)

    def test_rejects_prices_outside_float64_range(self) -> None:
        for annual_return in (1000.0, -10000.0):
            with self.subTest(annual_return=annual_return):
                with self.assertRaises(FloatingPointError):
                    run_monte_carlo(
                        initial_price=100.0,
                        annual_return=annual_return,
                        annual_volatility=0.0,
                        days=1,
                        simulations=1,
                        trading_days=1,
                        seed=1,
                    )

    def test_preserves_representable_subnormal_prices(self) -> None:
        result = run_monte_carlo(
            initial_price=1e-320,
            annual_return=0.0,
            annual_volatility=0.0,
            days=1,
            simulations=1,
            trading_days=1,
            seed=1,
        )

        self.assertGreater(result.iloc[-1, 0], 0.0)


if __name__ == "__main__":
    unittest.main()
