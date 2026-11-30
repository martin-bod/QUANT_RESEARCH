import numpy as np
import pytest

import quant_research.portfolio.hedging as hedging


@pytest.fixture
def cb_parameters():
    return {
        "spot": 100.0,
        "maturity": 2.0,
        "steps": 100,
        "coupon_frequency": 2,
    }


@pytest.fixture
def fake_greeks(monkeypatch):
    def fake_convertible_bond_greeks(parameters):
        spot = parameters["spot"]
        maturity = parameters["maturity"]

        return {
            "price": 10.0 + 0.5 * spot + maturity,
            "delta": 0.5,
            "gamma": 0.01,
            "vega": 0.1,
        }

    monkeypatch.setattr(
        hedging,
        "convertible_bond_greeks",
        fake_convertible_bond_greeks,
    )


def test_initial_delta_hedge_is_short_stock(
    cb_parameters, fake_greeks
):
    results, summary = hedging.simulate_dynamic_delta_hedge(
        cb_parameters=cb_parameters,
        spot_path=[100, 105],
        dt_years=0.25,
    )

    assert results.loc[0, "stock_position"] == pytest.approx(-0.5)
    assert summary["number_of_bonds"] == pytest.approx(1.0)


def test_delta_hedge_is_rebalanced(
    cb_parameters, fake_greeks
):
    results, _ = hedging.simulate_dynamic_delta_hedge(
        cb_parameters=cb_parameters,
        spot_path=[100, 105, 110],
        dt_years=0.25,
    )

    assert results.loc[1, "target_stock_position"] == pytest.approx(-0.5)
    assert results.loc[2, "target_stock_position"] == pytest.approx(-0.5)


def test_cb_pnl_is_calculated(
    cb_parameters, fake_greeks
):
    results, _ = hedging.simulate_dynamic_delta_hedge(
        cb_parameters=cb_parameters,
        spot_path=[100, 110],
        dt_years=0.25,
        liquidate_at_end=False,
    )

    assert results.loc[1, "cb_pnl"] == pytest.approx(4.75)


def test_stock_hedge_pnl_is_calculated(
    cb_parameters, fake_greeks
):
    results, _ = hedging.simulate_dynamic_delta_hedge(
        cb_parameters=cb_parameters,
        spot_path=[100, 110],
        dt_years=0.25,
        liquidate_at_end=False,
    )

    assert results.loc[1, "stock_hedge_pnl"] == pytest.approx(-5.0)


def test_delta_hedge_pnl_offsets_delta_component(
    cb_parameters, fake_greeks
):
    results, _ = hedging.simulate_dynamic_delta_hedge(
        cb_parameters=cb_parameters,
        spot_path=[100, 110],
        dt_years=0.25,
        liquidate_at_end=False,
    )

    assert results.loc[1, "cb_pnl"] == pytest.approx(4.75)
    assert results.loc[1, "stock_hedge_pnl"] == pytest.approx(-5.0)
    assert results.loc[1, "net_pnl"] == pytest.approx(-0.25)


def test_transaction_costs_are_deducted(
    cb_parameters, fake_greeks
):
    results, summary = hedging.simulate_dynamic_delta_hedge(
        cb_parameters=cb_parameters,
        spot_path=[100, 110],
        dt_years=0.25,
        transaction_cost_bps=10,
    )

    # Initial hedge: 0.5 * 100 * 0.001 = 0.05
    # Final liquidation: 0.5 * 110 * 0.001 = 0.055
    expected_cost = 0.05 + 0.055

    assert summary["total_transaction_cost"] == pytest.approx(
        expected_cost
    )
    assert summary["total_net_pnl"] < 0.0


def test_borrow_cost_is_deducted(
    cb_parameters, fake_greeks
):
    results, summary = hedging.simulate_dynamic_delta_hedge(
        cb_parameters=cb_parameters,
        spot_path=[100, 100],
        dt_years=0.25,
        stock_borrow_rate=0.04,
        liquidate_at_end=False,
    )

    expected_borrow_cost = 0.5 * 100 * 0.04 * 0.25

    assert summary["total_borrow_cost"] == pytest.approx(
        expected_borrow_cost
    )


def test_multiple_bonds_scale_the_hedge(
    cb_parameters, fake_greeks
):
    results, _ = hedging.simulate_dynamic_delta_hedge(
        cb_parameters=cb_parameters,
        spot_path=[100, 105],
        dt_years=0.25,
        number_of_bonds=10,
        liquidate_at_end=False,
    )

    assert results.loc[0, "stock_position"] == pytest.approx(-5.0)


def test_final_hedge_is_liquidated(
    cb_parameters, fake_greeks
):
    results, _ = hedging.simulate_dynamic_delta_hedge(
        cb_parameters=cb_parameters,
        spot_path=[100, 105],
        dt_years=0.25,
        liquidate_at_end=True,
    )

    assert results.loc[len(results) - 1, "stock_position"] == 0.0


def test_final_hedge_can_be_kept_open(
    cb_parameters, fake_greeks
):
    results, _ = hedging.simulate_dynamic_delta_hedge(
        cb_parameters=cb_parameters,
        spot_path=[100, 105],
        dt_years=0.25,
        liquidate_at_end=False,
    )

    assert results.loc[len(results) - 1, "stock_position"] == pytest.approx(-0.5)


def test_invalid_spot_path_raises_error(
    cb_parameters, fake_greeks
):
    with pytest.raises(ValueError):
        hedging.simulate_dynamic_delta_hedge(
            cb_parameters=cb_parameters,
            spot_path=[100, 0, 105],
            dt_years=0.25,
        )


def test_horizon_cannot_reach_maturity(
    cb_parameters, fake_greeks
):
    with pytest.raises(ValueError):
        hedging.simulate_dynamic_delta_hedge(
            cb_parameters=cb_parameters,
            spot_path=[100, 105, 110],
            dt_years=1.0,
        )


def test_invalid_transaction_cost_raises_error(
    cb_parameters, fake_greeks
):
    with pytest.raises(ValueError):
        hedging.simulate_dynamic_delta_hedge(
            cb_parameters=cb_parameters,
            spot_path=[100, 105],
            dt_years=0.25,
            transaction_cost_bps=-1,
        )


def test_invalid_number_of_bonds_raises_error(
    cb_parameters, fake_greeks
):
    with pytest.raises(ValueError):
        hedging.simulate_dynamic_delta_hedge(
            cb_parameters=cb_parameters,
            spot_path=[100, 105],
            dt_years=0.25,
            number_of_bonds=0,
        )


def test_summary_matches_dataframe(
    cb_parameters, fake_greeks
):
    results, summary = hedging.simulate_dynamic_delta_hedge(
        cb_parameters=cb_parameters,
        spot_path=[100, 105, 110],
        dt_years=0.25,
    )

    assert summary["total_cb_pnl"] == pytest.approx(
        results["cb_pnl"].sum()
    )
    assert summary["total_stock_hedge_pnl"] == pytest.approx(
        results["stock_hedge_pnl"].sum()
    )
    assert summary["total_net_pnl"] == pytest.approx(
        results["net_pnl"].sum()
    )


def test_result_contains_expected_columns(
    cb_parameters, fake_greeks
):
    results, _ = hedging.simulate_dynamic_delta_hedge(
        cb_parameters=cb_parameters,
        spot_path=[100, 105],
        dt_years=0.25,
    )

    expected_columns = {
        "spot",
        "cb_price",
        "delta_per_bond",
        "stock_position",
        "cb_pnl",
        "stock_hedge_pnl",
        "transaction_cost",
        "borrow_cost",
        "net_pnl",
        "cumulative_net_pnl",
    }

    assert expected_columns.issubset(results.columns)
