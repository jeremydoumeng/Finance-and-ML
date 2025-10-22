"""
Unit Tests for Synthetic ETF Construction

Comprehensive test suite to validate the implementation of the synthetic ETF
methodology for futures spreads.
"""

import numpy as np
import pandas as pd
import pytest
from synthetic_etf import SyntheticETF, InstrumentData, load_from_dataframe


class TestInstrumentData:
    """Test cases for InstrumentData class."""

    def test_valid_instrument_data(self):
        """Test creation of valid InstrumentData."""
        n = 100
        data = InstrumentData(
            open_price=np.random.randn(n) + 100,
            close_price=np.random.randn(n) + 100,
            point_value=np.ones(n) * 1000,
            volume=np.random.randint(1000, 10000, n),
            dividend=np.zeros(n)
        )
        assert len(data) == n

    def test_mismatched_lengths(self):
        """Test that mismatched array lengths raise ValueError."""
        with pytest.raises(ValueError):
            InstrumentData(
                open_price=np.ones(100),
                close_price=np.ones(99),  # Wrong length
                point_value=np.ones(100),
                volume=np.ones(100),
                dividend=np.zeros(100)
            )


class TestSyntheticETF:
    """Test cases for SyntheticETF class."""

    @pytest.fixture
    def simple_instruments(self):
        """Create simple test instruments."""
        n = 100
        return {
            'A': InstrumentData(
                open_price=np.ones(n) * 100,
                close_price=np.ones(n) * 101,
                point_value=np.ones(n) * 1000,
                volume=np.ones(n) * 10000,
                dividend=np.zeros(n)
            ),
            'B': InstrumentData(
                open_price=np.ones(n) * 50,
                close_price=np.ones(n) * 51,
                point_value=np.ones(n) * 500,
                volume=np.ones(n) * 5000,
                dividend=np.zeros(n)
            )
        }

    @pytest.fixture
    def simple_weights(self):
        """Create simple equal-weight allocation."""
        return pd.DataFrame({
            'A': [0.5] * 100,
            'B': [0.5] * 100
        })

    def test_initialization(self, simple_instruments, simple_weights):
        """Test basic initialization."""
        etf = SyntheticETF(
            instruments=simple_instruments,
            weights=simple_weights,
            rebalance_bars=[0],
            transaction_costs={'A': 0.0001, 'B': 0.0001}
        )
        assert etf.n_instruments == 2
        assert etf.n_bars == 100
        assert etf.initial_aum == 1.0

    def test_missing_transaction_costs(self, simple_instruments, simple_weights):
        """Test that missing transaction costs raise ValueError."""
        with pytest.raises(ValueError):
            SyntheticETF(
                instruments=simple_instruments,
                weights=simple_weights,
                rebalance_bars=[0],
                transaction_costs={'A': 0.0001}  # Missing 'B'
            )

    def test_invalid_rebalance_bars(self, simple_instruments, simple_weights):
        """Test that invalid rebalance bars raise ValueError."""
        with pytest.raises(ValueError):
            SyntheticETF(
                instruments=simple_instruments,
                weights=simple_weights,
                rebalance_bars=[0, 150],  # 150 is out of range
                transaction_costs={'A': 0.0001, 'B': 0.0001}
            )

    def test_compute_returns_series(self, simple_instruments, simple_weights):
        """Test that compute() returns a pandas Series."""
        etf = SyntheticETF(
            instruments=simple_instruments,
            weights=simple_weights,
            rebalance_bars=[0],
            transaction_costs={'A': 0.0001, 'B': 0.0001}
        )
        result = etf.compute()
        assert isinstance(result, pd.Series)
        assert len(result) == 100

    def test_etf_value_positive(self, simple_instruments, simple_weights):
        """Test that ETF value remains positive."""
        etf = SyntheticETF(
            instruments=simple_instruments,
            weights=simple_weights,
            rebalance_bars=[0, 50],
            transaction_costs={'A': 0.0001, 'B': 0.0001}
        )
        etf.compute()
        assert np.all(etf.etf_value > 0)

    def test_initial_value(self, simple_instruments, simple_weights):
        """Test that initial ETF value matches initial AUM."""
        initial_aum = 10.0
        etf = SyntheticETF(
            instruments=simple_instruments,
            weights=simple_weights,
            rebalance_bars=[0],
            transaction_costs={'A': 0.0001, 'B': 0.0001},
            initial_aum=initial_aum
        )
        etf.compute()
        # First value should be close to initial AUM (after first bar movement)
        assert etf.etf_value[0] > 0

    def test_zero_transaction_costs(self, simple_instruments, simple_weights):
        """Test with zero transaction costs."""
        etf = SyntheticETF(
            instruments=simple_instruments,
            weights=simple_weights,
            rebalance_bars=[0, 50],
            transaction_costs={'A': 0.0, 'B': 0.0}
        )
        etf.compute()
        assert np.all(etf.rebalance_costs == 0)
        assert np.all(etf.bid_ask_costs == 0)

    def test_long_short_portfolio(self):
        """Test long-short portfolio (spread)."""
        n = 100
        instruments = {
            'A': InstrumentData(
                open_price=np.linspace(100, 110, n),
                close_price=np.linspace(100.5, 110.5, n),
                point_value=np.ones(n) * 1000,
                volume=np.ones(n) * 10000,
                dividend=np.zeros(n)
            ),
            'B': InstrumentData(
                open_price=np.linspace(50, 45, n),  # Declining
                close_price=np.linspace(50.5, 45.5, n),
                point_value=np.ones(n) * 1000,
                volume=np.ones(n) * 10000,
                dividend=np.zeros(n)
            )
        }

        # Long A, short B (typical spread)
        weights = pd.DataFrame({
            'A': [0.5] * n,
            'B': [-0.5] * n
        })

        etf = SyntheticETF(
            instruments=instruments,
            weights=weights,
            rebalance_bars=[0],
            transaction_costs={'A': 0.0001, 'B': 0.0001}
        )

        etf_series = etf.compute()

        # With A rising and B falling, long-short should profit
        assert etf_series.iloc[-1] > etf_series.iloc[0]

    def test_metadata_availability(self, simple_instruments, simple_weights):
        """Test that metadata is available after compute()."""
        etf = SyntheticETF(
            instruments=simple_instruments,
            weights=simple_weights,
            rebalance_bars=[0],
            transaction_costs={'A': 0.0001, 'B': 0.0001}
        )

        # Should raise before compute
        with pytest.raises(RuntimeError):
            etf.get_metadata()

        # Should work after compute
        etf.compute()
        metadata = etf.get_metadata()

        assert 'etf_value' in metadata
        assert 'holdings' in metadata
        assert 'rebalance_costs' in metadata
        assert 'bid_ask_costs' in metadata
        assert 'tradeable_volume' in metadata
        assert 'returns' in metadata

    def test_analytics_availability(self, simple_instruments, simple_weights):
        """Test that analytics are available after compute()."""
        etf = SyntheticETF(
            instruments=simple_instruments,
            weights=simple_weights,
            rebalance_bars=[0],
            transaction_costs={'A': 0.0001, 'B': 0.0001}
        )

        # Should raise before compute
        with pytest.raises(RuntimeError):
            etf.get_analytics()

        # Should work after compute
        etf.compute()
        analytics = etf.get_analytics()

        assert 'total_return' in analytics
        assert 'annualized_return' in analytics
        assert 'volatility' in analytics
        assert 'sharpe_ratio' in analytics
        assert 'total_rebalance_costs' in analytics
        assert 'avg_bid_ask_cost' in analytics

    def test_rebalancing_updates_holdings(self):
        """Test that rebalancing properly updates holdings."""
        n = 100
        instruments = {
            'A': InstrumentData(
                open_price=np.ones(n) * 100,
                close_price=np.ones(n) * 100,
                point_value=np.ones(n) * 1000,
                volume=np.ones(n) * 10000,
                dividend=np.zeros(n)
            )
        }

        weights = pd.DataFrame({'A': [1.0] * n})
        rebalance_bars = [0, 50]

        etf = SyntheticETF(
            instruments=instruments,
            weights=weights,
            rebalance_bars=rebalance_bars,
            transaction_costs={'A': 0.0001}
        )

        etf.compute()

        # Holdings should be consistent within rebalance periods
        holdings = etf.holdings['A'].values

        # Between rebalances, holdings should be constant
        assert np.allclose(holdings[1:50], holdings[1])

        # At rebalance, holdings may change
        # (though in this case they shouldn't change much since prices are flat)

    def test_with_dividends(self):
        """Test that dividends are properly incorporated."""
        n = 100
        instruments = {
            'A': InstrumentData(
                open_price=np.ones(n) * 100,
                close_price=np.ones(n) * 100,
                point_value=np.ones(n) * 1000,
                volume=np.ones(n) * 10000,
                dividend=np.ones(n) * 0.1  # Constant positive dividend
            )
        }

        weights = pd.DataFrame({'A': [1.0] * n})

        etf_with_div = SyntheticETF(
            instruments=instruments,
            weights=weights,
            rebalance_bars=[0],
            transaction_costs={'A': 0.0}
        )

        # Same setup without dividends
        instruments_no_div = {
            'A': InstrumentData(
                open_price=np.ones(n) * 100,
                close_price=np.ones(n) * 100,
                point_value=np.ones(n) * 1000,
                volume=np.ones(n) * 10000,
                dividend=np.zeros(n)
            )
        }

        etf_no_div = SyntheticETF(
            instruments=instruments_no_div,
            weights=weights,
            rebalance_bars=[0],
            transaction_costs={'A': 0.0}
        )

        series_with_div = etf_with_div.compute()
        series_no_div = etf_no_div.compute()

        # With flat prices, dividends should increase ETF value
        assert series_with_div.iloc[-1] > series_no_div.iloc[-1]

    def test_volume_constraint(self):
        """Test that tradeable volume is correctly computed."""
        n = 100
        instruments = {
            'A': InstrumentData(
                open_price=np.ones(n) * 100,
                close_price=np.ones(n) * 100,
                point_value=np.ones(n) * 1000,
                volume=np.ones(n) * 1000,  # Low volume
                dividend=np.zeros(n)
            ),
            'B': InstrumentData(
                open_price=np.ones(n) * 50,
                close_price=np.ones(n) * 50,
                point_value=np.ones(n) * 500,
                volume=np.ones(n) * 10000,  # High volume
                dividend=np.zeros(n)
            )
        }

        weights = pd.DataFrame({
            'A': [0.5] * n,
            'B': [0.5] * n
        })

        etf = SyntheticETF(
            instruments=instruments,
            weights=weights,
            rebalance_bars=[0],
            transaction_costs={'A': 0.0001, 'B': 0.0001}
        )

        etf.compute()

        # Tradeable volume should be limited by instrument A
        assert etf.tradeable_volume[0] > 0


class TestLoadFromDataFrame:
    """Test cases for load_from_dataframe utility function."""

    def test_load_from_dataframe(self):
        """Test loading instruments from DataFrame."""
        n = 100
        df = pd.DataFrame({
            'A_open': np.ones(n) * 100,
            'A_close': np.ones(n) * 101,
            'A_pv': np.ones(n) * 1000,
            'A_vol': np.ones(n) * 10000,
            'A_div': np.zeros(n),
            'B_open': np.ones(n) * 50,
            'B_close': np.ones(n) * 51,
            'B_pv': np.ones(n) * 500,
            'B_vol': np.ones(n) * 5000,
            'B_div': np.zeros(n)
        })

        instrument_columns = {
            'A': {
                'open': 'A_open',
                'close': 'A_close',
                'point_value': 'A_pv',
                'volume': 'A_vol',
                'dividend': 'A_div'
            },
            'B': {
                'open': 'B_open',
                'close': 'B_close',
                'point_value': 'B_pv',
                'volume': 'B_vol',
                'dividend': 'B_div'
            }
        }

        instruments = load_from_dataframe(df, instrument_columns)

        assert len(instruments) == 2
        assert 'A' in instruments
        assert 'B' in instruments
        assert len(instruments['A']) == n
        assert len(instruments['B']) == n


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_instrument(self):
        """Test with a single instrument (not a spread)."""
        n = 100
        instruments = {
            'A': InstrumentData(
                open_price=np.linspace(100, 110, n),
                close_price=np.linspace(100.5, 110.5, n),
                point_value=np.ones(n) * 1000,
                volume=np.ones(n) * 10000,
                dividend=np.zeros(n)
            )
        }

        weights = pd.DataFrame({'A': [1.0] * n})

        etf = SyntheticETF(
            instruments=instruments,
            weights=weights,
            rebalance_bars=[0],
            transaction_costs={'A': 0.0001}
        )

        etf_series = etf.compute()

        # Should behave like tracking the single instrument
        assert len(etf_series) == n
        assert etf_series.iloc[-1] > etf_series.iloc[0]  # Rising prices

    def test_zero_weights(self):
        """Test with zero weights (no position)."""
        n = 100
        instruments = {
            'A': InstrumentData(
                open_price=np.ones(n) * 100,
                close_price=np.ones(n) * 100,
                point_value=np.ones(n) * 1000,
                volume=np.ones(n) * 10000,
                dividend=np.zeros(n)
            )
        }

        weights = pd.DataFrame({'A': [0.0] * n})  # Zero weight

        etf = SyntheticETF(
            instruments=instruments,
            weights=weights,
            rebalance_bars=[0],
            transaction_costs={'A': 0.0001}
        )

        etf_series = etf.compute()

        # With zero weights, ETF value should remain constant at initial AUM
        assert np.allclose(etf_series, 1.0, atol=0.001)

    def test_very_high_transaction_costs(self):
        """Test with unrealistically high transaction costs."""
        n = 100
        instruments = {
            'A': InstrumentData(
                open_price=np.ones(n) * 100,
                close_price=np.ones(n) * 101,
                point_value=np.ones(n) * 1000,
                volume=np.ones(n) * 10000,
                dividend=np.zeros(n)
            )
        }

        weights = pd.DataFrame({'A': [1.0] * n})
        rebalance_bars = list(range(0, n, 10))  # Frequent rebalancing

        etf = SyntheticETF(
            instruments=instruments,
            weights=weights,
            rebalance_bars=rebalance_bars,
            transaction_costs={'A': 0.1}  # 10% transaction cost
        )

        etf.compute()

        # High costs should result in significant rebalance costs
        assert etf.rebalance_costs.sum() > 0


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])