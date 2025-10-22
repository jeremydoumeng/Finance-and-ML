"""
Synthetic ETF Construction for Futures Spreads

This module implements the methodology for converting a basket of futures contracts
into a synthetic ETF-like time series that can be traded and modeled as a single instrument.

The approach solves several problems inherent to trading futures spreads:
1. Time-varying weights that can cause spurious convergence
2. Negative spread values that break many models
3. Non-aligned trading times across constituents
4. Proper accounting for transaction costs and slippage

Reference: Financial Machine Learning methodology for basket replication
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Tuple
from dataclasses import dataclass
import warnings


@dataclass
class InstrumentData:
    """
    Container for instrument price and metadata.

    Attributes:
        open_price: Opening price at each bar
        close_price: Closing price at each bar
        point_value: USD value of one point (includes FX rate)
        volume: Trading volume at each bar
        dividend: Carry, dividend, or coupon (can be negative for costs)
    """
    open_price: np.ndarray
    close_price: np.ndarray
    point_value: np.ndarray
    volume: np.ndarray
    dividend: np.ndarray

    def __post_init__(self):
        """Validate that all arrays have the same length."""
        lengths = [
            len(self.open_price),
            len(self.close_price),
            len(self.point_value),
            len(self.volume),
            len(self.dividend)
        ]
        if len(set(lengths)) != 1:
            raise ValueError(f"All arrays must have the same length. Got: {lengths}")

    def __len__(self) -> int:
        return len(self.open_price)


class SyntheticETF:
    """
    Construct a synthetic ETF from a basket of futures contracts.

    This class implements the $1 investment value methodology that converts
    a basket of futures with time-varying weights into a tradeable synthetic
    ETF series. The resulting series:
    - Reflects true PnL changes
    - Is strictly positive
    - Accounts for transaction costs
    - Can be modeled like a single instrument

    Example:
        >>> instruments = {
        ...     'CL': InstrumentData(open_prices, close_prices, point_values, volumes, dividends),
        ...     'HO': InstrumentData(open_prices, close_prices, point_values, volumes, dividends)
        ... }
        >>> weights = pd.DataFrame({'CL': [0.6, 0.6, ...], 'HO': [0.4, 0.4, ...]})
        >>> rebalance_bars = [0, 60, 120]  # Rebalance every 60 bars
        >>> transaction_costs = {'CL': 0.0001, 'HO': 0.0001}  # 1 basis point
        >>>
        >>> etf = SyntheticETF(instruments, weights, rebalance_bars, transaction_costs)
        >>> etf_series = etf.compute()
        >>> metadata = etf.get_metadata()
    """

    def __init__(
            self,
            instruments: Dict[str, InstrumentData],
            weights: pd.DataFrame,
            rebalance_bars: List[int],
            transaction_costs: Dict[str, float],
            initial_aum: float = 1.0
    ):
        """
        Initialize the synthetic ETF constructor.

        Args:
            instruments: Dictionary mapping instrument names to InstrumentData objects
            weights: DataFrame with instrument names as columns and allocation weights as values.
                    Index represents bar numbers (0 to T-1)
            rebalance_bars: List of bar indices where rebalancing/rolling occurs
            transaction_costs: Dictionary mapping instrument names to transaction cost rates
                             (e.g., 0.0001 for 1 basis point)
            initial_aum: Initial assets under management (default: $1)

        Raises:
            ValueError: If inputs are inconsistent or invalid
        """
        self.instruments = instruments
        self.weights = weights
        self.rebalance_bars = set(rebalance_bars)
        self.transaction_costs = transaction_costs
        self.initial_aum = initial_aum

        # Validate inputs
        self._validate_inputs()

        # Extract dimensions
        self.instrument_names = list(instruments.keys())
        self.n_instruments = len(self.instrument_names)
        self.n_bars = len(next(iter(instruments.values())))

        # Initialize output arrays
        self.etf_value: Optional[np.ndarray] = None
        self.holdings: Optional[pd.DataFrame] = None
        self.rebalance_costs: Optional[np.ndarray] = None
        self.bid_ask_costs: Optional[np.ndarray] = None
        self.tradeable_volume: Optional[np.ndarray] = None

    def _validate_inputs(self):
        """Validate input consistency and raise errors if issues found."""
        # Check that all instruments have the same length
        lengths = [len(data) for data in self.instruments.values()]
        if len(set(lengths)) != 1:
            raise ValueError(f"All instruments must have the same number of bars. Got: {lengths}")

        # Check that weights DataFrame has correct columns
        missing_instruments = set(self.instruments.keys()) - set(self.weights.columns)
        if missing_instruments:
            raise ValueError(f"Weights missing for instruments: {missing_instruments}")

        extra_instruments = set(self.weights.columns) - set(self.instruments.keys())
        if extra_instruments:
            warnings.warn(f"Weights provided for unknown instruments (will be ignored): {extra_instruments}")

        # Check that transaction costs are provided for all instruments
        missing_costs = set(self.instruments.keys()) - set(self.transaction_costs.keys())
        if missing_costs:
            raise ValueError(f"Transaction costs missing for instruments: {missing_costs}")

        # Check that rebalance bars are valid
        n_bars = len(next(iter(self.instruments.values())))
        invalid_bars = [b for b in self.rebalance_bars if b < 0 or b >= n_bars]
        if invalid_bars:
            raise ValueError(f"Invalid rebalance bars (out of range [0, {n_bars - 1}]): {invalid_bars}")

    def compute(self) -> pd.Series:
        """
        Compute the synthetic ETF value series.

        Returns:
            pandas Series with the $1 investment value at each bar
        """
        # Initialize
        K = np.zeros(self.n_bars + 1)
        K[0] = self.initial_aum

        # Initialize holdings DataFrame
        holdings = pd.DataFrame(
            np.zeros((self.n_bars, self.n_instruments)),
            columns=self.instrument_names
        )

        # Initialize cost arrays
        rebalance_costs = np.zeros(self.n_bars)
        bid_ask_costs = np.zeros(self.n_bars)
        tradeable_volume = np.zeros(self.n_bars)

        # Main loop over bars
        for t in range(self.n_bars):
            # Determine if this is a rebalancing bar
            is_rebalance = t in self.rebalance_bars

            if is_rebalance:
                # Compute new holdings based on weights
                holdings.iloc[t] = self._compute_holdings_from_weights(t, K[t])

                # Compute rebalance costs
                if t > 0:
                    rebalance_costs[t] = self._compute_rebalance_costs(
                        holdings.iloc[t - 1], holdings.iloc[t], t
                    )
            else:
                # Carry forward previous holdings
                if t > 0:
                    holdings.iloc[t] = holdings.iloc[t - 1]
                else:
                    # First bar but not a rebalance bar - use weights anyway
                    holdings.iloc[t] = self._compute_holdings_from_weights(t, K[t])

            # Compute PnL from price changes and dividends
            pnl = self._compute_pnl(holdings.iloc[t], t)

            # Update ETF value
            K[t + 1] = K[t] + pnl

            # Compute bid-ask spread cost
            bid_ask_costs[t] = self._compute_bid_ask_cost(holdings.iloc[t], t)

            # Compute tradeable volume
            tradeable_volume[t] = self._compute_tradeable_volume(holdings.iloc[t], t)

        # Store results
        self.etf_value = K[1:]  # Exclude initial value
        self.holdings = holdings
        self.rebalance_costs = rebalance_costs
        self.bid_ask_costs = bid_ask_costs
        self.tradeable_volume = tradeable_volume

        return pd.Series(self.etf_value, name='synthetic_etf')

    def _compute_holdings_from_weights(self, t: int, capital: float) -> pd.Series:
        """
        Compute holdings at time t based on allocation weights.

        Args:
            t: Current bar index
            capital: Current capital (K_t)

        Returns:
            Series with holdings for each instrument
        """
        holdings = pd.Series(0.0, index=self.instrument_names)

        # Extract weights for this bar
        weights = self.weights.loc[t, self.instrument_names]

        # Compute de-levering factor
        total_abs_weight = weights.abs().sum()
        if total_abs_weight == 0:
            return holdings

        # Compute holdings for each instrument
        for name in self.instrument_names:
            instrument = self.instruments[name]

            # Get next open price (for futures rolls)
            if t + 1 < self.n_bars:
                next_open = instrument.open_price[t + 1]
            else:
                # Use current close if at the last bar
                next_open = instrument.close_price[t]

            point_value = instrument.point_value[t]

            # Compute de-levered weight
            omega_delevered = weights[name] / total_abs_weight

            # Compute number of contracts/shares
            if next_open != 0 and point_value != 0:
                holdings[name] = (omega_delevered * capital) / (next_open * point_value)
            else:
                holdings[name] = 0.0

        return holdings

    def _compute_pnl(self, holdings: pd.Series, t: int) -> float:
        """
        Compute profit and loss from holdings at bar t.

        Args:
            holdings: Current holdings (h_{t-1} in the notation)
            t: Current bar index

        Returns:
            Total PnL for this bar
        """
        pnl = 0.0

        for name in self.instrument_names:
            instrument = self.instruments[name]
            h = holdings[name]

            # Compute price change (delta)
            if t == 0:
                # First bar: use full bar movement
                delta = instrument.close_price[t] - instrument.open_price[t]
            else:
                # Subsequent bars: change from previous close to current close
                delta = instrument.close_price[t] - instrument.close_price[t - 1]

            point_value = instrument.point_value[t]
            dividend = instrument.dividend[t]

            # Add to PnL: holdings * (price_change + dividend) * point_value
            pnl += h * point_value * (delta + dividend)

        return pnl

    def _compute_rebalance_costs(
            self,
            old_holdings: pd.Series,
            new_holdings: pd.Series,
            t: int
    ) -> float:
        """
        Compute transaction costs associated with rebalancing.

        Args:
            old_holdings: Holdings before rebalance (h_{t-1})
            new_holdings: Holdings after rebalance (h_t)
            t: Current bar index

        Returns:
            Total rebalance cost (positive value representing cost)
        """
        cost = 0.0

        for name in self.instrument_names:
            instrument = self.instruments[name]

            h_old = old_holdings[name]
            h_new = new_holdings[name]

            close_price = instrument.close_price[t]

            # Get next open price
            if t + 1 < self.n_bars:
                next_open = instrument.open_price[t + 1]
            else:
                next_open = close_price

            point_value = instrument.point_value[t]
            tau = self.transaction_costs[name]

            # Cost = (|h_old| * close + |h_new| * next_open) * point_value * tau
            cost += (abs(h_old) * close_price + abs(h_new) * next_open) * point_value * tau

        return cost

    def _compute_bid_ask_cost(self, holdings: pd.Series, t: int) -> float:
        """
        Compute the cost of buying or selling one unit of the synthetic ETF.

        This represents the bid-ask spread cost for trading the basket.

        Args:
            holdings: Current holdings (h_{t-1} in the notation)
            t: Current bar index

        Returns:
            Cost per unit of synthetic ETF
        """
        cost = 0.0

        for name in self.instrument_names:
            instrument = self.instruments[name]
            h = holdings[name]
            close_price = instrument.close_price[t]
            point_value = instrument.point_value[t]
            tau = self.transaction_costs[name]

            # Cost = |h| * price * point_value * tau
            cost += abs(h) * close_price * point_value * tau

        return cost

    def _compute_tradeable_volume(self, holdings: pd.Series, t: int) -> float:
        """
        Compute the tradeable volume in units of the synthetic ETF.

        The volume is limited by the least liquid constituent.

        Args:
            holdings: Current holdings (h_{t-1} in the notation)
            t: Current bar index

        Returns:
            Number of tradeable synthetic ETF units
        """
        min_units = np.inf

        for name in self.instrument_names:
            instrument = self.instruments[name]
            h = holdings[name]
            volume = instrument.volume[t]

            # Avoid division by zero
            if abs(h) > 1e-10:
                units = volume / abs(h)
                min_units = min(min_units, units)

        return min_units if min_units != np.inf else 0.0

    def get_metadata(self) -> Dict[str, Union[pd.DataFrame, pd.Series]]:
        """
        Get metadata about the synthetic ETF construction.

        Returns:
            Dictionary containing:
                - 'etf_value': The synthetic ETF value series
                - 'holdings': DataFrame of holdings over time
                - 'rebalance_costs': Series of rebalance costs (treat as negative dividend)
                - 'bid_ask_costs': Series of bid-ask spread costs per unit
                - 'tradeable_volume': Series of tradeable volume in ETF units
                - 'returns': Series of returns

        Raises:
            RuntimeError: If compute() has not been called yet
        """
        if self.etf_value is None:
            raise RuntimeError("Must call compute() before accessing metadata")

        returns = pd.Series(self.etf_value).pct_change()

        return {
            'etf_value': pd.Series(self.etf_value, name='synthetic_etf'),
            'holdings': self.holdings,
            'rebalance_costs': pd.Series(self.rebalance_costs, name='rebalance_costs'),
            'bid_ask_costs': pd.Series(self.bid_ask_costs, name='bid_ask_costs'),
            'tradeable_volume': pd.Series(self.tradeable_volume, name='tradeable_volume'),
            'returns': returns
        }

    def get_analytics(self) -> Dict[str, float]:
        """
        Compute basic analytics for the synthetic ETF.

        Returns:
            Dictionary with key performance metrics

        Raises:
            RuntimeError: If compute() has not been called yet
        """
        if self.etf_value is None:
            raise RuntimeError("Must call compute() before accessing analytics")

        returns = pd.Series(self.etf_value).pct_change().dropna()

        total_return = (self.etf_value[-1] / self.initial_aum) - 1
        annualized_return = (1 + total_return) ** (252 / len(self.etf_value)) - 1
        volatility = returns.std() * np.sqrt(252)
        sharpe = annualized_return / volatility if volatility > 0 else 0

        total_rebalance_costs = self.rebalance_costs.sum()
        avg_bid_ask_cost = self.bid_ask_costs.mean()

        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe,
            'total_rebalance_costs': total_rebalance_costs,
            'avg_bid_ask_cost': avg_bid_ask_cost,
            'min_etf_value': self.etf_value.min(),
            'max_etf_value': self.etf_value.max(),
            'final_etf_value': self.etf_value[-1]
        }


def load_from_dataframe(
        df: pd.DataFrame,
        instrument_columns: Dict[str, Dict[str, str]],
) -> Dict[str, InstrumentData]:
    """
    Convenience function to load instrument data from a DataFrame.

    Args:
        df: DataFrame containing all instrument data
        instrument_columns: Nested dictionary mapping instrument names to column names.
                          Example:
                          {
                              'CL': {
                                  'open': 'CL_open',
                                  'close': 'CL_close',
                                  'point_value': 'CL_pv',
                                  'volume': 'CL_volume',
                                  'dividend': 'CL_dividend'
                              },
                              'HO': { ... }
                          }

    Returns:
        Dictionary mapping instrument names to InstrumentData objects
    """
    instruments = {}

    for instrument_name, columns in instrument_columns.items():
        instruments[instrument_name] = InstrumentData(
            open_price=df[columns['open']].values,
            close_price=df[columns['close']].values,
            point_value=df[columns['point_value']].values,
            volume=df[columns['volume']].values,
            dividend=df[columns['dividend']].values
        )

    return instruments