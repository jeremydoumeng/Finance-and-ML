"""
Example Usage of Synthetic ETF Construction

This script demonstrates how to use the SyntheticETF class for various
portfolio configurations including:
1. Simple long-only spread
2. Long-short spread
3. Multi-asset basket with quarterly rebalancing
4. Complex exotic portfolio with custom costs
"""

import numpy as np
import pandas as pd
from synthetic_etf import SyntheticETF, InstrumentData, load_from_dataframe


def generate_sample_data(n_bars: int = 252, seed: int = 42) -> pd.DataFrame:
    """Generate sample futures price data for demonstration."""
    np.random.seed(seed)

    # Generate correlated price series
    base_trend = np.cumsum(np.random.randn(n_bars) * 0.5) + 100

    df = pd.DataFrame()

    # Instrument 1: Crude Oil (CL)
    df['CL_open'] = base_trend + np.random.randn(n_bars) * 2
    df['CL_close'] = df['CL_open'] + np.random.randn(n_bars) * 1.5
    df['CL_point_value'] = 1000.0  # $1000 per point
    df['CL_volume'] = np.random.randint(10000, 50000, n_bars)
    df['CL_dividend'] = 0.0  # No carry for simplicity

    # Instrument 2: Heating Oil (HO)
    df['HO_open'] = base_trend * 0.8 + np.random.randn(n_bars) * 1.5
    df['HO_close'] = df['HO_open'] + np.random.randn(n_bars) * 1.2
    df['HO_point_value'] = 42000.0  # $42000 per point
    df['HO_volume'] = np.random.randint(5000, 25000, n_bars)
    df['HO_dividend'] = 0.0

    # Instrument 3: Natural Gas (NG)
    df['NG_open'] = base_trend * 0.3 + np.random.randn(n_bars) * 0.8
    df['NG_close'] = df['NG_open'] + np.random.randn(n_bars) * 0.6
    df['NG_point_value'] = 10000.0  # $10000 per point
    df['NG_volume'] = np.random.randint(20000, 100000, n_bars)
    df['NG_dividend'] = 0.0

    return df


def example_1_simple_spread():
    """Example 1: Simple long-short energy spread (CL vs HO)."""
    print("=" * 80)
    print("EXAMPLE 1: Simple Long-Short Energy Spread")
    print("=" * 80)

    # Generate data
    n_bars = 252
    df = generate_sample_data(n_bars)

    # Load instruments
    instruments = load_from_dataframe(
        df,
        {
            'CL': {
                'open': 'CL_open',
                'close': 'CL_close',
                'point_value': 'CL_point_value',
                'volume': 'CL_volume',
                'dividend': 'CL_dividend'
            },
            'HO': {
                'open': 'HO_open',
                'close': 'HO_close',
                'point_value': 'HO_point_value',
                'volume': 'HO_volume',
                'dividend': 'HO_dividend'
            }
        }
    )

    # Define weights: 60% long CL, 40% short HO
    weights = pd.DataFrame({
        'CL': [0.6] * n_bars,
        'HO': [-0.4] * n_bars
    })

    # Rebalance monthly (assume 21 trading days per month)
    rebalance_bars = list(range(0, n_bars, 21))

    # Transaction costs: 1 basis point for each instrument
    transaction_costs = {'CL': 0.0001, 'HO': 0.0001}

    # Construct synthetic ETF
    etf = SyntheticETF(
        instruments=instruments,
        weights=weights,
        rebalance_bars=rebalance_bars,
        transaction_costs=transaction_costs,
        initial_aum=1.0
    )

    # Compute
    etf_series = etf.compute()

    # Get analytics
    analytics = etf.get_analytics()

    print(f"\nTotal Return: {analytics['total_return']:.2%}")
    print(f"Annualized Return: {analytics['annualized_return']:.2%}")
    print(f"Volatility: {analytics['volatility']:.2%}")
    print(f"Sharpe Ratio: {analytics['sharpe_ratio']:.2f}")
    print(f"Total Rebalance Costs: ${analytics['total_rebalance_costs']:.4f}")
    print(f"Avg Bid-Ask Cost per Unit: ${analytics['avg_bid_ask_cost']:.4f}")
    print(f"Final ETF Value: ${analytics['final_etf_value']:.4f}")

    return etf


def example_2_multi_asset_basket():
    """Example 2: Multi-asset basket with quarterly rebalancing."""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Multi-Asset Energy Basket (Equal Weight)")
    print("=" * 80)

    # Generate data
    n_bars = 252
    df = generate_sample_data(n_bars)

    # Load all three instruments
    instruments = load_from_dataframe(
        df,
        {
            'CL': {
                'open': 'CL_open',
                'close': 'CL_close',
                'point_value': 'CL_point_value',
                'volume': 'CL_volume',
                'dividend': 'CL_dividend'
            },
            'HO': {
                'open': 'HO_open',
                'close': 'HO_close',
                'point_value': 'HO_point_value',
                'volume': 'HO_volume',
                'dividend': 'HO_dividend'
            },
            'NG': {
                'open': 'NG_open',
                'close': 'NG_close',
                'point_value': 'NG_point_value',
                'volume': 'NG_volume',
                'dividend': 'NG_dividend'
            }
        }
    )

    # Equal weight basket
    weights = pd.DataFrame({
        'CL': [1 / 3] * n_bars,
        'HO': [1 / 3] * n_bars,
        'NG': [1 / 3] * n_bars
    })

    # Quarterly rebalancing (63 trading days)
    rebalance_bars = list(range(0, n_bars, 63))

    # Different transaction costs for each instrument
    transaction_costs = {
        'CL': 0.0001,  # 1 bp
        'HO': 0.00015,  # 1.5 bp
        'NG': 0.00008  # 0.8 bp
    }

    # Construct synthetic ETF
    etf = SyntheticETF(
        instruments=instruments,
        weights=weights,
        rebalance_bars=rebalance_bars,
        transaction_costs=transaction_costs,
        initial_aum=1.0
    )

    # Compute
    etf_series = etf.compute()

    # Get analytics
    analytics = etf.get_analytics()

    print(f"\nTotal Return: {analytics['total_return']:.2%}")
    print(f"Annualized Return: {analytics['annualized_return']:.2%}")
    print(f"Volatility: {analytics['volatility']:.2%}")
    print(f"Sharpe Ratio: {analytics['sharpe_ratio']:.2f}")
    print(f"Total Rebalance Costs: ${analytics['total_rebalance_costs']:.4f}")
    print(f"Final ETF Value: ${analytics['final_etf_value']:.4f}")

    # Show holdings at different points
    metadata = etf.get_metadata()
    print("\nHoldings at key dates:")
    print(metadata['holdings'].iloc[[0, 63, 126, 189, -1]])

    return etf


def example_3_dynamic_weights():
    """Example 3: Exotic portfolio with time-varying weights."""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Dynamic Portfolio with Time-Varying Weights")
    print("=" * 80)

    # Generate data
    n_bars = 252
    df = generate_sample_data(n_bars)

    # Load instruments
    instruments = load_from_dataframe(
        df,
        {
            'CL': {
                'open': 'CL_open',
                'close': 'CL_close',
                'point_value': 'CL_point_value',
                'volume': 'CL_volume',
                'dividend': 'CL_dividend'
            },
            'HO': {
                'open': 'HO_open',
                'close': 'HO_close',
                'point_value': 'HO_point_value',
                'volume': 'HO_volume',
                'dividend': 'HO_dividend'
            },
            'NG': {
                'open': 'NG_open',
                'close': 'NG_close',
                'point_value': 'NG_point_value',
                'volume': 'NG_volume',
                'dividend': 'NG_dividend'
            }
        }
    )

    # Create time-varying weights (simulating a trend-following strategy)
    # Weights shift based on a simple moving average crossover signal
    weights_df = pd.DataFrame(index=range(n_bars))

    # Compute simple signals
    cl_sma_fast = pd.Series(df['CL_close']).rolling(20).mean()
    cl_sma_slow = pd.Series(df['CL_close']).rolling(50).mean()
    signal = (cl_sma_fast > cl_sma_slow).astype(float)

    # Shift weights based on signal
    weights_df['CL'] = 0.3 + 0.4 * signal  # Range: 0.3 to 0.7
    weights_df['HO'] = 0.5 - 0.3 * signal  # Range: 0.2 to 0.5
    weights_df['NG'] = 0.2 - 0.1 * signal  # Range: 0.1 to 0.2

    # Fill NaN values at the start
    weights_df = weights_df.fillna(method='bfill')

    # Rebalance when signal changes or monthly
    signal_changes = signal.diff().fillna(0) != 0
    monthly_rebal = pd.Series([i % 21 == 0 for i in range(n_bars)])
    rebalance_bars = list(weights_df.index[signal_changes | monthly_rebal])

    # Transaction costs
    transaction_costs = {'CL': 0.0001, 'HO': 0.00015, 'NG': 0.00008}

    # Construct synthetic ETF
    etf = SyntheticETF(
        instruments=instruments,
        weights=weights_df,
        rebalance_bars=rebalance_bars,
        transaction_costs=transaction_costs,
        initial_aum=1.0
    )

    # Compute
    etf_series = etf.compute()

    # Get analytics
    analytics = etf.get_analytics()

    print(f"\nTotal Return: {analytics['total_return']:.2%}")
    print(f"Annualized Return: {analytics['annualized_return']:.2%}")
    print(f"Volatility: {analytics['volatility']:.2%}")
    print(f"Sharpe Ratio: {analytics['sharpe_ratio']:.2f}")
    print(f"Number of Rebalances: {len(rebalance_bars)}")
    print(f"Total Rebalance Costs: ${analytics['total_rebalance_costs']:.4f}")

    # Show weight evolution
    print("\nWeight evolution at selected points:")
    sample_indices = [0, 60, 120, 180, 240]
    print(weights_df.iloc[sample_indices])

    return etf


def example_4_with_carry_costs():
    """Example 4: Portfolio with carry costs and dividends."""
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Portfolio with Carry Costs and Margin Charges")
    print("=" * 80)

    # Generate data
    n_bars = 252
    df = generate_sample_data(n_bars)

    # Add carry costs (negative dividends) - simulate margin/funding costs
    # Assume 3% annual cost, distributed daily
    daily_cost_rate = -0.03 / 252
    df['CL_dividend'] = daily_cost_rate * df['CL_close']
    df['HO_dividend'] = daily_cost_rate * df['HO_close']

    # Load instruments
    instruments = load_from_dataframe(
        df,
        {
            'CL': {
                'open': 'CL_open',
                'close': 'CL_close',
                'point_value': 'CL_point_value',
                'volume': 'CL_volume',
                'dividend': 'CL_dividend'
            },
            'HO': {
                'open': 'HO_open',
                'close': 'HO_close',
                'point_value': 'HO_point_value',
                'volume': 'HO_volume',
                'dividend': 'HO_dividend'
            }
        }
    )

    # Leveraged long position
    weights = pd.DataFrame({
        'CL': [1.2] * n_bars,  # 120% exposure
        'HO': [0.8] * n_bars  # 80% exposure
    })

    # Weekly rebalancing
    rebalance_bars = list(range(0, n_bars, 5))

    # Transaction costs
    transaction_costs = {'CL': 0.0001, 'HO': 0.00015}

    # Construct synthetic ETF
    etf = SyntheticETF(
        instruments=instruments,
        weights=weights,
        rebalance_bars=rebalance_bars,
        transaction_costs=transaction_costs,
        initial_aum=1.0
    )

    # Compute
    etf_series = etf.compute()

    # Get analytics
    analytics = etf.get_analytics()

    print(f"\nTotal Return: {analytics['total_return']:.2%}")
    print(f"Annualized Return: {analytics['annualized_return']:.2%}")
    print(f"Volatility: {analytics['volatility']:.2%}")
    print(f"Sharpe Ratio: {analytics['sharpe_ratio']:.2f}")
    print(f"Total Rebalance Costs: ${analytics['total_rebalance_costs']:.4f}")
    print("\nNote: Returns are net of ~3% annual carry costs")

    return etf


def example_5_trading_simulation():
    """Example 5: Simulating trading the synthetic ETF."""
    print("\n" + "=" * 80)
    print("EXAMPLE 5: Trading Simulation with Synthetic ETF")
    print("=" * 80)

    # Generate data and create ETF
    n_bars = 252
    df = generate_sample_data(n_bars)

    instruments = load_from_dataframe(
        df,
        {
            'CL': {
                'open': 'CL_open',
                'close': 'CL_close',
                'point_value': 'CL_point_value',
                'volume': 'CL_volume',
                'dividend': 'CL_dividend'
            },
            'HO': {
                'open': 'HO_open',
                'close': 'HO_close',
                'point_value': 'HO_point_value',
                'volume': 'HO_volume',
                'dividend': 'HO_dividend'
            }
        }
    )

    weights = pd.DataFrame({'CL': [0.6] * n_bars, 'HO': [0.4] * n_bars})
    rebalance_bars = list(range(0, n_bars, 21))
    transaction_costs = {'CL': 0.0001, 'HO': 0.0001}

    etf = SyntheticETF(instruments, weights, rebalance_bars, transaction_costs)
    etf_series = etf.compute()
    metadata = etf.get_metadata()

    # Simulate a simple strategy that trades the synthetic ETF
    # Example: Buy when ETF value < 1.0, sell when > 1.0
    trades = []
    position = 0
    entry_price = 0

    for t in range(len(etf_series)):
        etf_value = etf_series.iloc[t]
        bid_ask_cost = metadata['bid_ask_costs'].iloc[t]

        # Simple mean-reversion strategy
        if position == 0 and etf_value < 0.98:
            # Buy signal
            position = 100  # Buy 100 units
            entry_price = etf_value
            cost = position * bid_ask_cost
            trades.append({
                'bar': t,
                'action': 'BUY',
                'price': etf_value,
                'units': position,
                'cost': cost
            })
        elif position > 0 and etf_value > 1.02:
            # Sell signal
            exit_price = etf_value
            pnl = position * (exit_price - entry_price)
            cost = position * bid_ask_cost
            trades.append({
                'bar': t,
                'action': 'SELL',
                'price': etf_value,
                'units': position,
                'cost': cost,
                'pnl': pnl - cost
            })
            position = 0

    # Summary
    print(f"\nTotal Trades: {len(trades)}")
    if trades:
        total_pnl = sum(t.get('pnl', 0) for t in trades)
        total_costs = sum(t['cost'] for t in trades)
        print(f"Gross PnL: ${total_pnl:.2f}")
        print(f"Total Trading Costs: ${total_costs:.4f}")
        print(f"Net PnL: ${total_pnl:.2f}")

        print("\nTrade Log (first 5 trades):")
        for i, trade in enumerate(trades[:5]):
            print(f"  Trade {i + 1}: {trade['action']} {trade['units']} units @ ${trade['price']:.4f}")

    return etf, trades


if __name__ == "__main__":
    # Run all examples
    etf1 = example_1_simple_spread()
    etf2 = example_2_multi_asset_basket()
    etf3 = example_3_dynamic_weights()
    etf4 = example_4_with_carry_costs()
    etf5, trades = example_5_trading_simulation()

    print("\n" + "=" * 80)
    print("All examples completed successfully!")
    print("=" * 80)