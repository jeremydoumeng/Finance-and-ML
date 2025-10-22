import pandas as pd
import numpy as np
import yfinance as yf


def create_volume_bars_fast(df, volume_threshold):
    prices = df[['Open', 'High', 'Low', 'Close']].values
    volumes = df['Volume'].values
    timestamps = df.index.values

    bars = []
    cumvol = 0
    idx_start = 0

    for i in range(len(df)):
        cumvol += volumes[i]

        if cumvol >= volume_threshold:
            bar_data = prices[idx_start:i + 1]
            bars.append({
                'timestamp': timestamps[idx_start],
                'Open': bar_data[0, 0],
                'High': bar_data[:, 1].max(),
                'Low': bar_data[:, 2].min(),
                'Close': bar_data[-1, 3],
                'Volume': cumvol
            })

            cumvol = 0
            idx_start = i + 1

    return pd.DataFrame(bars).set_index('timestamp')


def get_volume_bars(stock, period="7d", interval="1m"):


    ticker = yf.Ticker(stock)
    df = ticker.history(period, interval)  # données minute
    avg_volume = df['Volume'].mean()
    volume_threshold = avg_volume * 10  # 10x le volume moyen par minutz
    volume_bars_df = create_volume_bars_fast(df, volume_threshold)
    print(volume_bars_df.head())
    volume_bars_df.to_csv("./treated/volume-bars/aapl_volume_bars.csv")

get_volume_bars("AAPL")
