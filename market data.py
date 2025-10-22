import yfinance as yf

# Download historical data
df = yf.download("AAPL", start="2024-01-01", end="2024-10-20")
df.to_csv("./data/aapl_data.csv")