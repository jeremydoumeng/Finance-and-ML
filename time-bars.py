import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt


def filter_market_hours(df):
    """
    Filtre pour garder uniquement les heures de marché
    NYSE/NASDAQ: 9:30 - 16:00 ET, Lundi-Vendredi
    """
    # Supprimer les lignes avec volume = 0 (marché fermé)
    df = df[df['Volume'] > 0].copy()

    # Filtrer les weekends si présents
    df = df[df.index.dayofweek < 5]

    return df


def plot_ticker_data(stock, period="7d", interval="1m"):
    """
    Télécharge et plot les données d'un ticker (heures de marché uniquement)
    """
    print(f"Téléchargement des données pour {stock}...")
    ticker = yf.Ticker(stock)
    df = ticker.history(period=period, interval=interval)

    if len(df) == 0:
        print("❌ Aucune donnée disponible")
        return

    print(f"{len(df)} observations téléchargées (données brutes)")

    # Filtrer les heures de marché
    df = filter_market_hours(df)
    print(f"{len(df)} observations après filtrage (marché ouvert)")
    print(f"Période: {df.index[0]} à {df.index[-1]}\n")

    if len(df) == 0:
        print("Aucune donnée disponible")
        return

    # Créer un index numérique continu pour l'affichage
    df['plot_index'] = range(len(df))

    # Identifier les changements de jour pour les marqueurs
    df['date'] = df.index.date
    day_changes = df['date'].ne(df['date'].shift()).cumsum()
    day_boundaries = df.groupby(day_changes)['plot_index'].first()[1:]  # Skip first

    # Créer le plot
    fig, ax = plt.subplots(figsize=(16, 8))
    fig.suptitle(f'{stock} - {period} ({interval} interval) - Heures de marché',
                 fontsize=16, fontweight='bold')

    # Plot du prix
    ax.plot(df['plot_index'], df['Close'], color='#2563eb', linewidth=1.5, label='Close')
    ax.fill_between(df['plot_index'], df['Low'], df['High'], alpha=0.2, color='#3b82f6', label='High-Low range')
    ax.set_ylabel('Prix ($)', fontweight='bold', fontsize=12)
    ax.set_xlabel('Temps (jours de marché)', fontweight='bold', fontsize=12)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(alpha=0.3)

    # Marquer les changements de jour
    for boundary in day_boundaries:
        ax.axvline(x=boundary, color='gray', linestyle='--', alpha=0.3, linewidth=1)

    # Stats
    current_price = df['Close'].iloc[-1]
    change = df['Close'].iloc[-1] - df['Close'].iloc[0]
    change_pct = (change / df['Close'].iloc[0]) * 100

    stats_text = f'Prix actuel: ${current_price:.2f}\n'
    stats_text += f'Variation: {change:+.2f} ({change_pct:+.2f}%)\n'
    stats_text += f'High: ${df["High"].max():.2f}\n'
    stats_text += f'Low: ${df["Low"].min():.2f}\n'
    stats_text += f'Moyenne: ${df["Close"].mean():.2f}'

    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

    # Labels de l'axe x
    unique_days = df['date'].unique()
    day_labels = []
    day_positions = []

    for day in unique_days:
        day_data = df[df['date'] == day]
        if len(day_data) > 0:
            # Position au milieu du jour
            mid_pos = day_data['plot_index'].iloc[len(day_data) // 2]
            day_positions.append(mid_pos)
            day_labels.append(pd.Timestamp(day).strftime('%m/%d'))

    ax.set_xticks(day_positions)
    ax.set_xticklabels(day_labels)

    plt.tight_layout()

    # Sauvegarder
    filename = f'{stock.lower()}_price.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"\n Graphique sauvegardé: {filename}")

    plt.show()

    # Sauvegarder CSV
    csv_filename = f'{stock.lower()}_price.csv'
    df[['Open', 'High', 'Low', 'Close', 'Volume']].to_csv(csv_filename)
    print(f"Données sauvegardées: {csv_filename}")

    # Stats résumées


    print("\nours inclus:")
    for day in unique_days:
        day_data = df[df['date'] == day]
        day_name = pd.Timestamp(day).strftime('%A')
        print(f"  {day} ({day_name}): {len(day_data)} minutes")

    return df


if __name__ == "__main__":
    plot_ticker_data("AAPL", period="7d", interval="1m")