import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import numpy as np


def load_volume_bars(csv_file):
    """Charge les volume bars depuis un CSV"""
    df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
    print(f"✓ {len(df)} volume bars chargées depuis {csv_file}")
    print(f"  Période: {df.index[0]} à {df.index[-1]}")
    return df


def plot_candlestick(volume_bars, title="Volume Bars"):
    """Plot candlestick chart avec volume (axe X continu)"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10),
                                   gridspec_kw={'height_ratios': [3, 1]})

    # Utiliser des indices continus au lieu de timestamps
    n_bars = len(volume_bars)
    x_positions = np.arange(n_bars)
    width = 0.6

    # Candlestick chart
    for i, (idx, row) in enumerate(volume_bars.iterrows()):
        # Couleur selon close > open
        color = 'green' if row['Close'] >= row['Open'] else 'red'
        edge_color = 'darkgreen' if color == 'green' else 'darkred'

        # Body du chandelier
        body_height = abs(row['Close'] - row['Open'])
        body_bottom = min(row['Open'], row['Close'])

        rect = Rectangle((x_positions[i] - width / 2, body_bottom),
                         width, body_height,
                         facecolor=color, edgecolor=edge_color,
                         alpha=0.8, linewidth=1.5)
        ax1.add_patch(rect)

        # Mèches (high/low)
        ax1.plot([x_positions[i], x_positions[i]], [row['Low'], row['High']],
                 color=edge_color, linewidth=1.5, alpha=0.8)

    # Formatage axe prix
    ax1.set_ylabel('Prix ($)', fontsize=13, fontweight='bold')
    ax1.set_title(title, fontsize=15, fontweight='bold', pad=20)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_xlabel('Volume Bar Index', fontsize=11)
    ax1.set_xlim(-1, n_bars)

    # Stats dans le titre
    total_return = ((volume_bars['Close'].iloc[-1] / volume_bars['Close'].iloc[0]) - 1) * 100
    ax1.text(0.02, 0.98, f'Return: {total_return:+.2f}%',
             transform=ax1.transAxes, fontsize=11,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Volume bars en bas
    colors = ['green' if row['Close'] >= row['Open'] else 'red'
              for _, row in volume_bars.iterrows()]
    ax2.bar(x_positions, volume_bars['Volume'], width=width,
            color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
    ax2.set_ylabel('Volume', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Volume Bar Index', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_xlim(-1, n_bars)

    # Formater les valeurs de volume
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x / 1e6:.1f}M' if x >= 1e6 else f'{x / 1e3:.0f}K'))

    plt.tight_layout()
    return fig


def plot_price_line(volume_bars, title="Volume Bars - Prix"):
    """Plot simple du prix avec points"""
    fig, ax = plt.subplots(figsize=(16, 8))

    # Ligne de prix
    ax.plot(volume_bars.index, volume_bars['Close'],
            linewidth=2, color='#2E86AB', alpha=0.8, label='Close')

    # Points pour chaque volume bar
    ax.scatter(volume_bars.index, volume_bars['Close'],
               s=50, c='orange', alpha=0.6, edgecolors='black',
               linewidth=0.5, zorder=5)

    # High/Low comme zone
    ax.fill_between(volume_bars.index,
                    volume_bars['Low'],
                    volume_bars['High'],
                    alpha=0.2, color='gray', label='High-Low Range')

    ax.set_ylabel('Prix ($)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Date/Heure', fontsize=13, fontweight='bold')
    ax.set_title(title, fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='best', fontsize=11)

    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig


def plot_statistics(volume_bars, title="Statistiques Volume Bars"):
    """Affiche les statistiques détaillées"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # 1. Distribution des volumes
    ax = axes[0, 0]
    ax.hist(volume_bars['Volume'], bins=30, alpha=0.7,
            color='steelblue', edgecolor='black')
    ax.axvline(volume_bars['Volume'].mean(), color='red',
               linestyle='--', linewidth=2, label=f"Moyenne: {volume_bars['Volume'].mean():.0f}")
    ax.axvline(volume_bars['Volume'].median(), color='green',
               linestyle='--', linewidth=2, label=f"Médiane: {volume_bars['Volume'].median():.0f}")
    ax.set_title('Distribution des Volumes', fontweight='bold')
    ax.set_xlabel('Volume')
    ax.set_ylabel('Fréquence')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Returns distribution
    ax = axes[0, 1]
    returns = volume_bars['Close'].pct_change().dropna() * 100
    ax.hist(returns, bins=40, alpha=0.7,
            color='coral', edgecolor='black')
    ax.axvline(returns.mean(), color='red',
               linestyle='--', linewidth=2, label=f"Moyenne: {returns.mean():.3f}%")
    ax.set_title('Distribution des Returns (%)', fontweight='bold')
    ax.set_xlabel('Return (%)')
    ax.set_ylabel('Fréquence')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Volume au fil du temps
    ax = axes[1, 0]
    ax.plot(volume_bars.index, volume_bars['Volume'],
            linewidth=1.5, color='purple', alpha=0.7)
    ax.fill_between(volume_bars.index, volume_bars['Volume'],
                    alpha=0.3, color='purple')
    ax.set_title('Volume au fil du temps', fontweight='bold')
    ax.set_ylabel('Volume')
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    # 4. High-Low range
    ax = axes[1, 1]
    hl_range = volume_bars['High'] - volume_bars['Low']
    ax.plot(volume_bars.index, hl_range,
            linewidth=1.5, color='teal', alpha=0.7)
    ax.fill_between(volume_bars.index, hl_range,
                    alpha=0.3, color='teal')
    ax.set_title('High-Low Range', fontweight='bold')
    ax.set_ylabel('Range ($)')
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.suptitle(title, fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    return fig


def plot_all(csv_file, stock_name=""):
    """Crée le graphique candlestick à partir du CSV"""
    print(f"\n{'=' * 60}")
    print(f" Chargement et visualisation des volume bars")
    print(f"{'=' * 60}\n")

    # Charger les données
    vb = load_volume_bars(csv_file)

    if vb.empty:
        print("nodata")
        return



    returns = ((vb['Close'].iloc[-1] / vb['Close'].iloc[0]) - 1) * 100
    print(f"  Return total: {returns:+.2f}%")

    # Créer le graphique

    title_prefix = f"{stock_name} - " if stock_name else ""

    # Candlestick uniquement
    fig = plot_candlestick(vb, title=f"{title_prefix}Volume Bars")
    fig.savefig('./charts/volume_bars.png', dpi=150, bbox_inches='tight')
    plt.show()

# ===== UTILISATION =====
if __name__ == "__main__":
    # Remplacez par le nom de votre fichier CSV
    csv_file = "treated /volume-bars/aapl_volume_bars.csv"

    # Créer le graphique
    plot_all(csv_file, stock_name="AAPL")