import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from cusum import apply_cusum_filter, get_cusum_stats
import os


def plot_cusum_from_csv(csv_file, threshold=None, method='auto'):
    """
    Charge les données depuis CSV et plot avec filtre CUSUM

    Parameters:
    -----------
    csv_file : str - chemin vers le fichier CSV
    threshold : float - seuil CUSUM (None = auto)
    method : str - 'auto', 'std', 'fixed'
    """
    print(f"📂 Chargement des données depuis {csv_file}...")

    # Charger les données
    df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
    print(f"✓ {len(df)} observations chargées")
    print(f"Période: {df.index[0]} à {df.index[-1]}\n")

    # Appliquer le filtre CUSUM
    print("🔍 Application du filtre CUSUM...")
    events_df, cumsum_df = apply_cusum_filter(df, threshold=threshold, method=method)

    if len(events_df) == 0:
        print("\n⚠️ Aucun événement détecté. Essayez avec un seuil plus faible.")
        return

    # Calculer les stats
    stats = get_cusum_stats(events_df, df)

    # Créer index continu
    df['plot_index'] = range(len(df))

    # Mapper les événements sur l'index continu
    events_df = events_df.merge(
        df[['plot_index']].reset_index(),
        left_on='timestamp',
        right_on=df.index.name if df.index.name else 'timestamp',
        how='left'
    )

    cumsum_df = cumsum_df.merge(
        df[['plot_index']].reset_index(),
        left_on='timestamp',
        right_on=df.index.name if df.index.name else 'timestamp',
        how='left'
    )

    # Identifier les changements de jour
    df['date'] = df.index.date
    day_changes = df['date'].ne(df['date'].shift()).cumsum()
    day_boundaries = df.groupby(day_changes)['plot_index'].first()[1:]

    # Créer les subplots
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    stock_name = csv_file.split('/')[-1].split('_')[0].upper()
    fig.suptitle(f'{stock_name} - Filtre CUSUM', fontsize=16, fontweight='bold')

    # 1. Prix avec événements CUSUM
    ax1 = axes[0]
    ax1.plot(df['plot_index'], df['Close'], color='#2563eb', linewidth=1.5, label='Prix', zorder=1)
    ax1.fill_between(df['plot_index'], df['Low'], df['High'], alpha=0.2, color='#3b82f6')

    # Marquer les événements
    buy_events = events_df[events_df['type'] == 'buy']
    sell_events = events_df[events_df['type'] == 'sell']

    if len(buy_events) > 0:
        ax1.scatter(buy_events['plot_index'], buy_events['price'],
                    color='#22c55e', s=100, marker='^', zorder=5,
                    label=f'Achat ({len(buy_events)})', edgecolors='black', linewidth=1)

    if len(sell_events) > 0:
        ax1.scatter(sell_events['plot_index'], sell_events['price'],
                    color='#ef4444', s=100, marker='v', zorder=5,
                    label=f'Vente ({len(sell_events)})', edgecolors='black', linewidth=1)

    # Marquer les changements de jour
    for boundary in day_boundaries:
        ax1.axvline(x=boundary, color='gray', linestyle='--', alpha=0.3, linewidth=1)

    ax1.set_ylabel('Prix ($)', fontweight='bold', fontsize=12)
    ax1.set_title('Prix avec événements CUSUM détectés', fontweight='bold', fontsize=13)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(alpha=0.3)

    # Stats
    current_price = df['Close'].iloc[-1]
    change = df['Close'].iloc[-1] - df['Close'].iloc[0]
    change_pct = (change / df['Close'].iloc[0]) * 100

    stats_text = f'Prix: ${current_price:.2f} ({change_pct:+.2f}%)\n'
    stats_text += f'Événements: {stats["total_events"]}\n'
    stats_text += f'Seuil: {threshold if threshold else "auto"}'

    ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes,
             fontsize=9, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

    # 2. Sommes cumulées (S+ et S-)
    ax2 = axes[1]
    ax2.plot(cumsum_df['plot_index'], cumsum_df['sPos'],
             color='#22c55e', linewidth=2, label='S+ (haussier)')
    ax2.plot(cumsum_df['plot_index'], cumsum_df['sNeg'],
             color='#ef4444', linewidth=2, label='S- (baissier)')

    # Lignes de seuil
    threshold_value = threshold if threshold else (df['Close'].diff().std() * 2)
    ax2.axhline(y=threshold_value, color='#22c55e', linestyle='--',
                linewidth=2, alpha=0.5, label=f'Seuil +{threshold_value:.4f}')
    ax2.axhline(y=-threshold_value, color='#ef4444', linestyle='--',
                linewidth=2, alpha=0.5, label=f'Seuil -{threshold_value:.4f}')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)

    # Marquer les changements de jour
    for boundary in day_boundaries:
        ax2.axvline(x=boundary, color='gray', linestyle='--', alpha=0.3, linewidth=1)

    ax2.set_ylabel('Somme cumulée', fontweight='bold', fontsize=12)
    ax2.set_xlabel('Temps (jours de marché)', fontweight='bold', fontsize=12)
    ax2.set_title('Sommes cumulées S+ et S-', fontweight='bold', fontsize=13)
    ax2.legend(loc='upper left', fontsize=10)
    ax2.grid(alpha=0.3)

    # Labels de l'axe x
    unique_days = df['date'].unique()
    day_labels = []
    day_positions = []

    for day in unique_days:
        day_data = df[df['date'] == day]
        if len(day_data) > 0:
            mid_pos = day_data['plot_index'].iloc[len(day_data) // 2]
            day_positions.append(mid_pos)
            day_labels.append(pd.Timestamp(day).strftime('%m/%d'))

    for ax in axes:
        ax.set_xticks(day_positions)
        ax.set_xticklabels(day_labels)

    plt.tight_layout()

    # Créer le dossier filters s'il n'existe pas
    os.makedirs('filters', exist_ok=True)

    # Sauvegarder le graphique
    filename = os.path.basename(csv_file).replace('.csv', '_cusum.png')
    output_file = os.path.join('filters', filename)
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\n✅ Graphique sauvegardé: {output_file}")

    plt.show()

    # Sauvegarder les événements
    events_filename = os.path.basename(csv_file).replace('.csv', '_cusum_events.csv')
    events_csv = os.path.join('filters', events_filename)
    events_df.to_csv(events_csv, index=False)
    print(f"✅ Événements sauvegardés: {events_csv}")



if __name__ == "__main__":
    # Utilisation avec seuil automatique
    plot_cusum_from_csv("../aapl_price.csv", threshold=2.2, method='auto')

    # Ou avec seuil manuel
    # plot_cusum_from_csv("aapl_price.csv", threshold=0.5)