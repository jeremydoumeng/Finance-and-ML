import pandas as pd
import numpy as np


def apply_cusum_filter(df, threshold=3, method='auto'):
    """
    Applique le filtre CUSUM sur une série de prix

    Parameters:
    -----------
    df : DataFrame - avec colonnes OHLCV et index datetime
    threshold : float - seuil de détection (None = auto)
    method : str - 'auto', 'std', 'fixed'

    Returns:
    --------
    events : DataFrame - événements détectés avec leurs infos
    cumsum_data : DataFrame - données des sommes cumulées S+ et S-
    """

    # Calculer le seuil automatiquement si non fourni
    if threshold is None:
        if method == 'auto' or method == 'std':
            # Basé sur l'écart-type des variations de prix
            price_changes = df['Close'].diff().dropna()
            threshold = price_changes.std() * 2
        else:
            threshold = 1

    print(f"🎯 Seuil CUSUM: {threshold:.4f}")

    # Initialisation
    events = []
    cumsum_data = []
    sPos, sNeg = 0, 0

    # Calcul du CUSUM
    for i in range(1, len(df)):
        diff = df['Close'].iloc[i] - df['Close'].iloc[i - 1]

        # Accumulation asymétrique
        sPos = max(0, sPos + diff)
        sNeg = min(0, sNeg + diff)

        # Enregistrer les sommes cumulées
        cumsum_data.append({
            'timestamp': df.index[i],
            'sPos': sPos,
            'sNeg': sNeg,
            'price': df['Close'].iloc[i]
        })

        # Détection d'événements
        event_type = None
        if sNeg < -threshold:
            event_type = 'sell'
            sNeg = 0
        elif sPos > threshold:
            event_type = 'buy'
            sPos = 0

        if event_type:
            events.append({
                'timestamp': df.index[i],
                'price': df['Close'].iloc[i],
                'type': event_type,
                'index': i
            })

    events_df = pd.DataFrame(events)
    cumsum_df = pd.DataFrame(cumsum_data)

    if len(events_df) > 0:
        print(f"✓ {len(events_df)} événements détectés")
        print(f"  - {len(events_df[events_df['type'] == 'buy'])} signaux d'achat")
        print(f"  - {len(events_df[events_df['type'] == 'sell'])} signaux de vente")
    else:
        print("⚠️ Aucun événement détecté (essayez un seuil plus faible)")

    return events_df, cumsum_df


def get_cusum_stats(events_df, df):
    """
    Calcule des statistiques sur les événements CUSUM

    Parameters:
    -----------
    events_df : DataFrame - événements détectés
    df : DataFrame - données de prix originales

    Returns:
    --------
    stats : dict - statistiques
    """
    if len(events_df) == 0:
        return {}

    # Calculer l'intervalle moyen entre événements
    if len(events_df) > 1:
        time_diffs = events_df['timestamp'].diff().dropna()
        avg_interval = time_diffs.mean()
    else:
        avg_interval = pd.Timedelta(0)

    # Calculer les variations de prix entre événements
    price_changes = events_df['price'].diff().dropna()

    stats = {
        'total_events': len(events_df),
        'buy_signals': len(events_df[events_df['type'] == 'buy']),
        'sell_signals': len(events_df[events_df['type'] == 'sell']),
        'avg_interval': avg_interval,
        'avg_price_change': price_changes.mean(),
        'max_price_change': price_changes.max(),
        'min_price_change': price_changes.min()
    }

    return stats


def filter_events_by_type(events_df, event_type):
    """
    Filtre les événements par type

    Parameters:
    -----------
    events_df : DataFrame - tous les événements
    event_type : str - 'buy' ou 'sell'

    Returns:
    --------
    filtered_df : DataFrame - événements filtrés
    """
    return events_df[events_df['type'] == event_type].copy()