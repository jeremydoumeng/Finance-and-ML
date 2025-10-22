import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf, OAS


def download_data(tickers, start, end):
    """Télécharge les données et calcule les returns"""
    data = yf.download(tickers, start=start, end=end, auto_adjust=True)
    if len(tickers) == 1:
        prices = data['Close']
    else:
        prices = data['Close']
    returns = prices.pct_change().dropna()
    return returns


def shrink_covariance(returns, method='ledoit_wolf'):
    """
    Estime la matrice de covariance avec shrinkage
    Methods: 'ledoit_wolf', 'oas', 'sample'
    """
    if method == 'ledoit_wolf':
        lw = LedoitWolf()
        cov_matrix = lw.fit(returns).covariance_
    elif method == 'oas':
        oas = OAS()
        cov_matrix = oas.fit(returns).covariance_
    else:  # sample
        cov_matrix = returns.cov().values

    return cov_matrix


def estimate_expected_returns(returns, method='historical'):
    """
    Estime les returns espérés
    Methods: 'historical', 'ewma', 'capm'
    """
    if method == 'historical':
        mu = returns.mean().values
    elif method == 'ewma':
        # Exponentially Weighted Moving Average
        mu = returns.ewm(span=60).mean().iloc[-1].values
    else:
        mu = returns.mean().values

    return mu


def robust_mean_variance(returns, target_return=None, gamma=1.0,
                         lambda_l2=0.01, lambda_l1=0.0,
                         cov_method='ledoit_wolf',
                         long_only=True, max_weight=1.0):
    """
    Robust Mean-Variance Optimization

    Parameters:
    -----------
    returns : DataFrame - returns historiques
    target_return : float - return cible (None = max Sharpe)
    gamma : float - risk aversion parameter (plus élevé = plus conservateur)
    lambda_l2 : float - L2 regularization (Ridge)
    lambda_l1 : float - L1 regularization (Lasso, pour sparsity)
    cov_method : str - 'ledoit_wolf', 'oas', 'sample'
    long_only : bool - contrainte long only
    max_weight : float - poids maximum par actif

    Returns:
    --------
    dict avec weights et métriques
    """
    n_assets = len(returns.columns)

    # Estimation robuste
    mu = estimate_expected_returns(returns, method='ewma')
    Sigma = shrink_covariance(returns, method=cov_method)

    # Fonction objectif : -return + gamma * risk + regularization
    def objective(w):
        portfolio_return = w @ mu
        portfolio_risk = w @ Sigma @ w
        l2_penalty = lambda_l2 * (w @ w)
        l1_penalty = lambda_l1 * np.sum(np.abs(w))

        # On minimise : -return + gamma*risk + penalties
        return -portfolio_return + gamma * portfolio_risk + l2_penalty + l1_penalty

    # Contraintes
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]  # sum = 1

    if target_return is not None:
        constraints.append({'type': 'eq', 'fun': lambda w: w @ mu - target_return})

    # Bornes
    if long_only:
        bounds = tuple((0, max_weight) for _ in range(n_assets))
    else:
        bounds = tuple((-max_weight, max_weight) for _ in range(n_assets))

    # Point initial
    w0 = np.ones(n_assets) / n_assets

    # Optimisation
    result = minimize(objective, w0, method='SLSQP',
                      bounds=bounds, constraints=constraints)

    if not result.success:
        print(f" Optimisation warning: {result.message}")

    weights = result.x

    # Calcul des métriques
    portfolio_return = weights @ mu * 252
    portfolio_vol = np.sqrt(weights @ Sigma @ weights) * np.sqrt(252)
    sharpe = portfolio_return / portfolio_vol if portfolio_vol > 0 else 0

    # Diversification ratio
    individual_vols = np.sqrt(np.diag(Sigma)) * np.sqrt(252)
    diversification = (weights @ individual_vols) / portfolio_vol if portfolio_vol > 0 else 0

    return {
        'weights': weights,
        'return': portfolio_return,
        'volatility': portfolio_vol,
        'sharpe': sharpe,
        'diversification': diversification
    }


def efficient_frontier(returns, n_points=50, **kwargs):
    """Calcule la frontière efficiente"""
    mu = estimate_expected_returns(returns, method='ewma')
    min_return = mu.min() * 252
    max_return = mu.max() * 252

    target_returns = np.linspace(min_return, max_return, n_points)
    frontier = []

    for target in target_returns:
        try:
            result = robust_mean_variance(returns, target_return=target / 252, **kwargs)
            result['target_return'] = target
            frontier.append(result)
        except:
            continue

    return pd.DataFrame(frontier)


def compare_methods(returns):
    """Compare différentes méthodes d'optimisation"""
    results = {}

    # 1. Robust MV (Ledoit-Wolf + L2)
    results['Robust MV (LW+L2)'] = robust_mean_variance(
        returns, gamma=1.0, lambda_l2=0.01, cov_method='ledoit_wolf'
    )

    # 2. Robust MV (OAS + L2)
    results['Robust MV (OAS+L2)'] = robust_mean_variance(
        returns, gamma=1.0, lambda_l2=0.01, cov_method='oas'
    )

    # 3. Naïve (sample covariance, no regularization)
    results['Naive MV'] = robust_mean_variance(
        returns, gamma=1.0, lambda_l2=0.0, cov_method='sample'
    )

    return results


def plot_results(returns, results, tickers):
    """Visualise les résultats"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Frontière efficiente avec portfolios optimaux
    ax = axes[0, 0]

    # Calculer frontière pour méthode robuste
    print("\n Calcul de la frontière efficiente...")
    frontier_robust = efficient_frontier(returns, n_points=30, gamma=1.0,
                                         lambda_l2=0.01, cov_method='ledoit_wolf')
    frontier_naive = efficient_frontier(returns, n_points=30, gamma=1.0,
                                        lambda_l2=0.0, cov_method='sample')

    ax.plot(frontier_robust['volatility'], frontier_robust['return'],
            'b-', linewidth=2, label='Robust (LW+L2)', alpha=0.7)
    ax.plot(frontier_naive['volatility'], frontier_naive['return'],
            'r--', linewidth=2, label='Naive (Sample)', alpha=0.5)

    # Marquer les portfolios optimaux
    colors = plt.cm.tab10(range(len(results)))
    for (name, port), color in zip(results.items(), colors):
        ax.scatter(port['volatility'], port['return'],
                   s=200, marker='*', c=[color],
                   edgecolors='black', linewidth=2, label=name, zorder=5)

    ax.set_xlabel('Volatilité (annualisée)', fontweight='bold', fontsize=12)
    ax.set_ylabel('Return (annualisé)', fontweight='bold', fontsize=12)
    ax.set_title('Frontière Efficiente - Robust vs Naive', fontweight='bold', fontsize=14)
    ax.legend(fontsize=9, loc='best')
    ax.grid(alpha=0.3)

    # 2. Allocations
    ax = axes[0, 1]
    n_portfolios = len(results)
    x = np.arange(n_portfolios)
    width = 0.8 / len(tickers)

    colors_assets = plt.cm.Set3(np.linspace(0, 1, len(tickers)))
    for i, ticker in enumerate(tickers):
        weights = [p['weights'][i] * 100 for p in results.values()]
        ax.bar(x + i * width, weights, width, label=ticker,
               color=colors_assets[i], alpha=0.8)

    ax.set_ylabel('Allocation (%)', fontweight='bold', fontsize=12)
    ax.set_title('Comparaison des Allocations', fontweight='bold', fontsize=14)
    ax.set_xticks(x + width * (len(tickers) - 1) / 2)
    ax.set_xticklabels([n.replace('_', ' ') for n in results.keys()],
                       rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis='y')

    # 3. Sharpe Ratio comparison
    ax = axes[1, 0]
    sharpes = [p['sharpe'] for p in results.values()]
    bars = ax.barh(list(results.keys()), sharpes, alpha=0.7,
                   color=plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(sharpes))))
    ax.set_xlabel('Sharpe Ratio', fontweight='bold', fontsize=12)
    ax.set_title('Comparaison Sharpe Ratios', fontweight='bold', fontsize=14)
    ax.grid(alpha=0.3, axis='x')

    # Ajouter les valeurs sur les barres
    for bar, sharpe in zip(bars, sharpes):
        ax.text(sharpe + 0.02, bar.get_y() + bar.get_height() / 2,
                f'{sharpe:.3f}', va='center', fontsize=10)

    # 4. Risk-Return metrics
    ax = axes[1, 1]
    names = list(results.keys())
    returns_list = [p['return'] * 100 for p in results.values()]
    vols = [p['volatility'] * 100 for p in results.values()]

    x_pos = np.arange(len(names))
    width = 0.35

    bars1 = ax.bar(x_pos - width / 2, returns_list, width, label='Return (%)',
                   alpha=0.8, color='green')
    bars2 = ax.bar(x_pos + width / 2, vols, width, label='Volatilité (%)',
                   alpha=0.8, color='red')

    ax.set_ylabel('Pourcentage (%)', fontweight='bold', fontsize=12)
    ax.set_title('Return vs Volatilité', fontweight='bold', fontsize=14)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    return fig


def print_results(results, tickers):
    """Affiche les résultats détaillés"""
    print("\n" + "=" * 90)
    print("📊 RÉSULTATS ROBUST MEAN-VARIANCE OPTIMIZATION")
    print("=" * 90)

    for name, port in results.items():
        print(f"\ {name.upper()}")
        print(f"   Return annuel:        {port['return'] * 100:6.2f}%")
        print(f"   Volatilité:           {port['volatility'] * 100:6.2f}%")
        print(f"   Sharpe Ratio:         {port['sharpe']:6.3f}")
        print(f"   Diversification:      {port['diversification']:6.3f}")
        print(f"   Allocations:")

        # Trier par poids pour meilleure lisibilité
        weights_sorted = sorted(zip(tickers, port['weights']),
                                key=lambda x: x[1], reverse=True)
        for ticker, weight in weights_sorted:
            if weight > 0.001:  # Afficher seulement si > 0.1%
                print(f"      {ticker:6s}: {weight * 100:5.1f}%")


# ===== UTILISATION =====
if __name__ == "__main__":
    # Configuration
    tickers = [
        # Mega-cap Tech (8)
        'AAPL',  # Apple
        'MSFT',  # Microsoft
        'GOOGL',  # Alphabet
        'AMZN',  # Amazon
        'NVDA',  # NVIDIA
        'META',  # Meta (Facebook)
        'TSLA',  # Tesla
        'NFLX',  # Netflix

        # Finance (6)
        'JPM',  # JPMorgan Chase
        'BAC',  # Bank of America
        'GS',  # Goldman Sachs
        'MS',  # Morgan Stanley
        'V',  # Visa
        'MA',  # Mastercard

        # Consumer (5)
        'WMT',  # Walmart
        'HD',  # Home Depot
        'NKE',  # Nike
        'SBUX',  # Starbucks
        'MCD',  # McDonald's

        # Healthcare (4)
        'JNJ',  # Johnson & Johnson
        'PFE',  # Pfizer
        'UNH',  # UnitedHealth
        'ABBV',  # AbbVie

        # Industrial & Energy (4)
        'BA',  # Boeing
        'CAT',  # Caterpillar
        'XOM',  # ExxonMobil
        'CVX',  # Chevron

        # Semiconductors (3)
        'AMD',  # AMD
        'INTC',  # Intel
        'QCOM',  # Qualcomm
    ]
    start = '2020-01-01'
    end = '2024-10-20'

    print(" Téléchargement des données...")
    returns = download_data(tickers, start, end)
    results = compare_methods(returns)
    print_results(results, tickers)
    fig = plot_results(returns, results, tickers)
    fig.savefig('portfolio-analysis/robust_portfolio_optimization.png', dpi=150, bbox_inches='tight')
    # Sauvegarder les résultats
    results_df = pd.DataFrame(results).T
    results_df.to_csv('portfolio-analysis/robust_portfolios.csv')


    plt.show()