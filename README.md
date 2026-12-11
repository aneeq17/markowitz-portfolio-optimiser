# Markowitz and Single-Index Model portfolio optimiser

A Python rebuild of the Excel portfolio model I built in an investments course at UNSW (2025). It takes any list of tickers and finds:

- the **global minimum-variance portfolio**, with and without short sales
- the **maximum-Sharpe (tangency) portfolio**, with and without short sales
- the **utility-maximising portfolio** for a chosen risk aversion
- all of the above again using the **Single-Index Model** covariance matrix, which needs 2n + 1 estimates instead of n(n+1)/2

```bash
pip install -r requirements.txt
python portfolio_optimiser.py                                    # ten stocks, 2014-2018
python portfolio_optimiser.py AAPL MSFT JPM XOM --start 2019-01-01 --end 2024-12-31 --risk-aversion 3
```

## Validation against my original Excel model

I ran the script on the same 60 months of returns (Jan 2014 to Dec 2018) for ten US stocks: Adobe, McDonald's, BlackRock, Alphabet, Amazon, Mastercard, IBM, JPMorgan, Walmart and Chevron. It reproduces the Excel Solver answers. Figures are annualised, with a 3% risk-free rate.

| Portfolio | Return | Std dev | Sharpe |
| --- | --- | --- | --- |
| Markowitz max-Sharpe, long only | 22.5% | 14.0% | 1.39 |
| Markowitz max-Sharpe, shorts allowed | 52.5% | 26.4% | 1.88 |
| Markowitz GMVP, long only | 11.5% | 10.5% | 0.81 |
| **SIM max-Sharpe, long only** | **23.6%** | **14.2%** | **1.45** |

The long-only Markowitz tangency portfolio holds:

| Stock | Weight |
| --- | --- |
| Adobe | 45% |
| McDonald's | 42% |
| JPMorgan | 5% |
| Amazon | 4% |
| Mastercard | 4% |

## What it shows

- **Shorting buys Sharpe ratio, at a cost.** It lifts the in-sample Sharpe from 1.39 to 1.88, but the weights become extreme (for example -71% BlackRock), and that rarely survives out of sample.
- **The SIM gives similar answers with far fewer estimates.** The difference is that it spreads weight to Amazon and Mastercard, because it ignores correlations the market factor doesn't explain.
- **In-sample optimisation overfits.** Mean returns from five years of data are noisy, so these weights are a starting point for judgement, not a recommendation.

*Aneeq Mohamed, UNSW Economics (Econometrics and Finance). Educational tool, not investment advice.*
