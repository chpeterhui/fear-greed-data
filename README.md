# Market Mood data

Daily sentiment scores for the **Market Mood** iPhone app: one score for the US stock market and one for crypto, from 0 (Extreme Fear) to 100 (Extreme Greed).

- **Feed:** [`mood.json`](mood.json), updated twice a day by [`.github/workflows/publish.yml`](.github/workflows/publish.yml)
- **Method:** [`pipeline/mood.py`](pipeline/mood.py). Stocks use public data from FRED (Federal Reserve Bank of St. Louis); crypto uses Kraken public market data. Only derived 0–100 scores are published, never the underlying price series.
- [Privacy policy](PRIVACY.md) · [Support](SUPPORT.md)

For information only, not investment advice.
