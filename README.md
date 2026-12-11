# deribit-polymarket-scanner

Compares Polymarket crypto binary markets against Deribit options-implied probabilities to find mispricings.

## What it does

Scans Polymarket for BTC and ETH binary markets, builds a vol surface from Deribit option quotes and per-expiry forwards, and prices each market by payoff type:

| Market type | Example | Model |
|---|---|---|
| Digital option | "Will BTC be above $100K on Dec 31?" | N(d₂) via Black-Scholes |
| Range market | "Will BTC be between $80K and $82K on May 10?" | Digital call spread |
| Barrier / one-touch | "Will BTC reach $150K in 2026?" | GBM first-passage (Reiner-Rubinstein) |

For each matched market the scanner reports the Polymarket Gamma YES price, Deribit-implied probability, **Edge** (`PM price - Deribit-implied`: positive signals `BUY_NO`, negative signals `BUY_YES`), return/APY, and Gamma-reported liquidity ($).

## Usage

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run a scan or continuous polling loop:

```bash
python3 scripts/deribit_scanner.py
python3 scripts/deribit_scanner.py --min-edge 5 --min-liquidity 10000
python3 scripts/deribit_scanner.py --no-llm --loop --interval 600
```

Run tests:

```bash
PYTHONPATH=src python3 -m pytest
```

### Flags

| Flag | Default | Description |
|---|---|---|
| `--min-edge` | `3.0` | Minimum edge % to display |
| `--min-liquidity` | `10000` | Minimum Polymarket liquidity ($) |
| `--no-llm` | off | Regex-only market matching (LLM fallback requires optional `dspy-ai` and a configured DSPy LM) |
| `--loop` | off | Run continuously |
| `--interval` | `600` | Seconds between scans (with `--loop`) |
| `--risk-free-rate` | `0.05` | Continuously compounded rate for barrier/one-touch GBM drift |
| `-v`, `--verbose` | off | Verbose logging |

## Data sources

Both APIs are public and require no authentication:

- **Polymarket** — Gamma `/events` endpoint filtered to crypto markets
- **Deribit** — `/public/get_index_price` and `/public/get_book_summary_by_currency`

## Caveats

This is a statistical pricing tool, not risk-free arbitrage.

- **Hedging cost**: Polymarket settles binary outcomes while Deribit trades vanilla options; spread replication carries pin risk near expiry.
- **Vol surface extrapolation**: Probabilities for strikes outside Deribit's quoted grid are extrapolated and marked `~`.
- **Barrier monitoring bias**: Reiner-Rubinstein assumes continuous GBM monitoring, whereas Polymarket barrier markets resolve on 1-minute candles, so the continuous model slightly overstates touch probability.
- **Basis and staleness**: Polymarket's resolution oracle can diverge from Deribit's index, and vol snapshots age quickly in fast markets.

The scanner is read-only and never opens, modifies, or closes positions.
