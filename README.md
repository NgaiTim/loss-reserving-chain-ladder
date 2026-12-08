# loss-reserving-chain-ladder
P&amp;C Project

## Preparing the data

Download the CAS Loss Reserving Database CSV and place it in a `data/`
directory at the project root. The script expects:

```text
data/comauto_pos_98-07.csv
```

If the downloaded file has a different name or location, update `DATA_FILE`
in `load_clean.py`.

Run the script with:

```bash
python3 load_clean.py
```

## Steps

Install dependencies with `pip install -r requirements.txt`, then run the steps in order:

1. `python3 load_clean.py`: cleans the CAS data, picks the largest insurer
   with a complete 10x10 grid, and saves the paid triangle (known at end of 2007)
   and the full square (the later development, used as the answer key).
2. `python3 chain_ladder.py`: computes age-to-age factors, compares several
   averaging methods, projects ultimate losses and reserves, and backtests the
   projection against the actual development. It writes `link_ratios.csv`,
   `ldf_averages.csv`, `chain_ladder_results.csv` and `backtest.csv` to `output/`.

Settings at the top of `chain_ladder.py`: `SELECTED_AVERAGE` picks which average
is used, and `TAIL_FACTOR` sets development beyond lag 10.
