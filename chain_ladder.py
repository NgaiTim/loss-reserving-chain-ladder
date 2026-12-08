"""Step 2: chain ladder reserve estimate, checked against actual development.

Reads the triangles saved by load_clean.py, then:
  1. computes age-to-age (link) ratios,
  2. averages them several ways and selects development factors,
  3. projects ultimate losses and the unpaid reserve for each accident year,
  4. compares the projection with what was actually paid later (the backtest).

Run load_clean.py first.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path("output")
TAIL_FACTOR = 1.0  # development beyond lag 10 assumed negligible; revisit if needed
SELECTED_AVERAGE = "volume_weighted"  # which row of the averages table to use


def load_triangles():
    triangle = pd.read_csv(OUTPUT / "paid_triangle.csv", index_col="accident_year")
    full_square = pd.read_csv(OUTPUT / "paid_full_square.csv", index_col="accident_year")
    triangle.columns = triangle.columns.astype(int)
    full_square.columns = full_square.columns.astype(int)
    return triangle, full_square


def link_ratios(triangle):
    """Age-to-age factors: paid at lag k+1 divided by paid at lag k."""
    lags = triangle.columns
    ratios = pd.DataFrame(index=triangle.index)
    for k, k_next in zip(lags[:-1], lags[1:]):
        ratios[f"{k}-{k_next}"] = triangle[k_next] / triangle[k]
    return ratios


def average_factors(triangle, ratios):
    """Common ways of averaging the link ratios in each column."""
    lags = triangle.columns
    rows = {}

    # Volume-weighted: sum of next-lag losses / sum of current-lag losses,
    # using only accident years that have both values.
    vw = []
    for k, k_next in zip(lags[:-1], lags[1:]):
        both = triangle[[k, k_next]].dropna()
        vw.append(both[k_next].sum() / both[k].sum())
    rows["volume_weighted"] = vw

    rows["simple_average"] = ratios.mean().tolist()
    rows["latest_3_simple"] = [col.dropna().tail(3).mean() for _, col in ratios.items()]

    def mean_excluding_hi_lo(col):
        col = col.dropna()
        if len(col) <= 2:
            return col.mean()
        return col.sort_values().iloc[1:-1].mean()

    rows["excl_high_low"] = [mean_excluding_hi_lo(col) for _, col in ratios.items()]

    return pd.DataFrame(rows, index=ratios.columns).T


def project(triangle, selected):
    """Ultimate and reserve by accident year from the selected factors."""
    # Cumulative development factor to ultimate for each lag (including tail).
    ldf = np.append(selected.values, TAIL_FACTOR)
    cdf = np.cumprod(ldf[::-1])[::-1]
    cdf = pd.Series(cdf, index=triangle.columns, name="cdf_to_ult")

    latest_lag = triangle.notna().sum(axis=1)
    latest_paid = triangle.apply(lambda row: row.dropna().iloc[-1], axis=1)

    result = pd.DataFrame({
        "latest_lag": latest_lag,
        "paid_to_date": latest_paid,
        "cdf_to_ult": latest_lag.map(cdf),
    })
    result["ultimate"] = result["paid_to_date"] * result["cdf_to_ult"]
    result["reserve"] = result["ultimate"] - result["paid_to_date"]
    return result, cdf


def backtest(result, full_square):
    """Compare projected ultimate with actual paid at lag 10."""
    actual_ult = full_square[full_square.columns.max()]
    bt = result[["paid_to_date", "ultimate", "reserve"]].copy()
    bt["actual_ultimate"] = actual_ult
    bt["actual_reserve"] = bt["actual_ultimate"] - bt["paid_to_date"]
    bt["error"] = bt["ultimate"] - bt["actual_ultimate"]
    bt["reserve_error_pct"] = np.where(
        bt["actual_reserve"] != 0, bt["error"] / bt["actual_reserve"] * 100, np.nan
    )
    return bt


def main():
    triangle, full_square = load_triangles()

    ratios = link_ratios(triangle)
    averages = average_factors(triangle, ratios)
    selected = averages.loc[SELECTED_AVERAGE]

    result, cdf = project(triangle, selected)
    bt = backtest(result, full_square)

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    print("Age-to-age factors:\n", ratios.round(3), "\n")
    print("Averages:\n", averages.round(4), "\n")
    print(f"Selected ({SELECTED_AVERAGE}), tail = {TAIL_FACTOR}")
    print("Cumulative factors to ultimate:\n", cdf.round(4), "\n")
    print("Chain ladder projection:\n", result.round({"cdf_to_ult": 4, "ultimate": 0, "reserve": 0}), "\n")
    print("Backtest against actual development:\n", bt.round(1), "\n")

    total_res = bt["reserve"].sum()
    actual_res = bt["actual_reserve"].sum()
    print(f"Total estimated reserve: {total_res:,.0f}")
    print(f"Total actual reserve:    {actual_res:,.0f}")
    print(f"Difference:              {total_res - actual_res:,.0f} "
          f"({(total_res / actual_res - 1) * 100:+.1f}%)")

    # Which averaging method would have been closest, for reference.
    print("\nTotal reserve by averaging method (actual = "
          f"{actual_res:,.0f}):")
    for method in averages.index:
        method_res = project(triangle, averages.loc[method])[0]["reserve"].sum()
        print(f"  {method:<16} {method_res:>12,.0f}  ({(method_res / actual_res - 1) * 100:+.1f}%)")

    ratios.to_csv(OUTPUT / "link_ratios.csv")
    averages.to_csv(OUTPUT / "ldf_averages.csv")
    result.to_csv(OUTPUT / "chain_ladder_results.csv")
    bt.to_csv(OUTPUT / "backtest.csv")
    print("\nSaved link_ratios, ldf_averages, chain_ladder_results and backtest CSVs to output/")


if __name__ == "__main__":
    main()
