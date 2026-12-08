"""Step 1: load and clean CAS Loss Reserving Database data.

Put the CSV you downloaded from the CAS website in a folder called data/
and change DATA_FILE below if your file has a different name.
"""
from pathlib import Path

import pandas as pd

DATA_FILE = Path("data/comauto_pos_98-07.csv")
LAST_KNOWN_YEAR = 2007  # the supplied data covers accident years 1998-2007


def find_col(df, *names):
    """Find a CAS column across line-of-business naming variations."""
    matches = [
        column
        for column in df.columns
        if any(column == name or column.startswith(name) for name in names)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one matching column for {names}, got {matches}")
    return matches[0]


def load_raw(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"CSV not found: {path}\n"
            "Place the CAS data file in the data/ directory or update DATA_FILE "
            "in load_clean.py."
        )

    df = pd.read_csv(path)
    print("Shape (rows, columns):", df.shape)
    print("Columns:", list(df.columns))
    print(df.head(), "\n")
    return df


def clean(df):
    # 1. Rename to short, readable names
    df = df.rename(
        columns={
            "GRCODE": "company_code",
            "GRNAME": "company_name",
            "AccidentYear": "accident_year",
            "DevelopmentYear": "calendar_year",
            "DevelopmentLag": "dev_lag",
            find_col(df, "CumPaidLoss_", "CumPaidLoss"): "paid",
            find_col(df, "IncurLoss_", "IncurredLosses"): "incurred",
            find_col(df, "EarnedPremNet_", "EarnedPremNet"): "premium",
        }
    )
    df = df[
        ["company_code", "company_name", "accident_year",
         "calendar_year", "dev_lag", "paid", "incurred", "premium"]
    ]

    # 2. Basic quality checks
    print("Missing values per column:\n", df.isna().sum(), "\n")
    df = df.dropna(subset=["paid", "incurred"])
    df = df.drop_duplicates()

    # Calendar year should equal accident year + lag - 1
    bad = df["calendar_year"] != df["accident_year"] + df["dev_lag"] - 1
    print("Rows where calendar year doesn't line up:", int(bad.sum()))
    df = df[~bad]

    print("Rows with negative paid losses:", int((df["paid"] < 0).sum()), "\n")
    return df


def pick_company(df):
    """Keep one insurer with a complete 10x10 grid (100 rows),
    choosing the one with the most total premium."""
    counts = df.groupby("company_code").size()
    complete = counts[counts == 100].index
    df = df[df["company_code"].isin(complete)]

    # premium is repeated across development lags, so use lag 1 only
    size = df[df["dev_lag"] == 1].groupby("company_code")["premium"].sum()
    chosen = size.idxmax()
    print(f"{len(complete)} insurers have complete data. Chose company_code {chosen}.")
    return df[df["company_code"] == chosen]


def build_triangles(df):
    """Split into what was known at end of 2007 (the triangle you reserve from)
    and the later development (the answer key you can check against)."""
    known = df[df["calendar_year"] <= LAST_KNOWN_YEAR]
    later = df[df["calendar_year"] > LAST_KNOWN_YEAR]

    triangle = known.pivot_table(
        index="accident_year", columns="dev_lag", values="paid", aggfunc="sum"
    )
    full_square = df.pivot_table(
        index="accident_year", columns="dev_lag", values="paid", aggfunc="sum"
    )
    return triangle, full_square, later


def main():
    df = load_raw(DATA_FILE)
    df = clean(df)
    df = pick_company(df)
    triangle, full_square, _ = build_triangles(df)

    print(f"\nPaid loss triangle (known as of end of {LAST_KNOWN_YEAR}):")
    print(triangle.round(0))

    Path("output").mkdir(exist_ok=True)
    triangle.to_csv("output/paid_triangle.csv")
    full_square.to_csv("output/paid_full_square.csv")
    print("\nSaved output/paid_triangle.csv and output/paid_full_square.csv")


if __name__ == "__main__":
    main()