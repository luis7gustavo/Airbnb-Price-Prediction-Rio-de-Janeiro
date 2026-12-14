"""Parse Inside Airbnb's Rio snapshot, whose listing prices are already in BRL."""
import pandas as pd


def clean_price(df):
    result = df.copy()
    numeric = result["price"].astype("string").str.replace(r"[$,]", "", regex=True)
    result["preco_brl"] = pd.to_numeric(numeric, errors="coerce")
    return result.dropna(subset=["preco_brl"])
