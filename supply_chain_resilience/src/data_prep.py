"""Préparation des données : sous-ensemble M5 et zone portuaire AIS."""
import urllib.request
import numpy as np
import pandas as pd
from .config import *
from .synthetic import generate_synthetic_m5, generate_synthetic_ais


# ====================================================================== M5
def build_m5_subset(n_items=N_ITEMS, store_id=STORE_ID, dept_id=DEPT_ID, state_id=STATE_ID):
    """Construit (et sauvegarde) l'historique long des `n_items` produits les plus vendus."""
    d = get_m5_dir()
    sales_file = find_sales_file(d)
    cal = pd.read_csv(d / "calendar.csv", parse_dates=["date"])

    parts = []
    for chunk in pd.read_csv(sales_file, chunksize=5000):
        parts.append(chunk[(chunk.store_id == store_id) & (chunk.dept_id == dept_id)])
    sales = pd.concat(parts, ignore_index=True)
    day_cols = [c for c in sales.columns if c.startswith("d_")]

    # choix des produits : volumes élevés, demande peu intermittente
    recent = sales[day_cols[-365:]]
    vol = recent.sum(axis=1)
    zero_share = (recent == 0).mean(axis=1)
    order = vol[zero_share < 0.5].sort_values(ascending=False).head(n_items).index
    sales = sales.loc[order].copy()
    items = sales["item_id"].tolist()

    long = sales.melt(id_vars=["item_id", "dept_id", "cat_id", "store_id", "state_id"],
                      value_vars=day_cols, var_name="d", value_name="sales")
    cal = cal.rename(columns={f"snap_{state_id}": "snap"})
    keep = ["d", "date", "wm_yr_wk", "wday", "month", "year",
            "event_name_1", "event_type_1", "snap"]
    long = long.merge(cal[keep], on="d", how="left")

    pp = []
    for chunk in pd.read_csv(d / "sell_prices.csv", chunksize=1_000_000):
        pp.append(chunk[(chunk.store_id == store_id) & (chunk.item_id.isin(items))])
    prices = pd.concat(pp, ignore_index=True)[["item_id", "wm_yr_wk", "sell_price"]]

    long = long.merge(prices, on=["item_id", "wm_yr_wk"], how="left")
    long = long.sort_values(["item_id", "date"]).reset_index(drop=True)
    long["sell_price"] = long.groupby("item_id")["sell_price"].transform(lambda s: s.ffill().bfill())
    long["sales"] = long["sales"].astype(float)

    long.to_parquet(PROCESSED / "m5_subset.parquet", index=False)
    cal[keep].to_parquet(PROCESSED / "m5_calendar.parquet", index=False)
    prices.to_parquet(PROCESSED / "m5_prices.parquet", index=False)
    set_data_source("m5", "réel (Kaggle M5)" if get_m5_dir() == M5_DIR else "synthétique")
    return long


# ====================================================================== AIS
def download_ais(days=AIS_DAYS):
    """Télécharge les fichiers AIS journaliers de MarineCadastre (zip, ~150 Mo chacun)."""
    paths = []
    for day in days:
        y, m, dd = day.split("-")
        url = AIS_URL.format(year=y, month=m, day=dd)
        dest = AIS_DIR / f"AIS_{y}_{m}_{dd}.zip"
        if not dest.exists():
            print("Téléchargement", url)
            urllib.request.urlretrieve(url, dest)
        paths.append(dest)
    return paths


def prepare_ais_zone(bbox=PORT_BBOX, vessel_types=CARGO_TANKER_TYPES):
    """Filtre les fichiers AIS réels sur la zone portuaire (cargos/tankers).
    S'il n'y a aucun fichier réel : génère un trafic synthétique."""
    files = sorted(AIS_DIR.glob("AIS_*.zip")) + sorted(AIS_DIR.glob("AIS_*.csv"))
    cols = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Heading",
            "VesselName", "VesselType", "Status"]
    if not files:
        print("Aucun fichier AIS réel -> données SYNTHÉTIQUES générées.")
        df = generate_synthetic_ais(AIS_ZONE_FILE)
        set_data_source("ais", "synthétique")
        return df
    out = []
    for f in files:
        print("Lecture", f.name)
        for chunk in pd.read_csv(f, usecols=cols, chunksize=500_000):
            m = (chunk.LAT.between(bbox["lat_min"], bbox["lat_max"])
                 & chunk.LON.between(bbox["lon_min"], bbox["lon_max"])
                 & chunk.VesselType.between(*vessel_types))
            if m.any():
                out.append(chunk[m])
    df = pd.concat(out, ignore_index=True)
    df["BaseDateTime"] = pd.to_datetime(df["BaseDateTime"])
    df = df.drop_duplicates(["MMSI", "BaseDateTime"]).sort_values(["MMSI", "BaseDateTime"])
    df.to_parquet(AIS_ZONE_FILE, index=False)
    set_data_source("ais", "réel (MarineCadastre)")
    return df
