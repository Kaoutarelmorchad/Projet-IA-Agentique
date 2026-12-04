"""Générateurs de données synthétiques (mode secours si M5 / AIS réels absents).

Les fichiers produits ont le même format que les données réelles :
le reste du pipeline n'a donc aucune modification à subir.
"""
import numpy as np
import pandas as pd
from pathlib import Path


# ====================================================================== M5
def generate_synthetic_m5(out_dir, n_items=40, n_days=1941, horizon=28, seed=42):
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = n_days + horizon
    dates = pd.date_range("2011-01-29", periods=total, freq="D")

    cal = pd.DataFrame({"date": dates})
    iso = dates.isocalendar()
    cal["wm_yr_wk"] = ((iso["year"].astype(int) % 100) * 100 + iso["week"].astype(int) + 10000).values
    cal["weekday"] = dates.day_name()
    cal["wday"] = ((dates.dayofweek + 2) % 7) + 1          # samedi = 1 (convention M5)
    cal["month"] = dates.month
    cal["year"] = dates.year
    cal["d"] = [f"d_{i + 1}" for i in range(total)]

    ev = [None] * total
    evt = [None] * total
    for i, dt in enumerate(dates):
        if dt.month == 12 and dt.day == 25:
            ev[i], evt[i] = "Christmas", "National"
        elif dt.month == 7 and dt.day == 4:
            ev[i], evt[i] = "IndependenceDay", "National"
        elif dt.month == 1 and dt.day == 1:
            ev[i], evt[i] = "NewYear", "National"
        elif dt.month == 11 and dt.dayofweek == 3 and 22 <= dt.day <= 28:
            ev[i], evt[i] = "Thanksgiving", "National"
        elif dt.month == 2 and dt.dayofweek == 6 and dt.day <= 7:
            ev[i], evt[i] = "SuperBowl", "Sporting"
    cal["event_name_1"], cal["event_type_1"] = ev, evt
    cal["event_name_2"], cal["event_type_2"] = None, None
    snap = (dates.day <= 10).astype(int)
    cal["snap_CA"], cal["snap_TX"], cal["snap_WI"] = snap, snap, snap

    week_pat = np.array([0.85, 0.85, 0.90, 0.95, 1.10, 1.35, 1.20])   # lundi..dimanche
    yearly = 1 + 0.15 * np.sin(2 * np.pi * (dates.dayofyear.values - 60) / 365.25)
    t = np.arange(total)
    weeks = pd.unique(cal["wm_yr_wk"])
    wk_index = pd.Series(np.arange(len(weeks)), index=weeks)
    week_of_day = wk_index.loc[cal["wm_yr_wk"]].values
    has_event = np.array([e is not None for e in ev])

    sales_rows, price_rows = [], []
    for i in range(n_items):
        item = f"FOODS_3_{i + 1:03d}"
        base = rng.gamma(2.0, 2.5) + 1.5
        trend = rng.normal(0.0002, 0.0003)
        p0 = rng.uniform(1.0, 8.0)
        wp = p0 * np.exp(np.cumsum(rng.normal(0, 0.01, len(weeks))))
        promo = rng.random(len(weeks)) < 0.06
        wp = np.round(np.where(promo, wp * 0.8, wp), 2)
        price_day = wp[week_of_day]
        elasticity = rng.uniform(-1.5, -0.5)
        lam = (base * week_pat[dates.dayofweek.values] * yearly * (1 + trend * t)
               * (1 + 0.08 * snap) * (price_day / np.median(wp)) ** elasticity)
        lam = np.where(has_event, lam * 1.15, lam)
        s = rng.poisson(np.clip(lam, 0.01, None))[:n_days]
        row = {"id": f"{item}_CA_1_evaluation", "item_id": item, "dept_id": "FOODS_3",
               "cat_id": "FOODS", "store_id": "CA_1", "state_id": "CA"}
        row.update({f"d_{k + 1}": int(v) for k, v in enumerate(s)})
        sales_rows.append(row)
        price_rows.append(pd.DataFrame({"store_id": "CA_1", "item_id": item,
                                        "wm_yr_wk": weeks, "sell_price": wp}))

    cal_out = cal.copy()
    cal_out["date"] = cal_out["date"].dt.strftime("%Y-%m-%d")
    cal_out.to_csv(out_dir / "calendar.csv", index=False)
    pd.concat(price_rows).to_csv(out_dir / "sell_prices.csv", index=False)
    pd.DataFrame(sales_rows).to_csv(out_dir / "sales_train_evaluation.csv", index=False)
    return out_dir


# ====================================================================== AIS
_OUTER = np.array([33.52, -118.46])     # entrée de la zone (large)
_ANCHOR = np.array([33.64, -118.27])    # zone de mouillage (attente)
_BERTH = np.array([33.745, -118.255])   # quai


def _haversine_nm(p0, p1):
    lat0, lon0, lat1, lon1 = map(np.radians, (p0[0], p0[1], p1[0], p1[1]))
    a = np.sin((lat1 - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(lat1) * np.sin((lon1 - lon0) / 2) ** 2
    return 3440.065 * 2 * np.arcsin(np.sqrt(a))


def _bearing(p0, p1):
    lat0, lat1 = np.radians(p0[0]), np.radians(p1[0])
    dlon = np.radians(p1[1] - p0[1])
    y = np.sin(dlon) * np.cos(lat1)
    x = np.cos(lat0) * np.sin(lat1) - np.sin(lat0) * np.cos(lat1) * np.cos(dlon)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


def _segment(p0, p1, speed, t0, rng, status, step_min=10):
    dist = _haversine_nm(p0, p1)
    dur_h = max(dist / max(speed, 0.5), step_min / 60)
    n = max(int(dur_h * 60 / step_min), 1)
    f = np.linspace(0, 1, n, endpoint=False)[:, None]
    pos = p0 + f * (p1 - p0) + rng.normal(0, 0.0006, (n, 2))
    times = [t0 + pd.Timedelta(minutes=step_min * k) for k in range(n)]
    sog = np.clip(rng.normal(speed, 0.6, n), 0.2, None)
    cog = np.full(n, _bearing(p0, p1)) + rng.normal(0, 3, n)
    return pos, times, sog, cog % 360, np.full(n, status), t0 + pd.Timedelta(hours=dur_h)


def generate_synthetic_ais(out_path, days=6, seed=42, disrupted_last_hours=48,
                           severity=20.0, anomaly_rate=0.05):
    """Trafic synthétique cargos/tankers autour d'un port, avec une congestion
    sur les `disrupted_last_hours` dernières heures (attentes x `severity`)."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2023-01-01 00:00:00")
    total_h = days * 24
    end = start + pd.Timedelta(hours=total_h)
    recs = []
    vid = 0
    for h in range(-72, total_h):
        disrupted = h >= total_h - disrupted_last_hours
        rate = 1.1 * (1.6 if disrupted else 1.0)
        for _ in range(rng.poisson(rate)):
            vid += 1
            mmsi = 366000000 + vid
            vtype = int(rng.integers(70, 90))
            name = f"VESSEL {vid:04d}"
            t = start + pd.Timedelta(hours=h, minutes=float(rng.uniform(0, 60)))
            kind = rng.choice(["normal", "loiter"], p=[1 - anomaly_rate / 2, anomaly_rate / 2])
            parts = []
            if kind == "loiter":
                pos0 = _OUTER + rng.normal(0, 0.03, 2)
                n = int(rng.integers(60, 120))
                cog = rng.uniform(0, 360)
                pts = []
                for k in range(n):
                    cog = (cog + rng.normal(0, 45)) % 360
                    pos0 = pos0 + 0.0008 * np.array([np.cos(np.radians(cog)), np.sin(np.radians(cog))])
                    pts.append(pos0.copy())
                pos = np.array(pts)
                times = [t + pd.Timedelta(minutes=10 * k) for k in range(n)]
                parts.append((pos, times, np.clip(rng.normal(3, 1, n), 0.5, None),
                              rng.uniform(0, 360, n), np.zeros(n, int)))
            else:
                mean_wait = 6.0 * (severity if disrupted else 1.0)
                wait_h = float(rng.exponential(mean_wait))
                pos, tm, sog, cog, st, t1 = _segment(_OUTER + rng.normal(0, 0.01, 2), _ANCHOR, 12, t, rng, 0)
                parts.append((pos, tm, sog, cog, st))
                n_w = max(int(wait_h * 6), 1)
                anchor_pt = _ANCHOR + rng.normal(0, 0.012, 2)
                pos = anchor_pt + rng.normal(0, 0.0008, (n_w, 2))
                tm = [t1 + pd.Timedelta(minutes=10 * k) for k in range(n_w)]
                parts.append((pos, tm, np.abs(rng.normal(0.1, 0.1, n_w)), rng.uniform(0, 360, n_w), np.ones(n_w, int)))
                t2 = t1 + pd.Timedelta(hours=wait_h)
                pos, tm, sog, cog, st, t3 = _segment(anchor_pt, _BERTH, 6, t2, rng, 0)
                parts.append((pos, tm, sog, cog, st))
                n_b = int(rng.integers(72, 200))
                pos = _BERTH + rng.normal(0, 0.0003, (n_b, 2))
                tm = [t3 + pd.Timedelta(minutes=10 * k) for k in range(n_b)]
                parts.append((pos, tm, np.zeros(n_b), rng.uniform(0, 360, n_b), np.full(n_b, 5)))
            for pos, tm, sog, cog, st in parts:
                for k in range(len(tm)):
                    recs.append((mmsi, tm[k], pos[k, 0], pos[k, 1], float(sog[k]), float(cog[k]),
                                 int(cog[k]), name, vtype, int(st[k])))
    df = pd.DataFrame(recs, columns=["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG",
                                     "Heading", "VesselName", "VesselType", "Status"])
    df = df[(df.BaseDateTime >= start) & (df.BaseDateTime < end)]
    # trous AIS : quelques navires perdent 6 à 10 h de signal
    ids = df["MMSI"].unique()
    gap_ids = rng.choice(ids, size=max(int(len(ids) * anomaly_rate / 2), 1), replace=False)
    drop = pd.Series(False, index=df.index)
    for m in gap_ids:
        sub = df[df.MMSI == m]
        if len(sub) < 60:
            continue
        g0 = sub.BaseDateTime.min() + (sub.BaseDateTime.max() - sub.BaseDateTime.min()) * 0.3
        g1 = g0 + pd.Timedelta(hours=float(rng.uniform(6, 10)))
        drop |= (df.MMSI == m) & (df.BaseDateTime >= g0) & (df.BaseDateTime <= g1)
    df = df[~drop].sort_values(["MMSI", "BaseDateTime"]).reset_index(drop=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df
