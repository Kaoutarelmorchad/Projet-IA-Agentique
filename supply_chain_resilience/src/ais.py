"""Agent 1 – Collecteur-Signaux-Externes : analyse AIS, anomalies, congestion portuaire."""
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .config import *

ANOMALY_FEATURES = ["mean_sog", "std_sog", "share_stopped", "duration_h",
                    "straightness", "max_gap_h", "path_nm", "turn_mean_deg"]
AMPLIFICATION = 2.0     # facteur de propagation du retard portuaire vers l'approvisionnement
WINDOW_H = 24           # fenêtre « récente » (heures)


def haversine_nm(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3440.065 * 2 * np.arcsin(np.sqrt(a))


def load_ais_zone():
    return pd.read_parquet(AIS_ZONE_FILE)


def clean_ais(df):
    df = df.copy()
    df["BaseDateTime"] = pd.to_datetime(df["BaseDateTime"])
    df = df.dropna(subset=["MMSI", "BaseDateTime", "LAT", "LON", "SOG"])
    df = df[(df.SOG < 50) & df.LAT.between(-90, 90) & df.LON.between(-180, 180)]
    df["COG"] = df["COG"].where(df["COG"] <= 360, np.nan)
    df["Status"] = df["Status"].fillna(0)
    df = df.drop_duplicates(["MMSI", "BaseDateTime"]).sort_values(["MMSI", "BaseDateTime"])
    # navire à l'arrêt hors quai (Status 5 = amarré) => en attente
    df["stopped"] = df["SOG"] < 0.5
    df["waiting"] = df["stopped"] & (df["Status"] != 5)
    return df.reset_index(drop=True)


def vessel_features(df, min_points=6):
    """Une ligne par navire : vitesse, arrêts, trajectoire, trous AIS, temps d'attente."""
    df = df.sort_values(["MMSI", "BaseDateTime"]).copy()
    g = df.groupby("MMSI")
    df["dt_h"] = g["BaseDateTime"].diff().dt.total_seconds() / 3600
    lat0, lon0 = g["LAT"].shift(), g["LON"].shift()
    df["step_nm"] = haversine_nm(lat0, lon0, df["LAT"], df["LON"])
    dcog = (df["COG"] - g["COG"].shift() + 180) % 360 - 180
    df["turn"] = np.where(df["SOG"] > 2, dcog.abs(), np.nan)
    df["wait_h"] = np.where(df["waiting"], df["dt_h"].clip(upper=1.0).fillna(0), 0.0)
    g = df.groupby("MMSI")
    f = g.agg(n_points=("LAT", "size"), t_start=("BaseDateTime", "min"), t_end=("BaseDateTime", "max"),
              mean_sog=("SOG", "mean"), std_sog=("SOG", "std"), share_stopped=("stopped", "mean"),
              path_nm=("step_nm", "sum"), max_gap_h=("dt_h", "max"), turn_mean_deg=("turn", "mean"),
              wait_h=("wait_h", "sum"), lat_first=("LAT", "first"), lon_first=("LON", "first"),
              lat_last=("LAT", "last"), lon_last=("LON", "last"))
    f = f[f["n_points"] >= min_points].copy()
    f["duration_h"] = (f["t_end"] - f["t_start"]).dt.total_seconds() / 3600
    disp = haversine_nm(f.lat_first, f.lon_first, f.lat_last, f.lon_last)
    f["straightness"] = np.where(f["path_nm"] > 0.5, (disp / f["path_nm"]).clip(0, 1), 1.0)
    f[["std_sog", "max_gap_h", "turn_mean_deg"]] = f[["std_sog", "max_gap_h", "turn_mean_deg"]].fillna(0)
    return f


def fit_anomaly_model(features, contamination=0.05):
    model = make_pipeline(StandardScaler(),
                          IsolationForest(n_estimators=300, contamination=contamination, random_state=SEED))
    model.fit(features[ANOMALY_FEATURES])
    joblib.dump(model, MODELS / "ais_isolation_forest.joblib")
    return model


def score_vessels(model, features):
    out = features.copy()
    out["anomaly_score"] = -model.score_samples(features[ANOMALY_FEATURES])   # plus grand = plus anormal
    out["is_anomaly"] = model.predict(features[ANOMALY_FEATURES]) == -1
    return out


def hourly_congestion(df):
    """Nombre de navires en attente et de navires présents, par heure."""
    hours = pd.date_range(df["BaseDateTime"].min().floor("h"), df["BaseDateTime"].max().floor("h"), freq="h")
    h = df["BaseDateTime"].dt.floor("h")
    wait = df[df["waiting"]].groupby(h[df["waiting"]])["MMSI"].nunique()
    tot = df.groupby(h)["MMSI"].nunique()
    return pd.DataFrame({"n_waiting": wait.reindex(hours, fill_value=0),
                         "n_vessels": tot.reindex(hours, fill_value=0)})


def severity_label(delay_days, z):
    if delay_days < 0.5 and z < 2:
        return "aucune"
    if delay_days < 2:
        return "faible"
    if delay_days < 5:
        return "modérée"
    return "élevée"


def build_signal(df, feats, window_h=WINDOW_H, amplification=AMPLIFICATION):
    """Convertit les observations AIS en signal exploitable par la chaîne logistique.

    Retard estimé via la loi de Little : W = L / lambda
      L = nb moyen de navires en attente, lambda = taux d'arrivée (navires/heure).
    """
    ts = hourly_congestion(df)
    t_end = ts.index.max()
    cut = t_end - pd.Timedelta(hours=window_h)
    recent, base = ts[ts.index > cut], ts[ts.index <= cut]
    if len(base) < 24:
        base = ts
    med = base["n_waiting"].median()
    mad = max(1.4826 * (base["n_waiting"] - med).abs().median(), 1.0)
    L_recent, L_base = recent["n_waiting"].mean(), base["n_waiting"].mean()
    z = float((L_recent - med) / mad)
    lam = max(feats.shape[0] / max((df["BaseDateTime"].max() - df["BaseDateTime"].min()).total_seconds() / 3600, 1), 0.1)
    extra_wait_h = max(L_recent - L_base, 0) / lam
    delay_days = float(np.clip(amplification * extra_wait_h / 24, 0, 21))
    rec_v = feats[feats["t_end"] > cut]
    n_anom = int(rec_v["is_anomaly"].sum()) if "is_anomaly" in rec_v else 0
    sev = severity_label(delay_days, z)
    return {
        "timestamp": str(t_end),
        "n_vessels_recent": int(recent["n_vessels"].max()),
        "n_waiting_recent": round(float(L_recent), 1),
        "n_waiting_baseline": round(float(L_base), 1),
        "z_score": round(z, 2),
        "extra_wait_hours": round(float(extra_wait_h), 1),
        "delay_days": round(delay_days, 1),
        "n_anomalous_vessels": n_anom,
        "severity": sev,
        "source": "AIS",
        "explanation": (f"{L_recent:.0f} navires en attente en moyenne sur les dernières {window_h} h "
                        f"(référence : {L_base:.0f}). Attente supplémentaire estimée : {extra_wait_h:.0f} h "
                        f"=> retard logistique estimé : {delay_days:.1f} jour(s). Sévérité : {sev}."),
    }


def collecteur_signaux_externes(force_delay=None, use_cache=True):
    """Point d'entrée de l'agent 1. `force_delay` permet de simuler un scénario manuel."""
    if force_delay is not None:
        d = float(force_delay)
        return {"timestamp": str(pd.Timestamp.now().floor("h")), "delay_days": d,
                "severity": severity_label(d, 0), "source": "scénario manuel", "z_score": None,
                "n_waiting_recent": None, "n_waiting_baseline": None, "n_anomalous_vessels": None,
                "extra_wait_hours": None,
                "explanation": f"Scénario manuel : retard d'approvisionnement de {d:.1f} jour(s)."}
    cache = OUTPUTS / "signal_ais.json"
    if use_cache and cache.exists():
        return json.loads(cache.read_text())
    df = clean_ais(load_ais_zone())
    feats = vessel_features(df)
    mpath = MODELS / "ais_isolation_forest.joblib"
    model = joblib.load(mpath) if mpath.exists() else fit_anomaly_model(feats)
    feats = score_vessels(model, feats)
    signal = build_signal(df, feats)
    cache.write_text(json.dumps(signal, indent=2, ensure_ascii=False))
    return signal
