import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from joblib import Parallel, delayed

FEATURE_COLS = [
    "lat", "lon", "year", "month",
    "pycno_depth", "pycno_N2",
    "mean_CT_surf", "mean_SA_surf", "strat_proxy",
]
MEDIAN_COLS = ["month", "pycno_depth", "pycno_N2", "mean_CT_surf", "mean_SA_surf", "strat_proxy"]


# ── feature engineering ────────────────────────────────────────────────────────

def _surf_features(df):
    s = df[df["pressure"] < 100].groupby("profile_id")[["CT", "SA"]].mean()
    s.columns = ["mean_CT_surf", "mean_SA_surf"]
    return s

def _deep_features(df):
    return df[df["pressure"].between(150, 250)].groupby("profile_id")["CT"].mean().rename("CT_200")

def build_features(df, pycno, hab_prof):
    """Build per-profile feature matrix from notebook DataFrames."""
    print("  Computing surface & deep features in parallel...")
    surf, deep = Parallel(n_jobs=2, prefer="threads")(
        [delayed(_surf_features)(df), delayed(_deep_features)(df)]
    )

    hab = hab_prof[["profile_id", "hab_thickness", "lat", "lon", "date"]].copy()
    hab["date"] = pd.to_datetime(hab["date"], utc=True)
    hab["year"]  = hab["date"].dt.year
    hab["month"] = hab["date"].dt.month

    features = (
        hab
        .merge(pycno[["profile_id", "pycno_depth", "pycno_N2"]], on="profile_id", how="left")
        .merge(surf.reset_index(),  on="profile_id", how="left")
        .merge(deep.reset_index(), on="profile_id", how="left")
    )
    features["strat_proxy"] = features["mean_CT_surf"] - features["CT_200"]

    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.dropna(subset=FEATURE_COLS + ["hab_thickness"])
    print(f"  Feature matrix: {len(features):,} profiles × {len(FEATURE_COLS)} features")
    return features.reset_index(drop=True)


# ── model training ─────────────────────────────────────────────────────────────

def train(features_df):
    """Train XGBoost with GPU (falls back to CPU). Returns (model, metrics, importance_df)."""
    import xgboost as xgb
    from sklearn.metrics import mean_squared_error, r2_score

    split_year = int(features_df["year"].quantile(0.80))
    train_mask = features_df["year"] <= split_year
    test_mask  = features_df["year"] >  split_year

    X_train = features_df.loc[train_mask, FEATURE_COLS]
    y_train = features_df.loc[train_mask, "hab_thickness"]
    X_test  = features_df.loc[test_mask,  FEATURE_COLS]
    y_test  = features_df.loc[test_mask,  "hab_thickness"]

    base_params = dict(
        n_estimators=500, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        early_stopping_rounds=30, random_state=42,
    )

    for device in ("cuda", "cpu"):
        try:
            model = xgb.XGBRegressor(**base_params, device=device, tree_method="hist")
            model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
            print(f"  XGBoost trained on {device.upper()}  "
                  f"(best iteration: {model.best_iteration})")
            break
        except Exception as e:
            if device == "cuda":
                print(f"  CUDA unavailable ({e}), falling back to CPU...")
            else:
                raise

    y_pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2   = float(r2_score(y_test, y_pred))
    metrics = {
        "rmse": rmse, "r2": r2,
        "split_year": split_year,
        "n_train": int(train_mask.sum()),
        "n_test":  int(test_mask.sum()),
    }

    importance_df = pd.DataFrame({
        "feature":    FEATURE_COLS,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(importance_df["feature"], importance_df["importance"], color="#4c9ed9")
    ax.invert_yaxis()
    ax.axvline(1 / len(FEATURE_COLS), color="tomato", lw=1.2, ls="--",
               alpha=0.7, label="uniform baseline")
    ax.set(xlabel="Feature Importance (gain)",
           title=f"XGBoost Feature Importances  |  R²={r2:.3f}  RMSE={rmse:.1f} dbar")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

    return model, metrics, importance_df


# ── trend map ──────────────────────────────────────────────────────────────────

def predict_trend_map(model, features_df, grid_step=5.0, year_a=2010, year_b=2024,
                      pycno_trend_dbar_per_year=0.0):
    """Predict habitable thickness at year_a vs year_b on a lat/lon grid.

    pycno_trend_dbar_per_year: observed pycnocline shoaling rate (negative = shoaling).
      Because pycno_depth dominates feature importance (~71%), shifting it by the
      empirical trend is necessary to capture the climate signal — changing `year`
      alone has almost no effect (year importance ~0.7%).
    """
    half = grid_step / 2
    lat_ctrs = np.arange(-90  + half,  90, grid_step)
    lon_ctrs = np.arange(-180 + half, 180, grid_step)
    g_lats, g_lons = np.meshgrid(lat_ctrs, lon_ctrs, indexing="ij")
    grid = pd.DataFrame({"lat": g_lats.ravel(), "lon": g_lons.ravel()})

    feat = features_df.copy()
    feat["lat_cell"] = (np.floor(feat["lat"] / grid_step) * grid_step + half).clip(lat_ctrs[0], lat_ctrs[-1])
    feat["lon_cell"] = (np.floor(feat["lon"] / grid_step) * grid_step + half).clip(lon_ctrs[0], lon_ctrs[-1])

    cell_med = (
        feat.groupby(["lat_cell", "lon_cell"])[MEDIAN_COLS]
        .median()
        .reset_index()
        .rename(columns={"lat_cell": "lat", "lon_cell": "lon"})
    )

    grid = grid.merge(cell_med, on=["lat", "lon"], how="left")
    has_obs = ~grid[MEDIAN_COLS].isna().all(axis=1)

    global_med = features_df[MEDIAN_COLS].median()
    grid[MEDIAN_COLS] = grid[MEDIAN_COLS].fillna(global_med)

    ref_year = float(features_df["year"].median())
    other_cols = [c for c in FEATURE_COLS if c != "year"]
    for yr, col in ((year_a, "pred_a"), (year_b, "pred_b")):
        X = grid[other_cols].copy()
        X["year"] = yr
        # shift pycno_depth by empirical trend relative to dataset median year
        if pycno_trend_dbar_per_year != 0.0:
            X["pycno_depth"] = (X["pycno_depth"]
                                + pycno_trend_dbar_per_year * (yr - ref_year))
            X["pycno_depth"] = X["pycno_depth"].clip(lower=0)
        grid[col] = model.predict(X[FEATURE_COLS])

    grid["delta"]  = grid["pred_b"] - grid["pred_a"]
    grid["year_a"] = year_a
    grid["year_b"] = year_b
    grid.loc[~has_obs, "delta"] = np.nan

    n_shrink = int((grid["delta"] < -10).sum())
    n_grow   = int((grid["delta"] >  10).sum())
    print(f"  Grid cells shrinking >10 dbar : {n_shrink}")
    print(f"  Grid cells growing   >10 dbar : {n_grow}")
    return grid


def plot_trend_map(grid_df):
    """World map of predicted habitable-zone change. Red = shrinking, Green = growing."""
    year_a = int(grid_df["year_a"].iloc[0])
    year_b = int(grid_df["year_b"].iloc[0])

    pivot = grid_df.pivot(index="lat", columns="lon", values="delta")
    lats  = pivot.index.values
    lons  = pivot.columns.values
    Z     = pivot.values

    valid = Z[~np.isnan(Z)]
    vmax  = float(np.percentile(np.abs(valid), 97)) if len(valid) else 100.0
    norm  = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#1a1a2e")

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.set_facecolor("#1a1a2e")
    mesh = ax.pcolormesh(lons, lats, Z, cmap=cmap, norm=norm, shading="auto")
    cbar = plt.colorbar(mesh, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label(f"Predicted Change in Habitable Thickness (dbar)\n{year_a} → {year_b}", fontsize=10)
    ax.set(
        xlabel="Longitude", ylabel="Latitude",
        title=(f"Predicted Ocean Habitable Zone Change  ({year_a} → {year_b})\n"
               "Green = stable / growing     Red = shrinking     Dark = no Argo coverage"),
        xlim=(-180, 180), ylim=(-90, 90),
    )
    ax.axhline(0,     color="white", lw=0.5, alpha=0.35)
    ax.axhline( 23.5, color="white", lw=0.5, ls=":", alpha=0.3)
    ax.axhline(-23.5, color="white", lw=0.5, ls=":", alpha=0.3)
    ax.grid(True, alpha=0.12)
    plt.tight_layout()
    plt.show()
