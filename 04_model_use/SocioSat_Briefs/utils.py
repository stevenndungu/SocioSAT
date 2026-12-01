
import re

from pathlib import Path
import re
from turtle import title

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde, norm
from shapely import wkt


ALL_PAIRS = [
    (2023, 2024),
    (2024, 2025),
    (2023, 2025),
]

# ---------------------------------------------------------------------
# Analysis settings
# ---------------------------------------------------------------------
INTERVAL_LEVEL = 0.95
ASSIGNMENT_CRS = "EPSG:6933"

YEARS = [2023, 2024, 2025]
ANNUAL_PAIRS = [(2023, 2024), (2024, 2025)]
CUMULATIVE_PAIR = (2023, 2025)
MAP_PAIRS = [*ANNUAL_PAIRS, CUMULATIVE_PAIR]

# Admin-2 units included in the FDS/RMS analytical footprint.
# Keep the raw names here because coverage is matched before name corrections.
COVERED_ADMIN3_RAW = [
    "Juba", "Yei", "Bor", "Fenjak", "Malakal", "Baleit", "Bashola",
    "Bybor", "Oeiryal", "Odeth", "Aweil", "Rurali", "Wanjak", "ElLeiri",
    "Unknown_1", "Bentiu", "Mabein", "Malut", "Rank", "Kodok",
    "Gogiryal", "Teite", "Warab", "Wau", "Mareidi", "Ezura",
    "Tombura", "Yambio",
]

ADMIN_NAME_FIXES = {
    "Unknown_1": "Pariang",
    "Rank": "Renk",
}
# ---------------------------------------------------------------------
# helper functions
# ---------------------------------------------------------------------

YEAR_PATTERN = re.compile(r"^sei_(\d{4})$")

# UNHCR-theme plotting colours
UNHCR_BLUE = "#0072BC"
UNHCR_NAVY = "#18375F"
UNHCR_DEEP = "#003F6B"
UNHCR_MID = "#3E92C7"
UNHCR_SKY = "#80C8E8"
INK = "#263442"
GREY = "#5B6573"
NO_DATA = "#D8E1E7"
WHITE = "#FFFFFF"

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
PROJECT_DIR = Path.cwd()
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_FILE = Path(r"C:\Users\NDUNGUST\OneDrive - UNHCR\work\SocioSat Project resources\transfer_learning\prediction_maps\final_preds_ssd_2023_2024_2025.csv")
PREDICTIONS_FILE1 = Path(r"C:\Users\NDUNGUST\OneDrive - UNHCR\work\SocioSat Project resources\transfer_learning\prediction_maps\final_preds_ssd_2023_2024_2025_v1.csv")

ADMIN3_FILE = DATA_DIR / "admin3" / "gadm41_SSD_3.shp"
ADMIN3_FILE1 = Path(r"C:\Users\NDUNGUST\OneDrive - UNHCR\work\SocioSat Project resources\transfer_learning\00_socio_economic_index\data\ssd_admin_boundaries.shp\ssd_admin3.shp")
CAMPS_FILE = DATA_DIR / "camps" / "unhcr_refugee_camps.shp"

def detect_years(columns):
    years = sorted(
        int(match.group(1))
        for column in columns
        if (match := YEAR_PATTERN.match(str(column)))
    )
    if not years:
        raise ValueError("No columns matching sei_YYYY were found.")
    return years


def normalise_admin_name(value):
    if pd.isna(value):
        return ""
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def prediction_se(frame, year, level=INTERVAL_LEVEL):
    """Recover grid-level standard error from the prediction interval."""
    zcrit = norm.ppf(0.5 + level / 2)
    return (
        pd.to_numeric(frame[f"pred_upper_{year}"], errors="coerce")
        - pd.to_numeric(frame[f"pred_lower_{year}"], errors="coerce")
    ) / (2 * zcrit)


def save_figure(fig, filename):
    """Save each analytical figure as both PNG and SVG."""
    png_path = FIGURE_DIR / f"{filename}.png"
    svg_path = FIGURE_DIR / f"{filename}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
   


def style_axis(ax, grid_axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A7B8C5")
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(axis=grid_axis, color="#D6E2EA", linewidth=0.6, alpha=0.85)
    ax.set_axisbelow(True)


def change_cmap():
    return LinearSegmentedColormap.from_list(
        "unhcr_change",
        [UNHCR_DEEP, UNHCR_BLUE, "#F8FBFD", UNHCR_SKY, "#33A6C8"],
        N=256,
    )


def pair_name(start, end):
    return f"{start}_{end}"


# def assign_grids_to_admin3_and_camps(
#     grid,
#     admin3,
#     camps,
#     assignment_crs=ASSIGNMENT_CRS,
# ):
#     grid_work = grid.to_crs(assignment_crs).copy().reset_index(drop=True)
#     grid_work["_grid_index"] = grid_work.index

#     admin_work = admin3.to_crs(assignment_crs).copy()
#     camp_work = camps.to_crs(assignment_crs).copy()

#     eligible_admin = admin_work.loc[admin_work["in_sample_coverage"]].copy()

#     # -------------------------------------------------------------
#     # 1. Assign grid centroids to one Admin-2
#     # -------------------------------------------------------------
#     centroids = gpd.GeoDataFrame(
#         grid_work[["_grid_index"]].copy(),
#         geometry=grid_work.geometry.centroid,
#         crs=assignment_crs,
#     )

#     assigned = gpd.sjoin(
#         centroids,
#         eligible_admin[["GID_3", "NAME_1", "NAME_2", "NAME_3", "geometry"]],
#         how="left",
#         predicate="within",
#     )

#     # Rare boundary cases: use intersects as a fallback.
#     missing = assigned["GID_3"].isna()
#     if missing.any():
#         fallback = gpd.sjoin(
#             centroids.loc[missing].drop(columns=["index_right"], errors="ignore"),
#             eligible_admin[["GID_3", "NAME_1", "NAME_2", "NAME_3", "geometry"]],
#             how="left",
#             predicate="intersects",
#         )
#         fallback = (
#             fallback.sort_values(["_grid_index", "GID_3"])
#             .drop_duplicates("_grid_index")
#             .set_index("_grid_index")
#         )
#         for field in ["GID_3", "NAME_1", "NAME_2", "NAME_3"]:
#             assigned.loc[missing, field] = (
#                 assigned.loc[missing, "_grid_index"].map(fallback[field])
#             )

#     assigned = (
#         assigned.loc[assigned["GID_3"].notna()]
#         .sort_values(["_grid_index", "GID_3"])
#         .drop_duplicates("_grid_index")
#     )

#     assigned_attrs = assigned[
#         ["_grid_index", "GID_3", "NAME_1", "NAME_2", "NAME_3"]
#     ].copy()

#     assigned_grid = grid_work.merge(
#         assigned_attrs,
#         on="_grid_index",
#         how="inner",
#         validate="one_to_one",
#         suffixes=("", "_admin3"),
#     )

#     # Use the Admin-2 names from the boundary layer.
#     for field in ["NAME_1", "NAME_2", "NAME_3"]:
#         if f"{field}_admin3" in assigned_grid.columns:
#             assigned_grid[field] = assigned_grid[f"{field}_admin3"]
#             assigned_grid = assigned_grid.drop(columns=f"{field}_admin3")

#     assigned_grid = gpd.GeoDataFrame(
#         assigned_grid,
#         geometry="geometry",
#         crs=assignment_crs,
#     )

#     # -------------------------------------------------------------
#     # 2. Camp intersection using the full prediction-grid polygon
#     # -------------------------------------------------------------
#     camp_hits = gpd.sjoin(
#         assigned_grid[["_grid_index", "geometry"]],
#         camp_work[["camp_name", "camp_code", "geometry"]],
#         how="left",
#         predicate="intersects",
#     )

#     camp_flag = (
#         camp_hits.groupby("_grid_index")["index_right"]
#         .apply(lambda x: bool(x.notna().any()))
#     )

#     camp_names = (
#         camp_hits.loc[camp_hits["index_right"].notna()]
#         .groupby("_grid_index")["camp_name"]
#         .agg(lambda x: "; ".join(sorted(set(map(str, x)))))
#     )

#     camp_codes = (
#         camp_hits.loc[camp_hits["index_right"].notna()]
#         .groupby("_grid_index")["camp_code"]
#         .agg(lambda x: "; ".join(sorted(set(map(str, x)))))
#     )

#     assigned_grid["camp_intersect"] = (
#         assigned_grid["_grid_index"].map(camp_flag).fillna(False).astype(bool)
#     )
#     assigned_grid["camp_names"] = assigned_grid["_grid_index"].map(camp_names).fillna("")
#     assigned_grid["camp_codes"] = assigned_grid["_grid_index"].map(camp_codes).fillna("")
#     assigned_grid["area_type"] = np.where(
#         assigned_grid["camp_intersect"],
#         "Camp-intersecting",
#         "Non-camp",
#     )

#     return assigned_grid.to_crs("EPSG:4326")


def aggregate_noncamp_prediction_group(
    group,
    years=YEARS,
    level=INTERVAL_LEVEL,
):
    """
    Aggregate non-camp prediction grids within an Admin-2 unit.

    Only grids that do not intersect any camp are retained.
    Annual SEI is calculated as the unweighted mean across those grids.
    Model-prediction uncertainty is propagated to the Admin-2 mean.
    """

    # ---------------------------------------------------------
    # Keep only grids that do NOT intersect a camp
    # ---------------------------------------------------------
    group = group.loc[
        ~group["camp_intersect"]
    ].copy()

    result = {
        "grid_count": int(len(group)),
    }

    # If no non-camp grids remain
    if len(group) == 0:

        for year in years:
            result[f"sei_{year}"] = np.nan
            result[f"se_{year}"] = np.nan
            result[f"pred_lower_{year}"] = np.nan
            result[f"pred_upper_{year}"] = np.nan

        return result

    zcrit = norm.ppf(
        0.5 + level / 2
    )

    # ---------------------------------------------------------
    # Annual non-camp Admin-2 mean SEI
    # ---------------------------------------------------------
    for year in years:

        values = pd.to_numeric(
            group[f"sei_{year}"],
            errors="coerce",
        )

        grid_se = pd.to_numeric(
            group[f"se_{year}"],
            errors="coerce",
        )

        valid = (
            values.notna()
            & grid_se.notna()
        )

        values = values.loc[valid]
        grid_se = grid_se.loc[valid]

        n = len(values)

        if n == 0:
            result[f"sei_{year}"] = np.nan
            result[f"se_{year}"] = np.nan
            result[f"pred_lower_{year}"] = np.nan
            result[f"pred_upper_{year}"] = np.nan
            continue

        mean = float(
            values.mean()
        )

        # Propagated SE of the Admin-2 mean
        mean_se = float(
            np.sqrt(
                np.square(grid_se).sum()
            ) / n
        )

        result[f"sei_{year}"] = mean
        result[f"se_{year}"] = mean_se

        result[f"pred_lower_{year}"] = (
            mean - zcrit * mean_se
        )

        result[f"pred_upper_{year}"] = (
            mean + zcrit * mean_se
        )

    return result

def aggregate_camp_prediction_group(
    group,
    camp_name,
    years=YEARS,
):
    result = {
        "camp_name": camp_name,
        "grid_count": int(len(group)),
    }

    # Metadata
    if "camp_code" in group.columns:
        codes = (
            group["camp_code"]
            .dropna()
            .astype(str)
            .unique()
        )

        result["camp_code"] = "; ".join(sorted(codes))

    if "NAME_3" in group.columns:
        admin3_names = (
            group["NAME_3"]
            .dropna()
            .astype(str)
            .unique()
        )

        result["NAME_3"] = "; ".join(sorted(admin3_names))

    # ---------------------------------------------------------
    # Annual camp-level mean SEI only
    # ---------------------------------------------------------
    for year in years:
        values = pd.to_numeric(
            group[f"sei_{year}"],
            errors="coerce",
        ).dropna()

        result[f"sei_{year}"] = (
            float(values.mean())
            if len(values) > 0
            else np.nan
        )

    return result

def add_camp_absolute_changes(
    frame,
    pairs,
):
    out = frame.copy()

    for start, end in pairs:
        suffix = f"{start}_{end}"

        out[f"change_{suffix}"] = (
            pd.to_numeric(
                out[f"sei_{end}"],
                errors="coerce",
            )
            -
            pd.to_numeric(
                out[f"sei_{start}"],
                errors="coerce",
            )
        )

    return out


def add_absolute_change_metrics(
    frame,
    pairs,
    level=INTERVAL_LEVEL,
    valid_mask=None,
):
    out = frame.copy()

    zcrit = norm.ppf(
        0.5 + level / 2
    )

    if valid_mask is None:
        valid_mask = pd.Series(
            True,
            index=out.index,
        )

    valid_mask = (
        valid_mask
        .fillna(False)
        .astype(bool)
    )

    for start, end in pairs:

        suffix = f"{start}_{end}"

        start_mean = pd.to_numeric(
            out[f"sei_{start}"],
            errors="coerce",
        )

        end_mean = pd.to_numeric(
            out[f"sei_{end}"],
            errors="coerce",
        )

        start_se = pd.to_numeric(
            out[f"se_{start}"],
            errors="coerce",
        )

        end_se = pd.to_numeric(
            out[f"se_{end}"],
            errors="coerce",
        )

        # Signed absolute change in SEI points
        change = (
            end_mean - start_mean
        )

        # Propagated uncertainty
        change_se = np.sqrt(
            start_se**2 + end_se**2
        )

        invalid = (
            ~valid_mask
            | change.isna()
            | change_se.isna()
        )

        out[f"change_{suffix}"] = (
            change.mask(invalid)
        )

        out[f"change_se_{suffix}"] = (
            change_se.mask(invalid)
        )

        out[f"change_lower_{suffix}"] = (
            change - zcrit * change_se
        ).mask(invalid)

        out[f"change_upper_{suffix}"] = (
            change + zcrit * change_se
        ).mask(invalid)

    return out


# ### Change estimation and uncertainty

# Changes are calculated as the difference in mean SEI between two years,

# \[
# \Delta SEI = SEI_{t_2} - SEI_{t_1},
# \]

# so negative values indicate deterioration and positive values indicate improvement. Because the SEI is held on a common scale across years, the difference is expressed directly in **SEI points** rather than as a percentage change.

# Uncertainty in the difference is propagated from the annual standard errors using the standard variance-addition rule,

# \[
# SE(\Delta SEI)
# =
# \sqrt{SE_{t_1}^{2} + SE_{t_2}^{2}},
# \]

# which is appropriate when the two estimates are treated as independent or uncorrelated. This follows the standard law of propagation of uncertainty. If estimates across years are correlated, the covariance term should also be included; because temporal covariance is not available here, the calculation should be interpreted as a working approximation of model-prediction uncertainty. :chatgpt-content-reference{index="0"}

# Approximate 95% uncertainty intervals are constructed as the estimated change plus or minus the corresponding normal critical value multiplied by its propagated standard error. This normal approximation is appropriate when the underlying uncertainty distribution is reasonably well behaved, but the intervals represent **propagated model uncertainty only**, not all possible sources of uncertainty in the socioeconomic estimates. :chatgpt-content-reference{index="1"}

# `decline_probability` gives the probability of a change below zero under the assumed normal uncertainty distribution. `uncertainty_supported_decline` is flagged when the entire 95% interval lies below zero. These quantities are used as measures of the strength of the modelled signal and should not be interpreted as evidence of causality.

def add_change_metrics(
    frame,
    pairs,
    level=INTERVAL_LEVEL,
    valid_mask=None,
):
    """
    Calculate signed changes in mean SEI and propagate annual model
    uncertainty to the difference.

    Notes
    -----
    - Change is defined as SEI_end - SEI_start.
    - Negative values therefore indicate decline.
    - Variance of the difference is approximated as the sum of the
      annual variances, assuming errors are independent/uncorrelated.
    - Confidence intervals use a normal approximation.
    - These intervals reflect propagated model-prediction uncertainty,
      not all sources of uncertainty.
    """

    out = frame.copy()
    zcrit = norm.ppf(0.5 + level / 2)

    if valid_mask is None:
        valid_mask = pd.Series(True, index=out.index)

    valid_mask = valid_mask.fillna(False).astype(bool)

    for start, end in pairs:
        suffix = pair_name(start, end)

        start_mean = pd.to_numeric(
            out[f"sei_{start}"],
            errors="coerce",
        )

        end_mean = pd.to_numeric(
            out[f"sei_{end}"],
            errors="coerce",
        )

        start_se = pd.to_numeric(
            out[f"se_{start}"],
            errors="coerce",
        )

        end_se = pd.to_numeric(
            out[f"se_{end}"],
            errors="coerce",
        )

        # Signed change in SEI points
        change = end_mean - start_mean

        # Propagated SE of the difference.
        # Assumes annual estimation errors are independent/uncorrelated.
        change_se = np.sqrt(
            start_se**2 + end_se**2
        ).clip(lower=1e-12)

        invalid = (
            ~valid_mask
            | ~np.isfinite(change)
            | ~np.isfinite(change_se)
        )

        # Point estimate and approximate normal uncertainty interval
        out[f"change_{suffix}"] = change.mask(invalid)
        out[f"change_se_{suffix}"] = change_se.mask(invalid)

        out[f"change_lower_{suffix}"] = (
            change - zcrit * change_se
        ).mask(invalid)

        out[f"change_upper_{suffix}"] = (
            change + zcrit * change_se
        ).mask(invalid)

        # Probability that the modelled change is below zero,
        # assuming normally distributed uncertainty.
        out[f"decline_probability_{suffix}"] = (
            pd.Series(
                norm.cdf(
                    0,
                    loc=change,
                    scale=change_se,
                ),
                index=out.index,
            )
            .mask(invalid)
        )

        # Conservative flag: the full uncertainty interval is below zero.
        out[f"uncertainty_supported_decline_{suffix}"] = (
            valid_mask
            & (out[f"change_upper_{suffix}"] < 0)
        )

    return out


# Use `metric="absolute"` if you prefer SEI-point changes.
def add_non_overlapping_admin3_labels(
    ax,
    frame,
    fontsize=4.3,
    min_pixel_distance=18,
):
    work = frame.copy()
    work["_rep_point"] = work.geometry.representative_point()
    work["_area"] = work.to_crs("EPSG:6933").geometry.area.to_numpy()

    # Prioritise Pariang and Renk, then larger polygons.
    work["_priority"] = work["NAME_3"].isin({"Pariang", "Renk"}).astype(int)
    work = work.sort_values(["_priority", "_area"], ascending=[False, False])

    placed = []

    for _, row in work.iterrows():
        point = row["_rep_point"]
        px, py = ax.transData.transform((point.x, point.y))

        too_close = any(
            np.hypot(px - old_x, py - old_y) < min_pixel_distance
            for old_x, old_y in placed
        )
        if too_close:
            continue

        text = ax.text(
            point.x,
            point.y,
            row["NAME_3"],
            fontsize=fontsize,
            color=INK,
            ha="center",
            va="center",
            zorder=5,
        )
        text.set_path_effects([
            pe.withStroke(linewidth=1.6, foreground="white")
        ])
        placed.append((px, py))




# def plot_absolute_rankings(stratum_admin3, top_n=10):
#     camp_all = stratum_admin3.loc[stratum_admin3["camp_intersect"]].copy()
#     noncamp_all = stratum_admin3.loc[~stratum_admin3["camp_intersect"]].copy()

#     camp = camp_all.nsmallest(top_n, "change_2023_2026")
#     noncamp = noncamp_all.nsmallest(top_n, "change_2023_2026")

#     fig, axes = plt.subplots(
#         1,
#         2,
#         figsize=(12.8, 4.75),
#         facecolor="white",
#     )

#     def rank_panel(ax, frame, title, colour, show_errorbars):
#         ordered = frame.sort_values("change_2023_2026").copy()
#         y = np.arange(len(ordered))
#         values = ordered["change_2023_2026"].to_numpy(float)

#         ax.barh(
#             y,
#             values,
#             color=colour,
#             height=0.62,
#             alpha=0.96,
#         )

#         if show_errorbars:
#             lower = ordered["change_lower_2023_2026"].to_numpy(float)
#             upper = ordered["change_upper_2023_2026"].to_numpy(float)
#             xerr = np.vstack([
#                 np.maximum(values - lower, 0),
#                 np.maximum(upper - values, 0),
#             ])
#             ax.errorbar(
#                 values,
#                 y,
#                 xerr=xerr,
#                 fmt="none",
#                 ecolor=GREY,
#                 elinewidth=0.8,
#                 capsize=2,
#                 zorder=3,
#             )

#         labels = [
#             f"{name} (n={int(n)})"
#             for name, n in zip(ordered["NAME_3"], ordered["grid_count"])
#         ]

#         ax.set_yticks(y, labels=labels)
#         ax.invert_yaxis()
#         ax.axvline(0, color=INK, linewidth=0.8)
#         style_axis(ax)

#         ax.set_title(
#             title,
#             loc="left",
#             fontsize=9,
#             fontweight="bold",
#             color=UNHCR_NAVY,
#         )
#         ax.set_xlabel("Cumulative change in mean SEI (points)", fontsize=8)

#         for yi, value in zip(y, values):
#             if value <= -9:
#                 ax.text(
#                     value + 0.4,
#                     yi,
#                     f"{value:+.1f}",
#                     va="center",
#                     ha="left",
#                     fontsize=6.5,
#                     color="white",
#                 )
#             else:
#                 ax.text(
#                     value - 0.18,
#                     yi,
#                     f"{value:+.1f}",
#                     va="center",
#                     ha="right",
#                     fontsize=6.5,
#                     color=INK,
#                 )

#     rank_panel(
#         axes[0],
#         camp,
#         (
#             f"Camp-intersecting grids: top {len(camp)} declines\n"
#             f"{int(camp_all['grid_count'].sum())} grids across {len(camp_all)} Admin-2 units"
#         ),
#         UNHCR_DEEP,
#         False,
#     )

#     rank_panel(
#         axes[1],
#         noncamp,
#         (
#             f"Non-camp grids: top {len(noncamp)} declines\n"
#             f"{int(noncamp_all['grid_count'].sum()):,} grids across {len(noncamp_all)} Admin-2 units"
#         ),
#         UNHCR_BLUE,
#         True,
#     )

#     # Current brief settings
#     camp_min = float(camp["change_2023_2026"].min())
#     axes[0].set_xlim(min(-14, camp_min - 0.8), 0)
#     axes[1].set_xlim(-8, 0)

#     fig.suptitle(
#         "Strongest cumulative declines by Admin-2, 2023–2026",
#         x=0.02,
#         y=0.995,
#         ha="left",
#         fontsize=11,
#         fontweight="bold",
#         color=UNHCR_BLUE,
#     )

#     fig.text(
#         0.02,
#         0.01,
#         (
#             "Bar lengths and rankings are based on cumulative absolute change in mean SEI. "
#             "Camp rankings show point estimates only because camp-grid counts are small; "
#             "non-camp whiskers show propagated 95% confidence intervals. "
#             "n is the number of grids."
#         ),
#         fontsize=6.5,
#         color=GREY,
#     )

#     fig.subplots_adjust(
#         left=0.13,
#         right=0.99,
#         top=0.84,
#         bottom=0.17,
#         wspace=0.36,
#     )

#     return fig

def overall_mean_with_ci(frame, years, camp_flag, level=INTERVAL_LEVEL):
    zcrit = norm.ppf(0.5 + level / 2)
    subset = frame.loc[frame["camp_intersect"] == camp_flag]

    means = []
    lower = []
    upper = []

    for year in years:
        mean = subset[f"sei_{year}"].mean()
        mean_se = np.sqrt(np.square(subset[f"se_{year}"]).sum()) / len(subset)

        means.append(mean)
        lower.append(mean - zcrit * mean_se)
        upper.append(mean + zcrit * mean_se)

    return np.array(means), np.array(lower), np.array(upper)
    
def plot_sei_density(
    frame,
    years=YEARS,
    title="Distribution of modelled socioeconomic conditions",
):
    colours = {
        2023: "#A6A6A6",
        2024: "#56C5F2",
        2025: "#0072BC",
        2026: "#005B8E",
    }

    all_values = pd.concat(
        [pd.to_numeric(frame[f"sei_{year}"], errors="coerce") for year in years],
        ignore_index=True,
    ).replace([np.inf, -np.inf], np.nan).dropna()

    # xmin = max(0, float(all_values.quantile(0.005)) - 2)
    # xmax = float(all_values.quantile(0.995)) + 4
    # x = np.linspace(xmin, xmax, 700)
    xmin = 0
    xmax = 50
    x = np.linspace(0, 50, 1000)

    fig, ax = plt.subplots(
        figsize=(11, 7),
        facecolor="white",
    )

    for year in years:
        values = (
            pd.to_numeric(frame[f"sei_{year}"], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
            .to_numpy()
        )

        kde = gaussian_kde(
            values,
            bw_method="scott",
        )

        density = kde(x)

        ax.plot(
            x,
            density,
            linewidth=2.1,
            color=colours[year],
        )

        ax.fill_between(
            x,
            0,
            density,
            color=colours[year],
            alpha=0.08,
        )

        peak = np.argmax(density)

        ax.text(
            x[peak] + 0.7,
            density[peak] + 0.003,
            str(year),
            color=colours[year],
            fontsize=11,
            fontweight="bold",
        )

    style_axis(
        ax,
        grid_axis="y",
    )

    ax.set_xlim(
        xmin,
        xmax,
    )

    ax.set_ylim(
        bottom=0,
    )

    # Axis labels
    ax.set_xlabel(
        "Socioeconomic index",
        fontsize=11,
    )

    ax.set_ylabel(
        "Density",
        fontsize=11,
    )

    # Tick labels
    ax.tick_params(
        axis="both",
        labelsize=11,
    )

    # Directional annotations
    ax.text(
        0.0,
        1.01,
        "← lower conditions",
        transform=ax.transAxes,
        color="#7A8693",
        fontsize=11,
    )

    ax.text(
        1.0,
        1.01,
        "higher conditions →",
        transform=ax.transAxes,
        ha="right",
        color="#7A8693",
        fontsize=11,
    )

    # Title
    ax.set_title(
        title,
        loc="left",
        fontsize=12,
        fontweight="bold",
        color=UNHCR_NAVY,
        pad=28,
    )

    fig.tight_layout()

    return fig


# def plot_absolute_rankings(stratum_admin3, top_n=10):
#     camp_all = stratum_admin3.loc[
#         stratum_admin3["camp_intersect"]
#     ].copy()

#     noncamp_all = stratum_admin3.loc[
#         ~stratum_admin3["camp_intersect"]
#     ].copy()

#     # Rank by absolute SEI-point change
#     camp = camp_all.nsmallest(
#         top_n,
#         "change_2023_2025",
#     )

#     noncamp = noncamp_all.nsmallest(
#         top_n,
#         "change_2023_2025",
#     )

#     fig, axes = plt.subplots(
#         1,
#         2,
#         figsize=(12.8, 4.75),
#         facecolor="white",
#     )

#     def rank_panel(
#         ax,
#         frame,
#         title,
#         colour,
#     ):
#         ordered = (
#             frame
#             .sort_values("change_2023_2026")
#             .copy()
#         )

#         y = np.arange(len(ordered))

#         values = ordered[
#             "change_2023_2025"
#         ].to_numpy(float)

#         # --------------------------------------------------------
#         # Bars
#         # --------------------------------------------------------
#         ax.barh(
#             y,
#             values,
#             color=colour,
#             height=0.62,
#             alpha=0.96,
#         )

#         # --------------------------------------------------------
#         # Admin-2 labels
#         # --------------------------------------------------------
#         labels = [
#             f"{name} (n={int(n)})"
#             for name, n in zip(
#                 ordered["NAME_3"],
#                 ordered["grid_count"],
#             )
#         ]

#         ax.set_yticks(
#             y,
#             labels=labels,
#         )

#         ax.invert_yaxis()

#         ax.axvline(
#             0,
#             color=INK,
#             linewidth=0.8,
#         )

#         style_axis(ax)

#         # Tick labels
#         ax.tick_params(
#             axis="both",
#             labelsize=11,
#         )

#         # Panel title
#         ax.set_title(
#             title,
#             loc="left",
#             fontsize=11,
#             fontweight="bold",
#             color=UNHCR_NAVY,
#             pad=10,
#         )

#         # X-axis label
#         ax.set_xlabel(
#             "Cumulative change in mean SEI (points)",
#             fontsize=11,
#         )

#         # --------------------------------------------------------
#         # Value labels
#         # --------------------------------------------------------
#         for yi, value in zip(y, values):

#             if value <= -9:
#                 ax.text(
#                     value + 0.4,
#                     yi,
#                     f"{value:+.1f}",
#                     va="center",
#                     ha="left",
#                     fontsize=11,
#                     color="white",
#                 )

#             else:
#                 ax.text(
#                     value - 0.18,
#                     yi,
#                     f"{value:+.1f}",
#                     va="center",
#                     ha="right",
#                     fontsize=11,
#                     color=INK,
#                 )

#     # ------------------------------------------------------------
#     # Camp-intersecting panel
#     # ------------------------------------------------------------
#     rank_panel(
#         axes[0],
#         camp,
#         (
#             f"Camp-intersecting grids: top {len(camp)} declines\n"
#             f"{int(camp_all['grid_count'].sum())} grids across "
#             f"{len(camp_all)} Admin-2 units"
#         ),
#         UNHCR_DEEP,
#     )

#     # ------------------------------------------------------------
#     # Non-camp panel
#     # ------------------------------------------------------------
#     rank_panel(
#         axes[1],
#         noncamp,
#         (
#             f"Non-camp grids: top {len(noncamp)} declines\n"
#             f"{int(noncamp_all['grid_count'].sum()):,} grids across "
#             f"{len(noncamp_all)} Admin-2 units"
#         ),
#         UNHCR_BLUE,
#     )

#     # ------------------------------------------------------------
#     # Axis limits
#     # ------------------------------------------------------------

#     # Camp panel
#     if not camp.empty:
#         camp_min = float(
#             camp["change_2023_2025"].min()
#         )

#         axes[0].set_xlim(
#             min(-14, camp_min - 0.8),
#             0,
#         )

#     # Non-camp panel
#     axes[1].set_xlim(
#         -7.5,
#         0,
#     )

#     # ------------------------------------------------------------
#     # Overall title
#     # ------------------------------------------------------------
#     fig.suptitle(
#         "Strongest cumulative declines by Admin-2, 2023–2025",
#         x=0.02,
#         y=0.995,
#         ha="left",
#         fontsize=12,
#         fontweight="bold",
#         color=UNHCR_BLUE,
#     )

#     # ------------------------------------------------------------
#     # Figure note
#     # ------------------------------------------------------------
#     # fig.text(
#     #     0.02,
#     #     0.01,
#     #     (
#     #         "Bar lengths and rankings are based on cumulative absolute "
#     #         "change in mean SEI. Labels show the absolute SEI-point change; "
#     #         "n is the number of grids."
#     #     ),
#     #     fontsize=10,
#     #     color=GREY,
#     # )

#     fig.subplots_adjust(
#         left=0.16,
#         right=0.99,
#         top=0.82,
#         bottom=0.22,
#         wspace=0.42,
#     )

#     return fig



def plot_absolute_rankings(
    camp_summary,
    noncamp_admin3,
    top_n=10,
    start_year=2023,
    end_year=2025,
):
    """
    Plot the strongest cumulative declines for:

    1. Individual camps, using only grids intersecting each camp.
    2. Non-camp Admin-2 areas, using only grids that do not intersect camps.

    Rankings are based on signed absolute change in mean SEI points.
    Negative values indicate deterioration.
    """

    change_col = f"change_{start_year}_{end_year}"

    # ------------------------------------------------------------
    # Rank individual camps
    # ------------------------------------------------------------
    camp = (
        camp_summary
        .nsmallest(top_n, change_col)
        .copy()
    )

    # ------------------------------------------------------------
    # Rank non-camp Admin-2 units
    # ------------------------------------------------------------
    noncamp = (
        noncamp_admin3
        .nsmallest(top_n, change_col)
        .copy()
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.8, 4.75),
        facecolor="white",
    )

    # ============================================================
    # Internal plotting function
    # ============================================================
    def rank_panel(
        ax,
        frame,
        title,
        colour,
        label_col,
    ):

        ordered = (
            frame
            .sort_values(change_col)
            .copy()
        )

        y = np.arange(len(ordered))

        values = (
            ordered[change_col]
            .to_numpy(float)
        )

        # --------------------------------------------------------
        # Bars
        # --------------------------------------------------------
        ax.barh(
            y,
            values,
            color=colour,
            height=0.62,
            alpha=0.96,
        )

        # --------------------------------------------------------
        # Y-axis labels
        # --------------------------------------------------------
        labels = [
            f"{name}"# (n={int(n)})"
            for name, n in zip(
                ordered[label_col],
                ordered["grid_count"],
            )
        ]

        ax.set_yticks(
            y,
            labels=labels,
        )

        ax.invert_yaxis()

        ax.axvline(
            0,
            color=INK,
            linewidth=0.8,
        )

        style_axis(ax)

        ax.tick_params(
            axis="both",
            labelsize=11,
        )

        ax.set_title(
            title,
            loc="left",
            fontsize=11,
            fontweight="bold",
            color=UNHCR_NAVY,
            pad=10,
        )

        ax.set_xlabel(
            "Cumulative change in mean SEI (points)",
            fontsize=11,
        )

        # --------------------------------------------------------
        # Value labels — always inside bars
        # --------------------------------------------------------
        for yi, value in zip(y, values):

            # Small inward offset from the left edge of the bar
            padding = min(
                0.4,
                abs(value) * 0.10,
            )

            if value < 0:
                ax.text(
                    value + padding,
                    yi,
                    f"{value:+.1f}",
                    va="center",
                    ha="left",
                    fontsize=11,
                    color="white",
                    fontweight="normal",
                )

            else:
                ax.text(
                    value - padding,
                    yi,
                    f"{value:+.1f}",
                    va="center",
                    ha="right",
                    fontsize=11,
                    color="white",
                    fontweight="normal",
                )

    # ============================================================
    # Left panel: individual camps
    # ============================================================
    rank_panel(
        axes[0],
        camp,
        (
            f"Camp-intersecting areas"#: top {len(camp)} declines\n"
            #f"{len(camp_summary)} camps with modelled estimates"
        ),
        UNHCR_DEEP,
        label_col="camp_name",
    )

    # ============================================================
    # Right panel: non-camp Admin-2 areas
    # ============================================================
    rank_panel(
        axes[1],
        noncamp,
        (
            f"Non-camp areas"#: top {len(noncamp)} declines\n"
           # f"{len(noncamp_admin3)} Admin-2 units"
        ),
        UNHCR_BLUE,
        label_col="NAME_3",
    )

    # ============================================================
    # Axis limits
    # ============================================================

    if not camp.empty:
        camp_min = float(
            camp[change_col].min()
        )

        axes[0].set_xlim(
            #min(-14, camp_min - 0.8),
            min(-6, camp_min - 0.8),
            0,
        )

    if not noncamp.empty:
        noncamp_min = float(
            noncamp[change_col].min()
        )

        axes[1].set_xlim(
            min(-7.5, noncamp_min - 0.5),
            0,
        )

    # ============================================================
    # Overall title
    # ============================================================
    fig.suptitle(
        (
            "Strongest cumulative declines, "
            f"{start_year}–{end_year}"
        ),
        x=0.02,
        y=0.995,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=UNHCR_BLUE,
    )

    # ============================================================
    # Layout
    # ============================================================
    fig.subplots_adjust(
        left=0.19,
        right=0.99,
        top=0.82,
        bottom=0.22,
        wspace=0.45,
    )

    return fig



def plot_absolute_rankings_v2(
    camp_admin3,
    noncamp_admin3,
    top_n=10,
    start_year=2023,
    end_year=2025,
):
    """
    Compare camp-intersecting and non-camp SEI change at Admin-2 level.

    Ordering is determined entirely by the camp-intersecting estimates:
    strongest camp decline first.

    Both panels use the same NAME_3 order, but each panel has its own
    x-axis scale based on its respective values.
    """

    change_col = f"change_{start_year}_{end_year}"

    # ------------------------------------------------------------
    # 1. Keep Admin-2 units available in BOTH datasets
    # ------------------------------------------------------------
    common_admin3 = sorted(
        set(camp_admin3["NAME_3"])
        & set(noncamp_admin3["NAME_3"])
    )

    camp = (
        camp_admin3.loc[
            camp_admin3["NAME_3"].isin(common_admin3)
        ]
        .copy()
    )

    noncamp = (
        noncamp_admin3.loc[
            noncamp_admin3["NAME_3"].isin(common_admin3)
        ]
        .copy()
    )

    # ------------------------------------------------------------
    # 2. Rank ONLY by camp-intersecting change
    #
    # Most negative = strongest decline.
    # ------------------------------------------------------------
    camp = (
        camp
        .sort_values(
            change_col,
            ascending=False,
        )
        .head(top_n)
        .copy()
    )

    admin_order = (
        camp["NAME_3"]
        .tolist()
    )

    # ------------------------------------------------------------
    # 3. Apply the SAME Admin-2 order to non-camp data
    # ------------------------------------------------------------
    noncamp = (
        noncamp
        .set_index("NAME_3")
        .loc[admin_order]
        .reset_index()
    )

    # Camp already has correct ordering
    camp = (
        camp
        .set_index("NAME_3")
        .loc[admin_order]
        .reset_index()
    )

    # ------------------------------------------------------------
    # 4. Create figure
    # ------------------------------------------------------------
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.8, 5.2),
        facecolor="white",
        sharey=True,
    )

    # ============================================================
    # Internal plotting function
    # ============================================================
    def rank_panel(
        ax,
        frame,
        title,
        colour,
    ):

        y = np.arange(len(frame))

        values = (
            frame[change_col]
            .to_numpy(float)
        )

        # --------------------------------------------------------
        # Bars
        # --------------------------------------------------------
        ax.barh(
            y,
            values,
            color=colour,
            height=0.62,
            alpha=0.96,
        )

        # --------------------------------------------------------
        # Labels
        # --------------------------------------------------------
        labels = [
            f"{name}" #(n={int(n)})"
            for name, n in zip(
                frame["NAME_3"],
                frame["grid_count"],
            )
        ]

        ax.set_yticks(
            y,
            labels=labels,
        )

        # Strongest camp decline appears at the top
        ax.invert_yaxis()

        ax.axvline(
            0,
            color=INK,
            linewidth=0.8,
        )

        style_axis(ax)

        ax.tick_params(
            axis="both",
            labelsize=11,
        )

        ax.set_title(
            title,
            loc="left",
            fontsize=11,
            fontweight="bold",
            color=UNHCR_NAVY,
            pad=10,
        )

        ax.set_xlabel(
            "Cumulative change in mean SEI (points)",
            fontsize=11,
        )

        # --------------------------------------------------------
        # Values inside bars
        # --------------------------------------------------------
        for yi, value in zip(y, values):

            padding = min(
                0.4,
                max(abs(value) * 0.08, 0.15),
            )

            if value < 0:

                ax.text(
                    value + padding,
                    yi,
                    f"{value:+.1f}",
                    va="center",
                    ha="left",
                    fontsize=11,
                    color="white",
                )

            else:

                ax.text(
                    value - padding,
                    yi,
                    f"{value:+.1f}",
                    va="center",
                    ha="right",
                    fontsize=11,
                    color="white",
                )

        # --------------------------------------------------------
        # Panel-specific x-axis scale
        # --------------------------------------------------------
        finite_values = values[
            np.isfinite(values)
        ]

        if len(finite_values) > 0:

            xmin = finite_values.min()
            xmax = finite_values.max()

            value_range = xmax - xmin

            # Use a sensible padding even if values are close together
            padding = max(
                value_range * 0.08,
                0.5,
            )

            # Keep zero visible because these are changes
            left = min(
                xmin - padding,
                0,
            )

            right = max(
                xmax + padding,
                0,
            )

            ax.set_xlim(
                left,
                right,
            )

    # ============================================================
    # Left: camp-intersecting Admin-2
    # ============================================================
    rank_panel(
        axes[0],
        camp,
        (
            "Camp-intersecting areas\n"
           # "Unique camp-intersecting grids by Admin-2"
        ),
        UNHCR_DEEP,
    )

    # ============================================================
    # Right: non-camp Admin-2
    # ============================================================
    rank_panel(
        axes[1],
        noncamp,
        (
            "Non-camp areas\n"
            #"Non-camp grids by Admin-2"
        ),
        UNHCR_BLUE,
    )

    # ------------------------------------------------------------
    # Overall title
    # ------------------------------------------------------------
    fig.suptitle(
        (
            "Camp-intersecting vs non-camp socioeconomic change "
            f"by Admin-2, {start_year}–{end_year}"
        ),
        x=0.02,
        y=0.995,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=UNHCR_BLUE,
    )

    fig.subplots_adjust(
        left=0.17,
        right=0.99,
        top=0.82,
        bottom=0.18,
        wspace=0.20,
    )

    return fig
def plot_sei_camp_noncamp_bars(
    frame,
    years=(2023, 2024, 2025),
    title=None,
):
    """
    Plot annual mean modelled socioeconomic index for:
      1. Camp-intersecting areas
      2. Non-camp areas

    Parameters
    ----------
    frame : pandas.DataFrame
        Grid-level analysis dataframe containing:
        - camp_intersect
        - sei_YYYY columns

    years : sequence of int
        Years to display.

    title : str, optional
        Figure title.
    """

    # ------------------------------------------------------------
    # Calculate annual means directly from grid-level estimates
    # ------------------------------------------------------------
    rows = []

    for year in years:

        camp_mean = frame.loc[
            frame["camp_intersect"],
            f"sei_{year}"
        ].mean()

        noncamp_mean = frame.loc[
            ~frame["camp_intersect"],
            f"sei_{year}"
        ].mean()

        rows.append(
            {
                "year": year,
                "camp": camp_mean,
                "noncamp": noncamp_mean,
            }
        )

    plot_data = pd.DataFrame(rows)

    # ------------------------------------------------------------
    # Plot settings
    # ------------------------------------------------------------
    x = np.arange(len(plot_data))
    width = 0.35

    camp_colour = "#0072BC"
    noncamp_colour = "#F6C85F"

    text_colour = "#6F6F6F"
    label_colour = "#8C8C8C"

    fig, ax = plt.subplots(
        figsize=(9, 7.5),
        facecolor="white",
    )

    # ------------------------------------------------------------
    # Bars
    # ------------------------------------------------------------
    bars_camp = ax.bar(
        x - width / 2,
        plot_data["camp"],
        width,
        color=camp_colour,
        label="Camp-intersecting areas",
    )

    bars_noncamp = ax.bar(
        x + width / 2,
        plot_data["noncamp"],
        width,
        color=noncamp_colour,
        label="Non-camp areas",
    )

    # ------------------------------------------------------------
    # Value labels above bars
    # ------------------------------------------------------------
    for bars in (bars_camp, bars_noncamp):

        for bar in bars:

            height = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.45,
                f"{height:.1f}",
                ha="center",
                va="bottom",
                fontsize=11,
                color=label_colour,
            )

    # ------------------------------------------------------------
    # X axis
    # ------------------------------------------------------------
    ax.set_xticks(x)
    ax.set_xticklabels(
        plot_data["year"].astype(str),
        fontsize=11,
        color="#444444",
    )

    ax.set_xlabel(
        "Year",
        fontsize=11,
        color=text_colour,
        labelpad=12,
    )

    # ------------------------------------------------------------
    # Y axis
    # ------------------------------------------------------------
    ymax = max(
        plot_data["camp"].max(),
        plot_data["noncamp"].max(),
    )

    ax.set_ylim(
        0,
        np.ceil((ymax + 3) / 2) * 2,
    )

    ax.set_ylabel(
        "Mean socioeconomic index",
        fontsize=11,
        color=text_colour,
        labelpad=12,
    )

    ax.tick_params(
        axis="y",
        labelsize=10,
        colors="#666666",
        length=0,
    )

    # ------------------------------------------------------------
    # Clean frame
    # ------------------------------------------------------------
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)

    ax.spines["left"].set_color("#BDBDBD")
    ax.spines["left"].set_linewidth(0.6)

    ax.spines["bottom"].set_color("#222222")
    ax.spines["bottom"].set_linewidth(0.8)

    ax.tick_params(
        axis="x",
        length=0,
        pad=10,
    )

    # ------------------------------------------------------------
    # Title
    # ------------------------------------------------------------
    if title is None:
        title = ""

    ax.set_title(
        title,
        loc="left",
        fontsize=13,
        fontweight="normal",
        color=text_colour,
        pad=20,
    )

    # ------------------------------------------------------------
    # Legend
    # ------------------------------------------------------------
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper right",
    )

    fig.tight_layout()

    return fig


def assign_grids_to_admin3_and_camps(
    grid,
    admin3,
    camps,
    assignment_crs=ASSIGNMENT_CRS,
):
    grid_work = grid.to_crs(assignment_crs).copy().reset_index(drop=True)
    grid_work["_grid_index"] = grid_work.index

    admin_work = admin3.to_crs(assignment_crs).copy()
    camp_work = camps.to_crs(assignment_crs).copy()

    eligible_admin = admin_work.loc[
        admin_work["in_sample_coverage"]
    ].copy()

    # -------------------------------------------------------------
    # 1. Assign grid centroids to one Admin-2
    # -------------------------------------------------------------
    centroids = gpd.GeoDataFrame(
        grid_work[["_grid_index"]].copy(),
        geometry=grid_work.geometry.centroid,
        crs=assignment_crs,
    )

    assigned = gpd.sjoin(
        centroids,
        eligible_admin[
            ["GID_3", "NAME_1", "NAME_2", "NAME_3", "geometry"]
        ],
        how="left",
        predicate="within",
    )

    # Rare boundary cases: use intersects as a fallback
    missing = assigned["GID_3"].isna()

    if missing.any():
        fallback = gpd.sjoin(
            centroids.loc[missing].drop(
                columns=["index_right"],
                errors="ignore",
            ),
            eligible_admin[
                ["GID_3", "NAME_1", "NAME_2", "NAME_3", "geometry"]
            ],
            how="left",
            predicate="intersects",
        )

        fallback = (
            fallback
            .sort_values(["_grid_index", "GID_3"])
            .drop_duplicates("_grid_index")
            .set_index("_grid_index")
        )

        for field in ["GID_3", "NAME_1", "NAME_2", "NAME_3"]:
            assigned.loc[missing, field] = (
                assigned.loc[missing, "_grid_index"]
                .map(fallback[field])
            )

    assigned = (
        assigned.loc[assigned["GID_3"].notna()]
        .sort_values(["_grid_index", "GID_3"])
        .drop_duplicates("_grid_index")
    )

    assigned_attrs = assigned[
        ["_grid_index", "GID_3", "NAME_1", "NAME_2", "NAME_3"]
    ].copy()

    assigned_grid = grid_work.merge(
        assigned_attrs,
        on="_grid_index",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_admin3"),
    )

    # Use Admin-2 names from boundary layer
    for field in ["NAME_1", "NAME_2", "NAME_3"]:
        if f"{field}_admin3" in assigned_grid.columns:
            assigned_grid[field] = assigned_grid[
                f"{field}_admin3"
            ]

            assigned_grid = assigned_grid.drop(
                columns=f"{field}_admin3"
            )

    assigned_grid = gpd.GeoDataFrame(
        assigned_grid,
        geometry="geometry",
        crs=assignment_crs,
    )

    # -------------------------------------------------------------
    # 2. Identify grid × camp intersections
    # -------------------------------------------------------------
    grid_camp_hits = gpd.sjoin(
        assigned_grid[
            [
                "_grid_index",
                "GID_3",
                "NAME_1",
                "NAME_2",
                "NAME_3",
                "geometry",
            ]
        ],
        camp_work[
            [
                "camp_name",
                "camp_code",
                "geometry",
            ]
        ],
        how="inner",
        predicate="intersects",
    )

    # One row per unique grid × camp combination
    grid_camp_hits = (
        grid_camp_hits[
            [
                "_grid_index",
                "GID_3",
                "NAME_1",
                "NAME_2",
                "NAME_3",
                "camp_name",
                "camp_code",
            ]
        ]
        .drop_duplicates(
            ["_grid_index", "camp_code"]
        )
        .reset_index(drop=True)
    )

    # -------------------------------------------------------------
    # 3. Add simple camp/non-camp flag to main grid table
    # -------------------------------------------------------------
    camp_grid_ids = set(
        grid_camp_hits["_grid_index"]
    )

    assigned_grid["camp_intersect"] = (
        assigned_grid["_grid_index"]
        .isin(camp_grid_ids)
    )

    assigned_grid["area_type"] = np.where(
        assigned_grid["camp_intersect"],
        "Camp-intersecting",
        "Non-camp",
    )

    # -------------------------------------------------------------
    # 4. Readable camp-name field on main grid table
    # -------------------------------------------------------------
    camp_names = (
        grid_camp_hits
        .groupby("_grid_index")["camp_name"]
        .agg(
            lambda x: "; ".join(
                sorted(set(map(str, x)))
            )
        )
    )

    assigned_grid["camp_names"] = (
        assigned_grid["_grid_index"]
        .map(camp_names)
        .fillna("")
    )

    # Return both:
    # 1. one row per prediction grid
    # 2. one row per grid × camp intersection
    return (
        assigned_grid.to_crs("EPSG:4326"),
        grid_camp_hits,
    )



def aggregate_prediction_group(group, years=YEARS, level=INTERVAL_LEVEL):
    zcrit = norm.ppf(0.5 + level / 2)

    result = {
        "grid_count": int(len(group)),
        "camp_grid_count": int(group["camp_intersect"].sum()),
        "noncamp_grid_count": int((~group["camp_intersect"]).sum()),
        "camp_names": "; ".join(
            sorted({
                name
                for text in group["camp_names"]
                for name in str(text).split("; ")
                if name
            })
        ),
    }

    for year in years:
        mean = float(group[f"sei_{year}"].mean())
        grid_se = pd.to_numeric(group[f"se_{year}"], errors="coerce")
        mean_se = float(np.sqrt(np.square(grid_se).sum()) / len(group))

        result[f"sei_{year}"] = mean
        result[f"se_{year}"] = mean_se
        result[f"pred_lower_{year}"] = mean - zcrit * mean_se
        result[f"pred_upper_{year}"] = mean + zcrit * mean_se

    return result

def aggregate_camp_prediction_group(
    group,
    camp_name,
    years=YEARS,
):
    result = {
        "camp_name": camp_name,
        "grid_count": int(len(group)),
    }

    # Metadata
    if "camp_code" in group.columns:
        codes = (
            group["camp_code"]
            .dropna()
            .astype(str)
            .unique()
        )

        result["camp_code"] = "; ".join(sorted(codes))

    if "NAME_3" in group.columns:
        admin3_names = (
            group["NAME_3"]
            .dropna()
            .astype(str)
            .unique()
        )

        result["NAME_3"] = "; ".join(sorted(admin3_names))

    # ---------------------------------------------------------
    # Annual camp-level mean SEI only
    # ---------------------------------------------------------
    for year in years:
        values = pd.to_numeric(
            group[f"sei_{year}"],
            errors="coerce",
        ).dropna()

        result[f"sei_{year}"] = (
            float(values.mean())
            if len(values) > 0
            else np.nan
        )

    return result

def add_camp_absolute_changes(
    frame,
    pairs,
):
    out = frame.copy()

    for start, end in pairs:
        suffix = f"{start}_{end}"

        out[f"change_{suffix}"] = (
            pd.to_numeric(
                out[f"sei_{end}"],
                errors="coerce",
            )
            -
            pd.to_numeric(
                out[f"sei_{start}"],
                errors="coerce",
            )
        )

    return out



def plot_camps_from_summary(
    camp_summary,
    camps,
    admin3=None,
    change_col="change_2023_2025",
    figsize=(11, 10),
):
    """
    Plot camps included in camp_summary and label each camp with its
    cumulative SEI change.

    Parameters
    ----------
    camp_summary : pd.DataFrame
        Camp-level summary containing at least:
        - camp_name
        - grid_count
        - change_col

    camps : gpd.GeoDataFrame
        Camp polygons containing at least:
        - camp_name
        - geometry

    admin3 : gpd.GeoDataFrame, optional
        Admin-2 boundaries shown as geographic context.

    change_col : str
        Change column to display in brackets, e.g.
        "change_2023_2025".

    figsize : tuple
        Figure size.

    Returns
    -------
    fig : matplotlib.figure.Figure
    camp_map : gpd.GeoDataFrame
        Camp geometries joined to the analytical summary.
    """

    # ---------------------------------------------------------
    # Optional label repulsion
    # ---------------------------------------------------------
    try:
        from adjustText import adjust_text
        use_adjust_text = True
    except ImportError:
        use_adjust_text = False
        print(
            "adjustText is not installed; "
            "labels will use manual offsets only."
        )

    # ---------------------------------------------------------
    # 1. Check required columns
    # ---------------------------------------------------------
    required_summary = {
        "camp_name",
        "grid_count",
        change_col,
    }

    missing_summary = (
        required_summary
        - set(camp_summary.columns)
    )

    if missing_summary:
        raise ValueError(
            f"camp_summary is missing columns: "
            f"{sorted(missing_summary)}"
        )

    if "camp_name" not in camps.columns:
        raise ValueError(
            "camps must contain a 'camp_name' column."
        )

    # ---------------------------------------------------------
    # 2. Keep only camps included in camp_summary
    # ---------------------------------------------------------
    camp_names = (
        camp_summary["camp_name"]
        .dropna()
        .astype(str)
        .unique()
    )

    camp_map = (
        camps.loc[
            camps["camp_name"].isin(camp_names)
        ]
        .copy()
    )

    # Check unmatched camps
    unmatched = sorted(
        set(camp_names)
        - set(
            camp_map["camp_name"]
            .dropna()
            .astype(str)
            .unique()
        )
    )

    if unmatched:
        print(
            "Warning: no geometry found for:",
            unmatched,
        )

    # ---------------------------------------------------------
    # 3. Dissolve multiple polygons belonging to one camp
    # ---------------------------------------------------------
    camp_map = (
        camp_map[
            [
                "camp_name",
                "geometry",
            ]
        ]
        .dissolve(
            by="camp_name",
            as_index=False,
        )
    )

    # ---------------------------------------------------------
    # 4. Join analytical values
    # ---------------------------------------------------------
    camp_map = camp_map.merge(
        camp_summary[
            [
                "camp_name",
                "grid_count",
                change_col,
            ]
        ],
        on="camp_name",
        how="left",
        validate="one_to_one",
    )

    # ---------------------------------------------------------
    # 5. Project for plotting
    # ---------------------------------------------------------
    camp_map = camp_map.to_crs(
        ASSIGNMENT_CRS
    )

    camp_map["label_point"] = (
        camp_map.geometry
        .representative_point()
    )

    # ---------------------------------------------------------
    # 6. Create figure
    # ---------------------------------------------------------
    fig, ax = plt.subplots(
        figsize=figsize,
        facecolor="white",
    )

    # ---------------------------------------------------------
    # 7. Admin-2 background
    # ---------------------------------------------------------
    if admin3 is not None:

        admin_plot = admin3.to_crs(
            ASSIGNMENT_CRS
        )

        admin_plot.plot(
            ax=ax,
            facecolor="#F5F7F9",
            edgecolor="#C8D0D8",
            linewidth=0.7,
            zorder=1,
        )

    # ---------------------------------------------------------
    # 8. Plot camp polygons
    # ---------------------------------------------------------
    camp_map.plot(
        ax=ax,
        facecolor=UNHCR_BLUE,
        edgecolor=UNHCR_DEEP,
        linewidth=0.8,
        alpha=0.75,
        zorder=3,
    )

    # ---------------------------------------------------------
    # 9. Plot camp points
    # ---------------------------------------------------------
    ax.scatter(
        camp_map["label_point"].x,
        camp_map["label_point"].y,
        s=28,
        color=UNHCR_DEEP,
        edgecolor="white",
        linewidth=0.8,
        zorder=4,
    )

    # ---------------------------------------------------------
    # 10. Manual starting positions for crowded labels
    #
    # Values are offsets in display points: (x, y)
    # ---------------------------------------------------------
    label_offsets = {
        "Yida": (-12, 15),
        "Pamir": (-12, -10),
        "Ajuong Thok": (12, 12),

        "Kaya": (12, 20),
        "Yusuf Batil": (12, 7),
        "Gendrassa": (12, -7),
        "Doro": (-12, -17),

        "Malakal UNMISS POC": (12, -7),
        "Bentiu POC": (12, -8),

        "Wau UNMISS POC": (12, 0),

        "Bor POC": (-12, 10),
        "Pibor POC": (-12, -10),

        "Makpandu": (12, 8),
        "Gorom": (-12, 0),
        "Lasu": (12, -9),
    }

    default_offsets = [
        (12, 10),
        (12, -10),
        (-12, 10),
        (-12, -10),
    ]

    # ---------------------------------------------------------
    # 11. Add labels
    # ---------------------------------------------------------
    texts = []

    point_x = []
    point_y = []

    ordered_camps = (
        camp_map
        .sort_values("camp_name")
        .copy()
    )

    for i, (_, row) in enumerate(
        ordered_camps.iterrows()
    ):

        point = row["label_point"]

        point_x.append(point.x)
        point_y.append(point.y)

        camp_name = row["camp_name"]
        change_value = row[change_col]

        if pd.notna(change_value):

            label = (
                f"{camp_name} "
                f"({change_value:+.1f})"
            )

        else:

            label = camp_name

        dx, dy = label_offsets.get(
            camp_name,
            default_offsets[
                i % len(default_offsets)
            ],
        )

        # Convert display-point offset into map coordinates
        display_xy = ax.transData.transform(
            (
                point.x,
                point.y,
            )
        )

        label_display_xy = (
            display_xy[0] + dx,
            display_xy[1] + dy,
        )

        label_x, label_y = (
            ax.transData
            .inverted()
            .transform(
                label_display_xy
            )
        )

        txt = ax.text(
            label_x,
            label_y,
            label,
            fontsize=10,
            color=INK,
            ha="left" if dx >= 0 else "right",
            va="center",
            zorder=6,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.78,
                pad=0.7,
            ),
        )

        texts.append(txt)

    # ---------------------------------------------------------
    # 12. Repel labels further to minimise overlap
    # ---------------------------------------------------------
    if use_adjust_text and len(texts) > 0:

        adjust_text(
            texts,
            x=point_x,
            y=point_y,
            ax=ax,

            # Increase separation between labels
            expand_text=(
                1.25,
                1.55,
            ),

            expand_points=(
                1.25,
                1.50,
            ),

            force_text=0.9,
            force_points=0.6,

            only_move={
                "text": "xy",
                "points": "xy",
            },

            arrowprops=dict(
                arrowstyle="-",
                color="#7A8693",
                lw=0.7,
                alpha=0.85,
            ),
        )

    # ---------------------------------------------------------
    # 13. Map extent
    # ---------------------------------------------------------
    if admin3 is None and len(camp_map) > 0:

        xmin, ymin, xmax, ymax = (
            camp_map.total_bounds
        )

        x_range = xmax - xmin
        y_range = ymax - ymin

        xpad = (
            x_range * 0.12
            if x_range > 0
            else 10000
        )

        ypad = (
            y_range * 0.12
            if y_range > 0
            else 10000
        )

        ax.set_xlim(
            xmin - xpad,
            xmax + xpad,
        )

        ax.set_ylim(
            ymin - ypad,
            ymax + ypad,
        )

    # ---------------------------------------------------------
    # 14. Styling
    # ---------------------------------------------------------
    start_year = change_col.split("_")[1]
    end_year = change_col.split("_")[2]

    # ax.set_title(
    #     (
    #         "Camps included in the analysis, "
    #         "labelled with cumulative SEI change "
    #         f"({start_year}–{end_year})"
    #     ),
    #     loc="left",
    #     fontsize=12,
    #     fontweight="bold",
    #     color=UNHCR_NAVY,
    #     pad=12,
    # )

    ax.set_axis_off()

    fig.tight_layout()

    return fig, camp_map


def plot_admin3_grouped_changes(
    
    camp_admin3,
    noncamp_admin3,
    top_n=10,
    start_year=2023,
    end_year=2025,
):
    """
    Grouped horizontal bars comparing camp-intersecting and
    non-camp SEI change by Admin-2.

    Admin-2 units are ordered by camp-intersecting change,
    from strongest decline to weakest decline.
    """

    change_col = f"change_{start_year}_{end_year}"

    # ------------------------------------------------------------
    # 1. Keep Admin-2 units available in both datasets
    # ------------------------------------------------------------
    comparison = (
        camp_admin3[
            [
                "NAME_3",
                change_col,
                "grid_count",
            ]
        ]
        .rename(
            columns={
                change_col: "camp_change",
                "grid_count": "camp_grid_count",
            }
        )
        .merge(
            noncamp_admin3[
                [
                    "NAME_3",
                    change_col,
                    "grid_count",
                ]
            ].rename(
                columns={
                    change_col: "noncamp_change",
                    "grid_count": "noncamp_grid_count",
                }
            ),
            on="NAME_3",
            how="inner",
            validate="one_to_one",
        )
    )

    # ------------------------------------------------------------
    # 2. Sort by camp-intersecting decline
    # ------------------------------------------------------------
    comparison = (
        comparison
        .sort_values(
            "camp_change",
            ascending=True,
        )
        .head(top_n)
        .reset_index(drop=True)
    )

    # ------------------------------------------------------------
    # 3. Plot
    # ------------------------------------------------------------
    y = np.arange(len(comparison))
    bar_height = 0.34

    fig, ax = plt.subplots(
        figsize=(11.5, 6.5),
        facecolor="white",
    )

    camp_bars = ax.barh(
        y - bar_height / 2,
        comparison["camp_change"],
        height=bar_height,
        color=UNHCR_BLUE,
        label="Camp-intersecting areas",
    )

    noncamp_bars = ax.barh(
        y + bar_height / 2,
        comparison["noncamp_change"],
        height=bar_height,
        color="#F6C85F",
        label="Non-camp areas",
    )

    # Strongest decline at top
    ax.invert_yaxis()

    # ------------------------------------------------------------
    # 4. Y-axis labels
    # ------------------------------------------------------------
    ax.set_yticks(y)
    ax.set_yticklabels(
        comparison["NAME_3"],
        fontsize=12,
    )

    # ------------------------------------------------------------
    # 5. Zero line and styling
    # ------------------------------------------------------------
    ax.axvline(
        0,
        color=INK,
        linewidth=0.8,
    )

    style_axis(ax)

    ax.tick_params(
        axis="x",
        labelsize=12,
    )
    ax.tick_params(
        axis="y",
        labelsize=12,
    )

    ax.set_xlabel(
        f"Change in mean SEI, {start_year}–{end_year} (points)",
        fontsize=12,
    )

    ax.set_title(
        (
            "Camp-intersecting and non-camp socioeconomic change "
            #f"by Admin-2, {start_year}–{end_year}"
        ),
        loc="left",
        fontsize=14,
        fontweight="bold",
        color=UNHCR_BLUE,
        pad=14,
    )

    # ------------------------------------------------------------
    # 6. Labels on bars
    # ------------------------------------------------------------
    def add_labels(bars):
        for bar in bars:

            value = bar.get_width()

            if not np.isfinite(value):
                continue

            y_pos = bar.get_y() + bar.get_height() / 2

            padding = min(
                0.35,
                max(abs(value) * 0.06, 0.12),
            )

            if value < 0:
                ax.text(
                    value + padding,
                    y_pos,
                    f"{value:+.1f}",
                    va="center",
                    ha="left",
                    fontsize=12,
                    color="white",
                )
            else:
                ax.text(
                    value - padding,
                    y_pos,
                    f"{value:+.1f}",
                    va="center",
                    ha="right",
                    fontsize=12,
                    color="white",
                )

    add_labels(camp_bars)
    add_labels(noncamp_bars)

    # ------------------------------------------------------------
    # 7. Axis scale based on plotted values
    # ------------------------------------------------------------
    all_values = np.concatenate(
        [
            comparison["camp_change"].to_numpy(float),
            comparison["noncamp_change"].to_numpy(float),
        ]
    )

    all_values = all_values[np.isfinite(all_values)]

    xmin = all_values.min()
    xmax = all_values.max()

    value_range = xmax - xmin

    padding = max(
        value_range * 0.08,
        0.6,
    )

    ax.set_xlim(
        min(xmin - padding, 0),
        max(xmax + padding, 0.4),
    )

    # ------------------------------------------------------------
    # 8. Legend
    # Push it toward the left/lower part of the plotting area
    # so it sits close to the negative side and avoids overlap.
    # ------------------------------------------------------------
    ax.legend(
        frameon=False,
        fontsize=12,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.01),
    )

    fig.tight_layout()

    return fig, comparison



def save_png_svg(fig, output_stem, dpi=300, facecolor="white"):
    """
    Save a matplotlib figure as both PNG and SVG.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    output_stem : str or Path
        Path without file extension.
    dpi : int
        PNG resolution.
    facecolor : str
        Figure background colour.
    """
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_stem.with_suffix(".png"),
        dpi=dpi,
        bbox_inches="tight",
        facecolor=facecolor,
    )

    fig.savefig(
        output_stem.with_suffix(".svg"),
        bbox_inches="tight",
        facecolor=facecolor,
    )


def plot_change_maps_absolute(
    admin3_summary,
    pairs=MAP_PAIRS,
    output_dir="figures/change_maps",
    combined_name="admin3_change_maps_panel",
    label_column_prefix="change",
):
    """
    Plot Admin-2 absolute change maps for multiple year-pairs, using mean
    change values in the subplot titles.

    This function:
    1. creates a combined 1xN panel;
    2. creates one individual map per period;
    3. saves every figure as both PNG and SVG.

    Parameters
    ----------
    admin3_summary : GeoDataFrame
        Admin-2 summary polygons including:
        - has_grid_data
        - change_<start>_<end>
    pairs : list of tuple
        Year pairs, e.g. [(2023, 2024), (2024, 2025), (2023, 2025)]
    output_dir : str or Path
        Directory where figures will be saved.
    combined_name : str
        Base filename for the combined panel.
    label_column_prefix : str
        Prefix for change columns. Default is "change".

    Returns
    -------
    fig : matplotlib.figure.Figure
        Combined panel figure.
    individual_figs : dict
        Dictionary of individual figures keyed by (start, end).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    covered_mask = admin3_summary["has_grid_data"]

    title = "Admin-2 absolute change in mean socioeconomic index"
    cbar_label = "Change in Admin-2 mean socioeconomic index (points)"

    # ---------------------------------------------------------
    # Compute common colour scale across all requested periods
    # ---------------------------------------------------------
    arrays = [
        admin3_summary.loc[
            covered_mask,
            f"{label_column_prefix}_{start}_{end}",
        ].to_numpy(float)
        for start, end in pairs
    ]

    values = np.concatenate(arrays)
    finite = np.abs(values[np.isfinite(values)])
    limit = max(1.0, float(np.nanquantile(finite, 0.98)))

    cmap = change_cmap()
    colour_norm = TwoSlopeNorm(
        vmin=-limit,
        vcenter=0,
        vmax=limit,
    )

    # =========================================================
    # A. Combined 1x3 panel
    # =========================================================
    fig, axes = plt.subplots(
        1,
        len(pairs),
        figsize=(13.2, 4.1),   # slightly tighter than before
        constrained_layout=False,
        facecolor="white",
    )
    axes = np.atleast_1d(axes)

    for ax, (start, end) in zip(axes, pairs):
        column = f"{label_column_prefix}_{start}_{end}"

        # No-data polygons
        no_data = admin3_summary.loc[~covered_mask]
        if not no_data.empty:
            no_data.plot(
                ax=ax,
                facecolor=NO_DATA,
                edgecolor=WHITE,
                linewidth=0.35,
                hatch="////",
                zorder=1,
            )

        # Data polygons
        admin3_summary.loc[covered_mask].plot(
            ax=ax,
            column=column,
            cmap=cmap,
            norm=colour_norm,
            edgecolor=WHITE,
            linewidth=0.4,
            zorder=2,
        )

        add_non_overlapping_admin3_labels(
            ax,
            admin3_summary.loc[covered_mask],
        )

        mean_val = admin3_summary.loc[covered_mask, column].mean()

        ax.set_title(
            f"{start}–{end}\nMean {mean_val:+.1f}",
            fontsize=9,
            fontweight="bold",
            color=UNHCR_NAVY,
        )
        ax.set_axis_off()

    # Shared colourbar
    scalar = plt.cm.ScalarMappable(
        norm=colour_norm,
        cmap=cmap,
    )

    cbar_ax = fig.add_axes([0.31, 0.15, 0.38, 0.028])
    cbar = fig.colorbar(
        scalar,
        cax=cbar_ax,
        orientation="horizontal",
    )
    cbar.set_label(
        cbar_label,
        fontsize=8,
    )
    cbar.ax.tick_params(labelsize=8)
    cbar.outline.set_visible(False)

    # Legend for no-data areas
    fig.legend(
        handles=[
            Patch(
                facecolor=NO_DATA,
                edgecolor=GREY,
                hatch="////",
                #label="No RMS/FDS sample data",
                label="No FDS sample data",
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        frameon=False,
        fontsize=7,
    )

    fig.suptitle(
        title,
        x=0.02,
        y=0.98,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=UNHCR_BLUE,
    )

    # Bring the three panels closer together
    fig.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.82,
        bottom=0.27,
        wspace=0.005,
    )

    # Save combined panel
    save_png_svg(
        fig,
        output_dir / combined_name,
        dpi=300,
        facecolor="white",
    )

    # =========================================================
    # B. Individual period maps
    # =========================================================
    individual_figs = {}

    for start, end in pairs:
        column = f"{label_column_prefix}_{start}_{end}"

        fig_i, ax_i = plt.subplots(
            1,
            1,
            figsize=(5.0, 5.2),
            facecolor="white",
            constrained_layout=False,
        )

        no_data = admin3_summary.loc[~covered_mask]
        if not no_data.empty:
            no_data.plot(
                ax=ax_i,
                facecolor=NO_DATA,
                edgecolor=WHITE,
                linewidth=0.35,
                hatch="////",
                zorder=1,
            )

        admin3_summary.loc[covered_mask].plot(
            ax=ax_i,
            column=column,
            cmap=cmap,
            norm=colour_norm,
            edgecolor=WHITE,
            linewidth=0.45,
            zorder=2,
        )

        add_non_overlapping_admin3_labels(
            ax_i,
            admin3_summary.loc[covered_mask],
        )

        mean_val = admin3_summary.loc[covered_mask, column].mean()

        ax_i.set_title(
            f"Admin-2 change in mean socioeconomic index, {start}–{end}\nMean {mean_val:+.1f}",
            loc="left",
            fontsize=10,
            fontweight="bold",
            color=UNHCR_NAVY,
            pad=10,
        )
        ax_i.set_axis_off()

        scalar_i = plt.cm.ScalarMappable(
            norm=colour_norm,
            cmap=cmap,
        )
        cbar_i = fig_i.colorbar(
            scalar_i,
            ax=ax_i,
            orientation="horizontal",
            fraction=0.045,
            pad=0.02,
        )
        cbar_i.set_label(
            cbar_label,
            fontsize=8,
        )
        cbar_i.ax.tick_params(labelsize=8)
        cbar_i.outline.set_visible(False)

        ax_i.legend(
            handles=[
                Patch(
                    facecolor=NO_DATA,
                    edgecolor=GREY,
                    hatch="////",
                    #label="No RMS/FDS sample data",
                    label="No FDS sample data",
                )
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, -0.03),
            frameon=False,
            fontsize=7,
        )

        fig_i.tight_layout()

        file_stem = output_dir / f"admin3_change_map_{start}_{end}"

        save_png_svg(
            fig_i,
            file_stem,
            dpi=300,
            facecolor="white",
        )

        individual_figs[(start, end)] = fig_i

    return fig, individual_figs


def plot_camp_intersecting_grids(
    camp_name,
    grid_camp_hits,
    assigned_grid,
    camps,
    figsize=(10, 10),
    pad_fraction=0.25,
):
    """
    Plot all prediction grids intersecting a selected camp polygon.

    Parameters
    ----------
    camp_name : str
        Camp name as stored in camps['camp_name'].
    grid_camp_hits : pd.DataFrame or gpd.GeoDataFrame
        Grid-camp intersection table containing '_grid_index'
        and 'camp_name'.
    assigned_grid : gpd.GeoDataFrame
        Prediction grid GeoDataFrame containing '_grid_index'
        and geometry.
    camps : gpd.GeoDataFrame
        Camp polygons containing 'camp_name' and geometry.
    figsize : tuple, optional
        Figure size.
    pad_fraction : float, optional
        Extra map extent around the intersecting grids.

    Returns
    -------
    fig, ax, camp_grids
        Matplotlib figure/axis and GeoDataFrame of intersecting grids.
    """

    # ---------------------------------------------------------
    # Check camp exists
    # ---------------------------------------------------------
    if camp_name not in camps["camp_name"].unique():
        raise ValueError(
            f"Camp '{camp_name}' not found. "
            f"Available camps: {sorted(camps['camp_name'].unique())}"
        )

    # ---------------------------------------------------------
    # Find unique grids intersecting the camp
    # ---------------------------------------------------------
    camp_grid_ids = (
        grid_camp_hits.loc[
            grid_camp_hits["camp_name"].eq(camp_name),
            "_grid_index",
        ]
        .drop_duplicates()
        .tolist()
    )

    if len(camp_grid_ids) == 0:
        raise ValueError(
            f"No intersecting grids found for '{camp_name}'."
        )

    print(
        f"{camp_name}: "
        f"{len(camp_grid_ids)} unique intersecting grids"
    )

    # ---------------------------------------------------------
    # Extract intersecting grids
    # ---------------------------------------------------------
    camp_grids = (
        assigned_grid.loc[
            assigned_grid["_grid_index"].isin(camp_grid_ids)
        ]
        .copy()
    )

    # ---------------------------------------------------------
    # Extract camp polygon
    # ---------------------------------------------------------
    camp_polygon = (
        camps.loc[
            camps["camp_name"].eq(camp_name)
        ]
        .copy()
        .to_crs(assigned_grid.crs)
    )

    # ---------------------------------------------------------
    # Plot extent
    # ---------------------------------------------------------
    xmin, ymin, xmax, ymax = camp_grids.total_bounds

    width = xmax - xmin
    height = ymax - ymin

    pad_x = width * pad_fraction
    pad_y = height * pad_fraction

    nearby_grids = assigned_grid.cx[
        xmin - pad_x : xmax + pad_x,
        ymin - pad_y : ymax + pad_y,
    ]

    # ---------------------------------------------------------
    # Plot
    # ---------------------------------------------------------
    fig, ax = plt.subplots(
        figsize=figsize,
        facecolor="white",
    )

    # Nearby grids for context
    nearby_grids.plot(
        ax=ax,
        facecolor="none",
        edgecolor="#BFC7CE",
        linewidth=0.6,
    )

    # Camp-intersecting grids
    camp_grids.plot(
        ax=ax,
        facecolor="#56C5F2",
        edgecolor="#0072BC",
        linewidth=1.5,
        alpha=0.45,
    )

    # Camp polygon
    camp_polygon.plot(
        ax=ax,
        facecolor="#F6C85F",
        edgecolor="#222222",
        linewidth=2.0,
        alpha=0.75,
    )

    # Label each intersecting grid
    for _, row in camp_grids.iterrows():
        centroid = row.geometry.centroid

        ax.text(
            centroid.x,
            centroid.y,
            str(row["_grid_index"]),
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="#003F5C",
        )

    ax.set_title(
        f"{camp_name}: grids intersecting the camp polygon "
        f"(n={len(camp_grid_ids)})",
        loc="left",
        fontsize=13,
        fontweight="bold",
    )

    ax.set_xlim(
        xmin - pad_x,
        xmax + pad_x,
    )

    ax.set_ylim(
        ymin - pad_y,
        ymax + pad_y,
    )

    ax.set_axis_off()

    fig.tight_layout()

    return fig, ax, camp_grids



def change_cmap():
    """
    Diverging colour map for socioeconomic change.

    Negative values = deterioration (red/orange)
    Zero            = neutral (near white)
    Positive values = improvement (blue)
    """
    return LinearSegmentedColormap.from_list(
        "sei_change",
        [
            "#B2182B",  # strong deterioration
            "#EF8A62",
            "#F7F7F7",  # zero / little change
            "#67A9CF",
            "#2166AC",  # strong improvement
        ],
        N=256,
    )


def plot_change_maps_absolute(
    admin3_summary,
    pairs=MAP_PAIRS,
    output_dir="figures/change_maps",
    combined_name="admin3_change_maps_panel",
    label_column_prefix="change",
):
    """
    Plot Admin-2 absolute change maps for multiple year-pairs.

    Negative change is shown in red/orange hues and positive change
    in blue hues, with zero centred on a neutral colour.

    This function:
    1. creates a combined 1xN panel;
    2. creates one individual map per period;
    3. saves every figure as both PNG and SVG.

    Parameters
    ----------
    admin3_summary : GeoDataFrame
        Admin-2 summary polygons including:
        - has_grid_data
        - change_<start>_<end>

    pairs : list of tuple
        Year pairs, e.g.
        [(2023, 2024), (2024, 2025), (2023, 2025)]

    output_dir : str or Path
        Directory where figures will be saved.

    combined_name : str
        Base filename for the combined panel.

    label_column_prefix : str
        Prefix for change columns. Default is "change".

    Returns
    -------
    fig : matplotlib.figure.Figure
        Combined panel figure.

    individual_figs : dict
        Dictionary of individual figures keyed by (start, end).
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    covered_mask = (
        admin3_summary["has_grid_data"]
        .fillna(False)
        .astype(bool)
    )

    title = (
        "Admin-2 absolute change in mean socioeconomic index"
    )

    cbar_label = (
        "Change in Admin-2 mean socioeconomic index (points)"
    )

    # ---------------------------------------------------------
    # Validate requested columns
    # ---------------------------------------------------------
    change_columns = [
        f"{label_column_prefix}_{start}_{end}"
        for start, end in pairs
    ]

    missing_columns = [
        col
        for col in change_columns
        if col not in admin3_summary.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing change columns: "
            f"{missing_columns}"
        )

    # ---------------------------------------------------------
    # Common symmetric colour scale across all periods
    # ---------------------------------------------------------
    arrays = [
        admin3_summary.loc[
            covered_mask,
            column,
        ].to_numpy(dtype=float)
        for column in change_columns
    ]

    values = np.concatenate(arrays)

    finite = np.abs(
        values[
            np.isfinite(values)
        ]
    )

    if len(finite) == 0:
        raise ValueError(
            "No finite change values available for plotting."
        )

    limit = max(
        1.0,
        float(
            np.nanquantile(
                finite,
                0.98,
            )
        ),
    )

    cmap = change_cmap()

    colour_norm = TwoSlopeNorm(
        vmin=-limit,
        vcenter=0,
        vmax=limit,
    )

    # =========================================================
    # A. Combined panel
    # =========================================================
    fig, axes = plt.subplots(
        1,
        len(pairs),
        figsize=(13.2, 4.1),
        constrained_layout=False,
        facecolor="white",
    )

    axes = np.atleast_1d(
        axes
    )

    for ax, (start, end) in zip(
        axes,
        pairs,
    ):
        column = (
            f"{label_column_prefix}_{start}_{end}"
        )

        # -----------------------------------------------------
        # No-data polygons
        # -----------------------------------------------------
        no_data = (
            admin3_summary.loc[
                ~covered_mask
            ]
        )

        if not no_data.empty:
            no_data.plot(
                ax=ax,
                facecolor=NO_DATA,
                edgecolor=WHITE,
                linewidth=0.35,
                hatch="////",
                zorder=1,
            )

        # -----------------------------------------------------
        # Polygons with estimates
        # -----------------------------------------------------
        data = (
            admin3_summary.loc[
                covered_mask
            ]
        )

        data.plot(
            ax=ax,
            column=column,
            cmap=cmap,
            norm=colour_norm,
            edgecolor=WHITE,
            linewidth=0.4,
            zorder=2,
        )

        add_non_overlapping_admin3_labels(
            ax,
            data,
        )

        mean_val = (
            data[column]
            .mean()
        )

        ax.set_title(
            (
                f"{start}–{end}\n"
                f"Mean {mean_val:+.1f}"
            ),
            fontsize=9,
            fontweight="bold",
            color=UNHCR_NAVY,
        )

        ax.set_axis_off()

    # ---------------------------------------------------------
    # Shared colourbar
    # ---------------------------------------------------------
    scalar = plt.cm.ScalarMappable(
        norm=colour_norm,
        cmap=cmap,
    )

    scalar.set_array([])

    cbar_ax = fig.add_axes(
        [
            0.31,
            0.15,
            0.38,
            0.028,
        ]
    )

    cbar = fig.colorbar(
        scalar,
        cax=cbar_ax,
        orientation="horizontal",
    )

    cbar.set_label(
        cbar_label,
        fontsize=8,
    )

    cbar.ax.tick_params(
        labelsize=8,
    )

    cbar.outline.set_visible(
        False
    )

    # Direction labels
    cbar.ax.text(
        0.0,
        -1.7,
        "Deterioration",
        transform=cbar.ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color="#B2182B",
    )

    cbar.ax.text(
        1.0,
        -1.7,
        "Improvement",
        transform=cbar.ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#2166AC",
    )

    # ---------------------------------------------------------
    # No-data legend
    # ---------------------------------------------------------
    fig.legend(
        handles=[
            Patch(
                facecolor=NO_DATA,
                edgecolor=GREY,
                hatch="////",
                #label="No RMS/FDS sample data",
                label="No FDS sample data",
            )
        ],
        loc="lower center",
        bbox_to_anchor=(
            0.5,
            0.025,
        ),
        frameon=False,
        fontsize=7,
    )

    # ---------------------------------------------------------
    # Main title
    # ---------------------------------------------------------
    fig.suptitle(
        title,
        x=0.02,
        y=0.98,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=UNHCR_BLUE,
    )

    fig.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.82,
        bottom=0.29,
        wspace=0.005,
    )

    # ---------------------------------------------------------
    # Save combined figure
    # ---------------------------------------------------------
    save_png_svg(
        fig,
        output_dir / combined_name,
        dpi=300,
        facecolor="white",
    )

    # =========================================================
    # B. Individual period maps
    # =========================================================
    individual_figs = {}

    for start, end in pairs:

        column = (
            f"{label_column_prefix}_{start}_{end}"
        )

        fig_i, ax_i = plt.subplots(
            1,
            1,
            figsize=(5.0, 5.2),
            facecolor="white",
            constrained_layout=False,
        )

        # -----------------------------------------------------
        # No-data polygons
        # -----------------------------------------------------
        no_data = (
            admin3_summary.loc[
                ~covered_mask
            ]
        )

        if not no_data.empty:
            no_data.plot(
                ax=ax_i,
                facecolor=NO_DATA,
                edgecolor=WHITE,
                linewidth=0.35,
                hatch="////",
                zorder=1,
            )

        # -----------------------------------------------------
        # Data polygons
        # -----------------------------------------------------
        data = (
            admin3_summary.loc[
                covered_mask
            ]
        )

        data.plot(
            ax=ax_i,
            column=column,
            cmap=cmap,
            norm=colour_norm,
            edgecolor=WHITE,
            linewidth=0.45,
            zorder=2,
        )

        add_non_overlapping_admin3_labels(
            ax_i,
            data,
        )

        mean_val = (
            data[column]
            .mean()
        )

        ax_i.set_title(
            (
                "Admin-2 change in mean socioeconomic index, "
                f"{start}–{end}\n"
                f"Mean {mean_val:+.1f}"
            ),
            loc="left",
            fontsize=10,
            fontweight="bold",
            color=UNHCR_NAVY,
            pad=10,
        )

        ax_i.set_axis_off()

        # -----------------------------------------------------
        # Individual colourbar
        # -----------------------------------------------------
        scalar_i = plt.cm.ScalarMappable(
            norm=colour_norm,
            cmap=cmap,
        )

        scalar_i.set_array([])

        cbar_i = fig_i.colorbar(
            scalar_i,
            ax=ax_i,
            orientation="horizontal",
            fraction=0.045,
            pad=0.02,
        )

        cbar_i.set_label(
            cbar_label,
            fontsize=8,
        )

        cbar_i.ax.tick_params(
            labelsize=8,
        )

        cbar_i.outline.set_visible(
            False
        )

        cbar_i.ax.text(
            0.0,
            -1.7,
            "Deterioration",
            transform=cbar_i.ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color="#B2182B",
        )

        cbar_i.ax.text(
            1.0,
            -1.7,
            "Improvement",
            transform=cbar_i.ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="#2166AC",
        )

        # -----------------------------------------------------
        # No-data legend
        # -----------------------------------------------------
        ax_i.legend(
            handles=[
                Patch(
                    facecolor=NO_DATA,
                    edgecolor=GREY,
                    hatch="////",
                    label="No FDS sample data",
                )
            ],
            loc="lower center",
            bbox_to_anchor=(
                0.5,
                -0.04,
            ),
            frameon=False,
            fontsize=7,
        )

        fig_i.tight_layout()

        # -----------------------------------------------------
        # Save individual map
        # -----------------------------------------------------
        file_stem = (
            output_dir
            / f"admin3_change_map_{start}_{end}"
        )

        save_png_svg(
            fig_i,
            file_stem,
            dpi=300,
            facecolor="white",
        )

        individual_figs[
            (start, end)
        ] = fig_i

    return (
        fig,
        individual_figs,
    )