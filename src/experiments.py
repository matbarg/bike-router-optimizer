# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 1. Imports

# %%
import random
from pathlib import Path

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import ipywidgets as widgets

from IPython.display import HTML, display
from geopy.distance import geodesic
from shapely.geometry import Point
from scipy.stats import qmc

# %% [markdown]
# # 2. Configuration

# %%
RANDOM_SEED = 13

OD_PAIRS_COUNT = 40
ROUTES_PER_OD = 300

THETA_MIN = 0.2
THETA_MAX = 2.0

BASE_SAMPLE_ID = -1

API_URL = "http://localhost:8080/api/route"

EXAMPLE_OD_ID = 1
EXAMPLE_SAMPLE_ID = BASE_SAMPLE_ID

OD_DISTANCE_GROUPS = [
    {
        "label": "1-3km",
        "min_km": 1,
        "max_km": 3,
        "share": 0.15,
    },
    {
        "label": "3-5km",
        "min_km": 3,
        "max_km": 5,
        "share": 0.20,
    },
    {
        "label": "5-10km",
        "min_km": 5,
        "max_km": 10,
        "share": 0.40,
    },
    {
        "label": ">10km",
        "min_km": 10,
        "max_km": 15,
        "share": 0.25,
    },
]

# %% [markdown]
# ## 2.1 Export Configuration

# %%
EXPORT_DIR = Path("thesis_exports")
EXPORT_DIR.mkdir(exist_ok=True)

PLOTS_DIR = EXPORT_DIR / "plots"
MAPS_DIR = EXPORT_DIR / "maps"
TABLES_DIR = EXPORT_DIR / "tables"

PLOTS_DIR.mkdir(exist_ok=True)
MAPS_DIR.mkdir(exist_ok=True)
TABLES_DIR.mkdir(exist_ok=True)

ENABLE_EXPORTS = True

# Raw experiment data (routes, features, route geometries) is stored here after
# the routing run. Set LOAD_RAW_DATA = True to skip the routing requests in
# section 4.4 and load the stored data instead.
RAW_DATA_DIR = Path("raw_data")
RAW_DATA_DIR.mkdir(exist_ok=True)
LOAD_RAW_DATA = False


def export_plot(fig, filename, pdf=True):
    """Export a matplotlib figure to PDF."""
    if not ENABLE_EXPORTS:
        return

    plot_path = PLOTS_DIR / f"{filename}.pdf"
    fig.savefig(plot_path, format="pdf", bbox_inches="tight", dpi=300)
    print(f"Exported plot: {plot_path}")


def export_map(folium_map, filename):
    """Export a folium map to HTML."""
    if not ENABLE_EXPORTS:
        return

    map_path = MAPS_DIR / f"{filename}.html"
    folium_map.save(str(map_path))
    print(f"Exported map (HTML): {map_path}")


def export_table(df, table_name, include_csv=True, include_latex=True, float_format=None):
    """Export a DataFrame to CSV and LaTeX formats."""
    if not ENABLE_EXPORTS:
        return

    if include_csv:
        csv_path = TABLES_DIR / f"{table_name}.csv"
        df.to_csv(csv_path, index=False)
        print(f"Exported table (CSV): {csv_path}")

    if include_latex:
        latex_path = TABLES_DIR / f"{table_name}.tex"
        with open(latex_path, "w") as f:
            f.write(df.to_latex(index=False, float_format=float_format))
        print(f"Exported table (LaTeX): {latex_path}")


# %%
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# # 3. Defining the Trips

# %% [markdown]
# ## 3.1 Loading the Map Boundaries

# %%
vienna = gpd.read_file("resources/vienna.json")
vienna_polygon = vienna.geometry.union_all()

minx, miny, maxx, maxy = vienna.total_bounds

print(f"West:  {minx}")
print(f"South: {miny}")
print(f"East:  {maxx}")
print(f"North: {maxy}")

vienna_center = [
    (miny + maxy) / 2,
    (minx + maxx) / 2,
]

# %%
vienna_map = folium.Map(
    location=vienna_center,
    zoom_start=11,
)

folium.GeoJson(vienna.geometry.to_json()).add_to(vienna_map)

vienna_map

# %%
export_map(vienna_map, "01_vienna_boundaries")


# ## 3.2 Trip Sampling

# %% jupyter={"source_hidden": true}
def sample_point_in_polygon(polygon):
    """Sample one random point inside a polygon."""
    minx, miny, maxx, maxy = polygon.bounds

    while True:
        point = Point(
            random.uniform(minx, maxx),
            random.uniform(miny, maxy),
        )

        if polygon.contains(point):
            return point


def distance_group_counts(distance_groups, total_count):
    """Convert distance group shares into integer OD pair counts."""
    groups_with_counts = []

    for group in distance_groups:
        exact_count = group["share"] * total_count
        count = int(np.floor(exact_count))

        groups_with_counts.append({
            **group,
            "exact_count": exact_count,
            "count": count,
            "remainder": exact_count - count,
        })

    assigned_count = sum(
        group["count"]
        for group in groups_with_counts
    )

    remaining_count = total_count - assigned_count

    groups_with_counts = sorted(
        groups_with_counts,
        key=lambda group: group["remainder"],
        reverse=True,
    )

    for i in range(remaining_count):
        groups_with_counts[i]["count"] += 1

    return groups_with_counts


def sample_od_pair_for_distance_group(
        polygon,
        distance_group,
        max_attempts=1000,
):
    """Sample one origin-destination pair within a fixed distance group."""
    for _ in range(max_attempts):
        origin_point = sample_point_in_polygon(polygon)

        origin_lat = origin_point.y
        origin_lon = origin_point.x

        distance_km = random.uniform(
            distance_group["min_km"],
            distance_group["max_km"],
        )

        bearing = random.uniform(0, 360)

        destination = geodesic(kilometers=distance_km).destination(
            (origin_lat, origin_lon),
            bearing,
        )

        destination_point = Point(
            destination.longitude,
            destination.latitude,
        )

        if polygon.contains(destination_point):
            return {
                "origin_point": origin_point,
                "destination_point": destination_point,
                "distance_group": distance_group["label"],
                "sampled_distance_km": distance_km,
            }

    raise ValueError(
        f"Could not sample OD pair for distance group {distance_group['label']}"
    )


def generate_od_pairs_stratified(
        polygon,
        count,
        distance_groups,
):
    """Generate OD pairs with exact counts per distance group."""
    od_pairs = []

    groups_with_counts = distance_group_counts(
        distance_groups=distance_groups,
        total_count=count,
    )

    for group in groups_with_counts:
        for _ in range(group["count"]):
            od_pair = sample_od_pair_for_distance_group(
                polygon=polygon,
                distance_group=group,
            )

            od_pairs.append(od_pair)

    random.shuffle(od_pairs)

    return od_pairs


def point_to_lat_lon(point):
    """Convert shapely Point with x=lon, y=lat to (lat, lon)."""
    return point.y, point.x


# %%
od_pairs = generate_od_pairs_stratified(
    polygon=vienna_polygon,
    count=OD_PAIRS_COUNT,
    distance_groups=OD_DISTANCE_GROUPS,
)

len(od_pairs)

# %%
od_pairs_df = pd.DataFrame([
    {
        "od_id": od_id,
        "distance_group": od_pair["distance_group"],
        "sampled_distance_km": od_pair["sampled_distance_km"],
    }
    for od_id, od_pair in enumerate(od_pairs)
])

od_pairs_df

# %%
export_table(od_pairs_df, "02_od_pairs")

# %%
od_distance_summary_df = (
    od_pairs_df["distance_group"]
    .value_counts()
    .rename("count")
    .reset_index()
    .rename(columns={"index": "distance_group"})
)

od_distance_summary_df["share"] = (
        od_distance_summary_df["count"]
        / len(od_pairs_df)
)

od_distance_summary_df

# %%
export_table(od_distance_summary_df, "03_od_distance_summary")

# %% [markdown]
# ## 3.3 Showing the Trips on the Map

# %% jupyter={"source_hidden": true}
od_map = folium.Map(
    location=vienna_center,
    zoom_start=11,
)

folium.GeoJson(vienna.geometry.to_json()).add_to(od_map)

for od_id, od_pair in enumerate(od_pairs):
    origin_point = od_pair["origin_point"]
    destination_point = od_pair["destination_point"]

    origin_location = [origin_point.y, origin_point.x]
    destination_location = [destination_point.y, destination_point.x]

    midpoint_location = [
        (origin_point.y + destination_point.y) / 2,
        (origin_point.x + destination_point.x) / 2,
    ]

    popup_text = (
        f"OD {od_id}<br>"
        f"distance group: {od_pair['distance_group']}<br>"
        f"sampled distance: {od_pair['sampled_distance_km']:.2f} km"
    )

    folium.CircleMarker(
        location=origin_location,
        radius=3,
        color="green",
        fill=True,
        fill_opacity=0.8,
        popup=f"origin {od_id}<br>{popup_text}",
    ).add_to(od_map)

    folium.CircleMarker(
        location=destination_location,
        radius=3,
        color="red",
        fill=True,
        fill_opacity=0.8,
        popup=f"destination {od_id}<br>{popup_text}",
    ).add_to(od_map)

    folium.PolyLine(
        locations=[
            origin_location,
            destination_location,
        ],
        color="blue",
        weight=2,
        opacity=0.5,
        tooltip=popup_text,
    ).add_to(od_map)

    folium.Marker(
        location=midpoint_location,
        icon=folium.DivIcon(
            icon_size=(34, 22),
            icon_anchor=(17, 11),
            html=f"""
            <div style="
                width: 30px;
                height: 20px;
                line-height: 20px;
                font-size: 11px;
                font-weight: bold;
                color: black;
                background-color: white;
                border-radius: 4px;
                text-align: center;
            ">
                {od_id}
            </div>
            """
        ),
    ).add_to(od_map)

od_map

# %%
export_map(od_map, "04_od_pairs_map")


# %% [markdown] jp-MarkdownHeadingCollapsed=true
# # 4. Experiment Execution
#
# For each OD pair, first the baseline route is requested.
# Then one route is requested for each sampled theta vector.

# %% [markdown]
# ## 4.1 Routing Parameters and Theta Sampling

# %%
def route_params(
        cycleway_lane=1.0,
        cycleway_track=1.0,
        road_class_cycleway=1.0,
        road_class_primary_secondary_trunk=1.0,
        road_class_residential=1.0,
        road_class_path=1.0,
        road_class_footway=1.0,
        surface_cobblestone_gravel_unpaved=1.0,
        incline_avg_above_four_percent=1.0,
        decline_avg_above_four_percent=1.0,
        no_car_access=1.0,
        bike_road_access_designated=1.0,
        bike_road_access_dismount_or_get_off_bike=1.0,
        max_speed_above_thirty=1.0,
):
    """Create a routing preference vector."""
    return {
        "cyclewayLane": cycleway_lane,
        "cyclewayTrack": cycleway_track,
        "roadClassCycleway": road_class_cycleway,
        "roadClassPrimarySecondaryTrunk": road_class_primary_secondary_trunk,
        "roadClassResidential": road_class_residential,
        "roadClassPath": road_class_path,
        "roadClassFootway": road_class_footway,
        "surfaceCobblestoneGravelUnpaved": surface_cobblestone_gravel_unpaved,
        "inclineAvgAboveFourPercent": incline_avg_above_four_percent,
        "declineAvgAboveFourPercent": decline_avg_above_four_percent,
        "noCarAccess": no_car_access,
        "bikeRoadAccessDesignated": bike_road_access_designated,
        "bikeRoadAccessDismountOrGetOffBike": bike_road_access_dismount_or_get_off_bike,
        "maxSpeedAboveThirty": max_speed_above_thirty,
    }


BASE_THETA = route_params()
PARAMETER_COLUMNS = list(BASE_THETA.keys())


def sample_theta(theta_min=THETA_MIN, theta_max=THETA_MAX):
    """Sample one random routing preference vector."""
    return route_params(
        cycleway_lane=random.uniform(theta_min, theta_max),
        cycleway_track=random.uniform(theta_min, theta_max),
        road_class_cycleway=random.uniform(theta_min, theta_max),
        road_class_primary_secondary_trunk=random.uniform(theta_min, theta_max),
        road_class_residential=random.uniform(theta_min, theta_max),
        road_class_path=random.uniform(theta_min, theta_max),
        road_class_footway=random.uniform(theta_min, theta_max),
        surface_cobblestone_gravel_unpaved=random.uniform(theta_min, theta_max),
        incline_avg_above_four_percent=random.uniform(theta_min, theta_max),
        decline_avg_above_four_percent=random.uniform(theta_min, theta_max),
        no_car_access=random.uniform(theta_min, theta_max),
        bike_road_access_designated=random.uniform(theta_min, theta_max),
        bike_road_access_dismount_or_get_off_bike=random.uniform(theta_min, theta_max),
        max_speed_above_thirty=random.uniform(theta_min, theta_max),
    )


# %%
def generate_theta_samples(count):
    """Generate theta vectors used for all OD pairs."""
    rows = []

    for sample_id in range(count):
        theta = sample_theta()

        rows.append({
            "sample_id": sample_id,
            **theta,
        })

    return pd.DataFrame(rows)


# %%
def generate_theta_samples_lhs(count, theta_min, theta_max, seed):
    """
    Generate routing preference vectors using Latin Hypercube Sampling.

    Each parameter is sampled within [theta_min, theta_max].
    The same sampled parameter vectors can then be reused for all OD pairs.
    """
    n_parameters = len(PARAMETER_COLUMNS)

    sampler = qmc.LatinHypercube(
        d=n_parameters,
        seed=seed,
    )

    # Samples in the unit hypercube [0, 1]^d
    unit_samples = sampler.random(n=count)

    # Scale samples to [theta_min, theta_max]^d
    scaled_samples = qmc.scale(
        unit_samples,
        l_bounds=[theta_min] * n_parameters,
        u_bounds=[theta_max] * n_parameters,
    )

    theta_samples_df = pd.DataFrame(
        scaled_samples,
        columns=PARAMETER_COLUMNS,
    )

    theta_samples_df.insert(0, "sample_id", range(count))

    return theta_samples_df


# %%
# theta_samples_df = generate_theta_samples(ROUTES_PER_OD)
theta_samples_df = generate_theta_samples_lhs(
    count=ROUTES_PER_OD,
    theta_min=THETA_MIN,
    theta_max=THETA_MAX,
    seed=RANDOM_SEED,
)

theta_samples_df


# %% [markdown]
# ## 4.2 Helpers

# %%
def route_metric_row(route, od_id, sample_id, is_baseline, theta):
    """Create one row for route-level metrics."""
    properties = route["properties"]

    return {
        "od_id": od_id,
        "sample_id": sample_id,
        "is_baseline": is_baseline,
        "route_length_m": properties.get("distance"),
        "route_time_min": properties.get("time"),
        "route_ascend_m": properties.get("ascend"),
        "route_descend_m": properties.get("descend"),
        **theta,
    }


def route_features_long(route, od_id, sample_id, is_baseline):
    """Extract route features in long format.

    No artificial missing values are added here.
    """
    rows = []

    route_features = route["properties"]["routeFeatures"]

    for feature_group, values in route_features.items():
        for feature_value, share in values.items():
            rows.append({
                "od_id": od_id,
                "sample_id": sample_id,
                "is_baseline": is_baseline,
                "feature_group": feature_group,
                "feature_value": str(feature_value),
                "share": share,
            })

    return rows


def route_coordinates(route):
    """Convert GeoJSON route coordinates to folium-compatible coordinates."""
    return [
        (lat, lon)
        for lon, lat in route["geometry"]["coordinates"]
    ]


# %% [markdown]
# ## 4.3 API Request

# %%
def get_route(origin, destination, theta):
    """Request one route from the routing API."""
    payload = {
        "points": [
            {
                "lat": origin[0],
                "lon": origin[1],
            },
            {
                "lat": destination[0],
                "lon": destination[1],
            },
        ],
        "profile": "BASE",
        "mode": "CUSTOM",
        "withInstructions": False,
        "preferencesDto": theta,
    }

    response = requests.post(
        API_URL,
        json=payload,
    )

    response.raise_for_status()

    return response.json()


# %% [markdown]
# ## 4.4 Route Generation

# %%
if not LOAD_RAW_DATA:
    route_rows = []
    feature_rows = []
    route_records = []

    for od_id, od_pair in enumerate(od_pairs):
        origin = point_to_lat_lon(od_pair["origin_point"])
        destination = point_to_lat_lon(od_pair["destination_point"])

        try:
            base_route = get_route(
                origin=origin,
                destination=destination,
                theta=BASE_THETA,
            )

            route_rows.append(
                route_metric_row(
                    route=base_route,
                    od_id=od_id,
                    sample_id=BASE_SAMPLE_ID,
                    is_baseline=True,
                    theta=BASE_THETA,
                )
            )

            feature_rows.extend(
                route_features_long(
                    route=base_route,
                    od_id=od_id,
                    sample_id=BASE_SAMPLE_ID,
                    is_baseline=True,
                )
            )

            route_records.append({
                "od_id": od_id,
                "sample_id": BASE_SAMPLE_ID,
                "is_baseline": True,
                "route": base_route,
            })

            for _, theta_row in theta_samples_df.iterrows():
                sample_id = int(theta_row["sample_id"])

                theta = {
                    parameter: theta_row[parameter]
                    for parameter in PARAMETER_COLUMNS
                }

                route = get_route(
                    origin=origin,
                    destination=destination,
                    theta=theta,
                )

                route_rows.append(
                    route_metric_row(
                        route=route,
                        od_id=od_id,
                        sample_id=sample_id,
                        is_baseline=False,
                        theta=theta,
                    )
                )

                feature_rows.extend(
                    route_features_long(
                        route=route,
                        od_id=od_id,
                        sample_id=sample_id,
                        is_baseline=False,
                    )
                )

                route_records.append({
                    "od_id": od_id,
                    "sample_id": sample_id,
                    "is_baseline": False,
                    "route": route,
                })

        except Exception as error:
            print(f"Failed OD {od_id}: {error}")

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# # 5. Result Tables

# %%
if LOAD_RAW_DATA:
    routes_df = pd.read_pickle(RAW_DATA_DIR / "routes_df.pkl")
    features_df = pd.read_pickle(RAW_DATA_DIR / "features_df.pkl")
    route_records_df = pd.read_pickle(RAW_DATA_DIR / "route_records_df.pkl")
    print(f"Loaded raw data from {RAW_DATA_DIR}")
else:
    routes_df = pd.DataFrame(route_rows)
    features_df = pd.DataFrame(feature_rows)
    route_records_df = pd.DataFrame(route_records)

    routes_df.to_pickle(RAW_DATA_DIR / "routes_df.pkl")
    features_df.to_pickle(RAW_DATA_DIR / "features_df.pkl")
    route_records_df.to_pickle(RAW_DATA_DIR / "route_records_df.pkl")
    theta_samples_df.to_pickle(RAW_DATA_DIR / "theta_samples_df.pkl")
    od_pairs_df.to_pickle(RAW_DATA_DIR / "od_pairs_df.pkl")
    print(f"Saved raw data to {RAW_DATA_DIR}")

# %%
dataset_overview = pd.Series({
    "od_pairs": routes_df["od_id"].nunique(),
    "routes_total": len(routes_df),
    "baseline_routes": int(routes_df["is_baseline"].sum()),
    "sampled_routes": int((~routes_df["is_baseline"]).sum()),
    "theta_samples": len(theta_samples_df),
    "feature_groups": features_df["feature_group"].nunique(),
    "feature_values": (
        features_df[["feature_group", "feature_value"]]
        .drop_duplicates()
        .shape[0]
    ),
})

dataset_overview

# %%
export_table(dataset_overview.reset_index().rename(columns={0: "value", "index": "metric"}), "05_dataset_overview")


# %% [markdown]
# # 6. Evaluations

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ## 6.1 Functions

# %% [markdown]
# ### 6.1.0 L1 Distance

# %%
def build_l1_feature_matrix(features_df):
    """Create one feature-share vector for every generated route.

    Rows are identified by OD and sample ID. Columns represent individual
    feature values. Feature values that are absent from a route are set to 0.
    """
    return features_df.pivot_table(
        index=["od_id", "sample_id"],
        columns=["feature_group", "feature_value"],
        values="share",
        aggfunc="sum",
        fill_value=0,
    )


def add_l1_distance_to_baseline(features_df, routes_df):
    """Calculate each sampled route's L1 distance to its trip's baseline.

    The normalized distance divides the raw L1 distance by twice the number
    of feature groups. It therefore ranges from 0 to 1 when every feature
    group is a composition whose shares sum to 1.
    """
    feature_matrix = build_l1_feature_matrix(features_df)
    feature_group_count = features_df["feature_group"].nunique()

    if feature_group_count == 0:
        raise ValueError("Cannot calculate L1 distance without feature groups.")

    rows = []

    for od_id, od_routes_df in routes_df.groupby("od_id"):
        baseline_rows = od_routes_df[od_routes_df["is_baseline"]]

        if len(baseline_rows) != 1:
            raise ValueError(
                f"Expected exactly one baseline route for OD {od_id}, "
                f"found {len(baseline_rows)}."
            )

        baseline_sample_id = baseline_rows["sample_id"].iloc[0]
        baseline_key = (od_id, baseline_sample_id)

        if baseline_key not in feature_matrix.index:
            raise ValueError(f"Missing baseline feature vector for OD {od_id}.")

        baseline_features = feature_matrix.loc[baseline_key]
        sampled_routes_df = od_routes_df[~od_routes_df["is_baseline"]]

        for _, route_row in sampled_routes_df.iterrows():
            sample_id = route_row["sample_id"]
            route_key = (od_id, sample_id)

            if route_key not in feature_matrix.index:
                raise ValueError(
                    f"Missing feature vector for OD {od_id}, sample {sample_id}."
                )

            sample_features = feature_matrix.loc[route_key]
            l1_distance = (sample_features - baseline_features).abs().sum()

            rows.append({
                "od_id": od_id,
                "sample_id": sample_id,
                "baseline_sample_id": baseline_sample_id,
                "l1_distance_to_baseline": l1_distance,
                "normalized_l1_distance_to_baseline": (
                        l1_distance / (2 * feature_group_count)
                ),
            })

    return pd.DataFrame(rows)


def rank_trips_by_mean_l1_distance(route_l1_df):
    """Rank trips by sampled routes' mean L1 distance to the baseline."""
    ranking_df = (
        route_l1_df
        .groupby("od_id")
        .agg(
            # mean_l1_distance_to_baseline=("l1_distance_to_baseline","mean",),
            # median_l1_distance_to_baseline=("l1_distance_to_baseline","median",),
            # max_l1_distance_to_baseline=("l1_distance_to_baseline","max",),
            mean_normalized_l1_distance_to_baseline=("normalized_l1_distance_to_baseline", "mean",),
            median_normalized_l1_distance_to_baseline=("normalized_l1_distance_to_baseline", "median",),
            # max_normalized_l1_distance_to_baseline=("normalized_l1_distance_to_baseline","max",),
            # sample_route_count=("sample_id", "count"),
        )
        .reset_index()
        .sort_values(
            "mean_normalized_l1_distance_to_baseline",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    ranking_df.insert(0, "rank", ranking_df.index + 1)

    return ranking_df


# %%
def plot_route_l1_distances_for_trip(route_l1_df, od_id):
    """Plot each sampled route's normalized L1 distance to the baseline."""
    trip_l1_df = (
        route_l1_df[route_l1_df["od_id"] == od_id]
        .sort_values("normalized_l1_distance_to_baseline")
        .reset_index(drop=True)
    )

    if trip_l1_df.empty:
        raise ValueError(f"No L1-distance results found for trip {od_id}.")

    distances = trip_l1_df["normalized_l1_distance_to_baseline"]
    route_positions = np.arange(1, len(trip_l1_df) + 1)
    mean_distance = distances.mean()

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.scatter(
        route_positions,
        distances,
        color="tab:blue",
        alpha=0.75,
        s=35,
        label="Sample route",
    )

    ax.axhline(
        mean_distance,
        color="tab:red",
        linestyle="--",
        linewidth=1.5,
        label=f"Mean: {mean_distance:.3f}",
    )

    ax.axhline(
        0,
        color="black",
        linewidth=1,
        label="Baseline",
    )

    ax.set(
        title=f"Normalized L1 Distance to Baseline — Trip {od_id}",
        xlabel="Sample routes ordered by L1 distance",
        ylabel="Normalized L1 distance",
        ylim=(-0.02, 1.02),
    )

    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    plt.tight_layout()
    export_plot(fig, f"plot_l1_distances_to_base_route_trip{od_id}")
    plt.show()

    return trip_l1_df


# %% [markdown]
# ### 6.1.1 Trip Summary
#
# This section summarizes all generated routes for one OD pair.
#
# The baseline route is included in min, median, max, and range.
# It is also shown separately as its own column.

# %%
def od_metric_summary(routes_df, od_id):
    """Summarize simple route metrics for one OD pair.

    The baseline route is included in all statistics and also shown separately.
    """
    od_routes_df = routes_df[
        routes_df["od_id"] == od_id
        ].copy()

    baseline_row = od_routes_df[
        od_routes_df["is_baseline"]
    ].iloc[0]

    metric_columns = {
        "distance": "route_length_m",
        "time": "route_time_min",
        "ascend": "route_ascend_m",
        "descend": "route_descend_m",
    }

    rows = []

    for metric_name, column in metric_columns.items():
        values = od_routes_df[column]

        rows.append({
            "metric": metric_name,
            "baseline": baseline_row[column],
            "min": values.min(),
            "median": values.median(),
            "max": values.max(),
            "range": values.max() - values.min(),
        })

    return pd.DataFrame(rows)


def od_feature_variability_summary(features_df, routes_df, od_id, top_n=10):
    """Show the most variable feature values for one OD pair.

    The baseline route is included in min, median, max, and range.
    It is also shown separately as its own column.

    Missing feature values in a route are treated as 0 for this summary.
    """
    od_features_df = features_df[
        features_df["od_id"] == od_id
        ].copy()

    od_routes_df = routes_df[
        routes_df["od_id"] == od_id
        ].copy()

    sample_ids = od_routes_df["sample_id"].tolist()

    wide_df = (
        od_features_df
        .pivot_table(
            index="sample_id",
            columns=["feature_group", "feature_value"],
            values="share",
            aggfunc="sum",
            fill_value=0,
        )
    )

    wide_df = wide_df.reindex(
        sample_ids,
        fill_value=0,
    )

    baseline_sample_id = od_routes_df[
        od_routes_df["is_baseline"]
    ]["sample_id"].iloc[0]

    rows = []

    for feature_group, feature_value in wide_df.columns:
        values = wide_df[(feature_group, feature_value)]

        rows.append({
            "group": feature_group,
            "value": feature_value,
            "baseline": values.loc[baseline_sample_id],
            "min": values.min(),
            "median": values.median(),
            "max": values.max(),
            "range": values.max() - values.min(),
        })

    summary_df = pd.DataFrame(rows)

    summary_df = (
        summary_df
        .sort_values("range", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    return summary_df


def plot_all_routes_for_od(
        route_records_df,
        od_id,
        route_opacity=0.10,
        route_weight=3,
        baseline_weight=3,
        highlight_sample_ids=None,
        show_baseline=True,
        width="900px",
        height="500px",
):
    """Plot all routes for one OD pair on one map.

    Sampled routes are drawn with low opacity so overlapping corridors become visible.

    Optionally, one or multiple sampled routes can be highlighted.
    The baseline route can also be shown or hidden.
    """
    od_routes_df = route_records_df[
        route_records_df["od_id"] == od_id
        ].copy()

    if od_routes_df.empty:
        raise ValueError(f"No routes found for OD {od_id}")

    if highlight_sample_ids is None:
        highlight_sample_ids = []
    elif isinstance(highlight_sample_ids, int):
        highlight_sample_ids = [highlight_sample_ids]
    else:
        highlight_sample_ids = list(highlight_sample_ids)

    baseline_row = od_routes_df[
        od_routes_df["is_baseline"]
    ]

    if baseline_row.empty:
        first_route = od_routes_df.iloc[0]["route"]
    else:
        first_route = baseline_row.iloc[0]["route"]

    first_coordinates = route_coordinates(first_route)

    route_map = folium.Map(
        location=first_coordinates[0],
        zoom_start=13,
        # width=width,
        # height=height,
    )

    sampled_routes_df = od_routes_df[
        ~od_routes_df["is_baseline"]
    ]

    # Draw sampled routes first, with low opacity.
    for _, row in sampled_routes_df.iterrows():
        sample_id = int(row["sample_id"])
        coordinates = route_coordinates(row["route"])

        # Skip highlighted routes here. They are drawn later on top.
        if sample_id in highlight_sample_ids:
            continue

        # Broad transparent layer: shows overlap density.
        folium.PolyLine(
            locations=coordinates,
            color="blue",
            weight=6,
            opacity=0.05,
            tooltip=f"sample {sample_id}",
        ).add_to(route_map)

        # Thin visible layer: keeps solitary routes recognizable.
        folium.PolyLine(
            locations=coordinates,
            color="blue",
            weight=3,
            opacity=0.22,
            tooltip=f"sample {sample_id}",
        ).add_to(route_map)

    # Optionally draw baseline route.
    if show_baseline and not baseline_row.empty:
        baseline_route = baseline_row.iloc[0]["route"]
        baseline_coordinates = route_coordinates(baseline_route)

        folium.PolyLine(
            locations=baseline_coordinates,
            color="red",
            weight=baseline_weight,
            opacity=0.7,
            tooltip="baseline",
        ).add_to(route_map)

    # Draw highlighted sampled routes last.
    highlight_colors = [
        "orange",
        "purple",
        "green",
        "black",
        "cadetblue",
        "darkred",
        "darkblue",
    ]

    for i, highlight_sample_id in enumerate(highlight_sample_ids):
        highlight_row = sampled_routes_df[
            sampled_routes_df["sample_id"] == highlight_sample_id
            ]

        if highlight_row.empty:
            raise ValueError(
                f"No sampled route found for OD {od_id}, sample {highlight_sample_id}"
            )

        highlight_route = highlight_row.iloc[0]["route"]
        highlight_coordinates = route_coordinates(highlight_route)

        folium.PolyLine(
            locations=highlight_coordinates,
            color=highlight_colors[i % len(highlight_colors)],
            weight=route_weight,
            opacity=0.9,
            tooltip=f"highlighted sample {highlight_sample_id}",
        ).add_to(route_map)

    folium.CircleMarker(
        location=first_coordinates[0],
        radius=4,
        color="green",
        fill=True,
        fill_opacity=0.9,
        tooltip="origin",
    ).add_to(route_map)

    folium.CircleMarker(
        location=first_coordinates[-1],
        radius=4,
        color="red",
        fill=True,
        fill_opacity=0.9,
        tooltip="destination",
    ).add_to(route_map)

    return route_map


def plot_od_feature_ranges(features_df, routes_df, od_id, top_n=20):
    """Plot feature share ranges for one OD pair.

    Shows the top_n most variable feature values.
    Each line shows min-max range.
    Each small dot shows one generated route sample.
    Baseline and median are highlighted separately.

    Missing feature values are treated as 0.
    """
    summary_df = od_feature_variability_summary(
        features_df=features_df,
        routes_df=routes_df,
        od_id=od_id,
        top_n=top_n,
    ).copy()

    summary_df["feature"] = (
            summary_df["group"].astype(str)
            + ": "
            + summary_df["value"].astype(str)
    )

    # Largest range at the top.
    summary_df = (
        summary_df
        .sort_values("range", ascending=True)
        .reset_index(drop=True)
    )

    od_routes_df = routes_df[
        routes_df["od_id"] == od_id
        ].copy()

    sample_ids = od_routes_df["sample_id"].tolist()

    od_features_df = features_df[
        features_df["od_id"] == od_id
        ].copy()

    wide_df = (
        od_features_df
        .pivot_table(
            index="sample_id",
            columns=["feature_group", "feature_value"],
            values="share",
            aggfunc="sum",
            fill_value=0,
        )
    )

    wide_df = wide_df.reindex(
        sample_ids,
        fill_value=0,
    )

    baseline_sample_id = od_routes_df[
        od_routes_df["is_baseline"]
    ]["sample_id"].iloc[0]

    fig, ax = plt.subplots(figsize=(8, max(5, top_n * 0.38)))

    for y_pos, row in summary_df.iterrows():
        feature_group = row["group"]
        feature_value = row["value"]

        values = wide_df[(feature_group, feature_value)]

        # Min-max range line.
        ax.hlines(
            y=y_pos,
            xmin=row["min"],
            xmax=row["max"],
            linewidth=5,
            alpha=0.3,
        )

        # Individual route sample dots.
        ax.scatter(
            values,
            [y_pos] * len(values),
            s=25,
            alpha=0.35,
            color='orange',
            label="route samples" if y_pos == 0 else None,
            zorder=3,
        )

        # Baseline point.
        ax.scatter(
            values.loc[baseline_sample_id],
            y_pos,
            s=30,
            color='green',
            marker="D",
            label="baseline" if y_pos == 0 else None,
            zorder=5,
        )

        # Median point.
        ax.scatter(
            row["median"],
            y_pos,
            s=45,
            color='red',
            marker="x",
            label="median" if y_pos == 0 else None,
            zorder=5,
        )

    ax.set_yticks(range(len(summary_df)))
    ax.set_yticklabels(summary_df["feature"])

    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of route")
    ax.set_ylabel("Feature value")
    ax.set_title(f"Feature Share Distributions, OD {od_id}")

    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: f"{value:.0%}")
    )

    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")

    plt.tight_layout()
    export_plot(fig, f"plot_od_feature_ranges_od{od_id}")
    plt.show()

    return summary_df


def show_od_summary(od_id, top_n=20):
    """Display metric summary, feature variability summary, and route-overlap map for one OD pair."""
    display(HTML(f"<h3>OD {od_id}</h3>"))

    display(HTML("<h4>Route metric summary</h4>"))
    metric_table = od_metric_summary(
        routes_df=routes_df,
        od_id=od_id,
    ).round(2)
    export_table(metric_table, f"summary_od{od_id}_metrics")
    display(metric_table)

    display(HTML("<h4>Most variable route features</h4>"))
    feature_table = od_feature_variability_summary(
        features_df=features_df,
        routes_df=routes_df,
        od_id=od_id,
        top_n=top_n,
    ).round(3)
    export_table(feature_table, f"summary_od{od_id}_feature_variability")
    display(feature_table)

    display(HTML("<h4>Route feature ranges plot</h4>"))
    display(
        plot_od_feature_ranges(
            features_df=features_df,
            routes_df=routes_df,
            od_id=od_id,
            top_n=top_n,
        )
    )

    display(HTML("<h4>All generated routes</h4>"))
    route_map = plot_all_routes_for_od(
        route_records_df=route_records_df,
        od_id=od_id,
    )
    export_map(route_map, f"summary_od{od_id}_all_routes")
    display(route_map)

    display(HTML("<h4>L1 distances to base route</h4>"))
    display(
        plot_route_l1_distances_for_trip(route_l1_df=route_l1_df, od_id=od_id)
    )


# show_od_summary(
#    od_id=16,
#    top_n=20,
# )


# %% [markdown]
# ### 6.1.2 Single Route Summary
#
# This section shows one generated route.
#
# It contains:
#
# 1. A table with simple route metrics.
# 2. A stacked percentage bar plot where each feature group is one horizontal bar.


# %%
def plot_single_route_on_map(route_records_df, od_id, sample_id, width="500px", height="350px"):
    """Plot one selected route on a map."""
    route_row = route_records_df[
        (route_records_df["od_id"] == od_id)
        & (route_records_df["sample_id"] == sample_id)
        ]

    route = route_row.iloc[0]["route"]

    coordinates = route_coordinates(route)

    route_map = folium.Map(
        location=coordinates[0],
        zoom_start=13,
        width=width,
        height=height,
    )

    folium.PolyLine(
        locations=coordinates,
        color="blue",
        weight=4,
        opacity=0.8,
        tooltip=f"OD {od_id}, sample {sample_id}",
    ).add_to(route_map)

    folium.CircleMarker(
        location=coordinates[0],
        radius=3,
        color="green",
        fill=True,
        fill_opacity=0.9,
        tooltip="origin",
    ).add_to(route_map)

    folium.CircleMarker(
        location=coordinates[-1],
        radius=3,
        color="red",
        fill=True,
        fill_opacity=0.9,
        tooltip="destination",
    ).add_to(route_map)

    return route_map


def single_route_metric_table(routes_df, od_id, sample_id):
    """Show simple route metrics for one route."""
    route_row = routes_df[
        (routes_df["od_id"] == od_id)
        & (routes_df["sample_id"] == sample_id)
        ].iloc[0]

    return pd.DataFrame({
        "metric": [
            "distance",
            "time",
            "ascend",
            "descend",
        ],
        "value": [
            route_row["route_length_m"],
            route_row["route_time_min"],
            route_row["route_ascend_m"],
            route_row["route_descend_m"],
        ],
        "unit": [
            "m",
            "min",
            "m",
            "m",
        ],
    })


def single_route_feature_plot_df(features_df, od_id, sample_id):
    """Prepare feature shares for one route.

    Missing shares are added only for the plot and not stored in features_df.
    """
    route_features_df = features_df[
        (features_df["od_id"] == od_id)
        & (features_df["sample_id"] == sample_id)
        ].copy()

    missing_rows = []

    group_sums = (
        route_features_df
        .groupby("feature_group")["share"]
        .sum()
    )

    for feature_group, group_sum in group_sums.items():
        missing_share = max(0, 1.0 - group_sum)

        if missing_share > 1e-9:
            missing_rows.append({
                "od_id": od_id,
                "sample_id": sample_id,
                "is_baseline": sample_id == BASE_SAMPLE_ID,
                "feature_group": feature_group,
                "feature_value": "missing",
                "share": missing_share,
            })

    if missing_rows:
        route_features_df = pd.concat(
            [
                route_features_df,
                pd.DataFrame(missing_rows),
            ],
            ignore_index=True,
        )

    return route_features_df


def text_color_for_background(color):
    """Return black or white depending on background brightness."""
    r, g, b, _ = color

    brightness = 0.299 * r + 0.587 * g + 0.114 * b

    if brightness < 0.5:
        return "white"

    return "black"


def plot_single_route_features(features_df, od_id, sample_id, inside_label_min_share=0.08):
    """Plot one route's grouped features as stacked horizontal percentage bars.

    Within each feature group, segments are ordered from largest share on the left
    to smallest share on the right.

    Large segments are labeled inside the bar.
    Small segments are labeled outside the bar with connector lines and anchor dots.

    Missing shares are added only for the plot and not stored in features_df.
    """
    plot_source_df = single_route_feature_plot_df(
        features_df=features_df,
        od_id=od_id,
        sample_id=sample_id,
    )

    feature_groups = sorted(plot_source_df["feature_group"].unique())

    feature_values = sorted(plot_source_df["feature_value"].unique())
    cmap = plt.get_cmap("tab20")

    color_by_value = {
        value: cmap(i % cmap.N)
        for i, value in enumerate(feature_values)
    }

    fig, ax = plt.subplots(figsize=(10, 6))

    for y_pos, feature_group in enumerate(feature_groups):
        group_df = (
            plot_source_df[
                plot_source_df["feature_group"] == feature_group
                ]
            .sort_values("share", ascending=False)
            .reset_index(drop=True)
        )

        left = 0.0
        outside_label_number = 0

        for _, row in group_df.iterrows():
            feature_value = row["feature_value"]
            share = row["share"]

            if share <= 0:
                continue

            color = color_by_value[feature_value]

            ax.barh(
                y=y_pos,
                width=share,
                left=left,
                height=0.75,
                color=color,
                edgecolor="white",
                linewidth=0.8,
            )

            center = left + share / 2
            label = f"{feature_value} ({share:.0%})"

            if share >= inside_label_min_share:
                ax.text(
                    x=center,
                    y=y_pos,
                    s=label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=text_color_for_background(color),
                    fontweight="bold",
                )
            else:
                y_offset = (outside_label_number % 3 - 1) * 0.18
                label_x = 1.03 + 0.10 * (outside_label_number // 3)
                label_y = y_pos + y_offset

                # Anchor dot makes it clear which small segment the label belongs to.
                ax.scatter(
                    center,
                    y_pos,
                    s=18,
                    color=color,
                    edgecolor="black",
                    linewidth=0.4,
                    zorder=5,
                )

                ax.annotate(
                    text=label,
                    xy=(center, y_pos),
                    xytext=(label_x, label_y),
                    ha="left",
                    va="center",
                    fontsize=8,
                    color="black",
                    arrowprops={
                        "arrowstyle": "-",
                        "linewidth": 0.9,
                        "color": color,
                        "shrinkA": 0,
                        "shrinkB": 4,
                    },
                    bbox={
                        "boxstyle": "round,pad=0.15",
                        "facecolor": "white",
                        "edgecolor": color,
                        "linewidth": 0.7,
                        "alpha": 0.95,
                    },
                )

                outside_label_number += 1

            left += share

    ax.set_yticks(range(len(feature_groups)))
    ax.set_yticklabels(feature_groups)

    ax.set_xlim(0, 1.35)
    ax.set_xlabel("Share of route")
    ax.set_ylabel("Feature group")
    # ax.set_title(f"Route Feature Composition, OD {od_id}, Sample {sample_id}")

    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: f"{value:.0%}" if value <= 1 else "")
    )

    plt.tight_layout()
    export_plot(fig, f"plot_single_route_features_od{od_id}_sample{sample_id}")
    plt.show()

    return plot_source_df


def show_route_summary(od_id, sample_id):
    """Display metric summary, feature variability summary, and route-overlap map for one OD pair."""
    display(HTML(f"<h3>OD {od_id} Route {sample_id}</h3>"))

    display(HTML("<h4>Route metrics</h4>"))
    metric_table = single_route_metric_table(
        routes_df=routes_df,
        od_id=od_id,
        sample_id=sample_id,
    ).round(2)
    export_table(metric_table, f"route_od{od_id}_sample{sample_id}_metrics")
    display(metric_table)

    display(HTML("<h4>Route features</h4>"))
    plot_single_route_features(
        features_df=features_df,
        od_id=od_id,
        sample_id=sample_id,
        inside_label_min_share=0.10,
    )

    display(HTML("<h4>Route map</h4>"))
    route_map = plot_all_routes_for_od(
        route_records_df=route_records_df,
        od_id=od_id,
        highlight_sample_ids=[sample_id],
        show_baseline=True,
    )
    export_map(route_map, f"route_od{od_id}_sample{sample_id}")
    display(route_map)


# %%
# Select routes with a min or max feature share for an OD

def select_route_by_feature_share(
        features_df,
        routes_df,
        od_id,
        feature_group,
        feature_value,
        mode="max",
):
    """Select the route with the max or min share of a given feature.

    Missing feature values are treated as 0.
    """
    od_routes_df = routes_df[
        routes_df["od_id"] == od_id
        ].copy()

    sample_ids = od_routes_df["sample_id"].tolist()

    selected_feature_df = features_df[
        (features_df["od_id"] == od_id)
        & (features_df["feature_group"] == feature_group)
        & (features_df["feature_value"] == str(feature_value))
        ]

    feature_shares = (
        selected_feature_df
        .set_index("sample_id")["share"]
        .reindex(sample_ids, fill_value=0)
    )

    if mode == "max":
        selected_sample_id = feature_shares.idxmax()
    elif mode == "min":
        selected_sample_id = feature_shares.idxmin()
    else:
        raise ValueError("mode must be either 'max' or 'min'")

    selected_share = feature_shares.loc[selected_sample_id]

    return int(selected_sample_id), selected_share


# %%
# sample_id, share = select_route_by_feature_share(
#    features_df=features_df,
#    routes_df=routes_df,
#    od_id=EXAMPLE_OD_ID,
#    feature_group="average_slope",
#    feature_value="steep_down",
#    mode="max",
# )

# sample_id, share

# show_route_summary(
#    od_id=EXAMPLE_OD_ID,
#    sample_id=sample_id
# )

# %% [markdown]
# ## 6.2 Generated Route Behavior Space

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### 6.2.1 Example of Generated Routes
#
# This map provides an illustrative example of the route behavior generated for
# one trip. Sampled routes are shown in blue, while the baseline is highlighted
# in red. Darker segments indicate that multiple routes overlap.

# %%
example_routes_map = plot_all_routes_for_od(
    route_records_df=route_records_df,
    od_id=EXAMPLE_OD_ID,
)

export_map(
    example_routes_map,
    f"06_example_generated_routes_od{EXAMPLE_OD_ID}",
)

display(example_routes_map)

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### 6.2.2 Ranking of Trips by Mean L1 Distance to Baseline

# %%
route_l1_df = add_l1_distance_to_baseline(
    features_df=features_df,
    routes_df=routes_df,
)

route_l1_df.head().round(3)

# %%
od_l1_ranking_df = rank_trips_by_mean_l1_distance(
    route_l1_df=route_l1_df,
)

od_l1_ranking_df.round(3)

# %%
export_table(
    od_l1_ranking_df,
    "07_trip_ranking_by_l1_distance",
)

# %%
top_od = od_l1_ranking_df.head(1)
middle_od = od_l1_ranking_df.iloc[[len(od_l1_ranking_df) // 2]]
bottom_od = od_l1_ranking_df.tail(1)

selected_ods_df = pd.concat(
    [
        top_od.assign(selection_group="top"),
        middle_od.assign(selection_group="middle"),
        bottom_od.assign(selection_group="bottom"),
    ],
    ignore_index=True,
)

selected_ods_summary_df = selected_ods_df[
    [
        "selection_group",
        "rank",
        "od_id",
        "mean_normalized_l1_distance_to_baseline",
        "median_normalized_l1_distance_to_baseline",
        # "max_normalized_l1_distance_to_baseline",
    ]
]

selected_ods_summary_df.round(3)

# %%
export_table(
    selected_ods_summary_df,
    "08_selected_trips_by_l1_distance",
)

selected_od_ids = selected_ods_df["od_id"].tolist()

# %%
for _, row in selected_ods_df.iterrows():
    display(
        HTML(
            f"<h3>{row['selection_group'].capitalize()} L1 distance "
            f"Trip {row['od_id']} - rank {row['rank']}/{len(od_l1_ranking_df)}</h3>"
        )
    )

    selected_routes_map = plot_all_routes_for_od(
        route_records_df=route_records_df,
        od_id=int(row["od_id"]),
    )

    show_od_summary(od_id=int(row["od_id"]), top_n=20)


# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### 6.2.3 Mean Feature Ranges across Trips

# %% jupyter={"source_hidden": true}
def feature_variability_across_ods(features_df, routes_df):
    """Summarize feature variability across all OD pairs.

    For each OD pair and each feature value:
    - missing feature values are treated as 0
    - range = max share - min share

    Then ranges are aggregated across OD pairs.
    """
    rows = []

    for od_id, od_routes_df in routes_df.groupby("od_id"):
        od_features_df = features_df[
            features_df["od_id"] == od_id
            ].copy()

        sample_ids = od_routes_df["sample_id"].tolist()

        wide_df = (
            od_features_df
            .pivot_table(
                index="sample_id",
                columns=["feature_group", "feature_value"],
                values="share",
                aggfunc="sum",
                fill_value=0,
            )
        )

        wide_df = wide_df.reindex(
            sample_ids,
            fill_value=0,
        )

        baseline_sample_id = od_routes_df[
            od_routes_df["is_baseline"]
        ]["sample_id"].iloc[0]

        for feature_group, feature_value in wide_df.columns:
            values = wide_df[(feature_group, feature_value)]

            rows.append({
                "od_id": od_id,
                "feature_group": feature_group,
                "feature_value": feature_value,
                "baseline_share": values.loc[baseline_sample_id],
                "min": values.min(),
                "median": values.median(),
                "max": values.max(),
                "range": values.max() - values.min(),
            })

    feature_od_df = pd.DataFrame(rows)

    summary_df = (
        feature_od_df
        .groupby(["feature_group", "feature_value"])
        .agg(
            mean_range=("range", "mean"),
            median_range=("range", "median"),
            max_range=("range", "max"),
            mean_baseline_share=("baseline_share", "mean"),
        )
        .reset_index()
        .sort_values("mean_range", ascending=False)
        .reset_index(drop=True)
    )

    return summary_df, feature_od_df


# %%
feature_variability_summary_df, feature_variability_od_df = feature_variability_across_ods(
    features_df=features_df,
    routes_df=routes_df,
)

feature_variability_summary_df.head(50).round(3)

# %%
export_table(
    feature_variability_summary_df,
    "feature_range_statistics",
    float_format="%.3f",
)


# %% [markdown]
# ## 6.3 Persona Scoring

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### 6.3.1 Helpers

# %%
def min_max_normalize_by_od(df, column):
    """Min-max normalize one column within each OD pair."""
    min_values = df.groupby("od_id")[column].transform("min")
    max_values = df.groupby("od_id")[column].transform("max")

    denominator = max_values - min_values

    return pd.Series(
        np.where(
            denominator > 0,
            (df[column] - min_values) / denominator,
            0.5,
        ),
        index=df.index,
    )


def compute_persona_scores(
        df,
        persona_name,
        positive_features,
        negative_features,
):
    """Compute persona score from positive and negative feature columns.

    Positive features are preferred high.
    Negative features are preferred low.

    All features are normalized within each OD pair.
    """
    scored_df = df.copy()
    score_components = []

    persona_features = positive_features + negative_features

    for feature in persona_features:
        if feature not in scored_df.columns:
            print(f"Warning: missing feature column '{feature}', setting it to 0")
            scored_df[feature] = 0

    for feature in positive_features:
        score_column = f"{feature}_score"

        scored_df[score_column] = min_max_normalize_by_od(
            df=scored_df,
            column=feature,
        )

        score_components.append(score_column)

    for feature in negative_features:
        score_column = f"{feature}_score"

        scored_df[score_column] = (
                1
                - min_max_normalize_by_od(
            df=scored_df,
            column=feature,
        )
        )

        score_components.append(score_column)

    scored_df[f"{persona_name}_score"] = (
        scored_df[score_components]
        .mean(axis=1)
    )

    return scored_df


def best_persona_routes_per_od(scored_df, score_column, include_baseline=False):
    """Select the best-scoring route for each OD pair."""
    candidate_df = scored_df.copy()

    if not include_baseline:
        candidate_df = candidate_df[
            ~candidate_df["is_baseline"]
        ].copy()

    return (
        candidate_df
        .sort_values(["od_id", score_column], ascending=[True, False])
        .groupby("od_id")
        .head(1)
        .sort_values("od_id")
        .reset_index(drop=True)
    )


def add_baseline_comparison(best_routes_df, scored_df, persona_name):
    """Add baseline time, relative time change, and baseline persona score."""
    baseline_df = (
        scored_df[
            scored_df["is_baseline"]
        ][
            [
                "od_id",
                "route_time_min",
                f"{persona_name}_score",
            ]
        ]
        .rename(
            columns={
                "route_time_min": "base_route_time_min",
                f"{persona_name}_score": f"base_{persona_name}_score",
            }
        )
    )

    result_df = best_routes_df.merge(
        baseline_df,
        on="od_id",
        how="left",
    )

    result_df["relative_time_change_to_base"] = (
                                                        result_df["route_time_min"]
                                                        - result_df["base_route_time_min"]
                                                ) / result_df["base_route_time_min"]

    return result_df


# %%
def build_route_feature_matrix(features_df, routes_df, include_baseline=False):
    """Create one row per route with feature shares as columns.

    Missing feature values are treated as 0.
    """
    route_info_df = routes_df.copy()

    if not include_baseline:
        route_info_df = route_info_df[
            ~route_info_df["is_baseline"]
        ].copy()

    wide_features_df = (
        features_df
        .pivot_table(
            index=["od_id", "sample_id"],
            columns=["feature_group", "feature_value"],
            values="share",
            aggfunc="sum",
            fill_value=0,
        )
    )

    wide_features_df.columns = [
        f"{feature_group}:{feature_value}"
        for feature_group, feature_value in wide_features_df.columns
    ]

    wide_features_df = wide_features_df.reset_index()

    matrix_df = route_info_df.merge(
        wide_features_df,
        on=["od_id", "sample_id"],
        how="left",
    )

    feature_columns = [
        column
        for column in wide_features_df.columns
        if column not in ["od_id", "sample_id"]
    ]

    matrix_df[feature_columns] = matrix_df[feature_columns].fillna(0)

    return matrix_df, feature_columns


# %%
route_feature_matrix_df, feature_columns = build_route_feature_matrix(
    features_df=features_df,
    routes_df=routes_df,
    include_baseline=False,
)

# %%
persona_df, persona_feature_columns = build_route_feature_matrix(
    features_df=features_df,
    routes_df=routes_df,
    include_baseline=True,
)


# persona_df

# %%
def evaluate_persona(persona_df, persona_name, positive_features, negative_features):
    scored_df = compute_persona_scores(
        df=persona_df,
        persona_name=persona_name,
        positive_features=positive_features,
        negative_features=negative_features,
    )

    best_routes_per_od_df = best_persona_routes_per_od(
        scored_df=scored_df,
        score_column=f"{persona_name}_score",
        include_baseline=False,
    )

    best_routes_per_od_df = add_baseline_comparison(
        best_routes_df=best_routes_per_od_df,
        scored_df=scored_df,
        persona_name=persona_name,
    )

    best_score_per_od_table = best_routes_per_od_df[
        [
            "od_id",
            "sample_id",
            "route_time_min",
            "relative_time_change_to_base",
            "base_route_time_min",
            f"{persona_name}_score",
            f"base_{persona_name}_score",
            *PARAMETER_COLUMNS,
        ]
    ].copy()

    best_score_per_od_table = best_score_per_od_table.rename(
        columns={
            "route_time_min": "route_time",
            "base_route_time_min": "base_route_time",
        }
    )

    export_table(best_score_per_od_table, f"persona_{persona_name}_best_routes")

    display(
        best_score_per_od_table.style.format({
            "route_time": "{:.2f}",
            "relative_time_change_to_base": "{:+.0%}",
            "base_route_time": "{:.2f}",
            f"{persona_name}_score": "{:.3f}",
            f"base_{persona_name}_score": "{:.3f}",
            **{
                parameter: "{:.3f}"
                for parameter in PARAMETER_COLUMNS
            },
        })
    )

    best_parameter_summary_df = (
        best_routes_per_od_df[PARAMETER_COLUMNS]
        .agg(["mean", "median", "std"])
        .T
        .sort_values("mean", ascending=False)
    )

    export_table(best_parameter_summary_df.reset_index().rename(columns={"index": "parameter"}),
                 f"persona_{persona_name}_parameter_summary")

    display(best_parameter_summary_df.round(3))


# %%
def evaluate_persona_time_adjusted(
        persona_df,
        persona_name,
        positive_features,
        negative_features,
        max_relative_time_increase=0.40,
):
    """Evaluate persona routes with a maximum allowed time increase.

    For each OD pair, the selected route is the highest-scoring sampled route
    whose travel time is not more than max_relative_time_increase above the
    baseline route time.

    Example:
    max_relative_time_increase=0.40 allows routes up to +40% longer than baseline.
    """
    scored_df = compute_persona_scores(
        df=persona_df,
        persona_name=persona_name,
        positive_features=positive_features,
        negative_features=negative_features,
    )

    candidate_routes_df = scored_df[
        ~scored_df["is_baseline"]
    ].copy()

    candidate_routes_df = add_baseline_comparison(
        best_routes_df=candidate_routes_df,
        scored_df=scored_df,
        persona_name=persona_name,
    )

    feasible_routes_df = candidate_routes_df[
        candidate_routes_df["relative_time_change_to_base"]
        <= max_relative_time_increase
        ].copy()

    best_routes_per_od_df = (
        feasible_routes_df
        .sort_values(
            ["od_id", f"{persona_name}_score"],
            ascending=[True, False],
        )
        .groupby("od_id")
        .head(1)
        .sort_values("od_id")
        .reset_index(drop=True)
    )

    missing_od_ids = sorted(
        set(scored_df["od_id"].unique())
        - set(best_routes_per_od_df["od_id"].unique())
    )

    if missing_od_ids:
        print(
            "Warning: no feasible sampled route found for these OD pairs "
            f"with max_relative_time_increase={max_relative_time_increase:.0%}: "
            f"{missing_od_ids}"
        )

    best_score_per_od_table = best_routes_per_od_df[
        [
            "od_id",
            "sample_id",
            "route_time_min",
            "relative_time_change_to_base",
            "base_route_time_min",
            f"{persona_name}_score",
            f"base_{persona_name}_score",
            *PARAMETER_COLUMNS,
        ]
    ].copy()

    best_score_per_od_table = best_score_per_od_table.rename(
        columns={
            "route_time_min": "route_time",
            "base_route_time_min": "base_route_time",
        }
    )

    export_table(best_score_per_od_table, f"persona_{persona_name}_time_adjusted_best_routes")

    display(
        best_score_per_od_table.style.format({
            "route_time": "{:.2f}",
            "relative_time_change_to_base": "{:+.0%}",
            "base_route_time": "{:.2f}",
            f"{persona_name}_score": "{:.3f}",
            f"base_{persona_name}_score": "{:.3f}",
            **{
                parameter: "{:.3f}"
                for parameter in PARAMETER_COLUMNS
            },
        })
    )

    best_parameter_summary_df = (
        best_routes_per_od_df[PARAMETER_COLUMNS]
        .agg(["mean", "median", "std"])
        .T
        .sort_values("mean", ascending=False)
    )

    export_table(best_parameter_summary_df.reset_index().rename(columns={"index": "parameter"}),
                 f"persona_{persona_name}_time_adjusted_parameter_summary")

    display(best_parameter_summary_df.round(3))

    return best_routes_per_od_df


# %%
def plot_persona_scores_per_trip(
        persona_df,
        persona_name,
        positive_features,
        negative_features,
        max_relative_time_increase=0.40,
        include_baseline_in_median=True,
    ):
    """Plot persona scores per trip (OD pair).

    Produces a per-OD summary and a matplotlib figure with the following series:
    - best sampled route persona score (non-baseline)
    - baseline persona score
    - median persona score (including baseline by default)
    - best persona score when restricting routes to the given max_relative_time_increase

    Returns the summary DataFrame keyed by od_id.
    """
    # compute persona scores for all routes
    scored_df = compute_persona_scores(
        df=persona_df,
        persona_name=persona_name,
        positive_features=positive_features,
        negative_features=negative_features,
    )

    # baseline persona scores per od
    base_df = (
        scored_df[scored_df["is_baseline"]][["od_id", f"{persona_name}_score"]]
        .rename(columns={f"{persona_name}_score": "base_score"})
    )

    # best sampled (non-baseline) persona score per od
    best_sampled_df = (
        best_persona_routes_per_od(
            scored_df=scored_df,
            score_column=f"{persona_name}_score",
            include_baseline=False,
        )[["od_id", f"{persona_name}_score"]]
        .rename(columns={f"{persona_name}_score": "best_sampled_score"})
    )

    # median persona score per od
    if include_baseline_in_median:
        median_series = scored_df.groupby("od_id")[f"{persona_name}_score"].median()
    else:
        median_series = (
            scored_df[~scored_df["is_baseline"]].groupby("od_id")[f"{persona_name}_score"].median()
        )

    median_df = median_series.reset_index().rename(columns={f"{persona_name}_score": "median_score"})

    # best persona score per od when accounting for max_relative_time_increase
    try:
        time_adj_best_df = evaluate_persona_time_adjusted(
            persona_df=persona_df,
            persona_name=persona_name,
            positive_features=positive_features,
            negative_features=negative_features,
            max_relative_time_increase=max_relative_time_increase,
        )[["od_id", f"{persona_name}_score"]].rename(columns={f"{persona_name}_score": "best_time_adjusted_score"})
    except Exception:
        # if time-adjusted evaluation fails for some reason, continue with NaNs
        time_adj_best_df = pd.DataFrame(columns=["od_id", "best_time_adjusted_score"]) 

    # merge all series into one summary table
    summary_df = (
        base_df
        .merge(best_sampled_df, on="od_id", how="outer")
        #.merge(median_df, on="od_id", how="outer")
        .merge(time_adj_best_df, on="od_id", how="outer")
        .sort_values("od_id")
        .reset_index(drop=True)
    )

    # plotting
    x = np.arange(0, len(summary_df))
    fig, ax = plt.subplots(figsize=(10, 4))

    ax.scatter(x, summary_df["best_sampled_score"], label="Best sampled", marker="o", color="tab:blue", alpha=0.8)
    ax.scatter(x, summary_df["base_score"], label="Baseline", marker="x", color="tab:orange", alpha=0.9)
    #ax.scatter(x, summary_df["median_score"], label=("Median" if include_baseline_in_median else "Median (sampled)"), marker="s", color="tab:green", alpha=0.85)
    ax.scatter(x, summary_df["best_time_adjusted_score"], label=f"Best (<= {int(max_relative_time_increase*100)}% time increase)", marker="D", color="tab:red", alpha=0.9)

    ax.set(
        #title=f"{persona_name} scores per trip",
        xlabel="trips",
        ylabel=f"{persona_name} score",
        ylim=(0.0, 1.0),
    )

    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    plt.tight_layout()
    export_plot(fig, f"persona_{persona_name}_scores_per_trip")
    plt.show()

    # export the numeric summary as well
    export_table(summary_df, f"persona_{persona_name}_scores_per_trip")

    return summary_df


def evaluate_persona_by_aggregated_score(
        persona_df,
        persona_name,
        positive_features,
        negative_features,
        max_relative_time_increase=0.40,
):
    """Evaluate persona by aggregating scores across all OD pairs per sample.

    For each sample_id, this function:
    1. Filters routes where relative time increase is within the allowed limit
    2. Aggregates the persona score across all OD pairs for that sample
    3. Selects the sample with the highest aggregated score

    This differs from the trip-by-trip approach where we select the best route
    for each OD pair independently.
    """
    scored_df = compute_persona_scores(
        df=persona_df,
        persona_name=persona_name,
        positive_features=positive_features,
        negative_features=negative_features,
    )

    candidate_routes_df = scored_df[
        ~scored_df["is_baseline"]
    ].copy()

    candidate_routes_df = add_baseline_comparison(
        best_routes_df=candidate_routes_df,
        scored_df=scored_df,
        persona_name=persona_name,
    )

    # Filter routes that violate the time constraint
    feasible_routes_df = candidate_routes_df[
        candidate_routes_df["relative_time_change_to_base"]
        <= max_relative_time_increase
    ].copy()

    # Check which samples have routes for all OD pairs
    all_od_ids = set(scored_df["od_id"].unique())
    sample_coverage = (
        feasible_routes_df
        .groupby("sample_id")["od_id"]
        .apply(set)
    )

    # Only keep samples that cover all OD pairs
    complete_samples = [
        sample_id for sample_id, od_ids in sample_coverage.items()
        if od_ids == all_od_ids
    ]

    complete_feasible_routes_df = feasible_routes_df[
        feasible_routes_df["sample_id"].isin(complete_samples)
    ].copy()

    # Aggregate scores by sample_id
    aggregated_scores = (
        complete_feasible_routes_df
        .groupby("sample_id")
        .agg({
            f"{persona_name}_score": "mean",
            "route_time_min": "mean",
        })
        .reset_index()
        .rename(columns={
            f"{persona_name}_score": f"avg_{persona_name}_score",
            "route_time_min": "avg_route_time_min",
        })
        .sort_values(f"avg_{persona_name}_score", ascending=False)
    )

    # Select the best sample
    best_sample_id = aggregated_scores.iloc[0]["sample_id"]
    best_sample_routes_df = complete_feasible_routes_df[
        complete_feasible_routes_df["sample_id"] == best_sample_id
    ].copy()

    best_sample_routes_df = best_sample_routes_df.sort_values("od_id").reset_index(drop=True)

    best_score_per_od_table = best_sample_routes_df[
        [
            "od_id",
            "sample_id",
            "route_time_min",
            "relative_time_change_to_base",
            "base_route_time_min",
            f"{persona_name}_score",
            f"base_{persona_name}_score",
            *PARAMETER_COLUMNS,
        ]
    ].copy()

    best_score_per_od_table = best_score_per_od_table.rename(
        columns={
            "route_time_min": "route_time",
            "base_route_time_min": "base_route_time",
        }
    )

    export_table(best_score_per_od_table, f"persona_{persona_name}_aggregated_best_routes")

    display(
        best_score_per_od_table.style.format({
            "route_time": "{:.2f}",
            "relative_time_change_to_base": "{:+.0%}",
            "base_route_time": "{:.2f}",
            f"{persona_name}_score": "{:.3f}",
            f"base_{persona_name}_score": "{:.3f}",
            **{
                parameter: "{:.3f}"
                for parameter in PARAMETER_COLUMNS
            },
        })
    )

    print(f"\nAggregated Score Analysis for {persona_name} persona:")
    print(f"Total unique samples covering all OD pairs: {len(complete_samples)}")
    print(f"Best sample by aggregated score: {best_sample_id}")
    print(f"Average {persona_name} score: {aggregated_scores.iloc[0][f'avg_{persona_name}_score']:.4f}")
    print(f"Average route time: {aggregated_scores.iloc[0]['avg_route_time_min']:.2f} min")
    print()

    display(
        aggregated_scores.head(10).rename(columns={
            f"avg_{persona_name}_score": "Avg Score",
            "avg_route_time_min": "Avg Route Time (min)"
        }).style.format({
            "Avg Score": "{:.4f}",
            "Avg Route Time (min)": "{:.2f}",
        })
    )

    best_parameter_summary_df = (
        best_sample_routes_df[PARAMETER_COLUMNS]
        .agg(["mean", "median", "std"])
        .T
        .sort_values("mean", ascending=False)
    )

    export_table(best_parameter_summary_df.reset_index().rename(columns={"index": "parameter"}),
                 f"persona_{persona_name}_aggregated_parameter_summary")

    display(best_parameter_summary_df.round(3))

    return best_sample_routes_df, aggregated_scores


# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### 6.3.2 Safe


# %%
SAFE_POSITIVE_FEATURES = [
    "cycleway:lane",
    "cycleway:track",
    "road_class:cycleway",
    "road_class:residential",
]

SAFE_NEGATIVE_FEATURES = [
    "cycleway:no",
    "cycleway:shared_lane",
    "road_class:primary",
    "road_class:secondary",
    "max_speed:50.0",
]

evaluate_persona(
    persona_df=persona_df,
    persona_name="safe",
    positive_features=SAFE_POSITIVE_FEATURES,
    negative_features=SAFE_NEGATIVE_FEATURES
)

# %%
best_safe_routes_per_od_df = evaluate_persona_time_adjusted(
    persona_df=persona_df,
    persona_name="safe",
    positive_features=SAFE_POSITIVE_FEATURES,
    negative_features=SAFE_NEGATIVE_FEATURES,
    max_relative_time_increase=0.40,
)

# Plot persona scores per trip (safe)
safe_scores_per_trip = plot_persona_scores_per_trip(
    persona_df=persona_df,
    persona_name="safe",
    positive_features=SAFE_POSITIVE_FEATURES,
    negative_features=SAFE_NEGATIVE_FEATURES,
    max_relative_time_increase=0.40,
)

# %%
best_safe_routes_by_aggregated_score_df, safe_aggregated_scores = evaluate_persona_by_aggregated_score(
    persona_df=persona_df,
    persona_name="safe",
    positive_features=SAFE_POSITIVE_FEATURES,
    negative_features=SAFE_NEGATIVE_FEATURES,
    max_relative_time_increase=0.40,
)

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### 6.3.3 Comfort


# %%
COMFORT_POSITIVE_FEATURES = [
    "average_slope:moderate_down",
    "surface:asphalt",
]

COMFORT_NEGATIVE_FEATURES = [
    "average_slope:steep_up",
    "average_slope:steep_down",
    "surface:gravel",
    "surface:cobblestone",
]

evaluate_persona(
    persona_df=persona_df,
    persona_name="comfort",
    positive_features=COMFORT_POSITIVE_FEATURES,
    negative_features=COMFORT_NEGATIVE_FEATURES
)

# %%
best_comfort_routes_per_od_df = evaluate_persona_time_adjusted(
    persona_df=persona_df,
    persona_name="comfort",
    positive_features=COMFORT_POSITIVE_FEATURES,
    negative_features=COMFORT_NEGATIVE_FEATURES,
    max_relative_time_increase=0.40,
)

# Plot persona scores per trip (comfort)
comfort_scores_per_trip = plot_persona_scores_per_trip(
    persona_df=persona_df,
    persona_name="comfort",
    positive_features=COMFORT_POSITIVE_FEATURES,
    negative_features=COMFORT_NEGATIVE_FEATURES,
    max_relative_time_increase=0.40,
)

# %% [markdown]
# ### 6.3.4 Offroad


# %%
OFFROAD_POSITIVE_FEATURES = [
    "surface:ground",
    "surface:gravel",
    "road_class:path",
]

OFFROAD_NEGATIVE_FEATURES = [
    "surface:asphalt",
]

evaluate_persona(
    persona_df=persona_df,
    persona_name="offroad",
    positive_features=OFFROAD_POSITIVE_FEATURES,
    negative_features=OFFROAD_NEGATIVE_FEATURES
)

# %%
best_offroad_routes_per_od_df = evaluate_persona_time_adjusted(
    persona_df=persona_df,
    persona_name="offroad",
    positive_features=OFFROAD_POSITIVE_FEATURES,
    negative_features=OFFROAD_NEGATIVE_FEATURES,
    max_relative_time_increase=0.40,
)

# Plot persona scores per trip (offroad)
offroad_scores_per_trip = plot_persona_scores_per_trip(
    persona_df=persona_df,
    persona_name="offroad",
    positive_features=OFFROAD_POSITIVE_FEATURES,
    negative_features=OFFROAD_NEGATIVE_FEATURES,
    max_relative_time_increase=0.40,
)


# %%
PERSONA_DISPLAY_NAMES = {
    "safe": "Safe",
    "comfort": "Comfort",
    "offroad": "Off-road",
}

PERSONA_FEATURES = {
    "safe": (SAFE_POSITIVE_FEATURES, SAFE_NEGATIVE_FEATURES),
    "comfort": (COMFORT_POSITIVE_FEATURES, COMFORT_NEGATIVE_FEATURES),
    "offroad": (OFFROAD_POSITIVE_FEATURES, OFFROAD_NEGATIVE_FEATURES),
}

PERSONA_SCORES_PER_TRIP = {
    "safe": safe_scores_per_trip,
    "comfort": comfort_scores_per_trip,
    "offroad": offroad_scores_per_trip,
}

# Mean scores across all trips (table "Average score increases to the base routes")
persona_score_summary_df = pd.DataFrame([
    {
        "Routing style": PERSONA_DISPLAY_NAMES[persona_name],
        "Mean baseline score": scores_df["base_score"].mean(),
        "Mean best score": scores_df["best_sampled_score"].mean(),
        "Mean increase": (scores_df["best_sampled_score"] - scores_df["base_score"]).mean(),
        "Mean best score (time adj.)": scores_df["best_time_adjusted_score"].mean(),
        "Mean increase (time adj.)": (scores_df["best_time_adjusted_score"] - scores_df["base_score"]).mean(),
    }
    for persona_name, scores_df in PERSONA_SCORES_PER_TRIP.items()
])

export_table(persona_score_summary_df, "persona_score_summary", float_format="%.3f")
display(persona_score_summary_df.round(3))


# %%
def latex_escape(text):
    return str(text).replace("_", r"\_")


def routing_style_summary_latex(persona_features):
    """Build the LaTeX table listing positive and negative features per routing style."""

    def feature_cell(features):
        rows = " \\\\\n".join(latex_escape(feature) for feature in features)
        return "\\begin{tabular}[t]{@{}l@{}}\n" + rows + "\n\\end{tabular}"

    lines = [
        r"\begin{tabular}{p{3cm}p{6cm}p{6cm}}",
        r"\hline",
        r"\textbf{Routing Style} & \textbf{Positive Features} & \textbf{Negative Features} \\",
        r"\hline",
    ]

    for persona_name, (positive_features, negative_features) in persona_features.items():
        lines += [
            "",
            f"{PERSONA_DISPLAY_NAMES[persona_name]} &",
            feature_cell(positive_features),
            "&",
            feature_cell(negative_features),
            r"\\",
            "",
            r"\hline",
        ]

    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


if ENABLE_EXPORTS:
    routing_style_summary_path = TABLES_DIR / "routing_style_summary.tex"
    routing_style_summary_path.write_text(routing_style_summary_latex(PERSONA_FEATURES))
    print(f"Exported table (LaTeX): {routing_style_summary_path}")

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### 6.3.5 Show Persona Routes Across Selected Trips


# %%
def selected_persona_sample_ids_for_od(od_id, persona_best_route_dfs):
    """Return selected sample IDs for one OD from multiple persona result dataframes.

    persona_best_route_dfs should map persona names to their best-routes-per-OD dataframe.
    """
    selected_sample_ids = {}

    for persona_name, best_routes_df in persona_best_route_dfs.items():
        selected_row = best_routes_df[
            best_routes_df["od_id"] == od_id
            ]

        if selected_row.empty:
            selected_sample_ids[persona_name] = None
        else:
            selected_sample_ids[persona_name] = int(
                selected_row["sample_id"].iloc[0]
            )

    return selected_sample_ids


# %%
PERSONA_BEST_ROUTE_DFS = {
    "safe": best_safe_routes_per_od_df,
    "comfort": best_comfort_routes_per_od_df,
    "offroad": best_offroad_routes_per_od_df,
}

# selected_od_ids: top / middle / bottom trips by mean L1 distance (section 6.2.2)
for od_id in selected_od_ids:
    selected_sample_ids_by_persona = selected_persona_sample_ids_for_od(
        od_id=od_id,
        persona_best_route_dfs=PERSONA_BEST_ROUTE_DFS,
    )

    highlight_sample_ids = [
        sample_id
        for sample_id in selected_sample_ids_by_persona.values()
        if sample_id is not None
    ]

    display(HTML(f"<h3>OD {od_id}</h3>"))
    display(selected_sample_ids_by_persona)

    route_map = plot_all_routes_for_od(
        route_records_df=route_records_df,
        od_id=od_id,
        highlight_sample_ids=highlight_sample_ids,
        route_weight=5,
        show_baseline=True,
    )

    export_map(route_map, f"best_scored_routes_od{od_id}")
    display(route_map)

    # Show detailed summary for each persona route
    for persona_name, sample_id in selected_sample_ids_by_persona.items():
        if sample_id is not None:
            display(HTML(f"<h4>{persona_name.capitalize()} Persona Route</h4>"))
            show_route_summary(od_id=od_id, sample_id=sample_id)

# %%
show_route_summary(od_id=5, sample_id=5)

# %%
# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ## 6.4 Parameter Distributions of Best Routing-Style Routes
#
# For each routing style and OD pair, select the highest-scoring route
# that satisfies the travel-time constraint. Visualize the distribution
# of the associated parameter values across all OD pairs.


# %%
BOXPLOT_MAX_RELATIVE_TIME_INCREASE = 0.40


# %%
def select_best_routes_for_parameter_boxplots(
        persona_df,
        persona_name,
        positive_features,
        negative_features,
        max_relative_time_increase,
):
    """Select the best feasible route for each OD pair."""

    scored_df = compute_persona_scores(
        df=persona_df,
        persona_name=persona_name,
        positive_features=positive_features,
        negative_features=negative_features,
    )

    candidate_routes_df = scored_df[
        ~scored_df["is_baseline"]
    ].copy()

    candidate_routes_df = add_baseline_comparison(
        best_routes_df=candidate_routes_df,
        scored_df=scored_df,
        persona_name=persona_name,
    )

    feasible_routes_df = candidate_routes_df[
        candidate_routes_df["relative_time_change_to_base"]
        <= max_relative_time_increase
    ].copy()

    best_routes_df = (
        feasible_routes_df
        .sort_values(
            ["od_id", f"{persona_name}_score"],
            ascending=[True, False],
        )
        .groupby("od_id")
        .head(1)
        .sort_values("od_id")
        .reset_index(drop=True)
    )

    missing_od_ids = sorted(
        set(scored_df["od_id"].unique())
        - set(best_routes_df["od_id"].unique())
    )

    if missing_od_ids:
        print(
            f"Warning: no feasible {persona_name} route for OD pairs: "
            f"{missing_od_ids}"
        )

    return best_routes_df


# %%
boxplot_safe_routes_df = select_best_routes_for_parameter_boxplots(
    persona_df=persona_df,
    persona_name="safe",
    positive_features=SAFE_POSITIVE_FEATURES,
    negative_features=SAFE_NEGATIVE_FEATURES,
    max_relative_time_increase=BOXPLOT_MAX_RELATIVE_TIME_INCREASE,
)

boxplot_comfort_routes_df = select_best_routes_for_parameter_boxplots(
    persona_df=persona_df,
    persona_name="comfort",
    positive_features=COMFORT_POSITIVE_FEATURES,
    negative_features=COMFORT_NEGATIVE_FEATURES,
    max_relative_time_increase=BOXPLOT_MAX_RELATIVE_TIME_INCREASE,
)

boxplot_offroad_routes_df = select_best_routes_for_parameter_boxplots(
    persona_df=persona_df,
    persona_name="offroad",
    positive_features=OFFROAD_POSITIVE_FEATURES,
    negative_features=OFFROAD_NEGATIVE_FEATURES,
    max_relative_time_increase=BOXPLOT_MAX_RELATIVE_TIME_INCREASE,
)

BOXPLOT_ROUTES_BY_PERSONA = {
    "Safe": boxplot_safe_routes_df,
    "Comfort": boxplot_comfort_routes_df,
    "Off-road": boxplot_offroad_routes_df,
}

for persona_name, persona_routes_df in BOXPLOT_ROUTES_BY_PERSONA.items():
    print(f"{persona_name}: {len(persona_routes_df)} selected routes")


# %%
def build_parameter_distribution_summary(best_routes_by_persona):
    """Calculate descriptive statistics for selected parameter values."""

    summary_rows = []

    for persona_name, routes_df in best_routes_by_persona.items():
        for parameter in PARAMETER_COLUMNS:
            parameter_values = routes_df[parameter].dropna()

            q1 = parameter_values.quantile(0.25)
            median = parameter_values.quantile(0.50)
            q3 = parameter_values.quantile(0.75)

            summary_rows.append({
                "routing_style": persona_name,
                "parameter": parameter,
                "count": parameter_values.count(),
                "mean": parameter_values.mean(),
                "std": parameter_values.std(),
                "min": parameter_values.min(),
                "q1": q1,
                "median": median,
                "q3": q3,
                "iqr": q3 - q1,
                "max": parameter_values.max(),
            })

    return pd.DataFrame(summary_rows)


parameter_distribution_summary_df = (
    build_parameter_distribution_summary(
        best_routes_by_persona=BOXPLOT_ROUTES_BY_PERSONA,
    )
)

export_table(
    parameter_distribution_summary_df,
    "persona_best_parameter_distribution_summary",
    float_format="%.2f",
)

# Mean parameter values of the time-adjusted best routes per routing style
# (table "Mean best parameters for each routing style")
persona_best_mean_parameters_df = pd.DataFrame({
    "Parameter": PARAMETER_COLUMNS,
    **{
        persona_name: [
            persona_routes_df[parameter].mean()
            for parameter in PARAMETER_COLUMNS
        ]
        for persona_name, persona_routes_df in BOXPLOT_ROUTES_BY_PERSONA.items()
    },
})

export_table(
    persona_best_mean_parameters_df,
    "persona_best_mean_parameters_time_adjusted",
    float_format="%.2f",
)
display(persona_best_mean_parameters_df.round(2))

display(
    parameter_distribution_summary_df.style.format({
        "mean": "{:.3f}",
        "std": "{:.3f}",
        "min": "{:.3f}",
        "q1": "{:.3f}",
        "median": "{:.3f}",
        "q3": "{:.3f}",
        "iqr": "{:.3f}",
        "max": "{:.3f}",
    })
)


# %%
def plot_best_parameter_distributions(best_routes_by_persona):
    """Plot parameter-value distributions across selected best routes."""

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    parameter_order = PARAMETER_COLUMNS
    positions = np.arange(1, len(parameter_order) + 1)

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(best_routes_by_persona),
        figsize=(18, 7),
        sharex=True,
        sharey=True,
    )

    if len(best_routes_by_persona) == 1:
        axes = [axes]

    persona_colors = {
        "Safe": "tab:blue",
        "Comfort": "tab:green",
        "Off-road": "tab:orange",
    }

    sampling_q1 = THETA_MIN + 0.25 * (THETA_MAX - THETA_MIN)
    sampling_q3 = THETA_MIN + 0.75 * (THETA_MAX - THETA_MIN)
    sampling_midpoint = (THETA_MIN + THETA_MAX) / 2

    for ax, (persona_name, routes_df) in zip(
        axes,
        best_routes_by_persona.items(),
    ):
        if routes_df.empty:
            raise ValueError(
                f"No selected routes available for {persona_name}."
            )

        parameter_values = [
            routes_df[parameter].dropna().to_numpy()
            for parameter in parameter_order
        ]

        # Interquartile range of the initial uniform sampling.
        ax.axvspan(
            sampling_q1,
            sampling_q3,
            color="grey",
            alpha=0.10,
            zorder=0,
        )

        # Neutral parameter configuration.
        ax.axvline(
            1.0,
            color="black",
            linestyle="--",
            linewidth=1.2,
            zorder=1,
        )

        # Midpoint of the sampled parameter interval.
        ax.axvline(
            sampling_midpoint,
            color="grey",
            linestyle=":",
            linewidth=1.2,
            zorder=1,
        )

        boxplot = ax.boxplot(
            parameter_values,
            positions=positions,
            vert=False,
            widths=0.65,
            patch_artist=True,
            showfliers=True,
            medianprops={
                "color": "black",
                "linewidth": 1.5,
            },
            whiskerprops={
                "linewidth": 1.0,
            },
            capprops={
                "linewidth": 1.0,
            },
            flierprops={
                "marker": "o",
                "markersize": 3,
                "markerfacecolor": "black",
                "markeredgecolor": "black",
                "alpha": 0.5,
            },
        )

        color = persona_colors.get(persona_name, "tab:blue")

        for box in boxplot["boxes"]:
            box.set_facecolor(color)
            box.set_alpha(0.65)

        ax.set_title(
            f"{persona_name}\n"
            f"n = {len(routes_df)} trips"
        )

        ax.set_xlim(
            THETA_MIN - 0.05,
            THETA_MAX + 0.05,
        )

        ax.set_xlabel(r"Parameter value $\theta_k$")
        ax.grid(axis="x", alpha=0.25)

    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(parameter_order)
    axes[0].invert_yaxis()

    legend_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            linestyle="--",
            linewidth=1.2,
            label="Neutral value: 1.0",
        ),
        Line2D(
            [0],
            [0],
            color="grey",
            linestyle=":",
            linewidth=1.2,
            label=f"Sampling midpoint: {sampling_midpoint:.1f}",
        ),
        Patch(
            facecolor="grey",
            alpha=0.10,
            label=(
                "Sampling interquartile range: "
                f"{sampling_q1:.2f}–{sampling_q3:.2f}"
            ),
        ),
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )

    plt.tight_layout(
        rect=[0, 0.05, 1, 1],
    )

    export_plot(
        fig,
        "persona_best_parameter_distributions",
    )

    plt.show()

    return fig


parameter_distribution_figure = plot_best_parameter_distributions(
    best_routes_by_persona=BOXPLOT_ROUTES_BY_PERSONA,
)
