"""
Choropleth showing what share of each ICC census tract's population
falls outside a 0.5-mile walk from any MBTA subway or Silver Line stop.

Dark red = most people can't walk to subway.
Yellow   = most people are within walking distance.
"""

import os
import zipfile
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
import folium
from folium import GeoJsonTooltip
from dotenv import load_dotenv

load_dotenv()

from mbta_utilities import (
    STATE, COUNTIES, WALKSHED_MILES,
    get_gtfs,
    fetch_tract_geometries,
    build_subway_walkshed,
    fetch_mbta_shapes,
    add_map_base_layers,
)

CENSUS_API_KEY = os.environ.get("CENSUS_API_KEY")
OUTPUT_MAP = "subway_gap_map.html"


# ------------------------------------------------------------------------------
# STEP 1: pull block-level populations
# ------------------------------------------------------------------------------

def fetch_block_populations() -> gpd.GeoDataFrame:
    """
    Gets 2020 Decennial Census block populations and pairs them with
    block centroid locations from TIGER shapefiles.
    """

    # population counts from the Census API
    all_rows, cols = [], []
    for county in COUNTIES:
        url = (
            f"https://api.census.gov/data/2020/dec/pl"
            f"?get=P1_001N&for=block:*"
            f"&in=state:{STATE}+county:{county}"
            f"&key={CENSUS_API_KEY}"
        )
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        data = r.json()
        cols = data[0]
        all_rows.extend(data[1:])

    df = pd.DataFrame(all_rows, columns=cols)
    df["GEOID"]      = df["state"] + df["county"] + df["tract"] + df["block"]
    df["population"] = pd.to_numeric(df["P1_001N"], errors="coerce").fillna(0)
    df = df[df["population"] > 0][["GEOID", "population"]]
    print(f"  → {len(df):,} populated blocks from Census API")

    # block polygon geometries from TIGER
    gdfs = []
    for county in COUNTIES:
        fips        = str(int(county))   # e.g. "025" → "25"
        extract_dir = f"/tmp/blocks_{county}"
        shp         = f"{extract_dir}/tl_2020_{fips}_tabblock20.shp"

        if os.path.exists(shp):
            print(f"  → Using cached block shapefile for county {county}")
            gdfs.append(gpd.read_file(shp))
            continue

        os.makedirs(extract_dir, exist_ok=True)
        candidate_urls = [
            f"https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/tl_2020_{fips}_tabblock20.zip",
            f"https://www2.census.gov/geo/tiger/TIGER2020PL/TABBLOCK20/{STATE}/tl_2020_{fips}_tabblock20.zip",
        ]

        success = False
        for url in candidate_urls:
            print(f"Trying {url}")
            try:
                r = requests.get(url, timeout=180)
            except Exception as e:
                print(f"Request error: {e}")
                continue
            if r.status_code == 200:
                cache_zip = f"/tmp/blocks_{fips}.zip"
                with open(cache_zip, "wb") as f:
                    f.write(r.content)
                with zipfile.ZipFile(cache_zip) as z:
                    z.extractall(extract_dir)
                print(f"Success ({len(r.content)/1e6:.1f} MB)")
                gdfs.append(gpd.read_file(shp))
                success = True
                break
            else:
                print(f"HTTP {r.status_code}")

        if not success:
            print(f"  ⚠ Skipping county {county} — block shapefile unavailable")

    # join population counts to block centroids
    # (using centroids rather than full polygons keeps the spatial join fast)
    blocks = pd.concat(gdfs, ignore_index=True)
    blocks = blocks.to_crs(epsg=4326)
    blocks["GEOID20"] = blocks["GEOID20"].astype(str)
    blocks["geometry"] = blocks.to_crs(epsg=32619).geometry.centroid.to_crs(epsg=4326)

    merged = blocks[["GEOID20", "geometry"]].merge(
        df, left_on="GEOID20", right_on="GEOID", how="inner"
    )
    result = gpd.GeoDataFrame(merged[["GEOID20", "population", "geometry"]], crs="EPSG:4326")
    print(f"  → {len(result):,} populated block centroids ready")
    return result


# ------------------------------------------------------------------------------
# STEP 2: compute the subway gap score per tract
# ------------------------------------------------------------------------------

def compute_subway_gap(tracts: gpd.GeoDataFrame,
                       blocks: gpd.GeoDataFrame,
                       walkshed: gpd.GeoDataFrame) -> pd.Series:
    """
    Returns the share of each tract's population that lives outside
    the subway walkshed.

    1.0 = nobody is within walking distance
    0.0 = everyone is within walking distance

    Tracts with no matching block data default to 1.0 (worst case).
    """
    walkshed_poly = walkshed.geometry.iloc[0]

    joined = gpd.sjoin(
        blocks,
        tracts[["GEOID", "geometry"]],
        how="left",
        predicate="within",
    ).rename(columns={"GEOID": "tract_GEOID"})
    joined = joined[joined["tract_GEOID"].notna()]

    joined["in_walkshed"] = joined.geometry.within(walkshed_poly)

    tract_pop = joined.groupby("tract_GEOID")["population"].sum()
    covered   = (
        joined[joined["in_walkshed"]]
        .groupby("tract_GEOID")["population"]
        .sum()
    )

    gap = 1 - (covered / tract_pop.replace(0, np.nan))
    gap = gap.reindex(tracts["GEOID"]).fillna(1.0)
    gap.index.name = "GEOID"

    return gap.rename("subway_gap")


# ------------------------------------------------------------------------------
# STEP 3: render the map
# ------------------------------------------------------------------------------

def make_map(tracts, subway_gap, walkshed, icc_union, route_shapes) -> folium.Map:
    """Builds the choropleth with walkshed overlay, ICC boundary, and transit lines."""

    gdf = tracts.copy().set_index("GEOID")
    gdf["subway_gap"]  = subway_gap
    gdf["pct_outside"] = (gdf["subway_gap"] * 100).round(1)
    gdf = gdf.reset_index()

    bounds = gdf.total_bounds
    center = [(bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2]
    m = folium.Map(location=center, zoom_start=12, tiles="CartoDB positron")

    choro = folium.Choropleth(
        geo_data=gdf.__geo_interface__,
        name="Subway Gap",
        data=gdf,
        columns=["GEOID", "subway_gap"],
        key_on="feature.properties.GEOID",
        fill_color="YlOrRd",
        fill_opacity=0.75,
        line_opacity=0.15,
        legend_name=(
            f"Share of population outside {WALKSHED_MILES}-mile subway walkshed "
            "(0 = fully covered, 1 = no coverage)"
        ),
        nan_fill_color="lightgray",
    ).add_to(m)

    choro.geojson.add_child(
        GeoJsonTooltip(
            fields=["GEOID", "NAME", "pct_outside"],
            aliases=["Tract GEOID", "Tract Name", "% Outside Walkshed"],
            localize=True,
            sticky=True,
        )
    )

    add_map_base_layers(m, bounds, icc_union, walkshed, route_shapes)
    folium.LayerControl(collapsed=False).add_to(m)
    return m


# ------------------------------------------------------------------------------

if __name__ == "__main__":
    tracts, icc_union = fetch_tract_geometries()
    walkshed          = build_subway_walkshed()
    blocks            = fetch_block_populations()
    subway_gap        = compute_subway_gap(tracts, blocks, walkshed)
    route_shapes      = fetch_mbta_shapes()

    m = make_map(tracts, subway_gap, walkshed, icc_union, route_shapes)
    m.save(OUTPUT_MAP)
    print(f"\nSaved to '{OUTPUT_MAP}'")

    summary = tracts[["GEOID", "NAME"]].copy()
    summary["pct_outside"] = (subway_gap.values * 100).round(1)
    print("\nTop 10 tracts by subway gap:")
    print(
        summary.sort_values("pct_outside", ascending=False)
        .head(10)[["GEOID", "NAME", "pct_outside"]]
        .to_string(index=False)
    )