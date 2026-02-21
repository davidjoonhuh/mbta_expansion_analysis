import io
import os
import zipfile
import requests
import pandas as pd
import geopandas as gpd
import folium
from shapely.ops import unary_union

# FIPS codes
COUNTIES = ["025", "017", "021"]   # Suffolk, Middlesex, Norfolk
STATE    = "25"                    # Massachusetts

GTFS_URL   = "https://cdn.mbta.com/MBTA_GTFS.zip"
GTFS_CACHE = "/tmp/mbta_gtfs.zip"

WALKSHED_MILES  = 0.5
WALKSHED_METERS = WALKSHED_MILES * 1609.34   # 804.67 m

ICC_MUNICIPALITIES = {
    "Boston", "Cambridge", "Somerville", "Brookline", "Newton",
    "Watertown", "Belmont", "Arlington", "Medford", "Malden",
    "Everett", "Chelsea", "Revere", "Winthrop", "Milton",
}

# Official MBTA brand colors
ROUTE_COLORS = {
    "Red Line":      "#FA2D27",
    "Orange Line":   "#FD8A03",
    "Blue Line":     "#2F5DA6",
    "Green Line":    "#00843D",
    "Silver Line":   "#7C878E",
    "Commuter Rail": "#80276C",
}


# ------------------------------------------------------------------------------
# GTFS
# ------------------------------------------------------------------------------

def get_gtfs() -> zipfile.ZipFile:
    """
    Returns an open ZipFile handle to the MBTA GTFS archive.
    Downloads and caches on first call (~50 MB).

    Usage:
        with get_gtfs() as z:
            df = pd.read_csv(z.open("stops.txt"))
    """
    if not os.path.exists(GTFS_CACHE):
        print("Downloading MBTA GTFS (cached for reuse)...")
        r = requests.get(GTFS_URL, timeout=120)
        r.raise_for_status()
        with open(GTFS_CACHE, "wb") as f:
            f.write(r.content)
    return zipfile.ZipFile(GTFS_CACHE)


# ------------------------------------------------------------------------------
# Geography
# ------------------------------------------------------------------------------

def fetch_tract_geometries():
    """
    Downloads 2022 census tract shapefiles for the three ICC counties and
    filters to tracts whose centroid falls within the 15 ICC municipalities.

    Returns
    -------
    tracts : gpd.GeoDataFrame
        ICC census tract polygons in EPSG:4326, with GEOID and NAME columns.
    icc_union : shapely Polygon / MultiPolygon
        Merged boundary of all 15 ICC municipalities, useful for map outlines
        or clipping other layers.
    """
    print("Fetching ICC census tract geometries...")

    tract_shp = f"/tmp/tracts/tl_2022_{STATE}_tract.shp"
    if not os.path.exists(tract_shp):
        print("  → Downloading tract shapefile...")
        r = requests.get(
            f"https://www2.census.gov/geo/tiger/TIGER2022/TRACT/tl_2022_{STATE}_tract.zip",
            timeout=60,
        )
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            z.extractall("/tmp/tracts")
    else:
        print("  → Using cached tract shapefile")

    place_shp = f"/tmp/places/tl_2022_{STATE}_place.shp"
    if not os.path.exists(place_shp):
        print("  → Downloading place shapefile...")
        r = requests.get(
            f"https://www2.census.gov/geo/tiger/TIGER2022/PLACE/tl_2022_{STATE}_place.zip",
            timeout=60,
        )
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            z.extractall("/tmp/places")
    else:
        print("  → Using cached place shapefile")

    tracts = gpd.read_file(tract_shp)
    tracts = tracts[tracts["COUNTYFP"].isin(COUNTIES)].copy()
    tracts = tracts.to_crs(epsg=4326)
    tracts["GEOID"] = tracts["GEOID"].astype(str)

    places    = gpd.read_file(place_shp).to_crs(epsg=4326)
    icc_union = places[places["NAME"].isin(ICC_MUNICIPALITIES)].union_all()

    # project before taking centroids to avoid the geographic-CRS warning
    centroids = tracts.to_crs(epsg=32619).geometry.centroid.to_crs(epsg=4326)
    tracts    = tracts[centroids.within(icc_union)].copy()

    print(f"  → {len(tracts)} ICC tracts loaded")
    return tracts, icc_union


# ------------------------------------------------------------------------------
# Subway walkshed
# ------------------------------------------------------------------------------

def build_subway_walkshed() -> gpd.GeoDataFrame:
    """
    Buffers each subway and Silver Line stop by WALKSHED_METERS and unions
    the results into a single walkshed polygon.

    Returns a single-row GeoDataFrame in EPSG:4326.
    """
    print(f"Building {WALKSHED_MILES}-mile subway walkshed...")

    with get_gtfs() as z:
        stops  = pd.read_csv(z.open("stops.txt"), dtype={"stop_id": str})
        routes = pd.read_csv(z.open("routes.txt"), dtype={"route_id": str},
                             usecols=["route_id", "route_type", "route_short_name"])
        trips  = pd.read_csv(z.open("trips.txt"), dtype={"route_id": str, "trip_id": str},
                             usecols=["route_id", "trip_id"])
        # read stop_times in chunks — the file is large enough to cause issues otherwise
        chunks = []
        for chunk in pd.read_csv(z.open("stop_times.txt"), chunksize=500_000,
                                 dtype={"trip_id": str, "stop_id": str}, low_memory=False):
            chunks.append(chunk[["trip_id", "stop_id"]])
        st = pd.concat(chunks, ignore_index=True)

    def is_subway(row):
        if row["route_type"] in (0, 1):
            return True
        if row["route_type"] == 3 and str(row["route_short_name"]).upper().startswith("SL"):
            return True
        return False

    routes["is_subway"] = routes.apply(is_subway, axis=1)
    subway_route_ids    = set(routes[routes["is_subway"]]["route_id"])
    subway_trip_ids     = set(trips[trips["route_id"].isin(subway_route_ids)]["trip_id"])
    subway_stop_ids     = set(st[st["trip_id"].isin(subway_trip_ids)]["stop_id"])
    subway_stops        = stops[stops["stop_id"].isin(subway_stop_ids)].copy()
    print(f"  → {len(subway_stops)} subway / Silver Line stops found")

    stops_gdf = gpd.GeoDataFrame(
        subway_stops,
        geometry=gpd.points_from_xy(subway_stops["stop_lon"], subway_stops["stop_lat"]),
        crs="EPSG:4326",
    ).to_crs(epsg=32619)

    walkshed_poly = unary_union(stops_gdf.geometry.buffer(WALKSHED_METERS))
    return gpd.GeoDataFrame(geometry=[walkshed_poly], crs="EPSG:32619").to_crs(epsg=4326)


# ------------------------------------------------------------------------------
# MBTA route shapes
# ------------------------------------------------------------------------------

def fetch_mbta_shapes() -> dict:
    """
    Builds display polylines for all non-bus MBTA routes (subway, commuter
    rail, ferry) to use as map overlays.

    Returns a dict keyed by route_id. Each value is:
        {
            "name":   str,           # route display name
            "color":  str,           # hex color
            "shapes": [[[lat, lon], ...], ...]
        }
    """
    print("Loading MBTA route shapes...")
    with get_gtfs() as z:
        shapes = pd.read_csv(z.open("shapes.txt"))
        trips  = pd.read_csv(z.open("trips.txt"), usecols=["route_id", "shape_id"])
        routes = pd.read_csv(z.open("routes.txt"),
                             usecols=["route_id", "route_long_name", "route_type", "route_color"])

    shape_to_route = trips.drop_duplicates("shape_id").set_index("shape_id")["route_id"]
    routes         = routes.set_index("route_id")
    shapes         = shapes.sort_values(["shape_id", "shape_pt_sequence"])

    route_shapes = {}
    for shape_id, group in shapes.groupby("shape_id"):
        if shape_id not in shape_to_route.index:
            continue
        route_id = shape_to_route[shape_id]
        if route_id not in routes.index:
            continue
        row = routes.loc[route_id]
        if int(row["route_type"]) == 3:
            continue   # skip regular buses
        name  = str(row["route_long_name"])
        color = (
            "#" + str(row["route_color"])
            if pd.notna(row["route_color"]) and str(row["route_color"]) != "nan"
            else "#888888"
        )
        for key, brand in ROUTE_COLORS.items():
            if key.lower() in name.lower():
                color = brand
                break
        coords = group[["shape_pt_lat", "shape_pt_lon"]].values.tolist()
        if route_id not in route_shapes:
            route_shapes[route_id] = {"name": name, "color": color, "shapes": []}
        route_shapes[route_id]["shapes"].append(coords)

    print(f"  → {len(route_shapes)} routes loaded")
    return route_shapes


# ------------------------------------------------------------------------------
# Shared map layers
# ------------------------------------------------------------------------------

def add_map_base_layers(m: folium.Map, bounds, icc_union,
                        walkshed: gpd.GeoDataFrame,
                        route_shapes: dict) -> None:
    """
    Adds three standard layers to any metric map (in-place):
      - 0.5-mile subway walkshed (semi-transparent blue)
      - ICC boundary outline (dashed grey)
      - MBTA transit lines, one FeatureGroup per route
    """
    folium.GeoJson(
        walkshed.__geo_interface__,
        name=f"{WALKSHED_MILES}-mile Subway Walkshed",
        style_function=lambda _: {
            "color":       "#2F5DA6",
            "weight":      1.5,
            "fillColor":   "#2F5DA6",
            "fillOpacity": 0.15,
        },
    ).add_to(m)

    folium.GeoJson(
        gpd.GeoDataFrame(geometry=[icc_union], crs="EPSG:4326").__geo_interface__,
        name="ICC Boundary",
        style_function=lambda _: {
            "color": "#333333", "weight": 2.5,
            "fillOpacity": 0, "dashArray": "6 4",
        },
    ).add_to(m)

    # clip transit lines to the ICC bounding box before drawing
    minx, miny, maxx, maxy = bounds
    for route_id, info in route_shapes.items():
        fg = folium.FeatureGroup(name=info["name"], show=True)
        for coords in info["shapes"]:
            clipped = [
                pt for pt in coords
                if miny <= pt[0] <= maxy and minx <= pt[1] <= maxx
            ]
            if len(clipped) < 2:
                continue
            folium.PolyLine(
                locations=clipped, color=info["color"],
                weight=3.5, opacity=0.9, tooltip=info["name"],
            ).add_to(fg)
        fg.add_to(m)