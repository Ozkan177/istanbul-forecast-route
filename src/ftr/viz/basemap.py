"""Background map for the interactive pages, drawn from our own road network.

The public OpenStreetMap tile server rejects pages that are opened from disk (it requires a
Referer header), so the background is rendered once and embedded in the HTML as one image.
"""
from __future__ import annotations

import base64
import io

import folium
import numpy as np

LAND, WATER, ATTR = "#f3f1ec", "#cfe0ea", "&copy; OpenStreetMap contributors"
# colour and line width in px of small, main and express roads
ROADS = [("#d3cec2", 0.8), ("#beb7a8", 1.8), ("#a49d8e", 3.2)]
MAIN, EXPRESS = ("primary", "secondary"), ("motorway", "trunk")
MARGIN = (0.13, 0.04)  # degrees of longitude and latitude around the road network
NAMES = {"Bosphorus": (41.0535, 29.0400), "Golden Horn": (41.0335, 28.9560), "Sea of Marmara": (40.9800, 28.9450)}


def merc(lat):
    """Latitude to the y axis of Web Mercator, in degrees."""
    return np.degrees(np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)))


def water_polygons(cfg: dict, box: tuple[float, float, float, float]):
    """Sea and lakes inside box = (lon0, lat0, lon1, lat1); None if OpenStreetMap cannot be reached."""
    import geopandas as gpd
    import osmnx as ox
    from shapely.geometry import LineString, Point
    from shapely.geometry import box as rect
    from shapely.ops import polygonize, unary_union

    path = cfg["paths"]["interim"] / "osm_water.gpkg"
    if path.exists():
        return gpd.read_file(path)
    ox.settings.cache_folder = str(cfg["paths"]["interim"] / "osmnx_cache")
    try:
        gdf = ox.features_from_bbox(box, tags={"natural": ["coastline", "water"]})
    except Exception as e:  # noqa: BLE001 - the page also works without water
        print(f"   WARNING: no water on the map ({type(e).__name__}: {e})")
        return None
    frame = rect(*box)
    coast = gdf[(gdf["natural"] == "coastline") & gdf.geom_type.isin(["LineString", "Polygon"])]
    lines = [g if g.geom_type == "LineString" else LineString(g.exterior.coords) for g in coast.geometry]
    faces = list(polygonize(unary_union([*[ln.intersection(frame) for ln in lines], frame.boundary])))
    # OpenStreetMap draws coastlines with the water on the right-hand side
    votes = np.zeros(len(faces))
    for ln in lines:
        c = np.asarray(ln.coords)
        for (x0, y0), (x1, y1) in zip(c[:-1], c[1:]):
            d = np.hypot(x1 - x0, y1 - y0)
            if d == 0:
                continue
            nx, ny = (y1 - y0) / d * 1e-5, -(x1 - x0) / d * 1e-5
            for sign in (1, -1):
                p = Point((x0 + x1) / 2 + sign * nx, (y0 + y1) / 2 + sign * ny)
                for i, f in enumerate(faces):
                    if f.contains(p):
                        votes[i] += sign * d
                        break
    sea = [f for f, v in zip(faces, votes) if v > 0]
    lakes = [g.intersection(frame) for g in gdf[gdf["natural"] == "water"].geometry
             if g.geom_type in ("Polygon", "MultiPolygon")]
    out = gpd.GeoDataFrame(geometry=[g for g in sea + lakes if not g.is_empty], crs="EPSG:4326")
    out.to_file(path, driver="GPKG")
    return out


def road_image(cfg: dict, net, width: int = 4600) -> tuple[str, list[list[float]]]:
    """The road network as a PNG data URI and its [[south, west], [north, east]] bounds."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PathCollection
    from matplotlib.path import Path
    from PIL import Image

    lon0, lon1 = net.lon.min() - MARGIN[0], net.lon.max() + MARGIN[0]
    lat0, lat1 = net.lat.min() - MARGIN[1], net.lat.max() + MARGIN[1]
    y0, y1 = merc(lat0), merc(lat1)
    height = round(width * (y1 - y0) / (lon1 - lon0))
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor=LAND)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(lon0, lon1), ylim=(y0, y1))
    ax.axis("off")
    ring = lambda r: np.column_stack([np.asarray(r.coords)[:, 0], merc(np.asarray(r.coords)[:, 1])])  # noqa: E731
    water = water_polygons(cfg, (lon0, lat0, lon1, lat1))
    if water is not None:
        polys = [p for g in water.geometry for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon"]
        paths = [Path.make_compound_path(*[Path(ring(r), closed=True) for r in (p.exterior, *p.interiors)]) for p in polys]
        ax.add_collection(PathCollection(paths, facecolors=WATER, edgecolors="none", zorder=0))
    kind = np.char.replace(net.highway.astype(str), "_link", "")
    level = np.where(np.isin(kind, EXPRESS), 2, np.where(np.isin(kind, MAIN), 1, 0))
    for k, (colour, px) in enumerate(ROADS):
        ax.add_collection(LineCollection([np.column_stack([g[:, 0], merc(g[:, 1])]) for g in
                                          (np.asarray(net.geoms[e]) for e in np.flatnonzero(level == k))],
                                         colors=colour, linewidths=px * 0.72, capstyle="round", zorder=1 + k))
    buf = io.BytesIO()
    fig.savefig(buf, dpi=100, facecolor=LAND)
    plt.close(fig)
    small = io.BytesIO()
    Image.open(buf).convert("RGB").quantize(32).save(small, "PNG", optimize=True)
    uri = "data:image/png;base64," + base64.b64encode(small.getvalue()).decode()
    return uri, [[float(lat0), float(lon0)], [float(lat1), float(lon1)]]


def road_map(cfg: dict, net, location: list[float], zoom: int) -> folium.Map:
    """A folium map that needs no tile server."""
    fmap = folium.Map(location=location, zoom_start=zoom, tiles=None, min_zoom=11, max_zoom=16, zoom_snap=0.25)
    uri, bounds = road_image(cfg, net)
    folium.raster_layers.ImageOverlay(uri, bounds, attribution=ATTR, zindex=1).add_to(fmap)
    for name, pos in NAMES.items():
        folium.Marker(pos, icon=folium.DivIcon(
            icon_size=(140, 18), icon_anchor=(70, 9), class_name="ftr-water",
            html=f"<div style='font:italic 13px Georgia,serif;color:#5b8299;text-align:center'>{name}</div>")).add_to(fmap)
    fmap.get_root().header.add_child(folium.Element(f"<style>.leaflet-container{{background:{LAND} !important}}</style>"))
    return fmap
