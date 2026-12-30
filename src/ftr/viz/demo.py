"""Interactive demo map: pick an origin-destination pair and a departure hour, see the routes
planned with the historical average, a deep forecaster and the oracle (real speeds).

    .venv\\Scripts\\python -m ftr.viz.demo --model gwnet --day 2025-01-09

A static HTML page cannot run the router, so every (pair, hour) scenario is computed here
and embedded; two drop-downs switch between them. In most scenarios all methods choose the same road,
so every trip opens at the hour where the roads differ most and the hour list says how many there are.
The routes are drawn side by side. Each route's tooltip gives the planned
travel time and the real one (re-timed with the observed speeds of that day).
"""
from __future__ import annotations

import argparse
import json
import sys

import folium
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from ftr.config import load_config
from ftr.routing.regret import build_context, load_forecasts, real_cell_speeds
from ftr.routing.speeds import edge_speeds
from ftr.routing.tdastar import SpeedTable, retime, td_astar
from ftr.viz.basemap import road_map
from ftr.viz.style import METHOD_COLOURS, label

PLACES = {
    "Bakırköy": (40.9800, 28.8720), "Levent": (41.0800, 29.0100), "Zeytinburnu": (40.9940, 28.9000),
    "Mecidiyeköy": (41.0670, 28.9950), "Kadıköy": (40.9905, 29.0275), "Taksim": (41.0369, 28.9850),
    "Gaziosmanpaşa": (41.0650, 28.9120), "Eminönü": (41.0170, 28.9700), "Aksaray": (41.0110, 28.9500),
    "Beşiktaş": (41.0430, 29.0070), "Üsküdar": (41.0260, 29.0150), "Bayrampaşa": (41.0400, 28.9000),
}
PAIRS = [("Levent", "Bakırköy"), ("Gaziosmanpaşa", "Bakırköy"), ("Mecidiyeköy", "Bakırköy"),
         ("Gaziosmanpaşa", "Levent"), ("Üsküdar", "Bayrampaşa"), ("Bakırköy", "Levent")]
HOURS = [7, 8, 9, 12, 17, 18, 19, 21]
DIFFERENT = 0.15  # two routes count as different if they do not share more than this part of their length


def nearest_node(ctx, lat: float, lon: float) -> int:
    d = (ctx.net.lat - lat) ** 2 + ((ctx.net.lon - lon) * np.cos(np.radians(lat))) ** 2
    d = np.where(ctx.node_in_region, d, np.inf)
    return int(np.argmin(d))


def unshared(a: list[int], b: list[int], length: np.ndarray) -> float:
    """Share of the longer route that is not on the other one."""
    common = length[list(set(a) & set(b))].sum()
    return float(1 - common / max(length[a].sum(), length[b].sum()))


def to_metres(xy: np.ndarray, back: bool = False) -> np.ndarray:
    """(lon, lat) to local metres around Istanbul, or back."""
    k = np.array([111320 * np.cos(np.radians(41.04)), 110570.0])
    return xy / k if back else xy * k


def drop_loops(xy: np.ndarray, longest_m: float = 1500) -> np.ndarray:
    """Cut the small loops of motorway ramps: a parallel line cannot follow them."""
    out = [xy[0]]
    for p in xy[1:]:
        new = LineString([out[-1], p])
        for i in range(len(out) - 2):
            old = LineString([out[i], out[i + 1]])
            if old.intersects(new):
                x = old.intersection(new)
                x = np.array(x.coords[0])
                if LineString([x, *out[i + 1:], x]).length < longest_m:
                    out = [*out[:i + 1], x]
                break
        out.append(p)
    return np.array(out)


def beside(xy: np.ndarray, metres: float) -> list[list[tuple[float, float]]]:
    """The route moved sideways by some metres, as lists of (lat, lon)."""
    line = LineString(LineString(drop_loops(np.array(LineString(to_metres(xy)).simplify(12).coords))).simplify(35))
    moved = line.offset_curve(metres, join_style="round") if metres else line
    parts = [g for g in getattr(moved, "geoms", [moved]) if g.length > 200]
    if sum(g.length for g in parts) < 0.85 * line.length:
        parts = [line]
    return [[(float(y), float(x)) for x, y in to_metres(np.array(g.coords), back=True)] for g in parts]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default="gwnet", help="deep forecaster to show next to the historical average")
    ap.add_argument("--day", default="2025-01-09")
    ap.add_argument("--out", default="demo.html")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    r = cfg["routing"]
    clip = tuple(r["ratio_clip"])
    day = pd.Timestamp(args.day)
    ctx = build_context(cfg)
    edge_ff = ctx.net.ff_kph
    real = SpeedTable(edge_speeds(ctx.shares, real_cell_speeds(ctx.t, day), ctx.cell_ff, edge_ff,
                                  r["speed_method"], clip))
    methods = ["histavg", args.model]
    tables = {m: SpeedTable(edge_speeds(ctx.shares, load_forecasts(cfg, m)[day], ctx.cell_ff, edge_ff,
                                        r["speed_method"], clip)) for m in methods}
    nodes = {p: nearest_node(ctx, *ll) for p, ll in PLACES.items()}

    fmap = road_map(cfg, ctx.net, [41.035, 28.95], 12)
    layers, summary, notes, count, spread = {}, [], {}, {}, {}
    for a, b in PAIRS:
        for h in HOURS:
            key = f"{a}|{b}|{h}"
            fg = folium.FeatureGroup(name=key, show=False)
            t0 = h * 3600.0
            o_arr, o_path = td_astar(ctx.g, real, nodes[a], nodes[b], t0)
            routes = {"oracle": (o_path, o_arr - t0, o_arr - t0)}
            for m, sp in tables.items():
                planned, path = td_astar(ctx.g, sp, nodes[a], nodes[b], t0)
                routes[m] = (path, planned - t0, retime(ctx.g, real, path, t0) - t0)
            diff = [unshared(routes[x][0], routes[y][0], ctx.net.length_m)
                    for x, y in (("oracle", methods[0]), ("oracle", methods[1]), (methods[0], methods[1]))]
            count[key] = 3 if min(diff) > DIFFERENT else 2 if max(diff) > DIFFERENT else 1
            spread[key] = min(diff) + 0.01 * max(diff)
            reals = [real_s for _, _, real_s in routes.values()]
            notes[key] = ("All three methods chose the same route." if max(diff) == 0 else
                          "All three methods chose almost the same route." if count[key] == 1 else
                          f"{count[key]} different routes, real times within "
                          f"{(max(reals) - min(reals)) / 60:.1f} min of each other.")
            shapes = {name: np.concatenate([ctx.net.geoms[e] for e in routes[name][0]]) for name in routes}
            box = np.ptp(to_metres(np.concatenate(list(shapes.values()))), axis=0)
            gap = 5.5 * max(box[0] / 770, box[1] / 550)  # metres of about 5.5 pixels when the trip fills the page
            for name, side in zip(["oracle", *methods], (1, 0, -1)):
                path, planned, real_s = routes[name]
                txt = (f"{label(name)}: planned {planned / 60:.1f} min, real {real_s / 60:.1f} min"
                       + ("" if name == "oracle" else f" (+{(real_s - routes['oracle'][2]) / 60:.1f} min vs oracle)"))
                folium.PolyLine(beside(shapes[name], side * gap), color=METHOD_COLOURS.get(name, "#666666"), weight=5,
                                opacity=1, tooltip=txt).add_to(fg)
                summary.append({"pair": f"{a} -> {b}", "hour": h, "method": name,
                                "planned_min": planned / 60, "real_min": real_s / 60})
            folium.Marker(PLACES[a], tooltip=folium.Tooltip(a, permanent=True, direction="right"), icon=folium.Icon(color="green")).add_to(fg)
            folium.Marker(PLACES[b], tooltip=folium.Tooltip(b, permanent=True, direction="right"), icon=folium.Icon(color="red")).add_to(fg)
            fg.add_to(fmap)
            layers[key] = fg.get_name()

    map_name = fmap.get_name()
    pair_opts = "".join(f"<option value='{a}|{b}'>{a} → {b}</option>" for a, b in PAIRS)
    legend = "".join(
        f"<div><span style='display:inline-block;width:18px;height:4px;background:{METHOD_COLOURS.get(m, '#666')};"
        f"vertical-align:middle;margin-right:6px'></span>{label(m)}</div>" for m in ["oracle", *methods])
    panel = f"""
<div id="ftr-panel" style="position:fixed;top:12px;right:12px;z-index:1000;background:#fff;padding:10px 12px;
            border:1px solid rgba(11,11,11,.15);border-radius:6px;font:15px system-ui,'Segoe UI',sans-serif;
            color:#191919;max-width:430px">
  <div style="font-weight:600;margin-bottom:6px">Forecast, then route · {day:%a %d %b %Y}</div>
  <label>Trip <select id="ftr-pair">{pair_opts}</select></label><br>
  <label>Departure <select id="ftr-hour"></select></label>
  <div style="margin-top:8px;color:#666">{legend}</div>
  <div id="ftr-times" style="margin-top:8px"></div>
  <div style="margin-top:6px;color:#666;font-size:12px">Hover a route for its times. Oracle = route planned
  with the speeds that actually happened.</div>
</div>
<script>
(function() {{
  var layers = {json.dumps(layers)};
  var times = {json.dumps(summary)};
  var notes = {json.dumps(notes)};
  var hours = {json.dumps(HOURS)}, count = {json.dumps(count)}, spread = {json.dumps(spread)};
  var names = {json.dumps({m: label(m) for m in ['oracle', *methods]})};
  function fillHours() {{  // opens at the hour where the roads differ most
    var pair = document.getElementById('ftr-pair').value, box = document.getElementById('ftr-hour');
    var best = hours.reduce(function(a, b) {{ return spread[pair + '|' + b] > spread[pair + '|' + a] ? b : a; }});
    box.innerHTML = hours.map(function(h) {{
      var n = count[pair + '|' + h];
      return '<option value="' + h + '"' + (h === best ? ' selected' : '') + '>' + ('0' + h).slice(-2) + ':00 · '
        + (n === 1 ? 'same route' : n + ' routes') + '</option>'; }}).join('');
    show();
  }}
  function show() {{
    var map = {map_name};
    var key = document.getElementById('ftr-pair').value + '|' + document.getElementById('ftr-hour').value;
    Object.keys(layers).forEach(function(k) {{ var l = window[layers[k]]; if (map.hasLayer(l)) map.removeLayer(l); }});
    var layer = window[layers[key]];
    map.addLayer(layer);
    var parts = key.split('|'), rows = times.filter(function(r) {{
      return r.pair === parts[0] + ' -> ' + parts[1] && r.hour === +parts[2]; }});
    document.getElementById('ftr-times').innerHTML = rows.map(function(r) {{
      return names[r.method] + ': planned ' + r.planned_min.toFixed(1) + ' min, real ' + r.real_min.toFixed(1) + ' min'; }}).join('<br>')
      + '<div style="margin-top:6px;font-weight:600">' + notes[key] + '</div>';
    var side = document.getElementById('ftr-panel').offsetWidth;  // keep the route clear of the panel
    map.fitBounds(layer.getBounds(), {{paddingTopLeft: [40, 50], paddingBottomRight: [side + 40, 40]}});
  }}
  document.getElementById('ftr-pair').addEventListener('change', fillHours);
  document.getElementById('ftr-hour').addEventListener('change', show);
  window.addEventListener('load', fillHours);
}})();
</script>"""
    fmap.get_root().html.add_child(folium.Element(panel))
    out = cfg["paths"]["outputs"] / "figures" / args.out
    fmap.save(str(out))
    s = pd.DataFrame(summary)
    s.to_csv(cfg["paths"]["outputs"] / "metrics" / "demo_scenarios.csv", index=False, float_format="%.2f")
    piv = s.pivot_table(index=["pair", "hour"], columns="method", values="real_min").round(1)
    print(piv.head(16).to_string())
    print(f"{len(layers)} scenarios -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
