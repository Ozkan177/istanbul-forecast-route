"""Interactive demo map: pick an origin-destination pair and a departure hour, see the routes
planned with the historical average, a deep forecaster and the oracle (real speeds).

    .venv\\Scripts\\python -m ftr.viz.demo --model gwnet --day 2025-01-09

A static HTML page cannot run the router, so every (pair, hour) scenario is computed here
and embedded; two drop-downs switch between them. Each route's tooltip gives the planned
travel time and the real one (re-timed with the observed speeds of that day).
"""
from __future__ import annotations

import argparse
import json
import sys

import folium
import numpy as np
import pandas as pd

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
PAIRS = [("Bakırköy", "Levent"), ("Zeytinburnu", "Mecidiyeköy"), ("Kadıköy", "Taksim"),
         ("Gaziosmanpaşa", "Eminönü"), ("Aksaray", "Beşiktaş"), ("Üsküdar", "Bayrampaşa")]
HOURS = [7, 8, 9, 12, 17, 18, 19, 21]


def nearest_node(ctx, lat: float, lon: float) -> int:
    d = (ctx.net.lat - lat) ** 2 + ((ctx.net.lon - lon) * np.cos(np.radians(lat))) ** 2
    d = np.where(ctx.node_in_region, d, np.inf)
    return int(np.argmin(d))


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
    layers, summary, notes = {}, [], {}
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
            same = [name for name in methods if routes[name][0] == o_path]
            note = ("All three methods chose the same route." if len(same) == 2 else
                    f"Only {label(same[0])} chose the best route." if same else
                    "Neither forecast chose the best route.")
            # widest line first, so that routes on the same road stay visible as stripes
            for name, width in zip(["oracle", *methods], (15, 9, 3)):
                path, planned, real_s = routes[name]
                pts = [(float(p[1]), float(p[0])) for e in path for p in ctx.net.geoms[e]]
                txt = (f"{label(name)}: planned {planned / 60:.1f} min, real {real_s / 60:.1f} min"
                       + ("" if name == "oracle" else f" (+{(real_s - routes['oracle'][2]) / 60:.1f} min vs oracle)"))
                folium.PolyLine(pts, color=METHOD_COLOURS.get(name, "#666666"), weight=width,
                                opacity=1, tooltip=txt).add_to(fg)
                summary.append({"pair": f"{a} -> {b}", "hour": h, "method": name,
                                "planned_min": planned / 60, "real_min": real_s / 60})
            notes[key] = note
            folium.Marker(PLACES[a], tooltip=folium.Tooltip(a, permanent=True, direction="right"), icon=folium.Icon(color="green")).add_to(fg)
            folium.Marker(PLACES[b], tooltip=folium.Tooltip(b, permanent=True, direction="right"), icon=folium.Icon(color="red")).add_to(fg)
            fg.add_to(fmap)
            layers[key] = fg.get_name()

    map_name = fmap.get_name()
    pair_opts = "".join(f"<option value='{a}|{b}'>{a} → {b}</option>" for a, b in PAIRS)
    hour_opts = "".join(f"<option value='{h}'{' selected' if h == 12 else ''}>{h:02d}:00</option>" for h in HOURS)
    legend = "".join(
        f"<div><span style='display:inline-block;width:18px;height:4px;background:{METHOD_COLOURS.get(m, '#666')};"
        f"vertical-align:middle;margin-right:6px'></span>{label(m)}</div>" for m in ["oracle", *methods])
    panel = f"""
<div id="ftr-panel" style="position:fixed;top:12px;right:12px;z-index:1000;background:#fff;padding:10px 12px;
            border:1px solid rgba(11,11,11,.15);border-radius:6px;font:15px system-ui,'Segoe UI',sans-serif;
            color:#191919;max-width:430px">
  <div style="font-weight:600;margin-bottom:6px">Forecast, then route · {day:%a %d %b %Y}</div>
  <label>Trip <select id="ftr-pair">{pair_opts}</select></label><br>
  <label>Departure <select id="ftr-hour">{hour_opts}</select></label>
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
  var names = {json.dumps({m: label(m) for m in ['oracle', *methods]})};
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
  document.getElementById('ftr-pair').addEventListener('change', show);
  document.getElementById('ftr-hour').addEventListener('change', show);
  window.addEventListener('load', show);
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
