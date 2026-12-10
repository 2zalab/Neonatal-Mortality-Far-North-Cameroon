"""Figure 1: study area drawn from real boundaries.

Sources: OCHA COD-AB Cameroon (INC/OCHA, CC BY-IGO 3.0) for regions, divisions
(departments) and arrondissements; Natural Earth (public domain) for countries
and Lake Chad. Health-district polygons are not openly available; districts are
therefore listed by department (membership as in DHIS-Minsante-CM).
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from shapely.geometry import shape

from .config import FIGURES, ROOT
from .plots import save

BD = ROOT / "data and code" / "covariates" / "boundaries"
DEPT_COL = {"Logone-et-Chari": "#f6c76a", "Diamaré": "#9cc3ee", "Mayo-Danay": "#f3a37f",
            "Mayo-Kani": "#c6bdf0", "Mayo-Sava": "#f2b6cd", "Mayo-Tsanaga": "#9bd8bd"}
HD_BY_DEPT = {
    "Logone-et-Chari": ["Fotokol", "Goulfey", "Kousséri", "Makary"],
    "Diamaré": ["Bogo", "Gazawa", "Maroua 1", "Maroua 2", "Maroua 3", "Meri", "Petté"],
    "Mayo-Danay": ["Guéré", "Kar-Hay", "Maga", "Vélé", "Yagoua"],
    "Mayo-Kani": ["Guidiguis", "Kaélé", "Mindif", "Moulvoudaye", "Moutourwa"],
    "Mayo-Sava": ["Kolofata", "Mada", "Mora", "Tokombéré"],
    "Mayo-Tsanaga": ["Bourha", "Hina", "Koza", "Mogodé", "Mokolo", "Mozogo", "Roua"],
}
INK, INK2 = "#0b0b0b", "#52514e"


def _load(name):
    return [(f["properties"], shape(f["geometry"])) for f in json.load(open(BD / name))["features"]]


def _draw(ax, geom, **kw):
    polys = getattr(geom, "geoms", [geom])
    for p in polys:
        if p.geom_type != "Polygon":
            continue
        x, y = p.exterior.xy
        ax.fill(x, y, **kw)


def _line(ax, geom, **kw):
    for p in getattr(geom, "geoms", [geom]):
        if p.geom_type == "Polygon":
            ax.plot(*p.exterior.xy, **kw)


def fig_study_area():
    countries = _load("naturalearth_countries_central_africa.geojson")
    lakes = _load("naturalearth_lakes_lake_chad.geojson")
    regions = _load("ocha_cmr_regions.geojson")
    depts = _load("ocha_cmr_extreme_nord_divisions.geojson")
    arrs = _load("ocha_cmr_extreme_nord_arrondissements.geojson")
    fn = [g for p, g in regions if p["pcode"] == "CM004"][0]

    fig = plt.figure(figsize=(7.5, 6.2))
    ax = fig.add_axes([0.30, 0.06, 0.45, 0.88])
    for p, g in countries:
        _draw(ax, g, fc="#f1f0ec", ec="#9d9c97", lw=0.8, zorder=1)
    for p, g in regions:
        if p["pcode"] != "CM004":
            _draw(ax, g, fc="#e7e6e1", ec="#b9b8b2", lw=0.5, zorder=2)
    for p, g in depts:
        _draw(ax, g, fc=DEPT_COL[p["name_fr"]], ec="white", lw=1.4, zorder=3)
    for p, g in arrs:
        _line(ax, g, color="white", lw=0.35, alpha=0.9, zorder=4)
    for p, g in lakes:
        _draw(ax, g, fc="#bcd9f2", ec="#7fb0de", lw=0.6, zorder=5)
    _line(ax, fn, color=INK, lw=1.2, zorder=6)
    for p, g in depts:
        c = g.representative_point()
        if p["name_fr"] == "Logone-et-Chari":
            c = type(c)(14.88, 11.45)
        ax.text(c.x, c.y, p["name_fr"].replace("-et-", "-et-\n"), ha="center", va="center", fontsize=7.2,
                fontweight="bold", color=INK, zorder=7)
    for txt, x, y in [("NIGERIA", 13.6, 11.95), ("CHAD", 15.35, 11.55), ("Lake Chad", 14.55, 13.15),
                      ("Nord region", 14.1, 9.85)]:
        ax.text(x, y, txt, fontsize=7.5 if txt != "Lake Chad" else 7, color=INK2,
                style="italic" if txt in ("Lake Chad", "Nord region") else "normal", ha="center", zorder=8)
    minx, miny, maxx, maxy = fn.bounds
    ax.set_xlim(minx - 0.35, maxx + 0.35); ax.set_ylim(miny - 0.25, maxy + 0.15)
    ax.set_aspect(1 / np.cos(np.deg2rad(11.5)))
    ax.grid(color="#d6d5d0", lw=0.4, zorder=0)
    ax.tick_params(labelsize=7)
    ax.set_xticks([13.5, 14, 14.5, 15, 15.5]); ax.set_yticks([10, 10.5, 11, 11.5, 12, 12.5, 13])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}°E"); ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}°N")
    # scale bar (50 km) and north arrow
    km = 50 / (111.32 * np.cos(np.deg2rad(miny)))
    x0, y0 = minx - 0.2, miny - 0.15
    ax.add_patch(Rectangle((x0, y0), km, 0.035, fc=INK, zorder=9))
    ax.text(x0 + km / 2, y0 + 0.07, "50 km", ha="center", fontsize=6.5, zorder=9)
    ax.annotate("N", xy=(maxx + 0.15, maxy - 0.05), xytext=(maxx + 0.15, maxy - 0.4), ha="center", fontsize=8,
                fontweight="bold", arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2), zorder=9)

    # insets
    a1 = fig.add_axes([0.01, 0.56, 0.22, 0.38])
    for p, g in countries:
        _draw(a1, g, fc="#c9dcf2" if p["iso"] == "CMR" else "#efeeea", ec="#9d9c97", lw=0.4)
    _draw(a1, fn, fc="#e34948", ec="none")
    a1.set_xlim(2, 26); a1.set_ylim(-5, 21); a1.set_aspect("equal"); a1.set_xticks([]); a1.set_yticks([])
    a1.set_title("A  Cameroon (blue) and the Far North (red)", fontsize=7, loc="left")
    a2 = fig.add_axes([0.01, 0.10, 0.22, 0.40])
    for p, g in regions:
        _draw(a2, g, fc="#e34948" if p["pcode"] == "CM004" else "#e7e6e1", ec="white", lw=0.5)
        c = g.representative_point()
        if p["pcode"] != "CM004":
            a2.text(c.x, c.y, p["name_fr"], fontsize=4.8, ha="center", va="center", color=INK2)
    a2.set_aspect("equal"); a2.set_xticks([]); a2.set_yticks([])
    a2.set_title("B  Regions of Cameroon", fontsize=7, loc="left")

    # health districts by department
    at = fig.add_axes([0.75, 0.06, 0.25, 0.88]); at.set_axis_off()
    at.text(0, 1.0, "Health districts (n = 32)\nby department", fontsize=7.5, fontweight="bold", va="top")
    yy = 0.93
    for dept, hds in HD_BY_DEPT.items():
        at.add_patch(Rectangle((0, yy - 0.022), 0.08, 0.022, fc=DEPT_COL[dept], ec="none", transform=at.transAxes))
        at.text(0.11, yy - 0.011, f"{dept} ({len(hds)})", fontsize=7, fontweight="bold", va="center")
        yy -= 0.03
        for h in hds:
            at.text(0.11, yy - 0.006, h, fontsize=6.3, va="center", color=INK2); yy -= 0.0205
        yy -= 0.008
    save(fig, "Fig1_study_area")


if __name__ == "__main__":
    fig_study_area()
