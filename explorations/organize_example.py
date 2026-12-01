"""
The worked example of the table-design page: an invented but realistic wide table (a short-term-rental listings table
joined with hosts, reviews, calendar aggregates, neighbourhood statistics, and a wrongly joined parking table), with
DIADA-like link scores, run through organize.py's two algorithms. Writes results/organize/example.json.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import organize as O  # noqa: E402

SOURCES = {
    "listings": ["price", "accommodates", "bedrooms", "bathrooms", "room_type", "minimum_nights", "instant_bookable"],
    "hosts": ["host_listings", "superhost", "response_rate"],
    "reviews": ["review_score", "n_reviews", "reviews_month"],
    "calendar": ["availability", "occupancy"],
    "neighbourhoods": ["median_income", "crime_rate", "transit_stops", "dist_center"],
    "parking_zones": ["permit_fee", "zone_spaces"],
}
LINKS = [  # (a, b, DIADA score): > 10 strong, 6-10 medium, 4-6 weak
    ("accommodates", "bedrooms", 40), ("price", "accommodates", 30), ("price", "bedrooms", 25),
    ("bedrooms", "bathrooms", 22), ("accommodates", "bathrooms", 18), ("price", "bathrooms", 14),
    ("room_type", "price", 20), ("room_type", "accommodates", 16), ("room_type", "bedrooms", 11),
    ("room_type", "host_listings", 8),
    ("dist_center", "transit_stops", 24), ("dist_center", "median_income", 13), ("median_income", "crime_rate", 12),
    ("price", "dist_center", 15), ("price", "median_income", 8), ("transit_stops", "crime_rate", 7),
    ("dist_center", "crime_rate", 9), ("transit_stops", "median_income", 5),
    ("availability", "occupancy", 36), ("n_reviews", "reviews_month", 33), ("reviews_month", "occupancy", 14),
    ("n_reviews", "occupancy", 9), ("availability", "minimum_nights", 8), ("minimum_nights", "reviews_month", 6.5),
    ("instant_bookable", "host_listings", 11), ("instant_bookable", "minimum_nights", 5),
    ("host_listings", "minimum_nights", 5.5),
    ("superhost", "review_score", 17), ("superhost", "response_rate", 12), ("review_score", "response_rate", 6),
    ("superhost", "n_reviews", 5), ("review_score", "price", 4.5),
    ("permit_fee", "zone_spaces", 19),
]

if __name__ == "__main__":
    cols = [c for cs in SOURCES.values() for c in cs]
    g = O.Graph(cols, pd.DataFrame(LINKS, columns=["a", "b", "z"]))
    out = {"sources": SOURCES, "links": LINKS, "designs": {}}
    for name, strength in [("base", False), ("strength", True)]:
        t, _ = O.organize(g, strength)
        out["designs"][name] = [sorted(x) for x in t if len(x) > 1]
        print(name, O.score(g, t))
        for x in sorted(out["designs"][name], key=lambda x: (-len(x), x)):
            print("   ", x)
    out["designs"]["components"] = [sorted(x) for x in O.components(g) if len(x) > 1]
    (O.OUT / "example.json").write_text(json.dumps(out, indent=1))
