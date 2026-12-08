import os
import json
import urllib.request


# Open plant care data set on GitHub (Plantfolio common plants, CC BY-NC-SA 4.0).
# 980 houseplants and garden plants, each one has a growth rate class
# (slow / moderate / fast) and scientific + common names.
DB_NAME = "Plantfolio Common Plants dataset (Luminoid, GitHub)"
DB_URL = ("https://raw.githubusercontent.com/Luminoid/plantfolio-common-plants/"
          "main/dist/common_plants.json")
DB_FILE = os.path.join("data", "common_plants.json")

# The data set only says slow / moderate / fast. To turn that into inches per
# week I used the Arbor Day Foundation growth rate definitions:
#   slow     = 12 in or less per year
#   moderate = 13 to 24 in per year
#   fast     = 25 in or more per year (the upper end here is my guess)
# These are written for trees, so for a small houseplant they are more of an
# upper limit than a typical value. Divided by 52 weeks.
RATE_SOURCE = "Arbor Day Foundation growth-rate classes (arborday.org)"
RATE_IN_PER_YEAR = {
    "slow": (0.0, 12.0),
    "moderate": (13.0, 24.0),
    "fast": (25.0, 36.0),
}


def load_database():
    """
    Download the plant data set the first time, then reuse the saved copy.
    Returns a list of dicts, one per plant.
    """
    if not os.path.exists(DB_FILE):
        os.makedirs("data", exist_ok=True)
        print(f"    downloading {DB_URL}")
        urllib.request.urlretrieve(DB_URL, DB_FILE)

    f = open(DB_FILE)
    data = json.load(f)
    f.close()

    plants = []
    for p in data:
        # the first entry is a header, skip anything that is not a plant
        if not isinstance(p, dict) or "id" not in p or p.get("growthRate") is None:
            continue
        plants.append(p)
    return plants


def scientific_name(p):
    """
    The data set keeps example species in 'commonExamples' like
    "Peperomia obtusifolia (baby rubber plant), P. caperata, ...".
    Take the first one without the part in brackets.
    """
    ex = p.get("commonExamples", "") or ""
    first = ex.split(",")[0].split("(")[0].strip()
    return first


def weekly_rate(growth_class):
    """slow/moderate/fast -> (low, high) inches per week"""
    lo, hi = RATE_IN_PER_YEAR[growth_class]
    return lo / 52.0, hi / 52.0


def find_plant(plants, plant_id):
    for p in plants:
        if p["id"] == plant_id:
            return p
    return None


def rate_table(plants):
    """count how many plants in the data set are in each growth class"""
    counts = {"slow": 0, "moderate": 0, "fast": 0}
    for p in plants:
        if p["growthRate"] in counts:
            counts[p["growthRate"]] += 1
    return counts
