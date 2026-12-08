"""Build the raw Trial 3 row in the order used by ACL_FINAL.ipynb."""
from collections import defaultdict
from pathlib import Path
import os

import numpy as np
import pandas as pd

DATA = Path(os.environ.get("F1_DATA", "data"))
FEATURES = {
    "grid": "Grid position",
    "qualifying_position": "Qualifying position",
    "q1_gap_percentage": "Q1 gap to fastest (%)",
    "driver_podium_rate_pre_race": "Driver past podium rate",
    "driver_points_share_pre_race": "Driver points share",
    "constructor_podium_rate_pre_race": "Constructor past podium rate",
    "constructor_points_share_pre_race": "Constructor points share",
    "circuit_front_row_conversion_pre_race": "Circuit front-row conversion",
    "driver_circuit_lift_pre_race": "Driver lift at this circuit",
    "constructor_circuit_lift_pre_race": "Constructor lift at this circuit",
}


def read(name, fields=None):
    return pd.read_csv(DATA / (name + ".csv"), usecols=fields, na_values=[r"\N"])


def standings(entries, races, entity, table, first_year):
    previous = races.sort_values(["year", "round"]).copy()
    previous["prev"] = previous.groupby("year").raceId.shift()
    frame = entries[["raceId", entity]].merge(previous[["raceId", "year", "round", "prev"]], on="raceId")
    snapshot = read(table, ["raceId", entity, "points"]).rename(columns={"raceId": "prev"})
    frame = frame.merge(snapshot, on=["prev", entity], how="left", validate="many_to_one")
    debut = frame["round"].eq(frame.groupby(["year", entity])["round"].transform("min"))
    debut &= frame.points.isna() & frame.prev.isin(snapshot.prev)
    points = frame.points.mask((frame["round"].eq(1) | debut) & (frame.year >= first_year), 0)
    leader = frame.prev.map(snapshot.groupby("prev").points.max())
    return (points / leader.where(leader > 0)).mask(points.eq(0), 0).mask(frame.year < first_year)


def history_features(entries):
    # All competitors on a date see exactly the same historical snapshots.
    totals = defaultdict(lambda: [0, 0])
    output = {}
    def rate(key, prior, strength):
        hits, starts = totals[key]
        return (hits + strength * prior) / (starts + strength)
    for _, day in entries.groupby("date", sort=True):
        podiums, entries_seen = totals[("all",)]
        overall = podiums / entries_seen if entries_seen else 0.15
        hits, starts = totals[("front",)]
        front = hits / starts if starts else 0.70
        for row in day.itertuples():
            d, t, c = row.driverId, row.constructorId, row.circuitId
            dr, tr = rate(("d", d), overall, 10), rate(("t", t), overall, 10)
            output[row.Index] = (dr, tr, rate(("f", c), front, 10),
                                 rate(("dc", d, c), dr, 5) - dr, rate(("tc", t, c), tr, 5) - tr)
        for row in day.itertuples():
            d, t, c = row.driverId, row.constructorId, row.circuitId
            keys = [("all",), ("d", d), ("t", t), ("dc", d, c), ("tc", t, c)]
            if row.grid in (1, 2):
                keys.extend([("front",), ("f", c)])
            for key in keys:
                totals[key][0] += row.podium
                totals[key][1] += 1
    keys = list(FEATURES)
    return pd.DataFrame.from_dict(output, orient="index", columns=[keys[i] for i in (3, 5, 7, 8, 9)])


def feature_table():
    races = read("races", ["raceId", "year", "round", "circuitId", "date", "name"])
    results = read("results", ["resultId", "raceId", "driverId", "constructorId", "grid", "positionOrder",
                               "position", "positionText", "statusId"])
    status = results.statusId.map(read("status").set_index("statusId").status)
    results["historical_finish"] = status.fillna("Unclassified")
    retired = results.positionText.eq("R") & status.notna() & status.ne("Retired")
    results.loc[retired, "historical_finish"] = "Retired (" + status[retired] + ")"
    classified = results.position.notna()
    results.loc[classified, "historical_finish"] = "P" + results.loc[classified, "position"].astype(int).astype(str)
    # Match MS1's retained row and original row order, including shared drives.
    entries = (results.sort_values(["raceId", "driverId", "positionOrder", "resultId"])
               .drop_duplicates(["raceId", "driverId"]).sort_index().reset_index(drop=True)
               .merge(races, on="raceId", validate="many_to_one"))
    entries["podium"] = entries.positionOrder.le(3).astype(int)
    q = read("qualifying", ["raceId", "driverId", "position", "q1"]).rename(columns={"position": "qualifying_position"})
    times = q.q1.str.split(":", expand=True).astype(float)
    seconds = 60 * times[0] + times[1]
    q["q1_gap_percentage"] = 100 * (seconds / seconds.groupby(q.raceId).transform("min") - 1)
    entries = entries.merge(q.drop(columns="q1"), how="left", on=["raceId", "driverId"], validate="one_to_one")
    entries["driver_points_share_pre_race"] = standings(entries, races, "driverId", "driver_standings", 1950)
    entries["constructor_points_share_pre_race"] = standings(entries, races, "constructorId", "constructor_standings", 1958)
    entries = entries.join(history_features(entries))
    entries["grid"] = entries.grid.mask(entries.grid.eq(0), np.nan)
    return entries
