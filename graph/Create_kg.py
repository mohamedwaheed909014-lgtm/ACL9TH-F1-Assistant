"""
Milestone 2 - Formula 1 Knowledge Graph builder.

Reads the Formula 1 CSV files located in the same directory as this script and
builds the Knowledge Graph in Neo4j following the required schema.


"""

import csv
import os
import sys
from datetime import date

from neo4j import GraphDatabase
from neo4j.exceptions import ClientError, ServiceUnavailable

if __package__:
    from .aura import AuraQueryAPI
else:  # python graph/Create_kg.py
    from aura import AuraQueryAPI

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:  # running inside a notebook cell, where __file__ is undefined
    BASE_DIR = os.getcwd()
BATCH_SIZE = 2000
MISSING = {"\\N", ""}

# Folders searched, in order: the script's own folder (the required setup),
# the working directory, then the Kaggle dataset folder as a fallback.
SEARCH_DIRS = [
    os.environ.get("F1_DATA", "data"),
    BASE_DIR,
    os.getcwd(),
    "/kaggle/input/datasets/rohanrao/formula-1-world-championship-1950-2020",
    "/kaggle/input/formula-1-world-championship-1950-2020",
]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def find_file(name):
    """Return the first existing path for `name` among SEARCH_DIRS."""
    for folder in SEARCH_DIRS:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"{name} not found in any of: {SEARCH_DIRS}")


def read_config(path):
    """Parse KEY=VALUE lines, reading each value by its key (not by line number)."""
    config = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    for key in ("URI", "USERNAME", "PASSWORD"):
        if key not in config:
            raise KeyError(f"config.txt is missing the {key} entry")
    return config


# --------------------------------------------------------------------------- #
# Value conversion (missing values are dropped, never stored)
# --------------------------------------------------------------------------- #
def to_int(v):
    return None if v in MISSING else int(v)


def to_float(v):
    return None if v in MISSING else float(v)


def to_str(v):
    return None if v in MISSING else v


def to_date(v):
    return None if v in MISSING else date.fromisoformat(v)


def clean(props):
    """Remove properties whose value is missing."""
    return {k: v for k, v in props.items() if v is not None}


def read_csv(name):
    with open(find_file(name), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- #
# Row mappers: CSV row -> {"id": ..., "props": {...}, <foreign keys>}
# --------------------------------------------------------------------------- #
def map_driver(r):
    return {
        "id": to_int(r["driverId"]),
        "props": clean({
            "driverId": to_int(r["driverId"]),
            "driverRef": to_str(r["driverRef"]),
            "number": to_int(r["number"]),
            "code": to_str(r["code"]),
            "forename": to_str(r["forename"]),
            "surname": to_str(r["surname"]),
            "dob": to_date(r["dob"]),
            "nationality": to_str(r["nationality"]),
        }),
    }


def map_constructor(r):
    return {
        "id": to_int(r["constructorId"]),
        "props": clean({
            "constructorId": to_int(r["constructorId"]),
            "constructorRef": to_str(r["constructorRef"]),
            "constructor_name": to_str(r["name"]),
            "constructor_nationality": to_str(r["nationality"]),
        }),
    }


def map_circuit(r):
    return {
        "id": to_int(r["circuitId"]),
        "props": clean({
            "circuitId": to_int(r["circuitId"]),
            "circuitRef": to_str(r["circuitRef"]),
            "circuit_name": to_str(r["name"]),
            "circuit_loc": to_str(r["location"]),
            "circuit_country": to_str(r["country"]),
            "lat": to_float(r["lat"]),
            "lng": to_float(r["lng"]),
            "alt": to_int(r["alt"]),
        }),
    }


def map_season(r):
    return {"id": to_int(r["year"]), "props": {"year": to_int(r["year"])}}


def map_status(r):
    return {
        "id": to_int(r["statusId"]),
        "props": clean({
            "statusId": to_int(r["statusId"]),
            "status": to_str(r["status"]),
        }),
    }


def map_race(r):
    return {
        "id": to_int(r["raceId"]),
        "circuitId": to_int(r["circuitId"]),
        "year": to_int(r["year"]),
        "props": clean({
            "raceId": to_int(r["raceId"]),
            "year": to_int(r["year"]),
            "round": to_int(r["round"]),
            "name": to_str(r["name"]),
            "date": to_date(r["date"]),
            "time": to_str(r["time"]),
        }),
    }


def map_result(r):
    return {
        "id": to_int(r["resultId"]),
        "raceId": to_int(r["raceId"]),
        "driverId": to_int(r["driverId"]),
        "constructorId": to_int(r["constructorId"]),
        "statusId": to_int(r["statusId"]),
        "props": clean({
            "resultId": to_int(r["resultId"]),
            "number": to_int(r["number"]),
            "grid": to_int(r["grid"]),
            "position": to_int(r["position"]),
            "positionText": to_str(r["positionText"]),
            "positionOrder": to_int(r["positionOrder"]),
            "points": to_float(r["points"]),
            "laps": to_int(r["laps"]),
            "time": to_str(r["time"]),
            "milliseconds": to_int(r["milliseconds"]),
            "fastestLap": to_int(r["fastestLap"]),
            "rank": to_int(r["rank"]),
            "fastestLapTime": to_str(r["fastestLapTime"]),
            "fastestLapSpeed": to_float(r["fastestLapSpeed"]),
        }),
    }


def map_qualifying(r):
    return {
        "id": to_int(r["qualifyId"]),
        "raceId": to_int(r["raceId"]),
        "driverId": to_int(r["driverId"]),
        "constructorId": to_int(r["constructorId"]),
        "props": clean({
            "qualifyId": to_int(r["qualifyId"]),
            "number": to_int(r["number"]),
            "position": to_int(r["position"]),
            "q1": to_str(r["q1"]),
            "q2": to_str(r["q2"]),
            "q3": to_str(r["q3"]),
        }),
    }


def map_pitstop(r):
    race_id, driver_id, stop = to_int(r["raceId"]), to_int(r["driverId"]), to_int(r["stop"])
    event_id = f"{race_id}:{driver_id}:{stop}"
    return {
        "id": event_id,
        "raceId": race_id,
        "driverId": driver_id,
        "props": clean({
            "eventId": event_id,
            "stop": stop,
            "lap": to_int(r["lap"]),
            "time": to_str(r["time"]),
            "duration": to_str(r["duration"]),
            "milliseconds": to_int(r["milliseconds"]),
        }),
    }


# --------------------------------------------------------------------------- #
# Cypher
# --------------------------------------------------------------------------- #
CONSTRAINTS = [
    ("Driver", "driverId"),
    ("Constructor", "constructorId"),
    ("Circuit", "circuitId"),
    ("Season", "year"),
    ("Status", "statusId"),
    ("Race", "raceId"),
    ("Result", "resultId"),
    ("Qualifying", "qualifyId"),
    ("PitStop", "eventId"),
]


def merge_nodes_query(label, key):
    return (
        "UNWIND $rows AS row "
        f"MERGE (n:{label} {{{key}: row.id}}) "
        "SET n += row.props"
    )


def merge_rel_query(src_label, src_key, rel, dst_label, dst_key, fk):
    return (
        "UNWIND $rows AS row "
        f"MATCH (a:{src_label} {{{src_key}: row.id}}) "
        f"MATCH (b:{dst_label} {{{dst_key}: row.{fk}}}) "
        f"MERGE (a)-[:{rel}]->(b)"
    )


class KGBuilder:
    def __init__(self, uri, user, password, database=None):
        self.driver = GraphDatabase.driver(uri, auth=(user, password), connection_timeout=8)
        self.database = database or None  # None -> server's default database
        self.aura = AuraQueryAPI.for_uri(uri, user, password, database)
        self.using_https = False

    def connect(self):
        try:
            self.driver.verify_connectivity()
        except ServiceUnavailable:
            if not self.aura:
                raise
            print("Bolt unavailable. Trying Aura HTTPS on port 443...", flush=True)
            self.aura.run("RETURN 1 AS ok", read_only=True)
            self.using_https = True
            print("Connected to Aura over HTTPS.", flush=True)

    def close(self):
        self.driver.close()

    def session(self):
        return self.driver.session(database=self.database)

    def run(self, query, **params):
        if self.using_https:
            return self.aura.run(query, params)
        with self.session() as s:
            result = s.run(query, **params)
            rows = [record.data() for record in result]
            result.consume()
            return rows

    def run_batched(self, query, rows):
        if self.using_https:
            for i in range(0, len(rows), BATCH_SIZE):
                self.run(query, rows=rows[i:i + BATCH_SIZE])
            return
        with self.session() as s:
            for i in range(0, len(rows), BATCH_SIZE):
                s.run(query, rows=rows[i:i + BATCH_SIZE]).consume()

    # ---- schema ----------------------------------------------------------
    def create_constraints(self):
        for label, key in CONSTRAINTS:
            name = f"{label.lower()}_{key.lower()}_unique"
            modern = (f"CREATE CONSTRAINT {name} IF NOT EXISTS "
                      f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE")
            legacy = f"CREATE CONSTRAINT ON (n:{label}) ASSERT n.{key} IS UNIQUE"
            try:
                self.run(modern)
            except ClientError as exc:
                # Older Neo4j versions (< 4.4) only understand the legacy syntax.
                if exc.code != "Neo.ClientError.Statement.SyntaxError":
                    raise
                try:
                    self.run(legacy)
                except Exception as e:
                    if "already exists" not in str(e).lower():
                        raise
        try:
            self.run("CALL db.awaitIndexes(300)")
        except Exception:
            pass

    # ---- loading ---------------------------------------------------------
    def load_nodes(self, label, key, rows):
        self.run_batched(merge_nodes_query(label, key), rows)
        print(f"  {label:<12} {len(rows):>6} nodes")

    def load_rels(self, src, src_key, rel, dst, dst_key, fk, rows):
        self.run_batched(merge_rel_query(src, src_key, rel, dst, dst_key, fk), rows)
        print(f"  ({src})-[:{rel}]->({dst})")

    def build(self):
        print("Creating constraints...")
        self.create_constraints()

        print("Loading entity nodes...")
        drivers = [map_driver(r) for r in read_csv("drivers.csv")]
        constructors = [map_constructor(r) for r in read_csv("constructors.csv")]
        circuits = [map_circuit(r) for r in read_csv("circuits.csv")]
        seasons = [map_season(r) for r in read_csv("seasons.csv")]
        statuses = [map_status(r) for r in read_csv("status.csv")]
        races = [map_race(r) for r in read_csv("races.csv")]

        self.load_nodes("Driver", "driverId", drivers)
        self.load_nodes("Constructor", "constructorId", constructors)
        self.load_nodes("Circuit", "circuitId", circuits)
        self.load_nodes("Season", "year", seasons)
        self.load_nodes("Status", "statusId", statuses)
        self.load_nodes("Race", "raceId", races)

        print("Linking races...")
        self.load_rels("Race", "raceId", "AT_CIRCUIT", "Circuit", "circuitId", "circuitId", races)
        self.load_rels("Race", "raceId", "IN_SEASON", "Season", "year", "year", races)

        print("Loading Result facts...")
        results = [map_result(r) for r in read_csv("results.csv")]
        self.load_nodes("Result", "resultId", results)
        self.load_rels("Result", "resultId", "FOR_RACE", "Race", "raceId", "raceId", results)
        self.load_rels("Result", "resultId", "BY_DRIVER", "Driver", "driverId", "driverId", results)
        self.load_rels("Result", "resultId", "FOR_CONSTRUCTOR", "Constructor", "constructorId",
                       "constructorId", results)
        self.load_rels("Result", "resultId", "HAS_STATUS", "Status", "statusId", "statusId", results)

        print("Loading Qualifying facts...")
        quali = [map_qualifying(r) for r in read_csv("qualifying.csv")]
        self.load_nodes("Qualifying", "qualifyId", quali)
        self.load_rels("Qualifying", "qualifyId", "FOR_RACE", "Race", "raceId", "raceId", quali)
        self.load_rels("Qualifying", "qualifyId", "BY_DRIVER", "Driver", "driverId", "driverId", quali)
        self.load_rels("Qualifying", "qualifyId", "FOR_CONSTRUCTOR", "Constructor", "constructorId",
                       "constructorId", quali)

        print("Loading PitStop facts...")
        pits = [map_pitstop(r) for r in read_csv("pit_stops.csv")]
        self.load_nodes("PitStop", "eventId", pits)
        self.load_rels("PitStop", "eventId", "FOR_RACE", "Race", "raceId", "raceId", pits)
        self.load_rels("PitStop", "eventId", "BY_DRIVER", "Driver", "driverId", "driverId", pits)

    def summary(self):
        nodes = self.run("MATCH (n) RETURN count(n) AS c")[0]["c"]
        rels = self.run("MATCH ()-[r]->() RETURN count(r) AS c")[0]["c"]
        print(f"Done. Graph has {nodes} nodes and {rels} relationships.")


def main():
    config = read_config(find_file("config.txt"))
    builder = KGBuilder(
        config["URI"], config["USERNAME"], config["PASSWORD"], config.get("DATABASE")
    )
    try:
        builder.connect()
        builder.build()
        builder.summary()
    finally:
        builder.close()


if __name__ == "__main__":
    try:
        main()
    except (ConnectionError, ServiceUnavailable) as exc:
        sys.exit(f"Connection failed: {exc}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise
