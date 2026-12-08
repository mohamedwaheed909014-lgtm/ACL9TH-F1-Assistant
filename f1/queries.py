"""Fixed read-only queries. Values always travel as Neo4j parameters."""
from dataclasses import dataclass
from neo4j.exceptions import ServiceUnavailable
from graph.aura import AuraQueryAPI


@dataclass(frozen=True)
class Template:
    slots: tuple
    scope: str
    query: str


PERIOD = "r.year >= $start AND r.year <= $end"
NAME = "d.forename + ' ' + d.surname"
TEMPLATES = {
    "driver_race_points": Template(("driver", "event", "year"), "Driver points for this Grand Prix only. Sprint points excluded.", f"""
MATCH (d:Driver {{driverId:$driver}})<-[:BY_DRIVER]-(z:Result)-[:FOR_RACE]->(r:Race {{raceId:$race_id}})
RETURN {NAME} AS Driver, r.name AS Race, r.year AS Year, sum(z.points) AS Points LIMIT 1"""),
    "driver_season": Template(("driver", "period"), "Grand Prix points, wins and podiums. Sprint results excluded.", f"""
MATCH (d:Driver {{driverId:$driver}})<-[:BY_DRIVER]-(z:Result)-[:FOR_RACE]->(r:Race)
WHERE {PERIOD}
RETURN {NAME} AS Driver, sum(z.points) AS Points,
 count(DISTINCT CASE WHEN z.position=1 THEN r END) AS Wins,
 count(DISTINCT CASE WHEN z.position IN [1,2,3] THEN r END) AS Podiums LIMIT 1"""),
    "driver_circuit": Template(("driver", "circuit"), "Grand Prix entries at this circuit in the selected period.", f"""
MATCH (d:Driver {{driverId:$driver}})<-[:BY_DRIVER]-(z:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId:$circuit}})
WHERE {PERIOD} AND ($before IS NULL OR r.date < date($before))
RETURN {NAME} AS Driver, c.circuit_name AS Circuit, count(DISTINCT r) AS Race_entries,
 count(DISTINCT CASE WHEN z.position=1 THEN r END) AS Wins,
 count(DISTINCT CASE WHEN z.position IN [1,2,3] THEN r END) AS Podiums LIMIT 1"""),
    "team_points": Template(("team","period"), "Grand Prix results for this constructor. Excludes sprint points and championship adjustments.", f"""
MATCH (t:Constructor {{constructorId:$team}})<-[:FOR_CONSTRUCTOR]-(z:Result)-[:FOR_RACE]->(r:Race)
WHERE {PERIOD}
RETURN t.constructor_name AS Constructor, sum(z.points) AS Points,
 count(DISTINCT CASE WHEN z.position=1 THEN r END) AS Wins LIMIT 1"""),
    "reliability": Template(("team","period"), "Share of Grand Prix entries with status Finished or a +laps status.", f"""
MATCH (t:Constructor {{constructorId:$team}})<-[:FOR_CONSTRUCTOR]-(z:Result)-[:FOR_RACE]->(r:Race),
      (z)-[:HAS_STATUS]->(s:Status)
WHERE {PERIOD} AND ($before IS NULL OR r.date < date($before))
WITH t,count(z) AS entries,sum(CASE WHEN s.status='Finished' OR s.status STARTS WITH '+' THEN 1 ELSE 0 END) AS classified
RETURN t.constructor_name AS Constructor, entries AS Entries, classified AS Classified,
 round(toFloat(classified)/entries,4) AS Reliability LIMIT 1"""),
    "head_to_head": Template(("driver","other"), "Shared Grands Prix for the same constructor. Lower positionOrder finishes ahead. Shared drives use each driver's best order.", f"""
MATCH (a:Driver {{driverId:$driver}})<-[:BY_DRIVER]-(x:Result)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(y:Result)-[:BY_DRIVER]->(b:Driver {{driverId:$other}}),
      (x)-[:FOR_CONSTRUCTOR]->(t:Constructor)<-[:FOR_CONSTRUCTOR]-(y)
WHERE {PERIOD} AND ($team IS NULL OR t.constructorId=$team)
WITH a,b,t,r,min(x.positionOrder) AS pa,min(y.positionOrder) AS pb
RETURN a.forename+' '+a.surname AS Driver_A,b.forename+' '+b.surname AS Driver_B,
 t.constructor_name AS Constructor,count(*) AS Shared_races,
 sum(CASE WHEN pa<pb THEN 1 ELSE 0 END) AS A_ahead,
 sum(CASE WHEN pb<pa THEN 1 ELSE 0 END) AS B_ahead ORDER BY Shared_races DESC, Constructor LIMIT 10"""),
    "race_podium": Template(("event","year"), "Official Grand Prix finishing positions 1 through 3.", """
MATCH (r:Race {raceId:$race_id})<-[:FOR_RACE]-(z:Result)-[:BY_DRIVER]->(d:Driver)
WHERE z.position IN [1,2,3]
RETURN r.name AS Race,r.year AS Year,z.position AS Place,d.forename+' '+d.surname AS Driver
ORDER BY Place, Driver LIMIT 6"""),
    "race_venue": Template(("event","year"), "Venue recorded for this Grand Prix edition.", """
MATCH (r:Race {raceId:$race_id})-[:AT_CIRCUIT]->(c:Circuit)
RETURN r.name AS Race,r.year AS Year,c.circuit_name AS Circuit,c.circuit_loc AS City,
 c.circuit_country AS Country,r.raceId AS Race_ID,c.circuitId AS Circuit_ID LIMIT 1"""),
    "grid_gains": Template(("event","year"), "Greatest gain from a numbered grid slot to a classified finishing position. Ties are included, up to ten drivers.", """
MATCH (r:Race {raceId:$race_id})<-[:FOR_RACE]-(z:Result)-[:BY_DRIVER]->(d:Driver)
WHERE z.grid>0 AND z.position IS NOT NULL
WITH r,collect({driver:d.forename+' '+d.surname,grid:z.grid,finish:z.position,gain:z.grid-z.position}) AS records,
 max(z.grid-z.position) AS best
UNWIND records AS row WITH r,row,best WHERE row.gain=best
RETURN r.name AS Race,r.year AS Year,row.driver AS Driver,row.grid AS Grid,row.finish AS Finish,best AS Places_gained
ORDER BY Driver LIMIT 10"""),
    "fastest_stop": Template(("event","year"), "Shortest recorded pit-stop duration in milliseconds for this Grand Prix. Includes ties, up to ten records.", """
MATCH (r:Race {raceId:$race_id})<-[:FOR_RACE]-(p:PitStop)
WHERE p.milliseconds > 0
WITH r,min(p.milliseconds) AS best
MATCH (r)<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver) WHERE p.milliseconds=best
RETURN r.name AS Race,r.year AS Year,d.forename+' '+d.surname AS Driver,p.lap AS Lap,best AS Milliseconds
ORDER BY Driver,Lap LIMIT 10"""),
    "season_leader": Template(("year",), "Highest sum of Grand Prix points in one season. Sprints, dropped scores and title adjustments excluded.", """
MATCH (s:Season {year:$year})<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(z:Result)-[:BY_DRIVER]->(d:Driver)
WITH d,sum(z.points) AS points
WITH max(points) AS best,collect({driver:d.forename+' '+d.surname,points:points}) AS field
UNWIND field AS row WITH best,row WHERE row.points=best
RETURN row.driver AS Driver,best AS GP_points ORDER BY Driver LIMIT 10"""),
}


class GraphAddressError(ConnectionError):
    """The driver could not resolve a configured Neo4j hostname."""


def run_query(graph, intent, params):
    template = TEMPLATES[intent]
    try:
        if isinstance(graph, Graph) and graph.using_https:
            return graph.aura.run(template.query, params, read_only=True)
        with graph.session() as session:
            return session.execute_read(lambda tx: [dict(row) for row in tx.run(template.query, params)])
    except ServiceUnavailable:
        if not isinstance(graph, Graph) or not graph.aura:
            raise
        rows = graph.aura.run(template.query, params, read_only=True)
        graph.using_https = True
        return rows
    except ValueError as exc:
        # Neo4j 5 wraps getaddrinfo's OSError in a plain ValueError.
        if str(exc).startswith("Cannot resolve address ") and isinstance(exc.__cause__, OSError):
            raise GraphAddressError(
                "Neo4j could not resolve the database hostname. Check the connection URI "
                "in config.txt and your network connection, then retry. "
                "If you edit config.txt, restart Streamlit."
            ) from exc
        raise


class Graph:
    def __init__(self, config="config.txt"):
        from neo4j import GraphDatabase
        from graph.Create_kg import read_config
        conf = read_config(config)
        self.driver = GraphDatabase.driver(conf["URI"], auth=(conf["USERNAME"],conf["PASSWORD"]),
                                           connection_timeout=8, max_transaction_retry_time=5)
        self.database = conf.get("DATABASE")
        self.aura = AuraQueryAPI.for_uri(conf["URI"], conf["USERNAME"], conf["PASSWORD"], self.database)
        self.using_https = False

    def session(self):
        return self.driver.session(database=self.database)
