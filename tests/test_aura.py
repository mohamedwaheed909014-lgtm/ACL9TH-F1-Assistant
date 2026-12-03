import os
import unittest
from datetime import date
from unittest.mock import Mock, patch

from neo4j.exceptions import ServiceUnavailable

from f1.queries import Graph, run_query
from graph.Create_kg import KGBuilder
from graph.aura import AuraQueryAPI


class AuraTransportTest(unittest.TestCase):
    def setUp(self):
        self.uri = "neo4j+s://test.databases.neo4j.io"
        self.api = AuraQueryAPI.for_uri(self.uri, "user", "local-test", "neo4j")

    @patch("graph.aura.requests.post")
    def test_import_falls_back_and_preserves_date_parameters(self, post):
        response = Mock(status_code=202)
        response.json.return_value = {"data": {"fields": [], "values": []}, "bookmarks": ["b1"]}
        post.return_value = response
        builder = KGBuilder(self.uri, "user", "local-test", "neo4j")
        self.addCleanup(builder.close)
        with patch.object(builder.driver, "verify_connectivity", side_effect=ServiceUnavailable()):
            builder.connect()
        builder.load_nodes("Race", "raceId", [{"id": 1, "props": {"date": date(2024, 5, 5)}}])
        body = post.call_args.kwargs["json"]
        row = body["parameters"]["rows"]["_value"][0]["_value"]
        self.assertEqual(row["props"]["_value"]["date"], {"$type": "Date", "_value": "2024-05-05"})
        self.assertEqual(body["accessMode"], "Write")
        builder.run("RETURN 1")
        self.assertEqual(post.call_args.kwargs["json"]["bookmarks"], ["b1"])

    @patch("graph.aura.requests.post")
    def test_chat_uses_https_after_routing_failure(self, post):
        graph = Graph.__new__(Graph)
        graph.aura, graph.using_https = self.api, False
        response = Mock(status_code=202)
        response.json.return_value = {"data": {"fields": ["Driver"], "values": [["Max Verstappen"]]}}
        post.return_value = response
        with patch.object(graph, "session", side_effect=ServiceUnavailable()) as session:
            for _ in range(2):
                self.assertEqual(run_query(graph, "race_podium", {"race_id": 1019}), [{"Driver": "Max Verstappen"}])
        session.assert_called_once()
        self.assertEqual(post.call_args.kwargs["json"]["accessMode"], "Read")
        response.json.return_value = {"errors": [{"code": "Neo.ClientError.Security.Unauthorized", "message": "Login failed"}]}
        with self.assertRaisesRegex(ConnectionError, "Unauthorized"):
            run_query(graph, "race_podium", {"race_id": 1019})

    @unittest.skipUnless(os.environ.get("NEO4J_TEST_QUERY_URL"), "requires an isolated Neo4j Query API")
    def test_live_query_api(self):
        self.api.url = os.environ["NEO4J_TEST_QUERY_URL"]
        result = self.api.run(
            "UNWIND $rows AS row RETURN row.date.year AS year, row.score AS score, row.grid IS NULL AS missing",
            {"rows": [{"date": date(2024, 5, 5), "score": 3.5, "grid": None}]}, read_only=True)
        self.assertEqual(result, [{"year": 2024, "score": 3.5, "missing": True}])
        self.assertEqual(self.api.run("UNWIND [] AS n CREATE (:Race {raceId: n})"), [])
