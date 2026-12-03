"""Replay the full retrieval suite against Neo4j and its independent gold rows."""
import json
import unittest
from pathlib import Path
from f1.assistant import route
from f1.entities import Catalog
from f1.queries import Graph, TEMPLATES

class GraphIntegration(unittest.TestCase):
    def test_fifty_facts_and_twelve_context_turns(self):
        catalog,graph=Catalog(),Graph()
        try:
            for case in json.loads(Path("evaluation/results/gold.json").read_text(encoding="utf8")):
                p=case["packet"]
                if p["intent"] not in TEMPLATES:
                    continue
                with self.subTest(id=case["id"]):
                    result=route(p["question"],{},catalog,graph)
                    self.assertEqual(result["intent"],p["intent"])
                    self.assertEqual(result.get("rows"),p["rows"])
            for dialogue in json.loads(Path("evaluation/dialogues.json").read_text(encoding="utf8")):
                state={}
                for step in dialogue:
                    with self.subTest(question=step["q"]):
                        r=route(step["q"],state,catalog,graph)
                        self.assertEqual((r["kind"],r["intent"]),(step["kind"],step["intent"]))
                        for k,v in step["slots"].items():
                            self.assertEqual(state["slots"].get(k),v)
        finally:
            graph.driver.close()
