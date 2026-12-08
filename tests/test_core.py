import json
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from f1.assistant import route
from f1.entities import Catalog
from f1.features import FEATURES, feature_table
from f1.language import rules
from f1.podium import Podium
from f1.prediction_flow import prefill,explicit_features,explanation_packet

class RegressionTests(unittest.TestCase):
    def test_retirement_routing_and_signed_shap(self):
        from f1.grounding import verified_effects
        entry = self.table.query("year == 2024 and driverId == 1 and name == 'Australian Grand Prix'").iloc[0]
        self.assertEqual(entry.historical_finish, "Retired (Engine)")
        self.assertEqual(route("Where can I buy tickets for the 2024 Abu Dhabi Grand Prix?", {}, self.catalog)["kind"], "refusal")
        state = {"intent": "driver_season", "slots": {"driver": 1, "year": 2019}}
        self.assertEqual(route("How many points did Batman score in 2020?", state, self.catalog)["kind"], "clarify")
        self.assertNotIn("driver", state["slots"])
        packet = {"strongest_pp": {"Grid position": 34.0037}}
        self.assertFalse(verified_effects(packet, "Grid position lowered the estimate by 34 percentage points."))
        self.assertFalse(verified_effects(packet, "Grid position raised the estimate by 3 percentage points."))
        self.assertEqual(verified_effects(packet, "Grid position raised the estimate by 34 percentage points."), {"Grid position"})
    @classmethod
    def setUpClass(cls):
        cls.catalog=Catalog()
        cls.table=feature_table()
        cls.model=Podium()

    def test_held_out_set_and_labels(self):
        cases=json.loads(Path("evaluation/cases.json").read_text(encoding="utf8"))
        self.assertGreaterEqual(len(cases),50)
        self.assertEqual(len({c['question'] for c in cases}),len(cases))
        for case in cases:
            with self.subTest(case=case["id"]):
                slots,amb=self.catalog.extract(case["question"])
                self.assertEqual(rules(case["question"],{**dict.fromkeys(amb,True),**slots}),case["intent"])

    def test_m1_parity(self):
        table=self.table
        self.assertEqual(len(table),26668)
        self.assertEqual(len(table[table.year.between(1980,2019)]),16693)
        row=table[(table.driverId==844)&(table.name=="Bahrain Grand Prix")&(table.year==2022)][list(FEATURES)].to_numpy()
        self.assertAlmostEqual(float(self.model.probabilities(row)[0]),.715,delta=.0005)
        row[:,1:3]=np.nan
        self.assertAlmostEqual(float(self.model.probabilities(row)[0]),.430,delta=.0005)

    def test_chat_prefill_and_validation(self):
        slots,_=self.catalog.extract("Predict Norris at Miami in 2024, grid 8")
        inputs,sources,race,row=prefill(self.table,self.model,slots,self.catalog,explicit_features("grid 8"))
        self.assertEqual((inputs["grid"],sources["grid"]),(8.0,"Entered in chat"))
        self.assertEqual((race[4],int(row.positionOrder)),("2024-05-05",1))
        for v in ("",None,-1,2.5,100,float("nan"),float("inf")):
            with self.subTest(v=v),self.assertRaises(ValueError):
                self.model.validate({**inputs,"grid":v})
        self.model.validate({**inputs,"grid":0})
        with self.assertRaises(ValueError):
            self.model.validate({"grid":1})

    def test_followups_and_clarification(self):
        def query(graph,label,params):
            return [] if params.get("race_id")==-1 or (label=="fastest_stop" and params.get("race_id",10000)<500) else [{"fact":1}]
        with patch("f1.assistant.run_query",side_effect=query):
            for dialogue in json.loads(Path("evaluation/dialogues.json").read_text()):
                state={}
                for step in dialogue:
                    with self.subTest(message=step["q"]):
                        result=route(step["q"],state,self.catalog)
                        self.assertEqual(result["kind"],step["kind"])
                        self.assertEqual(result["intent"],step["intent"])
                        for key,v in step["slots"].items():
                            self.assertEqual(state["slots"].get(key),v)

    def test_explicit_metric_replaces_prior_track_record(self):
        state={}
        with patch("f1.assistant.run_query",return_value=[{"Wins":1}]):
            route("wins for Lewis Hamilton at Silverstone before 2020",state,self.catalog)
            result=route("How many points did he score in 2019?",state,self.catalog)
        self.assertEqual(result["intent"],"driver_season")
        self.assertEqual(result["params"],{"start":2019,"end":2019,"driver":1,"standings":{"2019":413}})

    def test_points_at_a_grand_prix(self):
        with patch("f1.assistant.run_query", return_value=[]):
            for questions in [
                ["How many points did Lewis Hamilton score at the 2024 Abu Dhabi Grand Prix?"],
                ["How many points did Lewis Hamilton score?", "2024 abu dhabi grand prix"],
                ["How many points did Lewis Hamilton score at Yas Marina?", "2024"],
                ["How many points did Schumacher score at the 2024 Abu Dhabi Grand Prix?", "Lewis Hamilton"],
            ]:
                state = {}
                with self.subTest(questions=questions):
                    for question in questions:
                        result = route(question, state, self.catalog)
                    self.assertEqual(result["template"], "driver_race_points")
                    self.assertEqual(result["params"], {"driver": 1, "race_id": 1144})
                    self.assertIn("raceId:$race_id", result["cypher"])
            season = route("How many points did he score in 2024?", state, self.catalog)
            self.assertEqual(season["template"], "driver_season")
            self.assertEqual(season["params"], {"driver": 1, "start": 2024, "end": 2024, "standings":{"2024":223}})
            self.assertNotIn("event", season["entities"])
            other_year = route("And in 2023?", state, self.catalog)
            self.assertEqual(other_year["template"], "driver_season")

    def test_season_points_scope_and_followups(self):
        state = {}
        with patch("f1.assistant.run_query", return_value=[]):
            def ask(question):
                return route(question, state, self.catalog)

            self.assertEqual(ask("How many points did Lewis Hamilton score including sprint points?")["kind"], "clarify")
            self.assertEqual(ask("2024")["params"]["standings"], {"2024": 223})
            self.assertIsNone(ask("How many points did he score without Sprints in 2024?")["params"]["standings"])
            self.assertIsNone(ask("And in 2023?")["params"]["standings"])
            self.assertEqual(ask("Lewis Hamilton's points across 2023 and 2024?")["params"]["standings"],
                             {"2023": 234, "2024": 223})
            self.assertEqual(ask("What did Mercedes score in 2024 including Sprints?")["params"]["standings"],
                             {"2024": 468})
            self.assertEqual(ask("Who scored the most points in 2024?")["params"]["standings"]["830"], 437)
            self.assertIsNone(ask("Who led Grand Prix points in 2024?")["params"]["standings"])

    def test_period_names_and_ambiguous_opponent(self):
        slots,ambiguities=self.catalog.extract("Compare Lewis Hamilton vs Schumacher between 2019–2020")
        self.assertEqual((slots["start"],slots["end"]),(2019,2020))
        self.assertEqual(slots["driver"],1)
        self.assertIn(30,ambiguities["other"])
        state={}
        with patch("f1.assistant.run_query",return_value=[{"Shared_races":0}]):
            result=route("Compare Lewis Hamilton vs Schumacher in 2012",state,self.catalog)
            self.assertEqual(result["kind"],"clarify")
            result=route("Michael Schumacher",state,self.catalog)
        self.assertEqual((result["params"]["driver"],result["params"]["other"]),(1,30))

    def test_graph_cutoff_and_postrace_isolation(self):
        slots={"event":"Miami Grand Prix","year":2024,"driver":846}
        inputs,_,race,row=prefill(self.table,self.model,slots,self.catalog,{})
        result={"probability":.3,"class":"No podium","threshold":.37,"baseline":.2,
                "contributions_pp":{"Grid position":12,"Qualifying position":-2}}
        with patch("f1.prediction_flow.run_query",return_value=[]) as query:
            packet=explanation_packet("Explain",slots,race,row,inputs,result,object())
            self.assertEqual(query.call_count,2)
            for call in query.call_args_list:
                self.assertEqual(call.args[2]["before"],"2024-05-05")
        self.assertNotIn("positionOrder",str(packet))
        self.assertEqual(set(packet["features"]),set(FEATURES.values()))

    def test_grounding_guard_preserves_the_original_reply(self):
        from f1.grounding import reviewed
        packet={"intent":"driver_season","question":"Norris in 2020?","entities":{"driver":"Lando Norris"},
                "scope":"Grand Prix points.","rows":[{"Driver":"Lando Norris","Points":97}]}
        answer=reviewed({"answer":"Lando Norris scored 999 points.","error":None},packet,self.catalog)
        self.assertEqual(answer["review"],"evidence wording")
        self.assertNotIn("999",answer["answer"])
        self.assertIn("999",answer["raw_answer"])

    def test_unsupported_pit_stat_preserves_cache(self):
        state={"intent":"race_podium","slots":{"year":2019}}
        result=route("How many pit stops at Monza in 2021?",state,self.catalog)
        self.assertEqual(result["kind"],"refusal")
        self.assertNotIn("cypher",result)
        self.assertEqual(state["slots"],{"year":2019})

    def test_embedding_abstention_asks_for_rephrasing(self):
        state={}
        def uncertain(question, slots):
            return "clarify"
        result=route("Who took the chequered flag?",state,self.catalog,classifier=uncertain)
        self.assertEqual(result["kind"],"clarify")
        self.assertNotIn("cypher",result)

if __name__=="__main__":
    unittest.main()
