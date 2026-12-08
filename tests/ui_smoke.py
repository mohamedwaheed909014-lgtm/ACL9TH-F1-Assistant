"""Run after loading an isolated Neo4j graph. Ollama is deliberately offline."""
import json
import os
import socket
import unittest
from pathlib import Path
from unittest.mock import patch
from neo4j import GraphDatabase
from streamlit.testing.v1 import AppTest

class InterfaceTest(unittest.TestCase):
    def test_prompt_styles_share_evidence_and_keep_original_scores(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        rows = [{"Driver": "Lewis Hamilton", "Points": 223, "Wins": 2, "Podiums": 5}]
        with (patch("f1.assistant.run_query", return_value=rows) as query,
              patch("f1.llm.log_turn") as log, patch("f1.llm.urllib.request.urlopen") as request):
            request.return_value.__enter__.return_value.read.side_effect = [
                json.dumps({"message": {"content": words}, "prompt_eval_count": tokens, "eval_count": 12})
                for words, tokens in [("Lewis Hamilton scored 999 points.", 100),
                                      ("Lewis Hamilton scored 223 points with 2 wins and 5 podiums.", 145)]
            ]
            at = AppTest.from_file(str(script), default_timeout=60).run()
            at.radio[0].set_value("Zero-shot vs few-shot").run()
            at.selectbox(key="prompt_model").set_value("smollm2:360m").run()
            at.chat_input[0].set_value("How many points did Lewis Hamilton score in 2024?").run()
            self.assertFalse(at.exception)
            query.assert_called_once()
            sent = [json.loads(call.args[0].data) for call in request.call_args_list]
            self.assertEqual([run["model"] for run in sent], ["smollm2:360m"] * 2)
            zero, few = [run["messages"] for run in sent]
            self.assertEqual(zero[1], few[1])
            from f1.llm import GOLD_EXAMPLE
            self.assertEqual(few[0]["content"], zero[0]["content"] + "\n" + GOLD_EXAMPLE)
            self.assertEqual([r["style"] for r in log.call_args.args[2]["answers"]], ["zero", "few"])
            self.assertEqual(at.table[0].value.loc["Unsupported names or numbers detected"].tolist(), ["Yes", "No"])
            self.assertTrue(any(e.label == "Original model wording (unverified)" for e in at.expander))
            at.radio[0].set_value("Two models").run()
            self.assertEqual(len(at.table), 1)
            self.assertEqual(request.call_count, 2)

            at.radio[0].set_value("Zero-shot vs few-shot").run()
            request.side_effect = OSError("offline")
            at.chat_input[0].set_value("And in 2019?").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.table), 1)
            self.assertEqual(sum(c.value == "API connection error" for c in at.caption), 2)

    def test_new_chat_drops_follow_up_context(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        with patch("f1.llm.log_turn"), patch("f1.assistant.run_query", return_value=[]) as query:
            at = AppTest.from_file(str(script), default_timeout=60).run()
            at.chat_input[0].set_value("How many points did Lewis Hamilton score?").run()
            at.chat_input[0].set_value("2019").run()
            self.assertEqual(query.call_args.args[2], {"driver": 1, "start": 2019, "end": 2019,
                                                       "standings": {"2019": 413}})
            previous_id = at.session_state["sid"]

            next(b for b in at.sidebar.button if b.label == "New chat").click().run()
            self.assertFalse(at.exception)
            self.assertFalse(at.chat_message)
            self.assertEqual(at.session_state["dialog"], {})
            self.assertNotEqual(previous_id, at.session_state["sid"])
            at.chat_input[0].set_value("And in 2020?").run()
            self.assertEqual(query.call_count, 1)
            self.assertEqual(len(at.session_state["chat"]), 1)

            at.chat_input[0].set_value("Predict Norris at the 2024 Miami Grand Prix, grid 5").run()
            self.assertEqual(at.text_input(key="v_grid").value, "5")
            next(b for b in at.sidebar.button if b.label == "New chat").click().run()
            self.assertEqual(at.session_state["view"], "Chat")
            next(b for b in at.sidebar.button if b.label == "Prediction").click().run()
            self.assertFalse(at.exception)
            self.assertIsNone(at.session_state["chosen_driver"])
            self.assertIsNone(at.session_state["chosen_race"])
            self.assertEqual(at.session_state["pred_question"], "")
            self.assertEqual(at.session_state["origin"]["grid"], "Training median")

    def test_dns_failure_in_chat_and_prediction(self):
        script=Path(__file__).resolve().parents[1]/"app.py"
        original_lookup=socket.getaddrinfo

        def lookup(host, port, *args, **kwargs):
            if host=="race-desk.invalid":
                raise socket.gaierror(socket.EAI_NONAME,"Unknown database host")
            return original_lookup(host, port, *args, **kwargs)

        with (
            GraphDatabase.driver("neo4j+s://race-desk.invalid", auth=None, max_transaction_retry_time=0) as driver,
            patch("f1.queries.Graph.session",side_effect=driver.session),
            patch("socket.getaddrinfo",side_effect=lookup),
            patch.dict(os.environ,OLLAMA_URL="http://127.0.0.1:1"),
        ):
            at=AppTest.from_file(str(script),default_timeout=120).run()
            at.chat_input[0].set_value("Who won the 2019 German Grand Prix?").run()
            self.assertFalse(at.exception)
            turn=at.session_state["chat"][-1]
            self.assertEqual(turn["kind"],"graph_error")
            self.assertIn("hostname",turn["answer"])
            self.assertEqual(turn["rows"],[])
            at.chat_input[0].set_value("Predict Norris at the 2024 Miami Grand Prix, grid 5").run()
            next(b for b in at.button if b.label=="Predict").click().run()
            self.assertFalse(at.exception)
            result,packet,_,actual,contextual=at.session_state["score"]
            self.assertAlmostEqual(result["probability"],.15723,places=4)
            self.assertEqual(actual,"P1")
            self.assertFalse(contextual)
            self.assertEqual(packet["historical_rows"],[])

    def test_chat_prediction_and_invalid_form(self):
        os.environ["OLLAMA_URL"]="http://127.0.0.1:1"
        script=Path(__file__).resolve().parents[1]/"app.py"
        at=AppTest.from_file(str(script),default_timeout=120).run()
        self.assertFalse(at.exception)
        at.chat_input[0].set_value("Who won the 2019 German Grand Prix?").run()
        self.assertFalse(at.exception)
        turn=at.session_state["chat"][-1]
        self.assertEqual(turn["rows"][0]["Driver"],"Max Verstappen")
        self.assertEqual(len(turn["answers"]),2)
        self.assertTrue(all(r["error"]=="API connection error" for r in turn["answers"]))
        at.chat_input[0].set_value("Predict Norris at the 2024 Miami Grand Prix, grid 5").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["view"],"Prediction")
        self.assertEqual(at.text_input(key="v_grid").value,"5")
        next(b for b in at.button if b.label=="Predict").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[2].value,"P1")
        at.text_input(key="v_grid").set_value("-5")
        next(b for b in at.button if b.label=="Predict").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.error)
        self.assertFalse(at.metric)

if __name__=="__main__":
    unittest.main()
