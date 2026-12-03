"""Run after loading an isolated Neo4j graph. Ollama is deliberately offline."""
import os
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

class InterfaceTest(unittest.TestCase):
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
