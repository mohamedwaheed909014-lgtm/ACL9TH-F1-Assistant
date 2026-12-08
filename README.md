# Formula 1 race desk

A Streamlit assistant for the ACL9TH Formula 1 project. Ask about historical races against the Milestone 2 Neo4j graph, compare two local language models side by side, or score a pre-race driver entry with the reproduced Milestone 1 podium model.

[Project documentation](PROJECT_DOCUMENTATION.md) · [Evaluation report](REPORT.md) · [Two-rater worksheet](evaluation/results/qualitative.csv) · [Frozen model and parity measurements](artifacts) · [Reproducible test sets](evaluation)

## Run on Windows

Use Python 3.11, a running Neo4j 5.x database and Ollama. Run the commands from the repository root. The Python commands below work in PowerShell without activating the virtual environment.

```powershell
git clone --branch Milestone3 --single-branch https://github.com/Magdy2004/ACL9TH-F1-Assistant.git
cd ACL9TH-F1-Assistant
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.prepare_data
Copy-Item config.example.txt config.txt
notepad config.txt
```

Enter the URI, username, password and database for your own Neo4j instance. Use an existing populated MS2 graph or load the verified CSVs into a separate empty database with the supplied builder. It merges by the original IDs. The complete snapshot contains 51,113 nodes and 163,510 relationships. No graph extension is required. Local configuration and turn logs are excluded from Git.

For Aura, copy the full `NEO4J_URI` from your downloaded instance credentials into the `URI` setting. The loader and chat try the Neo4j driver first. If Aura routing fails, they use the same credentials with Aura’s HTTPS Query API on port 443. A successful import ends with the node and relationship counts.

```powershell
.\.venv\Scripts\python.exe graph/Create_kg.py
ollama pull qwen2.5:0.5b
ollama pull smollm2:360m
ollama pull gemma3:270m
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Ollama Desktop normally starts its server. If you installed the CLI alone, run `ollama serve` in another terminal. Set `OLLAMA_URL` to use another Ollama host. An offline model displays “API connection error” and a direct reading of the retrieved facts. A disconnected Neo4j instance has a separate graph-connection message.

If you already have the course ZIP, use `python -m scripts.prepare_data --zip "path/to/formula1_dataset.zip"`. The importer checks all 11 required CSV hashes against the course snapshot. If you keep the CSVs elsewhere, set `F1_DATA` to their directory. On Linux or macOS, use `python3.11 -m venv .venv`, `.venv/bin/python` for the commands above and `cp config.example.txt config.txt`.

## Try a complete session

In Chat, **Compare → Two models** runs the same question through two different models.
Choose **Zero-shot vs few-shot** to run one model twice on the same retrieved rows. The few-shot prompt adds a worked example. Each turn shows both answers, the exact system prompts and, when both calls succeed, the original replies' evidence checks, token counts and response times. The evaluation report compares the styles across the full test set.

1. Ask **Who won the 2019 German Grand Prix?** The race podium comes from Neo4j. Expand the retrieval trace for its Cypher, parameters and original rows.
2. Ask **Where was the 2019 German Grand Prix held?** The venue trace displays the race-to-circuit drawing, the node and edge tables, and the relationship statement.
3. Ask **How many points did Lewis Hamilton score in 2019?** Then enter **And in 2020?**, followed by **What about Norris?** The sidebar exposes the cached driver and season.
4. Ask **How many points did Schumacher score in 2003?** Choose a full name from the clarification. Questions about weather, salaries, tyre compounds, football or other unsupported subjects receive a refusal. A supported question without matching rows has its own no-data response.
5. Ask **Predict Norris at the 2024 Miami Grand Prix, grid 5**. Edit any of the ten inputs and press **Predict**. For a purely manual scenario, open Prediction and leave the driver and edition unselected.

## Model and data

The source is the team's [Milestone 1 notebook](https://github.com/Magdy2004/ACL_9th/blob/main/ACL_FINAL.ipynb) and its [1950–2024 Formula 1 data](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020). The notebook saved example predictions and metrics but did not serialize its weights. We reproduced its selected network once offline. The app loads `artifacts/podium.json`, which contains the frozen dense layers, imputer, scaler, feature order, ranges and 100 training-background rows. The saved weights reproduce the notebook's two Leclerc examples at its published precision. The model class uses the original 0.37 threshold. The complete probability is compared to the threshold before display rounding.

The prediction cutoff is after qualifying, before the race. One historical row represents one driver and race. As in MS1, shared results are collapsed by lowest finishing order, then lowest result ID. Pre-race inputs use the following definitions.

| Inputs | Computation and form units |
|---|---|
| Grid and qualifying position | Enter whole positions. Grid 0 is a pit-lane start and goes through the original imputer. |
| Q1 gap | Percent slower than the fastest Q1 lap in that race, calculated as 100 × (driver time / fastest time − 1). |
| Driver and constructor podium rates | Earlier podiums plus ten times the historical field-wide rate, divided by earlier entries plus ten. The initial field prior is 0.15. |
| Driver and constructor points shares | Previous round's championship standings divided by its leader's points. Season openers and confirmed debuts start at zero under the notebook rules. These standings come from CSVs. GP points reported in chat come from graph Result nodes. |
| Circuit front-row conversion | Earlier podium rate for P1/P2 starters at the circuit, shrunk toward the all-circuit front-row rate with ten pseudo-starts. The initial prior is 0.70. |
| Driver and constructor circuit lift | Earlier circuit podium rate, shrunk toward that entity's earlier overall rate with five pseudo-visits, minus the overall rate. |

The historical features for every entrant on a date are computed before that date's results enter the accumulators. Driver, constructor, circuit and race identities select the applicable pre-race features. Final position, laps, pit events and current-race points are excluded from the input vector. The actual finish appears separately as a historical reference after scoring. Graph facts accompanying a prediction have a strict `r.date < date($before)` cutoff.

Each numerical field checks the observed MS1 snapshot range. Its help text gives the units, limits and pre-fill source. A missing historical measurement uses the fitted training median. An empty or invalid manual entry produces a field-specific error. Gray fields were populated automatically. Live SHAP uses probability-space output and the original independent 100-row training background, with seed 42. One SHAP percentage point means a change of 0.01 in estimated probability.

## Graph and language models

Season points and season leaders use the final round's driver or constructor standings. These totals include Sprint points and championship adjustments. For a range of seasons the query counts each season's final total once. The retrieval trace shows the standings values passed to Neo4j. Wins, podiums, single-Grand-Prix questions and explicit GP-only points come from the Milestone 2 graph. For example, Lewis Hamilton scored 223 championship points in 2024, 207 points in Grands Prix, and 12 in the Abu Dhabi Grand Prix. Existing databases can use the updated queries immediately. The evaluation includes both championship and explicit GP-only questions.

The sidebar cache is per session. A follow-up can replace only the season or driver. An unsupported turn preserves the last in-domain context. Clarifications, empty results and messages are retained in the thread. An evidence check substitutes a direct reading if a response invents a detectable number or F1 name, omits an answer, or fails the prediction explanation checks. The original model wording is available in an expander when the check intervenes. Logs in `logs/turns.jsonl` record each turn, its evidence and query, plus per-model prompts, responses, latency and token counts when a call is made.

## Reproduce the experiments

The repository includes the measured report. Open **REPORT.md** in GitHub to render the architecture diagram. The evaluated set contains 65 standalone questions (five per label across 11 graph query families, prediction and unsupported questions), additional multi-turn scenarios and five driver/race explanations spanning both predicted classes. The qualitative sheet selects four different cases per graph intent and model. Two human raters fill the worksheet independently using the report's rubric.

With data, Neo4j and all three Ollama models ready, run the following from the project root using the same environment. The first evaluation run downloads the neural intent encoder. CPU-only PyTorch is sufficient.

```text
python -m pip install -r requirements-eval.txt
python -m evaluation.prepare
python -m evaluation.compare qwen2.5:0.5b
python -m evaluation.compare smollm2:360m
python -m evaluation.compare gemma3:270m
python -m evaluation.report
python -m unittest tests.test_core
python -m unittest tests.ui_smoke
```

The report command prints each qualitative item and generates an unscored CSV. If the worksheet already contains human ratings or notes, it preserves them. The UI smoke test uses the real Neo4j graph and deliberately simulates an unavailable Ollama endpoint. Three GitHub Actions workflows capture model reproduction, application checks and the model comparison. Offline training is only needed to re-create weights, using `python -m scripts.reproduce` in the TensorFlow environment pinned in `.github/workflows/model.yml`.

## Project map

| Area | Entry points |
|---|---|
| Intent and entities | `f1/language.py`, `f1/entities.py`, `evaluation/cases.json` |
| Retrieval and prediction | `f1/queries.py`, `f1/features.py`, `f1/podium.py`, `f1/prediction_flow.py` |
| Language models and experiments | `f1/llm.py`, `evaluation/compare.py`, `evaluation/report.py` |
| Session and interface | `f1/assistant.py`, `app.py`, `tests/ui_smoke.py` |
