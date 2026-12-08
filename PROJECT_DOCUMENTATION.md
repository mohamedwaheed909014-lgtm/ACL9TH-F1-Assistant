# ACL9TH Formula 1 Race Desk

This is the technical and demonstration guide for the Milestone 3 Streamlit app. It answers historical Formula 1 questions and estimates one driver's chance of finishing in the top three. The historical snapshot covers 1950–2024. Use [README.md](README.md) for installation, [REPORT.md](REPORT.md) for measured results, and the [qualitative worksheet](evaluation/results/qualitative.csv) for human review.

## 1. How a question becomes an answer

```mermaid
flowchart TD
    A["Chat question"] --> B["Resolve intent and entities"]
    B --> C["Clarification or refusal"]
    B --> D["Bind Cypher parameters"]
    S["Final standings CSVs"] --> D
    D --> G["Neo4j"]
    G --> E["Retrieved rows and scope"]
    E --> L["Grounded Ollama answers"]
    B --> F["Prediction form"]
    H["Pre-race CSV features"] --> F
    F --> M["Frozen podium model and local SHAP"]
    G --> P["Pre-race graph evidence"]
    M --> X["Prediction explanation"]
    P --> X
```

For **“How many points did Lewis Hamilton score in 2024?”**, the catalogue maps Hamilton to driver ID 1 and the year to a one-season interval. The router selects `driver_season`. It supplies the driver's final standings value for 2024 as a query parameter. Neo4j matches the driver and race entries and returns **223 points, 2 Grand Prix wins and 5 Grand Prix podiums**. Each selected language model receives the same rows. Expand **Retrieved evidence** to see the entities, query, bound parameters, scope and raw results.

The scope matters. **“How many GP points did Lewis Hamilton score in 2024?”** counts race-result points and returns **207**. **“How many points did Lewis Hamilton score at the 2024 Abu Dhabi Grand Prix?”** filters by race ID 1144 and returns **12**. The 16-point difference between the first two answers is Hamilton's Sprint contribution that season. Other seasons can also involve championship adjustments. A general difference between standings and race points should not automatically be labelled as Sprint points.

## 2. Run on Windows

Use Python 3.11 and PowerShell. From the project folder containing `app.py`, create the environment once:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.prepare_data
```

The preparation script verifies the hashes of eleven source tables. The 2024 snapshot includes all 24 Grands Prix, ending with Abu Dhabi. To use the original course archive, run `scripts.prepare_data` with `--zip "C:\path\to\formula1_dataset.zip"`. Set `F1_DATA` to use a different data directory.

For a fresh checkout, copy [config.example.txt](config.example.txt) to `config.txt` and fill in `URI`, `USERNAME`, `PASSWORD` and `DATABASE`. For Aura, use the connection URI from the instance's credentials. The instance display name can differ from its hostname. The local config is ignored by Git. An existing populated MS2 graph is ready to use. For a new, empty instance, run:

```powershell
.\.venv\Scripts\python.exe graph\Create_kg.py
```

Run `ollama --version` to check whether Ollama is installed. Run `ollama list` to see which models are available locally. Install any missing models with these commands. The default local server requires no API key.

```powershell
ollama pull qwen2.5:0.5b
ollama pull smollm2:360m
ollama pull gemma3:270m
ollama list
```

For each app session, launch Streamlit from the same project folder.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Stop it with **Ctrl+C**. To update an existing checkout, run `git pull --ff-only origin Milestone3` in that folder, then restart Streamlit. The default Ollama endpoint is `http://127.0.0.1:11434`; `OLLAMA_URL` can point to another Ollama server.

## 3. Data model and retrieval

The loader preserves the MS2 graph schema. The original snapshot has 51,113 nodes and 163,510 relationships. Stable source IDs identify nodes; names and aliases help users find them.

| Source | Relationships or purpose |
|---|---|
| Race | Connects to Circuit through `AT_CIRCUIT` and Season through `IN_SEASON`. |
| Result | Links to Race, Driver, Constructor and Status through `FOR_RACE`, `BY_DRIVER`, `FOR_CONSTRUCTOR` and `HAS_STATUS`. Contains race points, grid and finishing information. |
| Qualifying | Links to Race, Driver and Constructor. Qualifying position and Q1 times also supply pre-race CSV features. |
| PitStop | Links to Race and Driver. Recorded duration in milliseconds supports fastest-stop queries. |
| Driver and constructor standings CSVs | The final round supplies championship totals. Earlier rounds supply the prediction model's pre-race points shares. Cumulative standings are never added together round by round. |

The [query library](f1/queries.py) contains fixed, parameterized Cypher. A user supplies values, such as a driver's ID or a year, while the application selects the query. Each query returns named, bounded rows.

| Query family | Example question | Evidence to inspect |
|---|---|---|
| Driver season | How many points did Lewis Hamilton score in 2024? | Championship points and GP wins/podiums for the period |
| Driver race | How many points did Lewis Hamilton score at the 2024 Abu Dhabi Grand Prix? | One driver's points, grid and classified finish for that edition |
| Driver circuit | How many wins did Lewis Hamilton take at Silverstone before 2020? | Race entries, wins and podiums at the circuit |
| Constructor season | How many points did Mercedes score in 2024? | Constructor standings and GP wins |
| Reliability | How reliable was Williams from 2014 to 2021? | Entries, classified count and ratio under the template's finished-or-lapped rule |
| Head-to-head | Did Norris or Ricciardo finish ahead more often at McLaren? | Shared races for the same constructor and the number each finished ahead |
| Race podium | Who won the 2019 German Grand Prix? | Finishing positions 1–3 and driver names |
| Race venue | Where was the 2019 German Grand Prix held? | Race, circuit, city and country; the UI also draws the race-to-circuit relationship |
| Grid gains | Who climbed most at Monza in 2021? | Starting grid, finish and places gained; the query includes ties |
| Fastest stop | Which driver had the shortest pit stop at Qatar in 2023? | Driver, lap and elapsed milliseconds |
| Season leader | Which driver earned the most points in 2024? | Highest final championship points and the driver or drivers tied on points |

## 4. Chat, session state and language models

The deployed rules normalize spelling, accents and punctuation, then match intent and entity aliases. The comparison classifier uses sentence embeddings and cosine similarity. It asks for rephrasing if the best similarity is below 0.34 or its lead over the next class is below 0.045. The report includes separate confusion matrices for the two methods.

A clarification stays in the thread. For example, start with **“How many points did Lewis Hamilton score?”**, answer **“2019”**, then ask **“And in 2020?”**. The sidebar shows which driver and year the app carries forward. An ambiguous surname such as Schumacher leads to a choice. **New chat** clears conversation and prediction context. Changing the selected model comparison affects subsequent turns.

- **Two models** sends one question and one evidence packet to two selected Ollama models. The two columns carry their model IDs.
- **Zero-shot vs few-shot** runs one model twice. Both runs have the same retrieved evidence and generation settings. The few-shot system prompt adds a worked example. Inspect the prompts, original wording, evidence checks, token counts and elapsed time for that turn.
- A supported query with zero rows receives a no-data response. An unsupported question receives a refusal. A model connection failure shows **API connection error** and a direct reading of the retrieved facts.
- The verifier can replace a generated answer with evidence wording. The original wording is available for inspection. Its checks use returned values and recognizable names; the comparison table does not establish semantic correctness on its own.

Each line in `logs/turns.jsonl` is tagged with a session ID and contains the question, routing decision, extracted entities, query and parameters, rows, and available model-call details. They are local diagnostic records. The UI's reset starts a new session ID.

## 5. Podium prediction

The model scores **one pre-race driver entry after qualifying**. A podium means an estimated finish in the top three. It does not select a Grand Prix winner from a field of drivers.

Start in **Prediction** for manual entry, or type **“Predict Norris at the 2024 Miami Grand Prix, grid 5”** in Chat. An explicit feature in the message takes priority over a historical pre-race value. Missing historical features use the stored training medians. Gray fields and field help identify pre-filled values. All fields are editable. **Predict** validates the entire row before inference; an invalid entry clears the previous score.

| Model input | Meaning at prediction time |
|---|---|
| Grid position | Whole starting slot. Zero denotes a pit-lane start and is imputed by the fitted preprocessing. |
| Qualifying position | Whole qualifying rank, which can differ from the grid after penalties. |
| Q1 gap to fastest (%) | Percentage slower than the fastest Q1 time at the event. |
| Driver past podium rate | Smoothed fraction of earlier entries that resulted in a podium. |
| Driver points share | Previous-round championship points divided by the leader's points. |
| Constructor past podium rate | Smoothed historical podium rate for the constructor. |
| Constructor points share | Previous-round constructor points divided by the leader's points. |
| Circuit front-row conversion | Smoothed podium rate for starters from P1 or P2 at the circuit. |
| Driver lift at this circuit | Smoothed driver podium rate at this circuit minus the driver's overall historical rate. |
| Constructor lift at this circuit | Corresponding difference for the constructor. |

The input limits are the observed MS1 ranges stored in [the model bundle](artifacts/podium.json). A fraction uses `0.25` for 25%. The app rejects blanks, non-numeric values, fractions in whole-position fields, and out-of-range values. History is calculated by date before incorporating that date's finishes. The current race outcome is reserved for the historical comparison.

The saved bundle contains imputation medians, scaler parameters, feature ordering, dense network weights, the threshold and the SHAP background. The network has two ReLU layers (32 and 16 units) and a sigmoid output. A probability at or above **0.37** gives the class **Podium**. Live SHAP compares the input to 100 training-background rows in probability space. A contribution of **+4 percentage points** raises the estimate by 0.04 from the baseline when combined with the other contributions. It describes the model's behavior, not a racing cause.

The explanation packet includes the feature values, strongest positive and negative effects, MS1 global importance, and available graph facts dated strictly before the event. If generated wording fails the evidence checks, the app uses a direct explanation. The historical result can show a classified finish, retirement reason, another recorded status, or Unknown for a manual entry. In the Norris example the expected output is **15.7%, No podium, historical finish P1**. This illustrates a genuine missed prediction.

**Model provenance.** The supplied MS1 notebook contained fitted-run outputs but no saved weights or full fitted preprocessor. The selected model was reproduced offline using the notebook procedure. Training used 1980–2019, validation 2020–2021 and testing 2022–2024. The reproduced validation and test average precision round to 0.756 and 0.698, matching the notebook. These comparisons establish numerical agreement on the reported checks. They do not establish byte-for-byte identity to the original weights. Streamlit only loads the saved reproduction. [Reproduction measurements](artifacts/reproduction.json)

## 6. Evaluation and human review

The evaluation separates classification, database retrieval, model wording and prediction explanation. The labelled set contains 65 questions, five for each of 13 labels. Eleven labels retrieve graph facts, one opens Prediction and one handles unsupported requests. Separate dialogues test ambiguity, follow-ups, refusals and empty results. The prediction cases include both predicted classes.

1. [Prepare evidence](evaluation/prepare.py) binds independently annotated slots to Cypher and freezes the graph rows. It also records routing checks, graph counts and both classifiers' predictions.
2. [Compare models](evaluation/compare.py) runs each model on the same frozen packets, once per prompt style. It records the prompt, raw answer, latency, tokens, failures and scores. For the weakest baseline metric, the revised experiment requests fresh zero-shot replies and applies the deployed decision or verifier before rescoring.
3. [Build the report](evaluation/report.py) aggregates the measurements, links the confusion matrices, lists error examples and writes the qualitative worksheet. Complete-row coverage is strict: a correct winner-only answer can omit other fields. The requested-fact table measures the specific fields the question asked for. Timing includes model-serving overhead.
4. Two human reviewers independently assign fluency from **1** (unreadable) to **5** (fluent and precise), and flag wording that asserts causality. Use the two rater columns in the worksheet and keep disagreements visible in notes. Machine scores and human ratings answer different questions.

For a full local run, use a populated Neo4j instance reachable over Bolt, the prepared CSVs, the three Ollama models, and the dependencies in [requirements-eval.txt](requirements-eval.txt). The embedding classifier needs its model available for download or already cached.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
.\.venv\Scripts\python.exe -m evaluation.prepare
.\.venv\Scripts\python.exe -m evaluation.compare qwen2.5:0.5b
.\.venv\Scripts\python.exe -m evaluation.compare smollm2:360m
.\.venv\Scripts\python.exe -m evaluation.compare gemma3:270m
.\.venv\Scripts\python.exe -m evaluation.report
```

To run the core checks from PowerShell, use `.\.venv\Scripts\python.exe -m unittest tests.test_core`. With a populated test graph and working connection settings, run `.\.venv\Scripts\python.exe -m unittest tests.live_routes tests.ui_smoke` for the routing and Streamlit integration checks.

The application tests check routing, model parity, feature validation, evidence handling, resets and prompt comparison. Integration tests also exercise a populated graph. The automated [application checks](.github/workflows/check.yml) use a disposable Neo4j instance. The separate [evaluation workflow](.github/workflows/evaluate.yml) prepares evidence, runs the language models and publishes the measurements. The [model workflow](.github/workflows/model.yml) is for offline reproduction.

## 7. A five-minute UI walkthrough

| Action | Expected observation |
|---|---|
| Open Chat, select **Two models**, and ask **Where was the 2019 German Grand Prix held?** | Both columns use the same venue evidence. The trace shows Hockenheimring in Hockenheim, Germany, and the race-to-circuit relationship. |
| Select **Zero-shot vs few-shot**. Ask **How many points did Lewis Hamilton score in 2024?** | The two columns show the selected model, each using the same 223-point result. Open **Inspect system prompts** to see the example added for the few-shot answer. |
| Ask **And in 2020?**, then click **New chat**. | The follow-up carries Hamilton forward to 2020. After reset the previous turns disappear and the sidebar cache is empty. |
| Ask **Predict Norris at the 2024 Miami Grand Prix, grid 5** and press **Predict**. | The form opens with historical pre-race inputs. The score is 15.7%, the predicted class is No podium and the recorded finish is P1. Inspect the signed SHAP bars beside the explanation. |
| Enter `2.5` for grid position and press **Predict** again. | The form asks for a whole number and clears the previous score. |

## 8. Troubleshooting a demo

| What you see | What to check |
|---|---|
| PowerShell cannot find the venv Python | Open the folder containing `app.py`. Create the project venv there and install `requirements.txt`. |
| Neo4j hostname or routing error | In Aura, check that the instance is running and copy its actual connection URI. Verify the local config, restart Streamlit, and retry. For supported Aura URIs the app can fall back to the HTTPS Query API when Bolt routing fails. |
| API connection error in answer columns | Run `ollama list`, confirm the selected model IDs are installed and check that the Ollama server is running. Retrieved rows can still be shown. |
| A follow-up keeps the previous driver | Inspect **Session cache**. Name the replacement driver, or click **New chat** for an unrelated question. |
| The two model answers look identical | Inspect the original wording and the evidence check. Both columns can show the same direct reading after a rejected response or a failed call. |
| A future race has no historical finish | The bundled snapshot ends in 2024. Use manual pre-race features for a hypothetical entry. Historical race results require a recorded edition. |

## 9. Where to change the code

| Area | Entry points |
|---|---|
| Streamlit widgets, history, evidence presentation | [app.py](app.py) |
| Intent rules, aliases, ambiguity and cached follow-ups | [language.py](f1/language.py), [entities.py](f1/entities.py), [assistant.py](f1/assistant.py) |
| Graph loading, query templates and Aura transport | [Create_kg.py](graph/Create_kg.py), [queries.py](f1/queries.py), [aura.py](graph/aura.py) |
| Features, inference and historical explanation context | [features.py](f1/features.py), [podium.py](f1/podium.py), [prediction_flow.py](f1/prediction_flow.py) |
| Prompts, Ollama calls, evidence checks and logging | [llm.py](f1/llm.py), [grounding.py](f1/grounding.py) |
| Dataset verification and offline model reconstruction | [prepare_data.py](scripts/prepare_data.py), [reproduce.py](scripts/reproduce.py) |
| Test questions, dialogues and expected behavior | [cases.json](evaluation/cases.json), [dialogues.json](evaluation/dialogues.json), [tests](tests) |

When adding a question type, update the classifier examples and rules, the Cypher template and slot requirements, the held-out questions and gold slots, the requested-facts scoring fields, and a regression test. Then regenerate the report so it describes the same behavior as the deployed app.
