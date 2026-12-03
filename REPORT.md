# Formula 1 race desk · Milestone 3

## Architecture

```mermaid
flowchart TD
  A["Chat question"] --> B["Intent, entity resolution and session cache"]
  B -->|facts| C["Parameterized Cypher"]
  C --> G[("Milestone 2 Neo4j graph")]
  G --> D["Named rows and scope"]
  D --> E["Two grounded model answers"]
  E --> UI["Streamlit and turn trace"]
  B -->|prediction| F["Editable pre-race features"]
  M["Prior-date CSV features"] --> F
  F --> N["Frozen network and live SHAP"]
  G -->|strictly earlier races| P["Prediction explanation"]
  N --> P
  P --> UI
```

## Graph retrieval

Each family accepts different drivers, constructors, race editions or seasons. The edition lookup accepts the Grand Prix name or a circuit and the year. Ten graph families cover the seven domain groups. Driver track records, team totals, race podiums, race venues, grid gains, fastest stops and season leader retrieval introduce distinct questions beyond the five MS2 verification queries.

| Family | Required entities | Held-out question | Live result |
|---|---|---|---|
| driver_season | driver, period | What was Lando Norris's points tally in 2021? | Driver = Lando Norris, Points = 160.0, Wins = 0, Podiums = 4 |
| driver_circuit | driver, circuit | How many wins did Lewis Hamilton take at Silverstone before 2020? | Driver = Lewis Hamilton, Circuit = Silverstone Circuit, Race_entries = 13, Wins = 6, Podiums = 9 |
| team_points | team, period | What did redbull score in 2021? | Constructor = Red Bull, Points = 578.5, Wins = 11 |
| reliability | team, period | What share of Williams entries were classified from 2014 to 2021? | Constructor = Williams, Entries = 320, Classified = 266, Reliability = 0.8313 |
| head_to_head | driver, other | Did Norris or Ricciardo finish ahead more often at McLaren? | Driver_A = Lando Norris, Driver_B = Daniel Ricciardo, Constructor = McLaren, Shared_races = 44, A_ahead = 32, B_ahead = 12 |
| race_podium | event, year | Who took victory at the German Grand Prix in 2019? | Race = German Grand Prix, Year = 2019, Place = 1, Driver = Max Verstappen / Race = German Grand Prix, Year = 2019, Place = 2, Driver = Sebastian Vettel / Race = German Grand Prix, Year = 2019, Place = 3, Driver = Daniil Kvyat |
| race_venue | event, year | Which country hosted the 2022 Japanese GP? | Race = Japanese Grand Prix, Year = 2022, Circuit = Suzuka Circuit, City = Suzuka, Country = Japan, Race_ID = 1092, Circuit_ID = 22 |
| grid_gains | event, year | Who climbed most at Monza in 2021? | Race = Italian Grand Prix, Year = 2021, Driver = Valtteri Bottas, Grid = 19, Finish = 3, Places_gained = 16 |
| fastest_stop | event, year | Find the shortest pit stop at Qatar in 2023. | Race = Qatar Grand Prix, Year = 2023, Driver = Oscar Piastri, Lap = 43, Milliseconds = 27489 |
| season_leader | year | Who led Grand Prix points in 2021? | Driver = Max Verstappen, GP_points = 388.5 |

Prediction takes optional driver and edition details into the form. Unsupported topics receive a refusal before graph retrieval. An in-scope template returning zero rows produces a distinct empty-data message.

## Intent and dialogue evaluation

The held-out set has 60 messages, five per label. The regular expressions use entity types and wording. The neural classifier embeds independent example phrasings with all-MiniLM-L6-v2, takes each label’s best cosine similarity, and abstains below 0.34 or a 0.045 winning margin. A regex checks unsupported topics. Similarity alone cannot trigger refusal.

| Method | Correct / total | Accuracy | Confusion matrix (rows are gold) |
|---|---:|---:|---|
| rules | 60/60 | 100.0% | [rules matrix](evaluation/results/rules_confusion.csv) |
| neural | 36/60 | 60.0% | [neural matrix](evaluation/results/neural_confusion.csv) |

The app deploys rules for the fixed query library. They resolve explicit stat words against known entity types, make ambiguous surnames inspectable and require no model download. The neural comparator trades some coverage for explicit abstention.

## Grounded language models

Every model received identical frozen evidence in each prompt condition. Zero-shot and few-shot differ only by one worked example. Each split has 50 fact questions, five explanation cases and five unsupported questions. Production refusals are deterministic. The refusal experiment separately tests whether each model follows the refusal decision. An API failure is counted as a failure to connect and excluded from model quality averages.

| Model | Prompt | Calls OK / total | Correctness | Faithfulness | Refusal | XAI fidelity | Mean s | Input tokens | Output tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen2.5:0.5b | zero | 60/60 | 6.0% | 94.0% | 60.0% | 48.3% | 2.15 | 233.23 | 33.03 |
| qwen2.5:0.5b | few | 60/60 | 6.0% | 94.0% | 20.0% | 0.0% | 2.16 | 278.07 | 32.95 |
| smollm2:360m | zero | 60/60 | 6.0% | 100.0% | 100.0% | 30.0% | 1.48 | 248.15 | 33.87 |
| smollm2:360m | few | 60/60 | 10.0% | 100.0% | 100.0% | 60.0% | 1.38 | 297.65 | 29.32 |
| gemma3:270m | zero | 60/60 | 0.0% | 88.0% | 60.0% | 13.3% | 2.08 | 229.47 | 42.77 |
| gemma3:270m | few | 60/60 | 0.0% | 100.0% | 100.0% | 0.0% | 1.96 | 275.30 | 34.47 |

Correctness is strict complete-row coverage of returned names and numbers, so a concise winner-only answer can score zero. Faithfulness checks for extra numbers and identifiable F1 names against the evidence. It can miss unsupported relationships and names outside the catalogue. XAI fidelity is recall of the two largest features per sign by their display labels. Lexical scoring can miss genuine paraphrases. Timing includes model loading and HTTP overhead. Token counts come from Ollama.

## Before and after

The preceding table reports raw zero-shot and few-shot outcomes on the same evidence for every model. For a separate intervention, select the lowest zero-shot metric per model. A post-generation check substitutes a direct rendering of the evidence when the answer fails that check. The resulting numbers measure the combined model and verifier. This intervention is evaluated on the same data used to select it and merits a fresh test set.

| Model | Weakest baseline metric | Before | After verification |
|---|---|---:|---:|
| qwen2.5:0.5b | correctness | 6.0% | 100.0% |
| smollm2:360m | correctness | 6.0% | 100.0% |
| gemma3:270m | correctness | 0.0% | 100.0% |

## Podium prediction

The supplied notebook contained fitted-run outputs. Its selected shallow network was reproduced offline from 16,693 training entries (1980–2019). The app loads the resulting weights, median imputer and standard scaler. Validation covers 2020–2021. Test seasons are 2022–2024. The original decision threshold is 0.37. The saved model uses 32 and 16 ReLU units, followed by a sigmoid. At inference, contributions are computed in probability space with the same independent 100-row training background and SHAP seed 42.

| Notebook parity check | Notebook | Reproduction |
|---|---:|---:|
| validation_ap | 0.756 | 0.756466 |
| test_ap | 0.698 | 0.697898 |
| leclerc_complete | 0.715 | 0.715333 |
| leclerc_partial | 0.430 | 0.430184 |

| Explanation case | Predicted class | Probability | Largest local contribution (pp) |
|---|---|---:|---:|
| Estimate Leclerc's podium chances in Bahrain in 2022. | Podium | 71.53% | Grid position +34.00 |
| Predict Lando Norris at Miami in 2024, grid 5. | No podium | 15.72% | Circuit front-row conversion -4.28 |
| Is Sergio Pérez likely to finish on the podium at the 2022 Saudi Arabian GP? | Podium | 55.55% | Grid position +29.49 |
| What are Max Verstappen's podium odds in the 2023 British GP? | Podium | 82.15% | Grid position +32.19 |
| Will Yuki Tsunoda reach the top three at the 2024 Japanese GP? | No podium | 0.75% | Grid position -5.05 |

## Error analysis and limits

End-to-end retrieval and follow-up checks passed 61 of 62 assertions. Gold records come from independently annotated slots and the live correct Cypher template. The graph count check verifies 51,113 nodes and 163,510 relationships.

- intent: 0 observed failures.
- entity/query: 1 observed failures. Example: How many points for Ferrari across 2017–2018?
- context/clarification: 0 observed failures.
- model misread or incomplete rows · qwen2.5:0.5b · driver_season-1. Model excerpt: “Lando Norris's points tally in 2021 was 160.”
- possible hallucination · qwen2.5:0.5b · reliability-3. Model excerpt: “Renault's completion rate for 2006 was 88.89%.”
- model misread or incomplete rows · smollm2:360m · driver_season-1. Model excerpt: “Lando Norris's points tally in 2021 was 160.0.”
- model misread or incomplete rows · gemma3:270m · driver_season-1. Model excerpt: “Okay, I understand. I will analyze the provided context and provide a summary of the data, focusing on the driver's points tally in 2021. I will not include any statistics, names, or predictions.”
- possible hallucination · gemma3:270m · driver_season-4. Model excerpt: “Okay, I understand. I will analyze the provided context and provide a summary of the Formula 1 race records, focusing on the points scored, wins, and podiums for Lewis Hamilton and other drivers in 2018 and 2019. I will ”

An early routing pass mistook McLaren and Williams for driver surnames in team points questions. The resolver now prioritizes the matching constructor for that bare term while preserving full driver names such as Bruce McLaren. A race name also resolves a circuit-city collision such as Las Vegas when the edition is explicit.

The snapshot ends in 2024. GP points can differ from a championship total because sprints and adjustments are outside the graph. City-only questions can need clarification when several tracks share a city. Historical rows with unavailable inputs display training defaults. What-if edits keep the actual finish as a historical reference. No probabilistic result certifies an individual race outcome.

## Two-rater qualitative review

The worksheet contains four different fact questions from each of ten families for each of three models (120 answers). Each reviewer assigns fluency independently: 1 unreadable, 2 hard to follow, 3 understandable with awkward phrasing, 4 clear with minor issues, 5 fluent and precise. Flag causal language if a response treats model reliance or an association as a real-world cause. Leave disputes visible in the notes. Human ratings are pending until the two reviewers enter them.

[Printable worksheet](evaluation/results/qualitative.csv) · [Full gold rows](evaluation/results/gold.json) · [Routing detail](evaluation/results/routing.json)

## Did the answer contain the fact the fan asked for?

The complete-row metric above can reject a correct short answer. For example, a points question does not require the driver’s win count. We annotated the requested fields for each of the 50 graph questions, then rescored the original model responses against the same frozen graph rows. This field-coverage check accepts surname-only references, equivalent pit times in seconds, and reliability ratios converted to percentages. It checks presence, so read it alongside faithfulness and the individual answers.

| Model | Zero-shot | Few-shot | Few-shot change |
|---|---:|---:|---:|
| qwen2.5:0.5b | 78.0% | 78.0% | +0.0 percentage points |
| smollm2:360m | 44.0% | 58.0% | +14.0 percentage points |
| gemma3:270m | 0.0% | 0.0% | +0.0 percentage points |

The original routing run exposed a year-range parser bug in the Ferrari 2017–2018 question. All 50 independently annotated queries executed successfully. Preserving Unicode dash boundaries fixed the entity extraction error. A [live Neo4j regression run](https://github.com/Magdy2004/ACL9TH-F1-Assistant/actions/runs/47117978918) then passed all 50 fact questions and 12 dialogue turns. The same run exercised chat, both offline-model fallbacks, prediction prefill, the SHAP plot, historical finish and invalid-input handling through Streamlit.

