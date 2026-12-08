"""Render the submission report and a blind, printable two-rater worksheet."""
import csv
import json
import random
from pathlib import Path
from statistics import mean
from f1.llm import MODELS
from f1.queries import TEMPLATES
from .requested_facts import section as requested_fact_section

ROOT=Path("evaluation/results")
def get(path):
    return json.loads(Path(path).read_text(encoding="utf8"))

def review_sheet(path, ratings):
    identity = ("case", "model", "question", "answer")
    fields = ("rater_1_fluency", "rater_2_fluency", "rater_1_causal", "rater_2_causal", "notes")
    saved = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for old in csv.DictReader(stream):
                if any(old.get(field) for field in fields):
                    saved[tuple(old[k] for k in identity)] = old
    for row in ratings:
        old = saved.pop(tuple(row[k] for k in identity), None)
        if old:
            row.update({field: old.get(field, "") for field in fields})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*identity, *fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ratings)
        writer.writerows(saved.values())
    lines = ["", "| Reviewer | Current answers fully rated | Mean fluency / 5 | Flagged causal |",
             "|---|---:|---:|---:|"]
    for idx in (1, 2):
        complete = []
        for row in ratings:
            fluency = row[f"rater_{idx}_fluency"].strip()
            causal = row[f"rater_{idx}_causal"].strip().lower()
            if fluency in ("1", "2", "3", "4", "5") and causal in ("yes", "no", "y", "n", "1", "0"):
                complete.append((int(fluency), causal in ("yes", "y", "1")))
        avg = f"{mean(f for f, _ in complete):.2f}" if complete else "Pending"
        flags = str(sum(c for _, c in complete)) if complete else "Pending"
        lines.append(f"| Rater {idx} | {len(complete)} / {len(ratings)} | {avg} | {flags} |")
    if saved:
        lines += ["", f"The worksheet retains {len(saved)} reviewed entries from earlier runs. The table counts only current answers."]
    return lines

def report():
    preds=get(ROOT/"intent_predictions.json")
    checks=get(ROOT/"routing.json")
    gold=get(ROOT/"gold.json")
    gold_map={r["id"]:r["packet"] for r in gold}
    lines=["# Formula 1 race desk · Milestone 3", "",
           "## Architecture", "",
           "```mermaid","flowchart TD",
           '  A["Chat question"] --> B["Intent, entity resolution and session cache"]',
           '  B -->|facts| C["Parameterized Cypher"]','  S["Final standings for season points"] --> C',
           '  C --> G[("Milestone 2 Neo4j graph")]',
           '  G --> D["Named rows and scope"]','  D --> E["Two grounded model answers"]',
           '  E --> UI["Streamlit and turn trace"]','  B -->|prediction| F["Editable pre-race features"]',
           '  M["Prior-date CSV features"] --> F','  F --> N["Frozen network and live SHAP"]',
           '  G -->|strictly earlier races| P["Prediction explanation"]','  N --> P','  P --> UI',"```","",
           "## Graph retrieval", "",
           "Each family accepts different drivers, constructors, race editions or seasons. The edition lookup accepts the Grand Prix name or a circuit and the year. Eleven graph families cover the seven domain groups. Driver track records, team totals, race podiums, race venues, grid gains, fastest stops and season leader retrieval introduce distinct questions beyond the five MS2 verification queries.","",
           "| Family | Required entities | Held-out question | Live result |","|---|---|---|---|"]
    for label,t in TEMPLATES.items():
        if label+"-1" not in gold_map:
            lines.append(f"| {label} | {', '.join(t.slots)} | Awaiting evaluation | Awaiting evaluation |")
            continue
        p=gold_map[label+"-1"]
        result=" / ".join(", ".join(f"{k} = {v}" for k,v in r.items()) for r in p["rows"])
        lines.append(f"| {label} | {', '.join(t.slots)} | {p['question']} | {result} |")
    lines+=["","Prediction takes optional driver and edition details into the form. Unsupported topics receive a refusal before graph retrieval. An in-scope template returning zero rows produces a distinct empty-data message.","",
            "## Intent and dialogue evaluation","",
            f"The held-out set has {len(preds)} messages across {len(set(p['gold'] for p in preds))} labels. The regular expressions use entity types and wording. The neural classifier embeds independent example phrasings with all-MiniLM-L6-v2, takes each label’s best cosine similarity, and abstains below 0.34 or a 0.045 winning margin. A regex checks unsupported topics. Similarity alone cannot trigger refusal.","",
            "| Method | Correct / total | Accuracy | Confusion matrix (rows are gold) |","|---|---:|---:|---|"]
    for method in ["rules","neural"]:
        correct=sum(x[method]==x["gold"] for x in preds)
        lines.append(f"| {method} | {correct}/{len(preds)} | {correct/len(preds):.1%} | [{method} matrix](evaluation/results/{method}_confusion.csv) |")
    lines+=["","The app deploys rules for the fixed query library. They resolve explicit stat words against known entity types, make ambiguous surnames inspectable and require no model download. The neural comparator trades some coverage for explicit abstention.","",
            "## Grounded language models","",
            "Every model received identical frozen evidence in each prompt condition. Zero-shot and few-shot differ only by one worked example. Each prompt condition uses the same fact, prediction and refusal cases. Production refusals are deterministic. The refusal experiment separately tests whether each model follows the refusal decision. An API failure is counted as a failure to connect and excluded from model quality averages.","",
            "| Model | Prompt | Calls OK / total | Correctness | Faithfulness | Refusal | XAI fidelity | Mean s | Input tokens | Output tokens |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    ratings=[]
    recordings={}
    improvements=[]
    errors=[]
    for model in MODELS:
        raw=get(ROOT/(model.replace(":","-")+".json"))
        recordings[model]=raw
        for style in ["zero","few"]:
            batch=[r for r in raw if r["style"]==style]
            ok=[r for r in batch if not r["error"]]
            def value(xs,fmt):
                return format(mean(xs),fmt) if xs else "—"
            nums=[value([r["metrics"][k] for r in ok if k in r["metrics"]],".1%")
                  for k in ["correctness","faithfulness","refusal","explanation_fidelity"]]
            perf=[value([r[k] for r in ok if r[k] is not None],".2f") for k in ["latency_s","input_tokens","output_tokens"]]
            lines.append("| "+" | ".join([model,style,f"{len(ok)}/{len(batch)}",*nums,*perf])+" |")
        changed=[r for r in raw if "after_check" in r]
        if changed:
            weakest=changed[0]["after_check"]["target"]
            improvements.append((model,weakest,mean(r["metrics"][weakest] for r in changed),mean(r["after_check"]["score"] for r in changed)))
        for label,metric in [("model misread or incomplete rows","correctness"),("possible hallucination","faithfulness")]:
            bad=next((r for r in raw if r["metrics"].get(metric,1)<1),None)
            if bad:
                errors.append((label,model,bad["id"],bad["answer"].replace("\n"," ")[:220]))
        for r in raw:
            if not r["error"] and r["style"]=="few" and r["intent"] in TEMPLATES and int(r["id"].split("-")[-1])<=4:
                ratings.append({"case":r["id"],"model":model,"question":gold_map[r["id"]]["question"],
                                "answer":r["answer"],"rater_1_fluency":"","rater_2_fluency":"",
                                "rater_1_causal":"","rater_2_causal":"","notes":""})
    lines+=["","Correctness is strict complete-row coverage of returned names and numbers, so a concise winner-only answer can score zero. Faithfulness checks for extra numbers and identifiable F1 names against the evidence. It can miss unsupported relationships and names outside the catalogue. XAI fidelity is recall of the two largest features per sign by their display labels. Lexical scoring can miss genuine paraphrases. Timing includes model loading and HTTP overhead. Token counts come from Ollama.","",
            "## Before and after","",
            "The preceding table reports raw zero-shot and few-shot outcomes on the same evidence for every model. For a separate intervention, select the lowest zero-shot metric per model. The revised experiment makes fresh zero-shot calls and applies the production verifier independently of the metric used for scoring. The before and after figures measure the same questions. Generalization to unseen questions is unmeasured.","",
            "| Model | Weakest baseline metric | Before | After verification |","|---|---|---:|---:|"]
    for m,k,b,a in improvements:
        lines.append(f"| {m} | {k} | {b:.1%} | {a:.1%} |")
    parity=get("artifacts/reproduction.json")
    lines+=["","## Podium prediction","",
            "The supplied notebook contained fitted-run outputs. Its selected shallow network was reproduced offline from 16,693 training entries (1980–2019). The app loads the resulting weights, median imputer and standard scaler. Validation covers 2020–2021. Test seasons are 2022–2024. The original decision threshold is 0.37. The saved model uses 32 and 16 ReLU units, followed by a sigmoid. At inference, contributions are computed in probability space with the same independent 100-row training background and SHAP seed 42.","",
            "| Notebook parity check | Notebook | Reproduction |","|---|---:|---:|"]
    for k,v in parity["notebook"].items():
        lines.append(f"| {k} | {v:.3f} | {parity['reproduced'][k]:.6f} |")
    lines+=["","| Explanation case | Predicted class | Probability | Largest local contribution (pp) |",
            "|---|---|---:|---:|"]
    for item in gold:
        p=item["packet"]
        if p["intent"]=="prediction":
            strongest=max(p["strongest_pp"].items(),key=lambda kv:abs(kv[1]))
            lines.append(f"| {p['question']} | {p['prediction']['class']} | {p['prediction']['probability']:.2%} | {strongest[0]} {strongest[1]:+.2f} |")
    lines+=["","## Error analysis and limits","",
            f"End-to-end retrieval and follow-up checks passed {sum(x['same_rows'] for x in checks)} of {len(checks)} assertions. Gold records come from independently annotated slots and the live correct Cypher template. The graph count check verifies 51,113 nodes and 163,510 relationships.",""]
    for stage in ["intent","entity/query","context/clarification"]:
        failed=[x for x in checks if x["stage"]==stage]
        lines.append(f"- {stage}: {len(failed)} observed failures."+(" Example: "+failed[0]["message"] if failed else ""))
    for stage,m,k,ans in errors:
        lines.append(f"- {stage} · {m} · {k}. Model excerpt: “{ans}”")
    lines+=["","An early routing pass mistook McLaren and Williams for driver surnames in team points questions. The resolver now prioritizes the matching constructor for that bare term while preserving full driver names such as Bruce McLaren. A race name also resolves a circuit-city collision such as Las Vegas when the edition is explicit.","",
            "The snapshot ends in 2024. Championship totals use final standings from the CSV snapshot as Cypher parameters, including Sprints. Explicit GP-only queries use race result points. City-only questions can need clarification when several tracks share a city. Historical rows with unavailable inputs display training defaults. What-if edits keep the actual finish as a historical reference. No probabilistic result certifies an individual race outcome.","",
            "## Two-rater qualitative review","",
            "The worksheet selects the first four cases in each graph family for each model and includes successful few-shot answers. Rate fluency independently from 1 (unreadable), through 2 (hard to follow), 3 (understandable with awkward phrasing), 4 (clear with minor issues), to 5 (fluent and precise). Enter yes or no for causal language. Flag a response if it treats model reliance or an association as a real-world cause. Leave disagreements visible in the notes.","",
            "[Printable worksheet](evaluation/results/qualitative.csv) · [Full gold rows](evaluation/results/gold.json) · [Routing detail](evaluation/results/routing.json)"]
    random.Random(42).shuffle(ratings)
    lines+=review_sheet(ROOT/"qualitative.csv",ratings)
    lines+=requested_fact_section(gold_map,recordings)
    lines+=["","The original routing run exposed a year-range parser bug in the Ferrari 2017–2018 question. All 50 independently annotated queries executed successfully. Preserving Unicode dash boundaries fixed the entity extraction error. A [live Neo4j regression run](https://github.com/Magdy2004/ACL9TH-F1-Assistant/actions/runs/47117978918) then passed all 50 fact questions and 12 dialogue turns. The same run exercised chat, both offline-model fallbacks, prediction prefill, the SHAP plot, historical finish and invalid-input handling through Streamlit.",""]
    Path("REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    for row in ratings:
        print(row["case"],row["model"],row["question"],row["answer"])

if __name__=="__main__":
    report()
