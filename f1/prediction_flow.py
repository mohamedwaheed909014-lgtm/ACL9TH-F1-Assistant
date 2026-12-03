import re
from .features import FEATURES
from .podium import GLOBAL
from .queries import run_query


def explicit_features(text):
    values={}
    patterns={"grid":r"(?:grid(?: position)?|start(?:s|ing)?(?: from)?(?: position)?)\s*(?:is|of|at|=|:)?\s*p?\s*(-?\d+(?:\.\d+)?)",
              "qualifying_position":r"(?:qualified|qualifying(?: position)?)\s*(?:is|at|of|=|:)?\s*p?\s*(-?\d+(?:\.\d+)?)",
              "q1_gap_percentage":r"q1(?: gap)?\s*(?:is|of|=|:)?\s*(-?\d+(?:\.\d+)?)"}
    for key,label in FEATURES.items():
        # Full form labels and machine-readable feature names work for all ten slots.
        p=patterns.get(key,r"(?!)")
        match=re.search(p,text,re.I) or re.search(r"(?:"+re.escape(label.split(" (%)")[0])+"|"+re.escape(key)+r")\s*(?:is|of|=|:)?\s*(-?\d+(?:\.\d+)?)",text,re.I)
        if match:
            values[key]=float(match[1])
    return values


def prefill(table, model, slots, catalog, supplied):
    races=catalog.event(slots)
    race=races[0] if len(races)==1 else None
    row=None
    if race and slots.get("driver") is not None:
        matches=table[(table.raceId==race[3]) & (table.driverId==slots["driver"])]
        if len(matches)==1:
            row=matches.iloc[0]
    inputs,source={},{}
    for i,key in enumerate(FEATURES):
        inputs[key]=float(model.median[i])
        source[key]="Training median"
        if row is not None and row[key]==row[key]:
            inputs[key]=float(row[key])
            source[key]="Historical pre-race feature"
        if key in supplied:
            inputs[key]=supplied[key]
            source[key]="Entered in chat"
    return inputs,source,race,row


def explanation_packet(question, slots, race, row, inputs, result, graph):
    history=[]
    if race:
        params={"start":0,"end":9999,"before":race[4],"circuit":race[2],
                "driver":slots.get("driver"),"team":int(row.constructorId) if row is not None else slots.get("team")}
        for intent,key in [("driver_circuit","driver"),("reliability","team")]:
            if params[key] is not None and graph is not None:
                history.extend(run_query(graph,intent,params))
    effects=result["contributions_pp"]
    strongest=sorted(((k,v) for k,v in effects.items() if v>0),key=lambda x:-x[1])[:2]
    strongest+=sorted(((k,v) for k,v in effects.items() if v<0),key=lambda x:x[1])[:2]
    summary={k:v for k,v in result.items() if k!="contributions_pp"}
    return {"intent":"prediction","question":question,"features":{FEATURES[k]:v for k,v in inputs.items()},
            "prediction":summary,"strongest_pp":dict(strongest),"MS1_global_mean_absolute_SHAP":GLOBAL,
            "historical_rows":history,"exclusive_history_cutoff":race[4] if race else None}
