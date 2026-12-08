"""Score the facts each held-out question asks for against frozen live rows."""
import re
from decimal import Decimal
from f1.language import norm
from f1.llm import MODELS
from statistics import mean

# Annotations follow the five distinct questions per family, in cases.json order.
FIELDS = {
    "driver_race_points":["Points","Grid","Finish","Finish Points","Grid Finish"],
    "driver_season":["Points","Podiums","Wins","Points","Points Wins Podiums"],
    "driver_circuit":["Wins","Podiums","Race_entries Wins Podiums","Wins","Podiums"],
    "team_points":["Points","Points","Wins","Points Wins","Points"],
    "reliability":["Reliability","Classified","Entries","Classified Reliability","Reliability"],
    "head_to_head":["Ahead_driver","Shared_races","A_ahead",
                    "Ahead_driver","Driver_A Driver_B A_ahead B_ahead"],
    "race_podium":["Winner","Driver","Second","Third","Driver"],
    "race_venue":["Country","Venue","Circuit","Venue","City"],
    "grid_gains":["Driver","Grid","Finish","Places_gained","Driver"],
    "fastest_stop":["Milliseconds","Lap","Driver","Driver Milliseconds","Milliseconds"],
    "season_leader":["Driver","Driver","Points","Driver Points","Driver"],
}

def mentions(answer,key,value):
    if isinstance(value,(int,float)):
        matches={Decimal(n) for n in re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?",answer.replace(",",""))}
        number=Decimal(str(value))
        if number in matches:
            return True
        if key=="Reliability":
            pct=[Decimal(v) for v in re.findall(r"(\d+(?:\.\d+)?)\s*(?:%|percent)",answer,re.I)]
            return any(abs(v-100*number)<=Decimal(".01") for v in pct)
        if key=="Milliseconds":
            seconds=[Decimal(v) for v in re.findall(r"(\d+(?:\.\d+)?)\s*(?:s\b|seconds?)",answer,re.I)]
            return any(v*1000==number for v in seconds)
        return False
    phrase=norm(str(value))
    text=" "+norm(answer)+" "
    if " "+phrase+" " in text:
        return True
    return key in {"Driver","Driver_A","Driver_B","Ahead_driver","Winner"} and (" "+phrase.split()[-1]+" ") in text

def covered(case,packet,answer):
    family,num=case.rsplit("-",1)
    fields=FIELDS[family][int(num)-1].split()
    rows=packet["rows"]
    for row in rows:
        for field in fields:
            if field in {"Winner","Second","Third"}:
                if row["Place"]!={"Winner":1,"Second":2,"Third":3}[field]:
                    continue
                value=row["Driver"]
            elif field=="Ahead_driver":
                if row["A_ahead"]==row["B_ahead"]:
                    if not re.search(r"\b(tie|tied|equal)\b",answer,re.I):
                        return False
                    continue
                value=row["Driver_A" if row["A_ahead"]>row["B_ahead"] else "Driver_B"]
            elif field=="Venue":
                if not (mentions(answer,"Circuit",row["Circuit"]) or
                        (mentions(answer,"City",row["City"]) and mentions(answer,"Country",row["Country"]))):
                    return False
                continue
            else:
                if field not in row:
                    return False
                value=row[field]
            if not mentions(answer,field,value):
                return False
    return True

def section(gold_map,recordings):
    lines=["","## Did the answer contain the fact the fan asked for?","",
           "The complete-row metric above can reject a correct short answer. For example, a points question does not require the driver’s win count. We annotated the requested fields for each of the graph questions, then rescored the original model responses against the same frozen graph rows. This field-coverage check accepts surname-only references, equivalent pit times in seconds, and reliability ratios converted to percentages. It checks presence, so read it alongside faithfulness and the individual answers.","",
           "| Model | Zero-shot | Few-shot | Few-shot change |","|---|---:|---:|---:|"]
    for model in MODELS:
        values=[]
        for style in ["zero","few"]:
            ok=[r for r in recordings[model] if r["style"]==style and not r["error"] and r["intent"] in FIELDS]
            values.append(mean(covered(r["id"],gold_map[r["id"]],r["answer"]) for r in ok) if ok else None)
        if None in values:
            lines.append(f"| {model} | Insufficient successful calls | | |")
        else:
            before,after=values
            lines.append(f"| {model} | {before:.1%} | {after:.1%} | {100*(after-before):+.1f} percentage points |")
    return lines
