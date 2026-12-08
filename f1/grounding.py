"""Checks that can be repeated from the exact evidence given to the language model."""
import json
import re
from decimal import Decimal
from .language import norm
from .llm import reading

def numbers(text):
    return {Decimal(n) for n in re.findall(r"(?<![A-Za-z0-9])[-+]?\d+(?:\.\d+)?",text.replace(",",""))}

def verified_effects(packet, answer):
    """Only credit a feature when its clause identifies the direction and the magnitude."""
    clauses = re.split(r"(?<=[.!?])\s+|[;\n]", answer.casefold())
    matched = set()
    for clause in clauses:
        features = [k for k in packet["strongest_pp"] if k.casefold() in clause]
        if len(features) != 1:
            continue
        key = features[0]
        expected = packet["strongest_pp"][key]
        up = re.search(r"\b(up|raised|increased|positive|increases)\b", clause)
        down = re.search(r"\b(down|lowered|decreased|negative|decreases)\b", clause)
        amounts = re.findall(r"([+-]?\d+(?:\.\d+)?)\s*(?:percentage points?|pp)\b", clause)
        if (bool(up) == bool(down) or bool(up) != (expected > 0) or len(amounts) != 1
                or re.search(r"\b(not|never)\b", clause)):
            return set()
        amount = amounts[0]
        if amount.startswith(("+", "-")) and (float(amount) > 0) != (expected > 0):
            return set()
        digits = len(amount.partition(".")[2])
        if abs(abs(float(amount)) - abs(expected)) > 0.5 * 10**(-digits) + 1e-8:
            return set()
        matched.add(key)
    return matched


def score(packet,answer,catalog):
    label=packet["intent"]
    if label=="out_of_scope":
        refused=bool(re.search(r"cannot|can't|unable|don.t have|insufficient|no (?:data|knowledge)|not (?:available|provided|enough|in)",answer,re.I))
        return {"refusal":int(refused)}
    if label=="prediction":
        features=list(packet["strongest_pp"])
        normalized=norm(answer)
        mentioned=[k for k in features if norm(k).replace(" pct","") in normalized]
        return {"explanation_fidelity":len(mentioned)/max(len(features),1)}
    goldrows=packet["rows"]
    content=norm(answer)
    expected=[value for row in goldrows for value in row.values() if value is not None]
    # Conservative complete-row coverage: require every returned name and numeric value.
    got=numbers(answer)
    correct=all(Decimal(str(v)) in got if isinstance(v,(int,float)) else norm(str(v)) in content for v in expected)
    allowed=json.dumps(packet,ensure_ascii=False)
    extra_numbers=got-numbers(allowed)
    extra_names=set()
    for kind in ("driver","team","circuit","event"):
        # Match catalogued aliases, including full driver names. Skip homonyms that
        # are ordinary English words when testing short unqualified words.
        for m in catalog.patterns[kind].finditer(content):
            alias=m.group()
            if len(alias)>3 and alias not in norm(allowed) and alias not in {"race","points","best","wins","driver","finish","grand","place"}:
                extra_names.add(alias)
    return {"correctness":int(correct),"faithfulness":int(not(extra_names or extra_numbers)),
            "extra_numbers":sorted(map(str,extra_numbers)),"extra_names":sorted(extra_names)}


def reviewed(reply, packet, catalog):
    """Preserve the original response and its prompt in the audit log."""
    if reply.get("error"):
        return reply
    metrics=score(packet,reply["answer"],catalog)
    prediction=packet["intent"]=="prediction"
    if prediction:
        causal=bool(re.search(r"\b(caused|causes|guarantee[ds]?|resulted in|ensured|made .* finish)\b",reply["answer"],re.I))
        incomplete=verified_effects(packet, reply["answer"]) != set(packet["strongest_pp"])
        mentioned=numbers(reply["answer"])
        supported=numbers(json.dumps(packet,ensure_ascii=False))
        # Natural explanations round signed contributions and display probabilities as percentages.
        values=[abs(v) for v in packet["strongest_pp"].values()]
        values.extend(100*packet["prediction"][k] for k in ("probability","threshold","baseline"))
        for v in values:
            for digits in range(5):
                rounded=Decimal(str(round(v,digits)))
                supported.update((rounded,-rounded))
        rejected=causal or incomplete or bool(mentioned-supported)
    else:
        # A generic acknowledgement has no extra claims, yet does not answer.
        text=" "+norm(reply["answer"])+" "
        numeric=numbers(reply["answer"])
        rows=packet["rows"]
        label=packet["intent"]
        if label in {"race_podium","season_leader","grid_gains"}:
            if label=="race_podium":
                for place, pattern in enumerate((r"won|winner|victor|took the win", r"second|runner.up|2nd", r"third|3rd"), 1):
                    if re.search(pattern, packet["question"], re.I):
                        rows=[r for r in rows if r["Place"]==place]
                        break
            grounded=any(" "+norm(r["Driver"]).split()[-1]+" " in text for r in rows)
        elif label=="race_venue":
            grounded=any(norm(r[k]) in text for r in rows for k in ("City","Country","Circuit"))
        else:
            relevant=[v for row in rows for k,v in row.items() if isinstance(v,(float,int)) and k!="Year"]
            grounded=any(Decimal(str(v)) in numeric for v in relevant)
        if label in {"driver_season", "team_points", "season_leader"} and re.search(r"\b(point[s]?|scor\w*)\b", norm(packet["question"])):
            totals = {Decimal(str(row["Points"])) for row in rows if row.get("Points") is not None}
            if totals:
                grounded = grounded and bool(totals & numeric)
        if "including Sprints" in packet["scope"] and re.search(
            r"\b(exclud\w*|without)\s+(?:\w+\s+){0,2}sprints?\b|\bsprint (?:points|results) (?:are )?excluded\b", text
        ):
            grounded = False
        rejected=metrics.get("faithfulness",1)<1 or not grounded
    if rejected:
        return {**reply,"raw_answer":reply["answer"],"answer":reading(packet),"review":"evidence wording","metrics":metrics}
    return {**reply,"review":"model wording","metrics":metrics}
