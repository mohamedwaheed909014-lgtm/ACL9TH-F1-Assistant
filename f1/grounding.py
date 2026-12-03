"""Checks that can be repeated from the exact evidence given to the language model."""
import json
import re
from decimal import Decimal
from .language import norm
from .llm import reading

def numbers(text):
    return {Decimal(n) for n in re.findall(r"(?<![A-Za-z0-9])[-+]?\d+(?:\.\d+)?",text.replace(",",""))}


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
        incomplete=metrics.get("explanation_fidelity",0)<1
        rejected=causal or incomplete
    else:
        rejected=metrics.get("faithfulness",1)<1
    if rejected:
        return {**reply,"raw_answer":reply["answer"],"answer":reading(packet),"review":"evidence wording","metrics":metrics}
    return {**reply,"review":"model wording","metrics":metrics}
