"""Session routing, clarifications and bounded graph retrieval."""
import re
from .language import norm, rules, OOS, GP_ONLY
from .queries import GraphAddressError, TEMPLATES, GP_ONLY_SCOPES, bind_season_points, run_query

REFUSAL = "I don’t have the knowledge to answer that question from this Formula 1 graph."
EMPTY = "The knowledge graph has no data for that question."
HELP = "Could you rephrase that? For example, ask for a driver's season points, a race podium, or a podium prediction."

def route(question, state, catalog, graph=None, classifier=rules):
    old = state.get("slots", {})
    fresh, ambiguous = catalog.extract(question)
    s = norm(question)
    pending = state.get("intent")
    base = dict(old)
    # A new circuit or GP supersedes the cached alternative event description.
    if "circuit" in fresh and "event" not in fresh:
        base.pop("event", None)
    if "event" in fresh and "circuit" not in fresh:
        base.pop("circuit", None)
    joined = {**base, **fresh}
    recognized = classifier(question, {**dict.fromkeys(ambiguous,True), **fresh})
    # Pronouns carry the identity into an explicitly named new statistic.
    if re.search(r"\b(he|his|they|their|that team|that circuit)\b", s) and not re.search(OOS,s):
        referenced = dict(fresh)
        if re.search(r"\b(he|his)\b",s):
            referenced["driver"]=old.get("driver")
        if re.search(r"\b(they|their|that team)\b",s):
            referenced["team"]=old.get("team")
        if "that circuit" in s:
            referenced["circuit"]=old.get("circuit")
        recognized = classifier(question, referenced)
    if recognized == "out_of_scope":
        return {"kind":"refusal","intent":recognized,"entities":{},"answer":REFUSAL}
    # Follow-ups consist of entity mentions and connective words, not an arbitrary
    # question containing a year/name (e.g. an unsupported driver's biography).
    residue = s
    for kind in catalog.patterns:
        residue = catalog.patterns[kind].sub(" ",residue)
    residue = re.sub(r"\b(?:\d{4}|and|in|at|for|what|how|about|instead|the|gp|grand|prix|please|from|to|between|before|after|since|or|versus|vs)\b"," ",residue).strip()
    ellipsis = bool(fresh or ambiguous) and not residue.strip()
    if pending and ellipsis:
        recognized = pending
    if (not ellipsis and recognized in {"driver_season", "driver_circuit", "driver_race_points"}
            and "driver" not in fresh and not re.search(r"\b(he|him|his|they|their|that driver)\b", s)):
        joined.pop("driver", None)
    if recognized in ("driver_season", "driver_circuit", "driver_race_points"):
        # A venue supplied as a clarification narrows the original points question.
        points = state.get("driver_points", False) if ellipsis else bool(re.search(r"\bpoints?\b", s))
        venue_given = any(key in fresh or key in ambiguous for key in ("event", "circuit"))
        refers_to_race = re.search(r"\b(there|(?:that|this) (?:race|circuit|track|grand prix))\b", s)
        if points and (venue_given or refers_to_race):
            recognized = "driver_race_points"
        elif recognized == "driver_season":
            joined.pop("event", None)
            joined.pop("circuit", None)
        state["driver_points"] = points
    if recognized=="clarify":
        if classifier is rules and not ellipsis and re.match(r"(who|when|what|how|where|why|which|does|can|is|tell)\b",s):
            return {"kind":"refusal","intent":"out_of_scope","entities":{},"answer":REFUSAL}
        return {"kind":"clarify","intent":None,"entities":{},"answer":HELP}
    if recognized=="head_to_head" and state.get("waiting")=="other" and fresh.get("driver") and "other" not in fresh:
        joined["driver"],joined["other"]=old.get("driver"),fresh["driver"]
    if recognized=="head_to_head" and recognized!=pending and "team" not in fresh:
        joined.pop("team",None)
    if recognized=="head_to_head" and recognized!=pending and "other" not in fresh:
        joined.pop("other",None)
    if recognized in GP_ONLY_SCOPES and not ellipsis:
        state["gp_only"] = bool(re.search(GP_ONLY, s))
    # Unknown or ambiguous entities never silently fall through to an older ID.
    relevant = set(TEMPLATES[recognized].slots) if recognized in TEMPLATES else {"driver","circuit","event","team"}
    if "event" in relevant:
        relevant.add("circuit")
    for kind, ids in ambiguous.items():
        if kind not in relevant and not (kind=="team" and recognized=="head_to_head"):
            continue
        joined.pop(kind,None)
        state.update(slots=joined,intent=recognized,waiting=kind)
        choices=", ".join(catalog.names["driver" if kind=="other" else kind][i] for i in ids)
        return {"kind":"clarify","intent":recognized,"entities":catalog.display(joined),
                "answer":f"Which {kind} did you mean? {choices}."}
    state.update(slots=joined,intent=recognized,waiting=None)
    turn={"intent":recognized,"entities":catalog.display(joined)}
    if recognized=="prediction":
        return {**turn,"kind":"prediction","answer":"I opened the prediction form. Check the pre-race inputs and press Predict."}
    template=TEMPLATES[recognized]
    for slot in template.slots:
        present = (joined.get("start") is not None if slot=="period" else
                   bool(joined.get("event") or joined.get("circuit")) if slot=="event" else joined.get(slot) is not None)
        if not present or (slot=="other" and joined.get("driver")==joined.get("other")):
            state["waiting"]=slot
            hint={"period":"season or year range","year":"single race or season year","other":"second driver's full name",
                  "event":"Grand Prix or circuit","team":"constructor","driver":"driver's full name"}.get(slot,slot)
            return {**turn,"kind":"clarify","answer":f"Which {hint} should I use?"}
    params={"start":0,"end":9999,"team":None,"before":None,**joined}
    if "event" in template.slots:
        matches=catalog.event(joined)
        if len(matches)>1:
            return {**turn,"kind":"clarify","answer":"Which Grand Prix at this circuit? "+", ".join(m[1] for m in matches)+"."}
        params["race_id"]=matches[0][3] if matches else -1
    scope = bind_season_points(recognized, params, catalog, state.get("gp_only", False))
    params={k:params[k] for k in set(re.findall(r"\$(\w+)",template.query))}
    trace={**turn,"template":recognized,"cypher":template.query.strip(),"params":params,"scope":scope}
    try:
        rows=run_query(graph,recognized,params)
    except GraphAddressError as exc:
        return {**trace,"kind":"graph_error","rows":[],"answer":str(exc)}
    except Exception as exc:
        from neo4j.exceptions import Neo4jError, DriverError
        if not isinstance(exc,(Neo4jError,DriverError, OSError,AttributeError)):
            raise
        return {**trace,"kind":"graph_error","rows":[],"answer":"The knowledge graph is unavailable. Check the Neo4j connection."}
    return {**trace,"kind":"qa" if rows else "empty","rows":rows,"answer":None if rows else EMPTY}
