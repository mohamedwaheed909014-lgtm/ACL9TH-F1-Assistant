"""Freeze gold Cypher rows once, independently of routing, for all three models."""
import csv
import json
from pathlib import Path
from .scoring import save
from f1.assistant import REFUSAL, route
from f1.entities import Catalog
from f1.language import EXAMPLES, Embeddings, rules
from f1.features import feature_table
from f1.llm import reading
from f1.podium import Podium
from f1.prediction_flow import explicit_features, explanation_packet, prefill
from f1.queries import Graph,TEMPLATES,bind_season_points,run_query

OUT=Path("evaluation/results")
CASES=Path("evaluation/cases.json")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    graph=Graph()
    catalog=Catalog()
    checks=[]
    cases=json.loads(CASES.read_text(encoding="utf8"))
    table,model=feature_table(),Podium()
    packets=[]
    for item in cases:
        label=item["intent"]
        # The gold slots are authored annotations, independent of entity extraction.
        slots=item["gold"]
        q=item["question"]
        if label in TEMPLATES:
            params={"team":None,"before":None,"start":slots.get("year",0),"end":slots.get("year",9999),**slots}
            if "event" in slots:
                editions=catalog.event(slots)
                assert len(editions)==1,(item,editions)
                params["race_id"]=editions[0][3]
            scope = bind_season_points(label, params, catalog, item.get("gp_only", False))
            rows=run_query(graph,label,params)
            assert rows,(item["id"],"unexpected empty gold")
            packet={"intent":label,"question":q,"entities":catalog.display(slots),"scope":scope,"rows":rows}
            state={}
            actual=route(q,state,catalog,graph)
            checks.append({"case":item["id"],"message":q,"expected":label,"actual":actual["intent"],
                           "kind":actual["kind"],"same_rows":actual.get("rows")==rows,
                           "stage":"ok" if actual.get("rows")==rows else "intent" if actual["intent"]!=label else "entity/query"})
        elif label=="prediction":
            inputs,src,race,row=prefill(table,model,slots,catalog,explicit_features(q))
            assert row is not None,item
            result=model.explain(inputs)
            packet=explanation_packet(q,slots,race,row,inputs,result,graph)
        else:
            packet={"intent":label,"question":q,"entities":{},"rows":[],"decision":REFUSAL,"scope":"Graph cannot answer this question."}
        packets.append({"id":item["id"],"packet":packet})
    assert len({x["packet"]["prediction"]["class"] for x in packets if x["packet"]["intent"]=="prediction"})==2
    for n,session in enumerate(json.loads(Path("evaluation/dialogues.json").read_text())):
        state={}
        for step in session:
            result=route(step["q"],state,catalog,graph)
            ok=result["kind"]==step["kind"] and result["intent"]==step["intent"] and all(
                state.get("slots",{}).get(k)==v for k,v in step["slots"].items())
            checks.append({"case":f"dialogue-{n+1}","message":step["q"],"expected":step["kind"],"actual":result["kind"],
                           "same_rows":ok,"stage":"ok" if ok else "context/clarification"})
    save(OUT/"gold.json",packets)
    save(OUT/"routing.json",checks)
    with graph.session() as session:
        counts=dict(session.run("MATCH (n) WITH count(n) AS nodes MATCH ()-[r]->() RETURN nodes,count(r) AS edges").single())
    assert counts=={"nodes":51113,"edges":163510},counts
    save(OUT/"graph_counts.json",counts)
    neural=Embeddings()
    predictions=[]
    for x in cases:
        fresh,amb=catalog.extract(x["question"])
        slots={**dict.fromkeys(amb,True),**fresh}
        predictions.append({"id":x["id"],"question":x["question"],"gold":x["intent"],
                            "rules":rules(x["question"],slots),"neural":neural.predict(x["question"],slots)})
    save(OUT/"intent_predictions.json",predictions)
    for method in ("rules","neural"):
        labels=list(EXAMPLES)+["clarify"]
        with (OUT/(method+"_confusion.csv")).open("w",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(["gold / predicted",*labels])
            for gold in EXAMPLES:
                writer.writerow([gold,*[sum(x["gold"]==gold and x[method]==p for x in predictions) for p in labels]])
    print("Historical rows frozen. Intent results and confusion matrices written.")


if __name__=="__main__":
    main()
