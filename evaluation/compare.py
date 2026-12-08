"""Run one model on the same frozen packets in both prompt conditions."""
import argparse
import json
from pathlib import Path
from f1.entities import Catalog
from f1.llm import generate
from f1.grounding import reviewed
from .scoring import score,save

def run(model):
    directory=Path("evaluation/results")
    catalog=Catalog()
    packets=json.loads((directory/"gold.json").read_text(encoding="utf8"))
    out=[]
    for case in packets:
        p=case["packet"]
        for style in ("zero","few"):
            response=generate(model,p,style)
            # Keep failures separate from actual model scores and latency.
            metrics={} if response["error"] else score(p,response["answer"],catalog)
            out.append({"id":case["id"],"intent":p["intent"],"style":style,**response,"metrics":metrics})
    # Evaluate a targeted post-generation check on the weakest baseline ratio.
    keys=["correctness","faithfulness","refusal","explanation_fidelity"]
    zero=[r for r in out if r["style"]=="zero" and not r["error"]]
    if not zero:
        raise RuntimeError(f"No successful responses from {model}")
    def mean(key):
        v=[r["metrics"][key] for r in zero if key in r["metrics"]]
        return sum(v)/len(v) if v else 1
    weakest=min(keys,key=mean)
    lookup={c["id"]:c["packet"] for c in packets}
    for r in zero:
        p=lookup[r["id"]]
        if weakest not in r["metrics"]:
            continue
        # The verifier has access only to the application's evidence packet.
        trial = generate(model, p, "zero")
        if trial["error"]:
            r["after_check_error"] = trial["error"]
            continue
        if p["intent"] == "out_of_scope":
            revised = p["decision"]
        else:
            revised = reviewed(trial, p, catalog)["answer"]
        r["after_check"]={"target":weakest,"answer":revised,"raw_answer":trial["answer"],
                          "score":score(p,revised,catalog)[weakest]}
    name=model.replace(":","-").replace("/","-")
    save(directory/(name+".json"),out)
    print(f"{model}: {len(out)} calls, {sum(r['error'] is not None for r in out)} errors.")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    run(parser.parse_args().model)
