"""Streamlit entry point. Run from the repository root."""
import uuid
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from neo4j.exceptions import DriverError, Neo4jError

from f1.assistant import route
from f1.entities import Catalog
from f1.features import FEATURES, feature_table
from f1.grounding import reviewed
from f1.llm import MODELS, generate, log_turn, pair
from f1.podium import Podium
from f1.prediction_flow import explanation_packet, explicit_features, historical_trace, prefill
from f1.queries import Graph

st.set_page_config(page_title="F1 Race Desk",page_icon="🏁",layout="wide")
STATE=st.session_state
PROMPT_LABELS = {"zero": "Zero-shot", "few": "Few-shot"}

@st.cache_resource
def graph_connection():
    return Graph()

@st.cache_resource
def resources():
    return Catalog(), Podium()

@st.cache_data
def history():
    return feature_table()

def switch(view):
    STATE.view=view

def new_chat():
    STATE.sid = str(uuid.uuid4())
    STATE.view = "Chat"
    STATE.chat = []
    STATE.dialog = {}
    # A prediction opened from chat also belongs to the conversation.
    for key in ("pending_question", "pending_prediction", "prefill_request",
                "pred_question", "pred_slots", "chosen_driver", "chosen_race",
                "applied", "origin", "initial", "score"):
        STATE.pop(key, None)

def answers(columns, replies, show_style=False):
    for column,reply in zip(columns,replies):
        with column:
            title = reply["model"]
            if show_style:
                title = f"{PROMPT_LABELS[reply['style']]} · {title}"
            st.markdown(f"**{title}**")
            if reply.get("error"):
                st.caption("API connection error")
            elif reply.get("review")=="evidence wording":
                st.caption("Evidence check used the direct reading.")
            st.write(reply["answer"])
            if reply.get("raw_answer"):
                with st.expander("Original model wording (unverified)"):
                    st.write(reply["raw_answer"])

def prompt_comparison(replies):
    if all(not reply.get("error") for reply in replies):
        zero, few = [reply.get("raw_answer", reply["answer"]) for reply in replies]
        st.caption("The original model replies were identical." if zero == few else
                   "The original model replies differed. The checks below use the original wording.")
        measures = {}
        for reply in replies:
            metrics = reply["metrics"]
            measures[PROMPT_LABELS[reply["style"]]] = {
                "All retrieved values mentioned": "Yes" if metrics["correctness"] else "No",
                "Unsupported names or numbers detected": "No" if metrics["faithfulness"] else "Yes",
                "Input tokens": str(reply["input_tokens"]) if reply["input_tokens"] is not None else "—",
                "Output tokens": str(reply["output_tokens"]) if reply["output_tokens"] is not None else "—",
                "Response time": f"{reply['latency_s']:.2f} s",
            }
        st.table(pd.DataFrame(measures))
    with st.expander("Inspect system prompts"):
        for column, reply in zip(st.columns(2), replies):
            column.markdown(f"**{PROMPT_LABELS[reply['style']]}**")
            column.text(reply["prompt"][0]["content"])

def venue_trace(row):
    nodes=[{"id":"race-"+str(row["Race_ID"]),"label":"Race","name":f"{row['Year']} {row['Race']}"},
           {"id":"circuit-"+str(row["Circuit_ID"]),"label":"Circuit","name":row["Circuit"]}]
    edges=[{"source":nodes[0]["id"],"relationship":"AT_CIRCUIT","target":nodes[1]["id"]}]
    from graphviz import Digraph
    dot=Digraph()
    dot.attr(rankdir="LR")
    for n in nodes:
        dot.node(n["id"],f"{n['label']}\n{n['name']}",shape="box")
    dot.edge(edges[0]["source"],edges[0]["target"],label="AT_CIRCUIT")
    st.graphviz_chart(dot.source)
    st.dataframe(nodes,hide_index=True)
    st.dataframe(edges,hide_index=True)
    st.code("(Race)-[:AT_CIRCUIT]->(Circuit)",language=None)

def render_turn(turn):
    with st.chat_message("user"):
        st.write(turn["message"])
    with st.chat_message("assistant"):
        if turn.get("answers"):
            compare_prompts = turn.get("comparison") == "prompt_styles"
            answers(st.columns(2), turn["answers"], show_style=compare_prompts)
            if compare_prompts:
                prompt_comparison(turn["answers"])
        else:
            st.write(turn["answer"])
        if turn["kind"] in ("qa","empty"):
            with st.expander("Retrieved evidence"):
                st.write("Intent",turn["intent"])
                st.json(turn["entities"])
                st.code(turn["cypher"],language="cypher")
                st.write("Parameters",turn["params"])
                if turn["rows"]:
                    if turn["intent"]=="race_venue":
                        venue_trace(turn["rows"][0])
                    st.dataframe(turn["rows"],hide_index=True)
                st.caption(turn["scope"])
                st.caption("Raw rows")
                st.json(turn["rows"],expanded=False)

def chat_view(catalog,graph):
    st.title("Race desk")
    st.caption("Ask about a Grand Prix, compare teammates, or predict a driver's podium chance.")
    comparison = st.radio("Compare", ["Two models", "Zero-shot vs few-shot"], horizontal=True)
    if comparison == "Two models":
        left, right = st.columns(2)
        first = left.selectbox("First model", MODELS, key="model_one")
        second = right.selectbox("Second model", [m for m in MODELS if m != first], key="model_two")
    else:
        model = st.selectbox("Model for both prompts", MODELS, key="prompt_model")
        st.caption("Both prompts use the same question and retrieved results. Few-shot adds a worked example.")
    for turn in STATE.chat:
        render_turn(turn)
    question=st.chat_input("Ask about Formula 1")
    if not question:
        return
    turn=route(question,STATE.dialog,catalog,graph)
    turn["message"]=question
    if turn["kind"]=="qa":
        packet={k:turn[k] for k in ["intent","entities","rows","scope"]}
        packet={"question":question,**packet}
        if comparison == "Zero-shot vs few-shot":
            turn["comparison"] = "prompt_styles"
            with st.spinner("Running both prompts on the same results…"):
                replies = [generate(model, packet, style) for style in ("zero", "few")]
        else:
            replies = pair([first, second], packet)
        turn["answers"] = [reviewed(reply, packet, catalog) for reply in replies]
    if turn["intent"]=="prediction":
        previous=STATE.get("pending_question","") if STATE.get("pending_prediction") else ""
        combined=(previous+" "+question).strip()
        STATE.pending_prediction=turn["kind"]=="clarify"
        STATE.pending_question=combined
        if turn["kind"]=="prediction":
            STATE.prefill_request={"slots":dict(STATE.dialog["slots"]),"question":combined}
            STATE.view="Prediction"
    elif turn["kind"] not in ("refusal","clarify"):
        STATE.pending_prediction=False
    STATE.chat.append(turn)
    log_turn(STATE.sid,question,turn)
    st.rerun()


def prediction_view(catalog,model,graph):
    st.title("Podium prediction")
    st.caption("Estimate a single driver's chance after qualifying and before lights out.")
    table=history()
    if "prefill_request" in STATE:
        request=STATE.pop("prefill_request")
        STATE.pred_slots=request["slots"]
        STATE.pred_question=request["question"]
        STATE.chosen_driver=STATE.pred_slots.get("driver")
        matches=catalog.event(STATE.pred_slots)
        STATE.chosen_race=matches[0][3] if len(matches)==1 else None
        STATE.applied=None
        STATE.pop("score",None)
    if "pred_slots" not in STATE:
        STATE.pred_slots={}
        STATE.pred_question=""
    race_labels={r[3]:f"{r[0]} · {r[1]}" for r in reversed(catalog.races)}
    l,r=st.columns(2)
    driver=l.selectbox("Driver (optional)",[None,*sorted(catalog.names["driver"],key=catalog.names["driver"].get)],
                       format_func=lambda k:catalog.names["driver"].get(k,"Manual features"),key="chosen_driver")
    race_id=r.selectbox("Grand Prix (optional)",[None,*race_labels],
                        format_func=lambda k:race_labels.get(k,"Manual features"),key="chosen_race")
    race_meta=next((r for r in catalog.races if r[3]==race_id),None)
    slots=dict(STATE.pred_slots)
    slots["driver"]=driver
    slots.update(event=race_meta[1] if race_meta else None,year=race_meta[0] if race_meta else None,
                 circuit=race_meta[2] if race_meta else None)
    sourcekey=(driver,race_id,STATE.pred_question)
    original,new_origin,race,row=prefill(table,model,slots,catalog,explicit_features(STATE.pred_question))
    if STATE.get("applied")!=sourcekey or "v_grid" not in STATE:
        STATE.applied=sourcekey
        STATE.origin=new_origin
        STATE.initial=original
        STATE.pop("score",None)
        for key,v in original.items():
            STATE["v_"+key]=str(int(v)) if key in ("grid","qualifying_position") and float(v).is_integer() else str(v)
    defaults=[k for k in FEATURES if STATE.origin[k]!="Entered in chat"
              and STATE.get("v_"+k)==(str(int(STATE.initial[k])) if k in ("grid","qualifying_position") and float(STATE.initial[k]).is_integer() else str(STATE.initial[k]))]
    # Gray fields were populated by the app. Every field stays editable.
    css=", ".join(".st-key-v_"+k+" input" for k in defaults)
    if css:
        st.markdown("<style>"+css+"{background-color:#e5e7eb;color:#374151}</style>",unsafe_allow_html=True)
    st.caption("Gray fields are pre-filled. Each field identifies its source. Grid 0 means a pit-lane start and uses Milestone 1's fitted imputer.")
    if STATE.pred_question:
        st.write("Chat request",STATE.pred_question)
    if driver is not None and race and row is None:
        st.info("The dataset has no entry for this driver at this edition. The form uses training medians for missing features.")
    with st.form("score_form"):
        columns=st.columns(2)
        values={}
        for i,(key,label) in enumerate(FEATURES.items()):
            lo,hi=model.limits[key]
            unit=("Whole position" if i<2 else "Percent slower than session best" if i==2 else
                  "Difference in podium rates" if "lift" in key else "Fraction")
            values[key]=columns[i%2].text_input(label,key="v_"+key,
                help=f"{unit}. Observed range {lo:.12g} to {hi:.12g}. Source: {STATE.origin[key]}.")
        choice=st.selectbox("Explanation model",MODELS)
        submit=st.form_submit_button("Predict",type="primary")
    if submit:
        STATE.pop("score",None)
        try:
            model.validate(values)
        except ValueError as exc:
            st.error(str(exc))
            log_turn(STATE.sid,STATE.pred_question or "Manual prediction",{"kind":"invalid","intent":"prediction","entities":catalog.display(slots),"answer":str(exc)})
            return
        inputs={k:float(v) for k,v in values.items()}
        with st.spinner("Scoring the row and calculating its local explanation…"):
            result=model.explain(inputs)
            q=STATE.pred_question or "Explain this manual pre-race feature row."
            try:
                packet=explanation_packet(q,slots,race,row,inputs,result,graph)
                contextual=graph is not None
            except (OSError,DriverError,Neo4jError):
                packet=explanation_packet(q,slots,race,row,inputs,result,None)
                contextual=False
            reply=reviewed(generate(choice,packet),packet,catalog)
            actual=int(row.positionOrder) if row is not None else None
            STATE.score=(result,packet,reply,actual,contextual)
            traces=historical_trace(slots,race,row,graph) if contextual else []
            log_turn(STATE.sid,q,{"kind":"prediction","intent":"prediction","entities":catalog.display(slots),
                "template":[t["template"] for t in traces],"cypher":[t["cypher"] for t in traces],
                "params":[t["params"] for t in traces],
                "rows":packet["historical_rows"],"features":inputs,"prediction":result,"answers":[reply]})
    if "score" in STATE:
        result,packet,reply,actual,contextual=STATE.score
        a,b,c=st.columns(3)
        a.metric("Podium probability",f"{result['probability']:.1%}")
        b.metric(f"Class at threshold {result['threshold']:.0%}",result["class"])
        c.metric("Historical finish",f"P{actual}" if actual is not None else "Unknown")
        plot,words=st.columns(2)
        effects=pd.Series(result["contributions_pp"]).sort_values()
        with plot:
            fig,ax=plt.subplots(figsize=(6.5,4.4))
            ax.barh(effects.index,effects.values,color=["#a24d30" if n<0 else "#16755a" for n in effects])
            ax.axvline(0,color="#404040",linewidth=.8)
            ax.set_xlabel("Change in podium probability (percentage points)")
            ax.set_title(f"Local SHAP · baseline {result['baseline']:.1%}")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        answers([words],[reply])
        if not contextual:
            st.caption("The historical graph context was unavailable for this prediction.")
        with st.expander("Evidence for this prediction"):
            st.json(packet)

def main():
    if "sid" not in STATE:
        new_chat()
    try:
        catalog,model=resources()
    except FileNotFoundError as exc:
        st.error(f"Project data is missing ({Path(exc.filename).name}). Follow the setup in README.md.")
        return
    try:
        graph=graph_connection()
    except (FileNotFoundError,KeyError,ValueError):
        graph=None
    st.sidebar.title("F1 Race Desk")
    st.sidebar.button("Chat",on_click=switch,args=("Chat",),use_container_width=True)
    st.sidebar.button("Prediction",on_click=switch,args=("Prediction",),use_container_width=True)
    st.sidebar.button("New chat", on_click=new_chat, use_container_width=True,
                      help="Clear the conversation and start your next question with an empty session cache.")
    st.sidebar.subheader("Session cache")
    st.sidebar.json({"intent":STATE.dialog.get("intent"),**catalog.display(STATE.dialog.get("slots",{}))})
    if graph is None:
        st.sidebar.caption("Set up config.txt to connect Neo4j.")
    if STATE.view=="Chat":
        chat_view(catalog,graph)
    else:
        prediction_view(catalog,model,graph)

if __name__=="__main__":
    main()
