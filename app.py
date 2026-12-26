"""Streamlit demo for fictional research cases; not a clinical service."""
import json
import os
from pathlib import Path

import streamlit as st

from diaedu.agents import run
from diaedu.llm import MockClient, OpenAICompatible
from diaedu.safety import NOTICE

st.set_page_config(page_title="DiaEdu AI | Research Lab", page_icon="🧪", layout="wide")
st.title("DiaEdu AI · Research Lab")
st.caption("Comparing generalist and specialist-agent architectures for diabetes education")
st.warning(NOTICE + " Do not enter personal or identifiable information.")
cases = json.loads((Path(__file__).parent / "data/scenarios.json").read_text(encoding="utf-8"))
with st.sidebar:
    st.header("Experiment configuration")
    use_mock = st.toggle("Offline plumbing demo", value=True)
    max_calls = st.slider("Maximum calls per iterative / multi-agent arm", 3, 5, 5)
    max_tokens = st.slider("Maximum output tokens per call", 150, 800, 450, 50)
    st.caption("Live mode uses DIAEDU_BASE_URL, DIAEDU_MODEL and optional DIAEDU_API_KEY environment variables. Remote endpoints receive your selected synthetic case.")
    if not use_mock:
        st.info("Model: " + os.getenv("DIAEDU_MODEL", "(not set)"))
selected = st.selectbox("Select a synthetic case", cases,
                         format_func=lambda x: f'{x["id"]} · {x["complexity"].title()}')
st.write(selected["query"])
st.caption("Draft synthetic scenario; not reviewed by clinical experts.")
if st.button("Run all three architectures", type="primary"):
    try:
        client = MockClient() if use_mock else OpenAICompatible.from_env()
        with st.spinner("Running comparison…"):
            results = {}
            results["multi"] = run(client, selected["query"], "multi",
                                   max_calls=max_calls, max_tokens=max_tokens)
            matched = None if results["multi"].status == "error" else max(1, results["multi"].calls)
            results["iterative"] = run(client, selected["query"], "iterative",
                                       max_calls=max_calls, max_tokens=max_tokens,
                                       matched_calls=matched)
            results["single"] = run(client, selected["query"], "single",
                                    max_calls=max_calls, max_tokens=max_tokens)
        for col, (mode, name) in zip(st.columns(3), [
            ("single","Single agent"),("iterative","Iterative generalist"),("multi","Specialist agents")]):
            r=results[mode]
            with col:
                st.subheader(name)
                st.metric("Model calls",r.calls)
                st.metric("Latency",f"{r.latency_s:.3f} s")
                tokens = None if r.prompt_tokens is None or r.completion_tokens is None else r.prompt_tokens+r.completion_tokens
                st.metric("Total tokens",str(tokens) if tokens is not None else "Not reported")
                st.caption("Status: "+r.status)
                if r.routing:
                    st.caption("Routing: "+", ".join(r.routing)+" ("+r.routing_source+")")
                st.write(r.answer)
                with st.expander("Trace"):
                    st.json(r.trace)
        if use_mock:
            st.info("Mock mode demonstrates the software flow only; outputs are not clinical or research evidence.")
    except Exception as e:
        st.error("Configuration or execution failed: "+type(e).__name__)
st.divider()
st.caption("No patient data collection, no diagnosis, no medical device or validated clinical triage.")
