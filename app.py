"""Streamlit demo for fictional research cases; not a clinical service."""
import hmac
import json
import os
from urllib.parse import urlsplit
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
model_id = os.getenv("DIAEDU_MODEL", "").strip()
base_url = os.getenv("DIAEDU_BASE_URL", "http://127.0.0.1:1234/v1")
parsed_url = urlsplit(base_url)
local_endpoint = parsed_url.hostname in ("localhost", "127.0.0.1", "::1")
access_code = os.getenv("DIAEDU_LIVE_ACCESS_CODE", "")
# Leave the public demonstration available. Do not enable unrestricted live calls
# to a remote service, which can incur inference charges.
live_ready = bool(model_id and (
    (local_endpoint and parsed_url.scheme in ("http", "https")) or
    (parsed_url.scheme == "https" and len(access_code) >= 20 and
     bool(os.getenv("DIAEDU_API_KEY", "")))
))
with st.sidebar:
    st.header("Experiment configuration")
    use_mock = st.toggle("Offline plumbing demo", value=True, disabled=not live_ready)
    if not live_ready:
        st.caption("Live inference is not configured. A model endpoint must be enabled by the administrator.")
    authorized = local_endpoint
    if live_ready and not local_endpoint and not use_mock:
        supplied = st.text_input("Researcher access code", type="password",
                                 help="Provided separately by the research administrator.")
        authorized = bool(supplied and hmac.compare_digest(
            supplied.encode("utf-8"), access_code.encode("utf-8")))
        if not authorized:
            st.info("Enter a valid researcher access code to run live inference.")
    max_calls = st.slider("Maximum calls per iterative / multi-agent arm", 3, 5, 5)
    max_tokens = st.slider("Maximum output tokens per call", 150, 800, 450, 50)
    st.caption("Live mode sends only the selected fictional case to the configured inference server.")
    if not use_mock and live_ready and authorized:
        st.info("Model: " + model_id)
selected = st.selectbox("Select a synthetic case", cases,
                         format_func=lambda x: f'{x["id"]} · {x["complexity"].title()}')
st.write(selected["query"])
st.caption("Draft synthetic scenario; not reviewed by clinical experts.")
if st.button("Run all three architectures", type="primary",
             disabled=not use_mock and not (live_ready and authorized)):
    try:
        if not use_mock and not (live_ready and authorized):
            st.stop()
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
