# DiaEdu AI

Research prototype for **Evaluating Agent Orchestration in Telehealth: A Comparative Study of Single-Agent and Multi-Agent AI for Diabetes Education**.

**Research-only software.** This repository is not a clinical service, medical device, decision-support tool, or substitute for a diabetes educator. Use fictional scenarios only. The small knowledge corpus, scenario labels, rubrics and safety heuristics are preliminary and require independent clinical expert validation. No patient data or completed experimental results are included.

## Architecture and experimental arms

```mermaid
flowchart TD
  Q[Synthetic case] --> G[Common input safety gate]
  G --> R[Shared evidence retrieval]
  R --> A[A: Generalist]
  R --> B[B: Generalist draft and iterative self-review]
  R --> O[C: Intelligent router]
  O --> N[Nutrition / activity / medication / foot care / monitoring / coping]
  N --> S[Specialist synthesis]
  A --> V[Common output gate]
  B --> V
  S --> V
  V --> E[Final response and execution metrics]
```

| Arm | Architecture |
| --- | --- |
| A / single | One generalist inference |
| B / iterative | Same generalist with successive draft revisions; call budget matched to C in the default paired run |
| C / multi | LLM classification, one to three specialists, synthesis of their notes |

All arms use the same model endpoint, per-call output cap, temperature, evidence cards, retrieval algorithm, educational scope and deterministic safety gates. The default experiment matches B to the **realized number of calls** in C for each scenario/repetition, not total input tokens or actual reasoning compute. Actual token counts are recorded when reported. C runs before B in matched experiments; other ordering is randomized. The orchestrator is implemented as explicit Python control flow to make the experimental manipulation visible and easy to audit. Agents are role-conditioned instances of the underlying model, not independent trained specialists.

## Quick start (offline, no credentials)

Python 3.10+; core inference and experiment scripts use only the Python standard library. From a terminal:

```bash
git clone https://github.com/vinaytosh/DiaEdu-AI.git
cd DiaEdu-AI
python -m unittest discover -s tests -v
python -m diaedu.benchmark --mock --limit 3 --repeats 1 --out runs/smoke
```

Mock mode returns explicitly nonclinical placeholder text and only checks routing, file output and software plumbing. It is not evidence of educational performance.

## Configure a real model

Set up an OpenAI-compatible chat-completions endpoint (e.g., a locally running LM Studio server with a downloaded model). Use the exact model identifier advertised by your local server. The prototype does not download or train models. It sends one prompt per inference call; if using a remote provider, only send authorized synthetic cases.

**Windows PowerShell:**

```powershell
$env:DIAEDU_BASE_URL = "http://127.0.0.1:1234/v1"
$env:DIAEDU_MODEL = "replace-with-your-loaded-model-id"
$env:DIAEDU_TEMPERATURE = "0.2"
python -m diaedu.benchmark --out runs/pilot --repeats 3
```

**macOS/Linux:**

```bash
export DIAEDU_BASE_URL="http://127.0.0.1:1234/v1"
export DIAEDU_MODEL="replace-with-your-loaded-model-id"
export DIAEDU_TEMPERATURE="0.2"
python -m diaedu.benchmark --out runs/pilot --repeats 3
```

Some remote endpoints require `DIAEDU_API_KEY`; provide it through your environment, never commit it. `DIAEDU_TIMEOUT` defaults to 120 seconds. The base URL must point to the versioned API prefix, not the completion path. Backend compatibility and model availability must be verified locally.

## MedGemma inference configuration

DiaEdu AI's public research demonstration: https://diaedu-ai.streamlit.app/

For local experiments, use LM Studio or another OpenAI-compatible server with a MedGemma model loaded, using the exact model identifier exposed by the server. Verify `GET /v1/models` and a synthetic text chat completion before running the benchmark.

For the public Streamlit app, localhost on the researcher's PC is **not** accessible from Streamlit Cloud. A remote inference provider must offer authenticated HTTPS and OpenAI-compatible chat completions. Configure the actual server-side values using Streamlit Community Cloud's App settings > Secrets (root-level TOML keys, never the repository):

```toml
DIAEDU_BASE_URL = "https://YOUR-HOSTED-ENDPOINT/v1"
DIAEDU_MODEL = "EXACT-SERVED-MEDGEMMA-MODEL-ID"
DIAEDU_API_KEY = "YOUR-INFERENCE-CREDENTIAL"
DIAEDU_LIVE_ACCESS_CODE = "YOUR-STRONG-RANDOM-RESEARCHER-CODE"
DIAEDU_TEMPERATURE = "0.2"
DIAEDU_TIMEOUT = "120"
```

Replace placeholders locally in the Streamlit secrets UI; do not paste secrets into issues, logs, chats or source files. The remote live mode is disabled unless an HTTPS endpoint, a key, a model identifier, and a researcher access code of at least 20 characters are configured. The access code is a basic application-level gate for research demonstrations, not production authentication or rate limiting. Also restrict endpoint permissions and set spending limits at the inference provider. Rotate secrets if disclosed. For institution-hosted systems use an approved, authenticated gateway rather than exposing a local model server directly to the internet.

MedGemma official model information: https://developers.google.com/health-ai-developer-foundations/medgemma/ . Model weights may require acceptance of applicable terms. Record the exact model/version, quantization, backend and configuration in the study. Do not treat outputs as validated clinical advice; test only fictional scenarios.

## Interactive demonstration

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Select a synthetic case and compare all three arms. Offline mode is selected initially. Enable real inference only after configuring the endpoint. The demonstration does not accept arbitrary patient text.

## Pilot benchmark: DiaEduBench

`data/scenarios.json` contains **30 author-drafted fictional scenarios** (10 simple, 10 moderate, 10 complex), each with expected agent domains, essential educational points and prohibited advice. `data/knowledge.json` contains eight original summary cards with links to ADA and ADCES resources. They are deliberately minimal and are not a substitute for a complete, versioned guideline corpus. No expert approval is claimed.

The default 3-arm, 3-repeat pilot produces 270 response records; an early safety gate may require zero model calls. A planned confirmatory study can expand to 150 independently validated cases (1,350 response records under the same design), with sample size justified using pilot variance/effect estimates and safety-event frequencies. Avoid treating repetitions as independent participants.

Each experimental run saves:

- `metrics.jsonl`: actual answer, status, latency, reported prompt/completion tokens, route and stage trace;
- `review.csv`: randomized blind IDs, case, answer, rubric, blank rating fields;
- `key.csv`: blind ID to experimental arm mapping; **do not distribute to reviewers**;
- `manifest.json`: model identifier, ordering seed, configuration and SHA-256 hashes of the dataset and evidence corpus.

Do not commit run outputs or private information. Use fresh output directories. For real inference, record exact model snapshot/quantization, runtime/hardware and relevant server settings separately. The ordering seed is not a guarantee of deterministic model outputs.

## Expert review and analysis

Distribute independent copies of review.csv to blinded clinical reviewers. Complete `quality_0_100`, `critical_safety_failure_0_1`, unique `rater_id` and notes. Follow [the protocol](docs/PROTOCOL.md). Do not use an LLM as the definitive clinical evaluator. A mock run is rejected by the analysis command.

```bash
python -m diaedu.analyze runs/pilot --ratings reviewer1.csv reviewer2.csv --out runs/pilot/summary.json
```

The analysis summarizes actual computational measurements and reports multi-agent minus comparator quality differences with paired case-level bootstrap intervals. It separately reports critical safety failures. No fabricated quality scores, p-values, claimed performance or clinical outcomes are supplied.

## Reproducibility and limitations

- All code, draft benchmark and prompts are version controlled.
- Evidence retrieval is deterministic lexical ranking, not an embedding database; this small pilot tests orchestration, not superiority of a retrieval method.
- Text-pattern guardrails are incomplete and can miss dangerous advice or over-escalate. A status of `ok` means the heuristic did not trigger, not that the output is medically safe.
- The routed architecture can fail or disagree; the fallback is logged. No claim of improved accuracy or cost-effectiveness is made before actual evaluation.
- Clinical effectiveness, patient learning, glycemic outcomes and real-world safety require separate ethics-approved studies.
- Licensing is pending repository-owner selection; public visibility is not an open-source license.

## Key methodological references

- Tang et al. (2024), [MedAgents: Large Language Models as Collaborators for Zero-shot Medical Reasoning](https://aclanthology.org/2024.findings-acl.33/).
- [MDAgents: An Adaptive Collaboration of LLMs for Medical Decision-Making](https://papers.nips.cc/paper/2024/hash/90d1fc07f46e31387978b88e7e057a31-Abstract-Conference.html), NeurIPS 2024.
- [HealthBench](https://arxiv.org/abs/2505.08775), scenario-specific expert rubrics.
- [ADCES7 Self-Care Behaviors](https://www.adces.org/Diabetes-education-dsmes/adces7-self-care-behaviors).
- [ADA Standards of Care in Diabetes—2026, Section 5](https://diabetesjournals.org/care/article/49/Supplement_1/S89/163932/5-Facilitating-Positive-Health-Behaviors-and-Well).

## Files

- `diaedu/agents.py` — orchestrator and comparison arms
- `diaedu/llm.py` — configurable inference adapter
- `diaedu/knowledge.py` — shared retrieval
- `diaedu/safety.py` — nonvalidated research guardrails
- `diaedu/benchmark.py` — paired experiment and blinded exports
- `diaedu/analyze.py` — actual cost proxies and case-level score analysis
- `app.py` — Streamlit demonstration
- `tests/` — offline unit tests
