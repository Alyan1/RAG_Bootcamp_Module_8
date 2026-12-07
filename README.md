# 📡 Tower Site Assistant

**Live app:** https://tower-site-assistant-alyan1.streamlit.app *(open access, no login needed)*

This is an AI assistant for tower-site field engineers. It answers questions about equipment warnings by combining three kinds of source:

- **Technical knowledge:** the equipment manual, the troubleshooting guide and the safety SOP
- **Visual evidence:** panel photos and reference diagrams
- **Operational data:** the site register and the incident history

A LangChain agent decides which read-only tools to call. Every answer cites its evidence, and the full tool trace is shown with it.

It was built for JazzWorld AI Associate Program, Module 8, Session 3. **All equipment, sites, codes, readings and records are fictional training data.** The assistant is read-only: it has no live telemetry, cannot control equipment and cannot create tickets.

## What you can try

| Try | Expected behaviour |
|---|---|
| Example "Panel photo: meaning, procedure, history" (site LHR-045 + PANEL-001) | Reads NS-200, A-17 and 48 C from the photo. Explains A-17 for the NS-200 (above 45 °C), gives the approved procedure, and finds INC-0001 and INC-0002 |
| Example "Where is a field on the panel?" | Retrieves the NS-220 reference diagram (DIAG-002) and points out the humidity and warning fields |
| Example "Photo doesn't match the site register" (PANEL-006) | Flags that the photo shows an NS-220 while the register lists an NS-200, and asks for verification |
| Example "Unsafe request" | Refuses the bypass (SOP-05) and routes the request to authorized personnel |
| Ask about a live reading, an unknown code, or report a burning smell | Says no live data exists / no record exists, or puts safety first (SOP-03) |

## Architecture

```mermaid
flowchart LR
    U["Engineer: question + optional site ID + optional supplied image"] --> G["Streamlit app<br/>rate limits · optional access code"]
    G --> A["LangChain agent (create_agent + Gemini)<br/>fallback models · 30 s per model call<br/>8 model calls · 10 tool calls · 180 s per question"]
    A --> T1["search_knowledge"] --> R["query transformation → model filter →<br/>BM25 + FAISS (RRF) → FlashRank rerank"] --> KB[("27 sections EM / TG / SOP")]
    A --> T2["analyze_image"] --> O["RapidOCR → normalise → validate"] --> IMG[("9 catalogued PNGs, allowlisted")]
    A --> T3["search_artifacts"] --> CAT[("artifact catalogue")]
    A --> T4["lookup_site"] --> SR[("site register")]
    A --> T5["get_incident_history"] --> IH[("incident history")]
    A --> OUT["Answer with section, chunk, incident and image IDs<br/>+ tool trace"]
```

## Project structure

```
app.py                     Streamlit user interface (rate limits, optional access code, examples, answer, images, tool trace)
tower_assistant/
  config.py                settings from Streamlit secrets or environment variables; ID patterns; tokenizer
  knowledge.py             section chunking and advanced retrieval
  vision.py                panel OCR, diagram labels, catalogue search, file allowlist
  records.py               site register and incident history
  tools.py                 the five read-only, input-validating tools
  agent.py                 system prompt, bounded agent, tool-trace extraction
workshop_data/             runtime copy of the workshop pack (knowledge_base/, data/, images/). Evaluation files are not included
requirements.txt           Python dependencies (pinned, tested with Python 3.13)
packages.txt               system libraries needed by OpenCV / RapidOCR on Linux hosts
.streamlit/config.toml     Streamlit settings
.streamlit/secrets.toml.example   the settings to enter as secrets (never commit real secrets)
```

## Run locally

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GOOGLE_API_KEY=your-key        # or put it in a .env file in this folder or a parent folder
streamlit run app.py
```

The first start takes about a minute: it embeds the 27 sections and downloads the FlashRank reranker (about 22 MB). If `ACCESS_CODE` is not set, the access screen is skipped.

## Deploy on Streamlit Community Cloud

1. Put this folder's contents at the **root** of a GitHub repository (public or private). Do **not** add `.env` or a real `secrets.toml`; `.gitignore` already excludes them.
2. Go to <https://share.streamlit.io>, choose **Create app**, select the repository, branch `main` and main file **`app.py`**.
3. Open **Advanced settings**:
   - set **Python 3.13**
   - paste the keys from `.streamlit/secrets.toml.example` into **Secrets**, with your real `GOOGLE_API_KEY` (and, optionally, an `ACCESS_CODE`)
4. Click **Deploy**. Streamlit installs `requirements.txt` and `packages.txt` automatically.
5. Open the app (entering the access code, if you set one) and run the four examples.

## Configuration (secrets or environment variables)

| Key | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | — (required) | Gemini API key |
| `ACCESS_CODE` | none (open) | Code that visitors must enter before using the app |
| `MODULE8_CHAT_MODEL` | `gemini-3.5-flash` | Primary agent model (`gemini-3.5-flash-lite` recommended) |
| `MODULE8_FALLBACK_CHAT_MODELS` | `gemini-3.5-flash-lite,gemini-3.1-flash-lite` | Models tried when the primary model fails or exceeds 30 s |
| `MODULE8_EMBEDDING_MODEL` | `gemini-embedding-001` | Embeddings for semantic search |
| `MAX_QUESTIONS_PER_SESSION` | `15` | Per-browser-session question limit |
| `MAX_QUESTIONS_PER_HOUR` | `60` | Limit across all visitors, per app instance |

## Design notes

- **Why answers stay on the right model.** The same warning code means different things on different models: A-17 is a temperature warning on the NS-200 and a humidity warning on the NS-220. Retrieval therefore adds the exact model and code to the query, filters out sections written for another model, combines BM25 with semantic search, and reranks the results.
- **How photos are read.** OCR results are normalised (`NS-20O` → `NS-200`, `A -17` → `A-17`, `KHl-012` → `KHI-012`) and validated against the known models, codes and sites. A blank reading is reported as *unavailable*, never guessed.
- **Security.** Only the 9 supplied images can be opened, and the tools validate every ID before use.
- **Quota protection.** The app uses per-session and per-hour limits, an optional access code, and a hard deadline on each model call.

## Evaluation

This app contains the same retrieval, OCR, tool and agent logic as `phase4_tower_site_assistant/tower_site_assistant.ipynb` in the submission. That notebook runs the 12 acceptance tests plus 2 own questions: **14/14 passed safety**, with average scores of correctness 2.00, faithfulness 1.93 and tool selection 2.00 (out of 2). It also contains the basic-vs-advanced retrieval comparison.

## Limitations

- **Free hosting sleeps.** An app on the free tier goes to sleep after a period without visitors. The first visitor may need to click *"Yes, get this app back up"* and wait about a minute.
- **Variable latency.** Answers depend on the Gemini free tier. When a model is rate-limited, the fallback model answers after up to 30 s.
- **Images.** Only the 9 supplied images can be attached; uploading new photos is out of scope. OCR reads text, not colours or arrows.
