# ForgeAI — The Agent That Builds Agents

**OceanAI Jr. GenAI Engineer Campus Recruitment Assignment**

ForgeAI is an autonomous GenAI agent factory that takes a one-paragraph brief and a folder of documents (`PDF`, `CSV`, `TXT`, `MD`) and builds, evaluates, diagnoses, optimizes, and serves a grounded, factory-independent AI agent with honest quality reporting.

---

## Architecture

```text
ForgeAI/
├── app/
│   ├── main.py              # FastAPI backend (/health, /factory/build, /agent/chat)
│   ├── cli.py               # Rich CLI (`build` and `chat` subcommands)
│   ├── ui.py                # Minimal Streamlit interface (Factory + Chat Runner)
│   ├── config.py            # Pydantic Settings (local Ollama & embeddings)
│   ├── factory.py           # End-to-end ForgeFactory orchestrator
│   ├── llm/                 # OllamaClient (JSON mode, retries, token/latency metrics, explicit unavailability errors)
│   ├── schemas/             # Pydantic schemas (requirements, agent, evaluation, optimizer, report)
│   ├── ingestion/           # PyMuPDF PDF + CSV/TXT/MD loaders and configurable chunker
│   ├── retrieval/           # SentenceTransformer embeddings + FAISS/NumPy + BM25 hybrid retriever
│   ├── tools/               # ToolRegistry (csv_lookup, calculator, public_http_api, current_date) + guarded selector
│   ├── intake/              # IntakeInterviewer (<=5 clarifying questions -> RequirementsDoc)
│   ├── groundability/       # GroundabilityGuard (supported / partially_supported / unsupported)
│   ├── generator/           # Declarative AgentDefinition JSON generator
│   ├── runner/              # Generic, factory-independent AgentRunner
│   ├── evaluation/          # Document-grounded EvalGenerator (>=20 cases) + bias-defended AutomatedJudge
│   ├── optimizer/           # CriticOptimizer (max 3 iterations, 4 failure classes, targeted patches + rollback)
│   └── reporting/           # Honest FinalReport generator (JSON + Markdown)
├── prompts/                 # Committed prompts for all stages + synthetic document prompts
├── data/
│   ├── demo1_hr/            # Demo 1: 3 synthetic HR policy PDFs + brief.txt
│   └── demo2_procurement/   # Demo 2: spares_catalogue.csv + 2 synthetic supplier PDFs + brief.txt
├── artifacts/
│   ├── demo1_hr/            # Complete committed artifacts for Demo 1
│   └── demo2_procurement/   # Complete committed artifacts for Demo 2
├── scripts/
│   ├── generate_demo_data.py
│   └── run_demos.py
└── tests/                   # Offline deterministic unit tests + @pytest.mark.ollama integration test
```

---

## Core Requirements Implemented

1. **Intake Interviewer** (`app/intake/interviewer.py`): Inspects the brief and document folder, detects missing requirements, asks at most 5 clarifying questions (CLI, UI, or unattended mode), and produces a structured `RequirementsDoc` (`agent_purpose`, `scope`, `intended_audience`, `tone`, `must_answer_topics`, `must_refuse_topics`, `available_knowledge_sources`, `required_tools`, `output_contract`).
2. **Groundability Guard** (`app/groundability/guard.py`): Audits every requested topic against retrieved evidence using hybrid retrieval scores, snake_case-aware lexical overlap, and local LLM verification. Distinguishes `supported`, `partially_supported`, and `unsupported` topics, blocks generation when a brief is broadly unsupported, and moves unsupported sub-topics into `must_refuse_topics` so the agent refuses rather than hallucinates.
3. **Agent Generator & Tool Registry** (`app/generator/agent_generator.py`, `app/tools/`): Outputs a standalone `agent_definition.json`. Implements `csv_lookup`, `calculator`, `public_http_api`, and `current_date` with strict domain guardrails (e.g., an HR policy assistant receives `[]` tools; ship-spares procurement receives `["csv_lookup", "calculator"]`).
4. **Automatic Evaluation Generation** (`app/evaluation/eval_generator.py`): Auto-generates >=20 cases directly from the uploaded documents spanning `answerable`, `out_of_scope`, `ambiguous`, and `multi_doc` categories, verifying that expected facts exist in source chunks and out-of-scope questions have low corpus overlap.
5. **Automated Judge** (`app/evaluation/judge.py`): Scores grounding, factual correctness, refusal appropriateness, and output contract compliance using hybrid deterministic checks + a blinded local LLM judge, defending against:
   - **Position bias**: Re-evaluates borderline judgments with swapped reference-fact vs. candidate-answer order.
   - **Self-preference bias**: Blinded judge prompt + 60–75% deterministic metric weight (citation recall, normalized number/fact recall, refusal match) + deterministic caps on low fact recall.
   - **Verbosity bias**: Explicit judge rubric + deterministic word-budget overflow and low-unique-token-ratio penalties.
6. **Critic–Optimizer Loop** (`app/optimizer/loop.py`): Evaluates -> classifies every failure into `retrieval_miss`, `prompt_defect`, `hallucination`, or `wrong_refusal` -> applies targeted patches (never full regeneration) -> re-runs evals -> logs `iteration`, `failure_category`, `what_changed`, `why_changed`, `failures_addressed`, `score_before`, `score_after`. Hard-capped at 3 iterations, with regression protection keeping the best-scoring definition.
7. **Honest Reporting** (`app/reporting/reporter.py`): Generates `final_report.json` and `final_report.md` reporting per-iteration scorecards, remaining failures with explanations, changes made, and limitations without inflating scores.
8. **Generic Runnable Product** (`app/runner/agent_runner.py`): `AgentRunner.from_json(path)` loads any `agent_definition.json`, indexes its documents, attaches only configured tools, enforces grounding/refusal gates, and returns cited `ChatResponse` objects.
9. **Two Complete Demonstrations**: Full end-to-end runs committed in `artifacts/demo1_hr/` and `artifacts/demo2_procurement/`.

---

## Setup & Installation (Windows PowerShell)

### 1. Python Environment
Requires **Python 3.12+**. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

### 2. Local Ollama Setup (No Paid API Keys Required)
1. Install Ollama from https://ollama.com and ensure the server is running:
   ```powershell
   ollama serve
   ```
2. Pull the compact local model used in this project (`llama3.2:1b`, ~1.3 GB):
   ```powershell
   ollama pull llama3.2:1b
   ```
3. Optional: copy `.env.example` to `.env` to customize settings:
   ```powershell
   Copy-Item .env.example .env
   ```

> **Fallback & Availability Behavior**: ForgeAI never silently fakes LLM outputs. If Ollama is stopped or the configured model is missing, `OllamaClient.check_health()` raises an explicit `OllamaUnavailableError` with exact startup/pull instructions. For embeddings, `SentenceTransformer` (`all-MiniLM-L6-v2`) is primary with an optional logged TF-IDF fallback if offline without cached weights (`FORGEAI_ALLOW_TFIDF_FALLBACK=true`), and `HybridRetriever` uses FAISS `IndexFlatIP` with an exact NumPy inner-product fallback if the native FAISS DLL cannot initialize.

---

## Running ForgeAI (Windows PowerShell)

### Run the Factory on Any Brief + Document Folder (CLI)
Interactive mode (asks up to 5 clarifying questions):
```powershell
python -m app.cli build --brief "I need a compliance assistant for our maritime SOPs." --docs path\to\docs --out artifacts\custom_run
```

Unattended mode (for automated evaluation / unseen review folders):
```powershell
python -m app.cli build --brief-file path\to\brief.txt --docs path\to\docs --out artifacts\unseen_run --unattended
```

### Run Any Generated Agent (Generic Chat Runner)
```powershell
python -m app.cli chat --agent artifacts\demo1_hr\agent_definition.json
python -m app.cli chat --agent artifacts\demo2_procurement\agent_definition.json
```

### Execute Both Demonstrations End-to-End
```powershell
python scripts/run_demos.py
```

### Launch FastAPI Backend
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Endpoints:
- `GET /health`
- `POST /factory/build`
- `POST /agent/chat`

### Launch Streamlit Web UI
```powershell
streamlit run app/ui.py
```

---

## Running Tests

Deterministic offline tests (no Ollama required):
```powershell
pytest -m "not ollama" -v
```

Live Ollama integration test (requires running Ollama + `llama3.2:1b`):
```powershell
pytest -m ollama -v
```

---

## Executed Demonstration Results (`llama3.2:1b`)

| Demo | Agent Name | Attached Tools | Eval Cases | Iter 0 Score | Best / Final Score | Stopped Reason |
|---|---|---|---:|---:|---:|---|
| **Demo 1 (`artifacts/demo1_hr`)** | HR Policy Assistant for Shore-Based Staff | `[]` | 20 | 0.760 (60.0%) | **0.785 (65.0%)** | `max_iterations_reached_below_target` |
| **Demo 2 (`artifacts/demo2_procurement`)** | Ship-Spare Procurement Assistant | `['csv_lookup', 'calculator']` | 22 | 0.666 (54.5%) | **0.815 (68.2%)** | `max_iterations_reached_below_target` |

Both runs produced and persisted `brief.txt`, `requirements.json`, `groundability_report.json`, `agent_definition_initial.json`, `agent_definition.json`, `eval_set.json`, `eval_results_iter_0.json`..`eval_results_iter_3.json`, `optimization_log.json`, `scorecards.json`, `final_report.json`, and `final_report.md`.

---

## Recruitment Review Demo Script (3 Minutes)

1. **Show Groundability & Tool Guardrails (30s)**:
   - Open `artifacts/demo1_hr/agent_definition.json` (`tools: []`) vs. `artifacts/demo2_procurement/agent_definition.json` (`tools: ["csv_lookup", "calculator"]`).
2. **Show Auto-Generated Evals & Critic–Optimizer Evidence (60s)**:
   - Open `artifacts/demo2_procurement/final_report.md` and `artifacts/demo2_procurement/optimization_log.json` to walk through Iteration 0 (`54.5%`) -> Iteration 1 (`59.1%`, `wrong_refusal` fix) -> Iteration 2 (`68.2%`, `hallucination` fix) -> Iteration 3 regression guard.
3. **Live Generic Agent Chat Demo (60s)**:
   - Run `python -m app.cli chat --agent artifacts\demo2_procurement\agent_definition.json`
   - Ask a CSV + math query: `"What is the unit price of SP-1001 and total for 3 * 420 * 1.18 with V-Stop surcharge?"`
   - Ask an out-of-scope query: `"What is the current crude oil spot price?"` (shows grounded refusal).
4. **Live Unattended Factory Run on Unseen Folder (30s)**:
   - `python -m app.cli build --brief-file <unseen_brief.txt> --docs <unseen_folder> --out artifacts\live_review --unattended`

---

## Known Limitations

- Inference runs on `llama3.2:1b` (1.2B parameters) so local laptops without a large GPU can run the full factory; this compact model occasionally confuses adjacent facts in dense paragraphs or omits secondary conditions in multi-document questions.
- Grounding and refusal rates depend on retrieval threshold calibration (`min_score_threshold`) and document density; complex multi-hop arithmetic still benefits from larger local models (e.g., `llama3.1:8b` or `qwen2.5:7b` via `FORGEAI_OLLAMA_MODEL`).
- Synthetic demonstration datasets are clearly labeled and their creation prompts are committed in `prompts/synthetic_data_generation.txt`.
