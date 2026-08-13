# HR Policy Assistant

An agentic AI system for HR policy and operations tasks using RAG (Retrieval-Augmented Generation) and MCP (Model Context Protocol).

## Features

- **Policy RAG**: Semantic search over company policy documents with citations
- **Agentic Workflows**: Multi-step HR tasks including PTO requests, remote work eligibility, benefits questions
- **MCP Integration**: 8 tools exposed via Model Context Protocol
- **Web Interface**: Chat interface for HR policy questions
- **Deployment Ready**: Free-tier compatible

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI-compatible API key (chat; defaults to DeepSeek's `https://api.deepseek.com/v1`)
- An `EMBEDDING_API_KEY` for the cloud embedder (SiliconFlow / BAAI/bge-m3) — only required when `EMBEDDING_BACKEND=api` (the default)

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd hrqa

# Create virtual environment
python -m venv venv
source venv/Scripts/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set environment variables
export OPENAI_API_KEY="your-api-key"  # Windows: set OPENAI_API_KEY=your-api-key

# Run the application
python -m src.api.main
```

### Running MCP Server Separately

```bash
# Terminal 1: Start MCP server
cd src/mcp
python app.py

# Terminal 2: Start main application
cd src/api
python main.py
```

### Running Together

```bash
python -m src.api.main
```

The application will start on http://localhost:8000

## Project Structure

```
hrqa/
├── policies/                    # HR policy documents (markdown)
│   ├── pto-policy.md
│   ├── remote-work-policy.md
│   ├── expense-policy.md
│   ├── data-security-policy.md
│   ├── benefits-policy.md
│   ├── onboarding-policy.md
│   ├── leave-policy.md
│   ├── workplace-conduct-policy.md
│   └── equipment-policy.md
├── mock_data/                   # Synthetic employee data
│   ├── employees.json
│   ├── pto_balances.json
│   ├── benefits.json
│   └── hr_tickets.json
├── src/
│   ├── rag/                    # RAG system
│   │   ├── document_loader.py
│   │   ├── chunker.py
│   │   ├── embedder.py
│   │   ├── vector_store.py
│   │   ├── retriever.py
│   │   ├── generator.py
│   │   └── rag_pipeline.py
│   ├── mcp_server/            # MCP server (the brief says "mcp/ or equivalent")
│   │   ├── server.py
│   │   ├── tools.py
│   │   ├── client.py
│   │   └── app.py
│   ├── agent/                  # Agent orchestrator
│   │   ├── planner.py
│   │   ├── executor.py
│   │   └── orchestrator.py
│   └── api/                    # FastAPI web app
│       └── main.py
├── tests/                       # Unit tests
├── evaluation/                  # Evaluation scripts
├── docs/                        # Documentation
├── .github/workflows/          # CI/CD pipeline
└── requirements.txt
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/health` | GET | Health check with MCP status |
| `/chat` | POST | Send HR question |
| `/capabilities` | GET | Get agent capabilities |
| `/demo/manager-lookup` | GET | Run manager-lookup demo (Demo 1) |
| `/demo/remote-work` | GET | Run remote-work demo (Demo 2) |

### Example Chat Request

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Can I take 3 days of PTO next week?",
    "employee_id": "EMP001"
  }'
```

## MCP Tools (8 Tools)

1. **lookup_employee_profile** - Get employee information
2. **check_pto_balance** - Check PTO balance
3. **lookup_benefits_status** - Check benefits enrollment
4. **create_mock_hr_ticket** - Create HR ticket (mock)
5. **draft_hr_email** - Draft HR email (mock)
6. **check_policy_compliance** - Check policy compliance
7. **search_policy_documents** - Search policy documents
8. **get_policy_section** - Get specific policy section

## Demo Tasks

### Demo 1: Manager Lookup (Identity Resolution)

```
User: Who is my manager? My employee ID is EMP002.

Expected Flow:
1. Implicit employee resolution (regex extracts "EMP002" from the prompt)
2. Look up employee profile → manager_id (EMP001)
3. Look up the manager's profile → name, title, location
4. Return a grounded answer that cites the manager_id link

Demonstrates: implicit entity resolution, two-step MCP tool use
(lookup_employee_profile × 2), and the orchestrator's system
guardrail that records every required tool call.
```

### Demo 2: Out-of-State Remote Work Compliance

```
User: Can I work remotely from another state for 6 weeks? My employee ID is EMP002.

Expected Flow:
1. Implicit employee resolution (regex extracts "EMP002" from the prompt)
2. Look up employee profile (work_arrangement = "remote")
3. Check policy compliance for the remote_work policy area
4. Search policy documents for "out-of-state remote work consecutive days"
5. Return a grounded answer that cites Remote Work Policy §6.1 and §7.2

Demonstrates: full agent loop with three tool types (profile,
compliance, RAG), policy-guardrail enforcement, and
multi-source citation.
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_rag.py -v

# Run with coverage
pytest --cov=src tests/
```

## Evaluation

```bash
# Run evaluation (real DeepSeek chat + real RAG + real MCP subprocess)
python -m evaluation.run_evaluation              # main run
python -m evaluation.run_evaluation --ablation   # main + chunk × k grid

# Mock-only counterpart (no LLM, exercises the rest of the pipeline)
python -m evaluation.run_mock_evaluation

# Each run writes:
#   evaluation/results.json                       (latest, authoritative)
#   evaluation/REPORT.md                          (markdown summary)
#   evaluation/snapshots/results_<real|mock>_<timestamp>.json  (per-run snapshot)
#   evaluation/snapshots/HISTORY.md               (progress curve, human-readable)
#   evaluation/snapshots/history.csv              (progress curve, machine-readable)
```

`evaluation/snapshots/HISTORY.md` shows the **progress curve** of the
agent over every run we have on record (18 runs as of 2026-08-10,
`pass_rate` trending from 0% → 100% on the 20-question evaluation
set; groundedness 0% → 89.7%; citation 0% → 95%).

## Deployment

### Render (Free Tier)

The repository ships with a `render.yaml` blueprint, so Render will pick up the
exact configuration below when you connect the repo. The blueprint treats the
web app, agent orchestrator, MCP server, and local FAISS vector store as a
single free-tier Web Service (matching the architecture document's "single
Render web service" recommendation).

#### Render Dashboard Settings

| Field | Value |
| --- | --- |
| **Branch** | `master` |
| **Root Directory** | `.` (project root) |
| **Build Command** | `./build.sh` |
| **Start Command** | `python -m src.api.main` |
| **Instance Type** | Free |

#### Required Environment Variables

Set these in the Render dashboard under **Environment → Environment Variables**
(or override `OPENAI_BASE_URL` if you use a non-OpenAI provider):

| Key | Required | Example / Default |
| --- | --- | --- |
| `OPENAI_API_KEY` | ✅ | `sk-...` (your provider key) |
| `OPENAI_BASE_URL` | optional | `https://api.deepseek.com/v1` (defaults to OpenAI) |
| `OPENAI_MODEL` | optional | `deepseek-v4-flash` |
| `POLICIES_DIR` | optional | `policies` |
| `VECTOR_STORE_PATH` | optional | `./data/vector_store` |
| `EMBEDDING_BACKEND` | optional | `api` (`local` also supported) | `api` uses SiliconFlow's BGE-M3 (cloud, ~0 MB RSS); `local` uses fastembed ONNX (~150 MB RSS, offline dev only). |
| `EMBEDDING_MODEL` | optional | `BAAI/bge-m3` (cloud) / `all-MiniLM-L6-v2` (local) | Model name on the active backend. |
| `EMBEDDING_API_KEY` | required when `EMBEDDING_BACKEND=api` | — | SiliconFlow API key. |
| `EMBEDDING_BASE_URL` | required when `EMBEDDING_BACKEND=api` | `https://api.siliconflow.cn/v1` | OpenAI-compatible embeddings endpoint. |
| `EMBEDDING_DIMENSION` | optional | inferred from first call | Override when the embedder does not advertise its dimension. |
| `APP_HOST` | optional | `0.0.0.0` |
| `MCP_PORT` | optional | `8001` (internal subprocess only) |
| `PYTHON_VERSION` | optional | `3.11.10` (set via `runtime.txt`) |
| `PYTHONUNBUFFERED` | optional | `1` |
| `HF_HUB_DISABLE_SYMLINKS_PREVENTION` | optional | `1` |

The `render.yaml` already declares every variable except
`OPENAI_API_KEY` and `EMBEDDING_API_KEY`, which are marked
`sync: false` so you must set them manually.

#### One-Click Deploy via Blueprint

1. Push the repo to GitHub on the `master` branch.
2. In Render, click **New → Blueprint**, point at the repo, and accept the
   plan. Render will:
   - detect `render.yaml`,
   - create the `hrqa-web` Web Service,
   - run `./build.sh` (installs deps and pre-builds the FAISS index),
   - start the app with `python -m src.api.main`.
3. In the service's **Environment** tab, paste your `OPENAI_API_KEY`
   (and optionally `OPENAI_BASE_URL`).
4. Wait for the first deploy to finish. The service exposes the chat UI and
   `/chat`, `/health`, `/capabilities`, and `/demo/*` endpoints under the
   automatic `*.onrender.com` URL.

#### Cold-Start Behavior

Render's free tier spins the service down after ~15 minutes of
inactivity. The first request after a spin-down wakes the container.
The lifespan is split into a **cheap phase** (only env-var reading
and `asyncio` primitives, blocking `listen()`) and a **heavy phase**
(MCP subprocess, RAG pipeline, agent orchestrator) that runs in a
background task. The embedder model itself is built lazily on first
use.

| Phase | Expected latency on Render free |
| --- | --- |
| First `/health` response after spin-down | ~1 s |
| Heavy init (background task) | ~5–8 s |
| First `/chat` (cold, including first cloud-embedder POST) | ~16 s end-to-end |
| First `/chat` (warm) | ~5–15 s |
| Chat P50 (warm) | ~8 s |
| Chat P95 (warm) | ~18 s |

> The "First `/chat` cold = 60 s" line in earlier revisions of this
> README reflected the pre-migration local `all-MiniLM-L6-v2` embedder
> (ONNX, ~150 MB RSS). After switching to `CloudEmbedder("BAAI/bge-m3")`
> via SiliconFlow, the dominant cold-start cost is the DeepSeek chat
> round-trip, not the embedder load. Measured cold-start on the
> deployed service is ~16 s, which lines up with
> `evaluation/results.json` `cold_start_ms = 16 279`. See
> `docs/deployed.md` for the full cold-start analysis and
> `docs/CHALLENGES.md §embedding-OOM` for the OOM incident this
> migration fixes.

Hit `/health` once before a recorded demo so heavy init is already
finished by the time the camera starts. See `docs/deployed.md` for
the full cold-start analysis and `docs/CHALLENGES.md §31` for the
post-mortem of the earlier "service never came up on free tier"
incident this design fixes.

### Railway

1. Create new Railway project
2. Connect repository
3. Configure environment variables
4. Deploy

## Documentation

- [Design & Evaluation](docs/design-and-evaluation.md) - Architecture and evaluation results
- [AI Tooling Usage](docs/ai-tooling.md) - How AI tools were used
- [Deployment Guide](docs/deployed.md) - Deployment instructions

## License

MIT
