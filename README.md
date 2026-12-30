# NutriScore AI — Full-Stack Multimodal Supermarket Food Nutrition Advisor

Full-stack AI application combining predictive data mining, Retrieval-Augmented Generation (RAG), multimodal nutrition-label photo extraction, a LangGraph ReAct agent with human-in-the-loop safety approvals, MongoDB persistence, and Docker Compose deployment.

## Key Capabilities

- **Predictive Data Mining & Modeling (`data_mining_and_modeling/`):** Tuned LightGBM multi-class classifier (**91.05% Accuracy**, **0.8931 Macro-F1**, **0.9924 ROC-AUC**) trained on 22,666 cleaned real-world Open Food Facts supermarket products to predict Nutri-Score grades (**A–E**), served via FastAPI (`POST /predict`) with automatic unit conversion (`kJ -> kcal`, `sodium mg -> salt g`) and per-category median imputation.
- **RAG Knowledge Pipeline (`backend/rag/` & `rag_evaluation/`):** Section-aware overlapping chunking (`700/120`, 34 chunks) + `gemini-embedding-001` (3,072-dim asymmetric embeddings) + cosine similarity retrieval over 5 authoritative nutrition guidelines (WHO Healthy Diet/Sugars/Sodium, MOH Malaysia MDG 2020 & Healthier Choice Logo/SSB tax, Nutri-Score FAQ, and UK FSA Traffic-Light Guide), achieving **100% Hit@4**, **MRR@4 = 1.000**, **100% citation rate**, and verified out-of-scope refusal.
- **Multimodal LangGraph Agent (`backend/agent/`):** Powered by Google Gemini (`gemini-3.5-flash-lite`) with Gemini Vision packaging photo extraction (`POST /vision/extract`), per-day persistent chat history, Food Diary & Healthy Shopping List tools, and backend-enforced **one-time user confirmation** before updating or deleting stored records.
- **Full-Stack Web App & Containerized Deployment (`frontend/`, `backend/`, `docker-compose.yml`):** Three-tab Streamlit UI (`AI Nutrition Advisor` with monthly Chat Calendar & per-turn photo upload, `Food Diary & Shopping List` with synced WHO progress bars, and `Database History`), unified FastAPI backend, and MongoDB 7 orchestrated via Docker Compose.

---

## Repository Structure

```text
.
├── backend/                     # Unified FastAPI API, LightGBM predictor, RAG, Vision, LangGraph Agent, MongoDB, Dockerfile
├── frontend/                    # Streamlit 3-tab web application & Dockerfile
├── data_mining_and_modeling/    # Open Food Facts dataset, Jupyter notebook, 9 EDA/model figures, trained model & metrics
├── rag_evaluation/              # Automated 6-question RAG evaluation script & evaluation reports
├── demo_assets/                 # Sample nutrition-label images & end-to-end demo prompts
├── tests/                       # Full-stack integration test suite
├── docker-compose.yml           # Single-command deployment (MongoDB 7 + FastAPI + Streamlit)
├── .dockerignore                # Excludes secrets & local caches from Docker image builds
└── .env.example                 # Environment variable template (no real API keys)
```

---

## Public Docker Hub Images

- **Backend:** https://hub.docker.com/r/jkkk1/nutriscore-backend
- **Frontend:** https://hub.docker.com/r/jkkk1/nutriscore-frontend

---

## Quick Start with Docker Compose (Recommended)

### 1. Configure Environment Variables

Copy `.env.example` to `.env` in the repository root and insert your Google Gemini API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_real_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
DOCKERHUB_USERNAME=jkkk1
MONGODB_URI=mongodb://localhost:27017
MONGODB_DB=food_nutrition_ai
```

> **Security Note:** Never commit `.env` or include real API keys in source code or Docker images.

### 2. Pull Public Images and Launch All Services

Make sure **Docker Desktop** is running, then execute from the repository root:

```powershell
docker compose pull
docker compose up -d
```

Once started:
- **Web Interface (Streamlit):** http://localhost:8501
- **Backend API & Swagger Docs (FastAPI):** http://localhost:8000/docs
- **MongoDB 7:** `localhost:27017` (database: `food_nutrition_ai`, persistent volume: `mongo_data`)

To stop all containers (while preserving MongoDB volume data):
```powershell
docker compose down
```

---

## Alternative: Run Locally Without Docker

Install backend and frontend dependencies (`pip install -r backend/requirements.txt -r frontend/requirements.txt`), configure `.env`, and start two terminals from the repository root:

```powershell
# Terminal 1 — FastAPI Backend
uvicorn backend.main:app --reload --port 8000

# Terminal 2 — Streamlit Frontend
streamlit run frontend/app.py
```

*(When MongoDB is not running locally, the backend automatically falls back to local JSON persistence inside `backend/local_store/`.)*

### Run Evaluation & Integration Tests

```powershell
python rag_evaluation/evaluate_rag.py
python tests/test_fullstack.py
```

---

## FastAPI Endpoints Overview

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` and `/health` | Service status, model/RAG readiness, and active database backend |
| `POST` | `/predict` | Predict Nutri-Score (A–E) with unit conversion, imputation & UK FSA warnings |
| `POST` | `/ask` | Grounded RAG Q&A over nutrition guidelines with inline source citations |
| `POST` | `/ingest` | Re-chunk and re-embed guideline documents into MongoDB / vector store |
| `POST` | `/vision/extract` | Parse packaged food nutrition labels via Gemini Vision |
| `POST` | `/agent/chat` | Text/base64 interaction with the LangGraph Gemini Agent |
| `POST` | `/agent/chat-with-image` | Multipart photo upload + Agent conversation |
| `GET` | `/agent/chat-history` | Retrieve per-day saved conversation transcripts & calendar dates |
| `GET/POST` | `/agent/pending-actions` & `.../resolve` | Inspect and approve/reject one-time sensitive diary/shopping edits or deletions |
| `GET/POST/DELETE` | `/diary` & `/shopping-list` | View WHO daily progress and manage Food Diary & Healthy Shopping List items |
| `GET` | `/history` | Inspect stored prediction and agent audit logs grouped by date |
