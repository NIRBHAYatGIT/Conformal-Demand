# Master's Final-Year AI + Data + FastAPI Capstone — Deep Domain Research

> **Research Date:** December 30, 2026  
> **Target Profile:** Master's Final-Year Capstone / Thesis + High-Conversion Resume & LinkedIn Portfolio  
> **Core Stack:** Python, AI (ML / LLMs / Agents), FastAPI, Modern Data Engineering Libraries

---

## 1. Executive Summary: What Actually Gets Interviews in 2026–2027

Hiring managers and technical leads report severe fatigue from **tutorial-clone portfolios**: untouched Jupyter notebooks on Kaggle CSVs, thin Streamlit wrappers around a single LLM API call, and basic "Chat with a PDF" demos. Because building a basic prototype takes hours, the hiring bar has shifted decisively toward **production-shaped systems engineering + empirical rigor**.

### The Rejection Pile vs. The Interview Pile

| Signal | Immediately Rejected ❌ | Converts to Interviews ✅ |
| :--- | :--- | :--- |
| **Problem Framing** | Generic chatbot / "92% accuracy on Titanic" | Specific high-stakes domain problem with messy, real-world data |
| **AI Architecture** | Single prompt / naive chunk-and-embed RAG | Hybrid retrieval, structured Pydantic outputs, stateful agents (LangGraph), or ML + LLM hybrid |
| **Validation** | "Looks cool when I try a few prompts" | Automated **evaluation harness** (Ragas / DeepEval / benchmark dataset) with baseline vs. improved metrics |
| **Engineering Rigor** | Monolithic notebook | Modular **FastAPI** service, async I/O, Docker Compose, `pytest`, Redis caching, rate limits |
| **Data Layer** | Static local CSV | **Polars / DuckDB** pipelines, Arrow zero-copy, Parquet, vector DB (`pgvector` / Qdrant), streaming or scheduled ingestion |
| **Failure Modes & Cost** | Happy-path only; ignores latency & tokens | Fallback routing, prompt-injection guardrails, **Langfuse / OpenTelemetry** tracing, drift alerts |
| **Academic Novelty** | Off-the-shelf tool chaining | Measurable research hypothesis, ablation study, and reproducible benchmark comparison |
| **README / Presentation** | "Clone repo and run `main.py`" | Engineering case study: baseline, what failed, trade-offs, quantified gains, architecture diagram, live demo |

### The 2026 Modern Python AI & Data Stack

```mermaid
flowchart LR
    U["Unstructured Docs (PDF/HTML)"] --> D["Docling / Layout Parser"]
    S["Structured / Streaming Data"] --> P["Polars + DuckDB (Arrow)"]
    D --> V["pgvector / Qdrant (Hybrid Search)"]
    P --> V
    P --> M["ML Layer (LightGBM / PyTorch / MLflow)"]
    C["Client / Live Demo UI"] --> F["FastAPI + Pydantic v2 (SSE / Async)"]
    F --> A["LangGraph Agent Orchestrator"]
    A --> V
    A --> M
    A --> O["Langfuse + OpenTelemetry + Ragas/DeepEval"]
```

---

## 2. Head-to-Head Comparison of 7 Standout Master's Capstone Ideas

| # | Project Idea | Best Target Job Roles | Core Data & AI Mix | Real Open Datasets / Benchmarks | Master's Thesis Novelty | Build Effort |
| :- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **FinAudit AI** — Verifiable Financial Filing & Table Reasoning Agent | AI Engineer, Applied Scientist, FinTech ML | Docling + Hybrid RAG + Python Calc Sandbox + LangGraph | **SEC EDGAR**, **FinanceBench**, **FinQA**, **TAT-QA**, **ConvFinQA** | Comparing layout-aware table RAG vs. XBRL-grounded tool execution on numerical hallucination | Medium–High |
| **2** | **QueryGuard** — Governed Semantic-Layer Text-to-SQL Analytics Agent | Data Engineer, Analytics Engineer, AI Engineer | DuckDB + Polars + Semantic Layer + Self-Correcting SQL Agent | **BIRD**, **Spider 2.0** (audited subset), custom messy Parquet warehouse | Ablation: raw schema vs. semantic layer vs. execution-feedback loop on silent logical errors | Medium |
| **3** | **FraudOps** — Real-Time Streaming Fraud & Zero-Day Anomaly MLOps Platform | ML Engineer, MLOps Engineer, Data Scientist | Redpanda/Kafka + LightGBM + Isolation Forest + Evidently + MLflow + LLM Triage | **IEEE-CIS Fraud Detection**, **PaySim** | Adaptive retraining trigger under synthetic concept drift + unsupervised zero-day fusion | High |
| **4** | **ConformalDemand** — Probabilistic Demand Forecasting & Inventory Copilot | Data Scientist, ML Engineer, Supply Chain DS | Polars + DuckDB + LightGBM + Adaptive Conformal Inference + What-If Agent | **M5 Forecasting (Walmart)** | Adaptive Conformal Inference (ACI) vs. standard quantile regression under non-stationary retail shifts | Medium |
| **5** | **ClauseAudit** — Precision Contract & Regulatory Compliance Auditor | AI Engineer, NLP Engineer, LegalTech | Docling + Clause-Span Hybrid RAG + Cross-Encoder Eval + NLI Verification | **LegalBench-RAG**, **CUAD**, **ContractNLI**, **PrivacyQA** | Character-span retrieval precision ablation & general vs. legal reranker failure analysis | Medium |
| **6** | **SentinelLog** — AIOps Streaming Log Anomaly & SOC Root-Cause Agent | AIOps / Platform ML, Security AI, Backend + AI | Drain3 + Sequence ML (LSTM/Transformer) + LangGraph RCA Agent | **Loghub (HDFS, BGL)** | Hybrid template-sequence anomaly detector + grounded LLM incident summarization reducing alert fatigue | Medium–High |
| **7** | **MedVerify** — Evidence-Grounded Clinical Trial & FDA Safety Copilot | Applied AI Scientist, Healthcare AI / NLP | Section-Aware Hybrid RAG + Hallucination Detector (HHEM / SLM) + Abstention | **ClinicalTrials.gov**, **DailyMed (FDA)**, **PubMedQA**, **MedHallu**, **BIOBENCH** | Calibrated abstention & citation entailment scoring to suppress high-risk clinical hallucinations | Medium–High |

---

## 3. Deep Breakdown of Each Idea (Features, Architecture, Evaluation & Resume Impact)

### Idea 1: **FinAudit AI** — Verifiable Financial Filing & Table Reasoning Agent
> **Pitch:** *An auditable financial analyst agent that ingests real SEC 10-K/10-Q filings, preserves complex multi-page tables, executes deterministic Python/Polars math instead of LLM mental arithmetic, and cites exact page/table evidence — benchmarked on FinanceBench & FinQA.*

**Why it lands jobs:** Everyone knows vanilla RAG fails terribly on numbers and financial tables. Showing you solved *table corruption + arithmetic hallucinations + citation auditability* screams senior-level engineering. Works brilliantly for **FinTech, Consulting, Big Tech AI Engineer, and GenAI Engineer** roles.

**Core Features (v1 — MVP + Benchmarkable):**
- **Automated SEC EDGAR Ingestion Pipeline:** Fetch 10-K/10-Q filings via SEC API, parse PDFs/HTML with **Docling** to keep multi-column tables, headers, units (`$ in millions`), and footnotes intact.
- **Dual-Store Indexing (Structured + Unstructured):** Store parsed narrative chunks + Markdown tables in **Qdrant / pgvector** (dense + BM25 hybrid search), and XBRL numeric facts in **DuckDB** queried via **Polars**.
- **LangGraph Multi-Step Analyst Agent:**
  1. Query decomposer (breaks comparative questions like *"Compare Apple vs. Microsoft R&D % of revenue FY23–FY25"* into sub-tasks).
  2. Hybrid retriever + metadata filter (ticker, filing year, form type, section).
  3. **Sandboxed Python Calculation Tool** (eliminates LLM mental-math errors; emits reproducible formula trace).
  4. Grounded verifier node that checks every figure in the draft answer against retrieved table cells and tool output.
- **Citation-First FastAPI Backend:** Async SSE streaming of reasoning steps, strict Pydantic v2 response schema (`answer`, `citations[{doc, page, table_id, quote}]`, `calculations[]`, `confidence`), Redis semantic caching.
- **Automated Evaluation Harness:** Run against a curated subset of **FinanceBench** and **FinQA** comparing 3 pipelines: (a) Naive RAG, (b) Hybrid Table-Aware RAG, (c) Hybrid RAG + XBRL/Python Tool Agent. Track numerical accuracy, **Ragas** faithfulness, citation precision, token cost, and p95 latency.
- **Observability:** Full **Langfuse** traces showing every node, retrieval score, tool call, and dollar cost per query.

**Stretch Features (v2 — Wow Factor):**
- **Period-over-Period Redline Diff:** Highlight material changes in Item 1A Risk Factors between consecutive 10-Ks.
- **Visual Chart/Table Cropper:** Render cited PDF page snippet with highlighted bounding box in the demo UI.
- **Model Routing:** Route simple lookups to a fast small model and multi-hop comparisons to a frontier model; measure cost reduction %.

**Academic Thesis Angle:** Quantify the *arithmetic & unit-alignment failure rate* of naive vs. layout-aware vs. neuro-symbolic (RAG + deterministic code execution) architectures on SEC filings.

**Resume Bullet Preview:**
> *Built **FinAudit AI**, a FastAPI + LangGraph financial research platform over SEC EDGAR filings combining Docling table-preserving ingestion, hybrid vector/BM25 retrieval (`pgvector`), and sandboxed Polars computation; evaluated on FinanceBench/FinQA, improving numerical accuracy from X% (naive RAG) to Y% while cutting token cost Z% via Redis semantic caching and Langfuse telemetry.*

---

### Idea 2: **QueryGuard** — Governed Semantic-Layer Text-to-SQL & Analytics Agent
> **Pitch:** *A production-safe natural-language BI agent backed by DuckDB & Polars that replaces brittle raw-schema Text-to-SQL with a governed YAML semantic layer, AST SQL safety checks, and self-correcting execution loops — evaluated on BIRD/Spider subsets.*

**Why it lands jobs:** Directly mirrors the #1 enterprise AI problem right now: business teams want "chat with our warehouse," but raw Text-to-SQL produces **silent logical errors** (wrong join, double-counted revenue, wrong churn window). Appeals heavily to **Data Engineering, Analytics Engineering, and AI Engineering** hiring managers.

**Core Features (v1):**
- **Medallion Data Pipeline (Polars + DuckDB):** Ingest messy multi-table Parquet/CSV datasets through Bronze → Silver → Gold layers with **Pandera / Great Expectations** schema & data quality checks.
- **Governed Semantic Layer (YAML):** Define canonical metrics (`net_revenue`, `30d_retention`, `churn_rate`), allowed dimensions, join graphs, and business glossary terms.
- **LangGraph Self-Correcting SQL Agent:**
  1. Schema linker (retrieves only relevant semantic metrics & columns via vector similarity — handles wide schemas).
  2. SQL generator constrained to DuckDB dialect + governed semantic views.
  3. **SQLGlot AST Safety Gate:** Blocks DDL/DML (`DROP`, `DELETE`, `UPDATE`), enforces row limits and timeout budgets, flags expensive Cartesian joins.
  4. Sandboxed **DuckDB** execution with `EXPLAIN` check; on error or empty sanity result, feeds traceback back to a repair node (max 3 retries, loop-guarded).
  5. Auto-generated **Polars** summary stats + chart spec (Vega-Lite / Plotly JSON) + plain-English explanation.
- **FastAPI Backend:** Async query endpoints, SSE step streaming, rate limiting, audit log table storing every generated SQL, execution time, and user feedback.
- **Benchmark & Ablation Suite:** Evaluate **Execution Accuracy**, **Silent Logical Error Rate**, **Valid SQL Rate**, and **Latency** on a subset of **BIRD** + an internal multi-table e-commerce/SaaS schema (comparing: Raw Schema vs. Schema Linking vs. Semantic Layer + Self-Correction).

**Stretch Features (v2):**
- **Clarification Loop:** Detects ambiguous user queries (e.g., *"Show me best customers"* — by revenue or order count?) and asks before guessing.
- **Query History Few-Shot Memory:** Indexes approved analyst queries in `pgvector` to improve accuracy over time.
- **Automated Anomaly Narrative:** Runs automated DuckDB profiling when a metric spikes/drops unexpectedly.

**Academic Thesis Angle:** Empirical study of **silent logical errors** in Text-to-SQL across raw schema prompting, RAG schema linking, and declarative semantic-layer grounding.

---

### Idea 3: **FraudOps** — Real-Time Streaming Fraud & Zero-Day Anomaly MLOps Platform
> **Pitch:** *An end-to-end streaming fraud detection microservice with sub-50 ms scoring, supervised + unsupervised anomaly fusion, Evidently AI concept-drift detection, automated MLflow retraining, and a LangGraph analyst investigation copilot.*

**Why it lands jobs:** Most students stop at `model.fit()`. This project proves you can build **the entire ML lifecycle**: real-time streaming features, severe class imbalance handling, drift detection, CI/CD shadow deployment, *plus* a modern GenAI triage layer. Killer for **ML Engineer, MLOps, and FinTech Data Science** roles.

**Core Features (v1):**
- **Streaming Replay Pipeline:** Replay **IEEE-CIS** and/or **PaySim** chronologically through **Redpanda** (Kafka-compatible, lightweight in Docker Compose) with realistic burst rates.
- **Online Feature Engineering (Polars / Redis):** Compute sliding-window velocity features (tx count & spend per card/device in last 5m / 1h / 24h) and store low-latency feature vectors in Redis.
- **Dual-Model Scoring Engine (FastAPI):**
  - **Supervised:** **LightGBM / XGBoost** tuned for **PR-AUC** and operational review-capacity threshold (not naive accuracy!).
  - **Unsupervised (Zero-Day):** **Isolation Forest / PyTorch Autoencoder** catching unseen fraud patterns.
  - **Ensemble Risk Router:** Returns `APPROVE`, `MANUAL_REVIEW`, or `BLOCK` + **SHAP** top-5 contributing factors in `<50 ms`.
- **MLOps, Drift & Automated Retraining:**
  - **MLflow** experiment tracking + model registry (`Staging` / `Production` / `Shadow`).
  - **Evidently AI** scheduled drift worker computing PSI / Wasserstein / KS-test scores on live windows; triggers automated retraining pipeline when drift exceeds threshold.
  - **Prometheus + Grafana** live metrics (p95 latency, throughput, flag rate, drift score).
- **LLM Fraud-Case Investigator (LangGraph):** For `MANUAL_REVIEW` alerts only (saves cost!), synthesizes transaction history, velocity spikes, and SHAP values into a structured case summary for human analysts.

**Stretch Features (v2):**
- **Shadow Mode A/B Comparison:** Score live stream with both Production and Candidate models silently before promotion.
- **Synthetic Concept-Drift Simulator:** Toggle attack scenarios (card-testing burst, account takeover, amount shift) in the demo UI to visibly trigger drift alerts and retraining live during your thesis defense!

**Academic Thesis Angle:** Comparing static supervised scoring vs. **hybrid supervised + unsupervised fusion with drift-triggered adaptive retraining** under simulated temporal concept drift.

---

### Idea 4: **ConformalDemand** — Probabilistic Demand Forecasting & Inventory Optimizer
> **Pitch:** *A distribution-free demand forecasting API for retail supply chains combining LightGBM + Adaptive Conformal Inference (ACI) for guaranteed coverage intervals, Polars hierarchical ETL, MLflow MLOps, and a LangGraph what-if scenario planner.*

**Why it lands jobs:** **Conformal Prediction** is one of the hottest applied-statistics topics in industry ML because stakeholders hate brittle point forecasts. Combining mathematically grounded uncertainty quantification + business inventory optimization (safety stock / stockout cost) makes hiring managers lean forward immediately. Ideal for **Data Scientist, Applied Scientist, and ML Engineer** roles.

**Core Features (v1):**
- **Polars + DuckDB ETL on M5 Walmart Dataset:** Process millions of hierarchical daily sales rows (Item → Dept → Store → State) with calendar events, SNAP indicators, and price dynamics without memory blow-up.
- **Point + Probabilistic Forecasting Engine:**
  - Baselines: Seasonal Naive, ETS/ARIMA, **LightGBM** (`MLForecast` / custom lag + rolling features).
  - **Conformal Wrapper:** Implement **Split Conformal Prediction** AND **Adaptive Conformal Inference (ACI)** for distribution-free 80%/90%/95% prediction intervals without Gaussian error assumptions.
- **Inventory Decision Optimizer:** Translate prediction intervals directly into **recommended reorder point, safety stock, expected stockout cost vs. holding cost** (using `scipy.optimize` / newsvendor math).
- **FastAPI Serving + Scenario UI:** Endpoints for single-SKU forecast, batch store-level forecast, coverage-drift report, and "what-if" price/promotion elasticity simulation.
- **MLOps:** **MLflow** tracking across folds (expanding-window temporal CV — zero leakage!), **Evidently** covariate drift monitoring, Docker Compose, GitHub Actions `pytest`.
- **LLM Planning Copilot (LangGraph):** Allows supply-chain planners to ask natural-language questions (*"Which stores in CA risk stockout next week during holidays if price rises 5%?"*) backed directly by DuckDB + forecast optimizer tools.

**Stretch Features (v2):**
- **Hierarchical Reconciliation:** Apply MinT / bottom-up reconciliation so item-level forecasts sum cleanly to store/state totals.
- **Multi-Horizon Calibration Dashboard:** Visualize empirical coverage vs. target coverage (`90%`) over shifting weeks.

**Academic Thesis Angle:** Empirical comparison of **Gaussian intervals, Quantile Regression (pinball loss), Split Conformal, and Adaptive Conformal Inference (ACI)** on coverage validity, interval width (sharpness), and simulated inventory cost on M5.

---

### Idea 5: **ClauseAudit** — Precision Contract & Regulatory Compliance Auditor
> **Pitch:** *An auditable LegalTech/Compliance engine that extracts risky clauses from contracts, checks compliance against policy playbooks using exact character-span retrieval, and proves retrieval quality on LegalBench-RAG, CUAD, and ContractNLI.*

**Why it lands jobs:** Enterprise compliance, procurement, and legal AI are massively funded verticals. Benchmarking against **LegalBench-RAG** (character-level span precision!) shows genuine NLP research maturity — especially demonstrating the known research finding that naive off-the-shelf rerankers can *hurt* legal retrieval!

**Core Features (v1):**
- **Structure-Aware Legal Ingestion (Docling):** Preserve nested section numbering (`12.3(b)`), defined terms cross-references, tables, and exact character offsets.
- **Clause-Level Hybrid Retriever (`pgvector` / Qdrant):** Dense embeddings + BM25 keyword search (crucial for statutory terms and section IDs), plus toggleable reranker for ablation testing.
- **Compliance Playbook & Risk Matrix Engine:** Pydantic-structured checks across 41 CUAD risk categories (unlimited liability, auto-renewal, IP assignment, governing law, change of control, data retention).
- **NLI Groundedness Verifier:** Uses **ContractNLI**-style entailment (`ENTAILMENT`, `CONTRADICTION`, `NOT_MENTIONED`) before marking any clause compliant/non-compliant, with exact inline character-span highlights.
- **FastAPI Backend:** Upload contract PDF/DOCX → async background processing → structured risk report JSON + side-by-side redline export + interactive Q&A with immutable audit log.
- **Benchmark Harness:** Quantified **Precision@k, Recall@k, Character-Span IoU** on **LegalBench-RAG** / **CUAD** / **ContractNLI** subsets comparing chunking strategies (fixed-size vs. clause-boundary vs. hierarchical parent-child) and general vs. domain reranking.

**Academic Thesis Angle:** Investigating chunk granularity, defined-term expansion, and reranker degradation on character-level precision in legal RAG (**LegalBench-RAG**).

---

### Idea 6: **SentinelLog** — AIOps Streaming Log Anomaly & SOC Root-Cause Agent
> **Pitch:** *A streaming IT/security observability engine that parses raw system logs into structured event templates via Drain3, flags sequential anomalies with ML/deep learning, and deploys a LangGraph triage agent to generate grounded root-cause digests.*

**Why it lands jobs:** AIOps, SRE, and Security AI are underserved in student portfolios (almost nobody builds them well!). Huge overlap with **Platform Engineering, Backend/FastAPI, ML Systems, and Cybersecurity AI** roles.

**Core Features (v1):**
- **Streaming Log Ingestion & Drain3 Templatization:** Stream **Loghub (HDFS / BGL)** logs in real time through **Drain3**, transforming noisy unstructured lines into structured `template_id` + parameter JSON stored in **DuckDB / ClickHouse**.
- **Hybrid Anomaly Detection:**
  - Unsupervised baseline (Isolation Forest on sliding-window template counts).
  - Sequential deep model (LSTM / lightweight Transformer, DeepLog-style) predicting expected next event template.
  - Explainable anomaly score + exact triggering sequence snippet.
- **LangGraph Incident Triage Agent:** Groups correlated alerts into a single incident (combats alert fatigue!), queries historical runbook/template KB (RAG), identifies probable root cause + severity, and drafts a structured incident report + safe remediation checklist (with human-in-the-loop gate — never auto-executes destructive commands).
- **FastAPI + WebSocket/SSE Live Console:** Real-time anomaly feed, template drift view (detects *brand-new* log templates from newly deployed bugs/attacks), and incident feedback loop (analyst marks True/False Positive).
- **Evaluation Harness:** Precision / Recall / F1 / Alert-Reduction Ratio on labeled HDFS & BGL splits + **LLM-as-judge** grounding score on root-cause explanations.

**Academic Thesis Angle:** Reducing SOC/SRE alert fatigue by combining online Drain3 template drift, sequential anomaly clustering, and retrieval-grounded root-cause synthesis.

---

### Idea 7: **MedVerify** — Evidence-Grounded Clinical Trial & FDA Safety Copilot
> **Pitch:** *A safety-critical biomedical research copilot over ClinicalTrials.gov, FDA DailyMed drug labels, and PubMed abstracts featuring an open-weights hallucination detector, calibrated abstention, and PMID/NCT citation verification — benchmarked on MedHallu & PubMedQA.*

**Why it lands jobs:** High-stakes domains force you to prove **trustworthiness, abstention, and citation precision**. Benchmark datasets like **MedHallu** let you show exact hallucination detection AUROC and safe abstention curves — rare and deeply impressive for **Applied Scientist / Healthcare AI / Trustworthy AI** roles.

**Core Features (v1):**
- **Structured Biomedical ETL (Polars + DuckDB):** Ingest **ClinicalTrials.gov** JSON/API records, **DailyMed** FDA Structured Product Labels (section-parsed: *Boxed Warning, Indications, Dosage, Adverse Reactions*), and **PubMed** abstracts.
- **Section-Aware Hybrid RAG:** Metadata-filtered retrieval preventing cross-drug contamination.
- **Hallucination Detection & Abstention Gate:** Run an open-weights factual consistency scorer (**Vectara HHEM** or fine-tuned small entailment model) on every claim before returning the response. Automatically abstain (*"Insufficient evidence in indexed FDA/trial sources"*) below calibrated threshold.
- **Deterministic Citation Verifier:** Confirms every cited `NCT_ID` / `PMID` exists in the retrieved set and entails the specific attached sentence.
- **FastAPI + Safety Evaluation Suite:** Evaluate faithfulness, citation precision, hallucination-detection F1/AUROC, and risk-coverage abstention curves on **MedHallu**, **PubMedQA**, and **BIOBENCH** subsets.

**Academic Thesis Angle:** Risk-coverage trade-offs of **calibrated abstention + lightweight NLI hallucination gates** in clinical/regulatory RAG.

---

## 4. Which One Should YOU Pick? (Strategic Recommendation)

Choose based on your **target job title** and **strengths**:

1. **Targeting AI Engineer / GenAI Engineer / Full-Stack AI (Broadest Job Market)**  
   → **#1 FinAudit AI** *(strongest visual demo + immediately recognizable business value + table RAG + Python tool execution + FinanceBench/FinQA)*  
   *(Runner-up: **#2 QueryGuard** if you love SQL & Data Engineering.)*
2. **Targeting Data Engineer / Analytics Engineer / BI + AI**  
   → **#2 QueryGuard** *(Polars + DuckDB medallion pipeline + semantic layer + SQLGlot + BIRD benchmark)*
3. **Targeting ML Engineer / MLOps / FinTech Data Scientist**  
   → **#3 FraudOps** *(streaming Redpanda + LightGBM/Autoencoder + Evidently drift + MLflow + <50 ms FastAPI + live drift simulation)*
4. **Targeting Core Data Scientist / Quantitative / Supply Chain / Applied Stats**  
   → **#4 ConformalDemand** *(strongest mathematical/thesis rigor with Adaptive Conformal Inference + inventory optimization + M5 Walmart)*
5. **Targeting Research-Heavy NLP / Trustworthy AI / Healthcare or LegalTech**  
   → **#5 ClauseAudit** (LegalBench-RAG) or **#7 MedVerify** (MedHallu)

---

## 5. What Makes ANY of These Go Viral on LinkedIn (Launch Checklist)

1. **90-Second Demo GIF / Video at Top of README** — Show the live query, streaming reasoning steps, citation/metric proof, and failure handling.
2. **One Killer Benchmark Chart** — e.g., *"Naive RAG: 41% numerical accuracy vs. FinAudit AI: 86% (FinanceBench subset)"* or *"Static LightGBM collapsed to 0.54 PR-AUC under drift → FraudOps auto-retrained back to 0.89."*
3. **Clean System Architecture Diagram** + **Docker Compose one-command startup** (`docker compose up`).
4. **Live Hosted Link** (Render / Railway / HF Spaces / Fly.io backend + Vercel frontend) so recruiters can click in 10 seconds.
5. **Engineering Post-Mortem Section in README** — Explicitly document 3 things that failed and how you fixed them.
6. **LinkedIn Post Series (4 posts as you build):** (1) Problem & Architecture, (2) Dataset/Data Engineering deep dive, (3) Surprising benchmark/ablation result, (4) Final live demo + GitHub repo + thesis defense lessons.

---

## 6. Key Next Decision for `/gsd-new-project`

To finalize `.planning/PROJECT.md`, `.planning/REQUIREMENTS.md`, `.planning/ROADMAP.md`, `.planning/STATE.md`, and `.planning/config.json`, confirm:
1. **Which project idea** (1–7, or a custom hybrid)?
2. **Target role** you're optimizing your resume for (AI Engineer, ML/MLOps Engineer, Data Engineer, or Data Scientist)?
3. **Compute & budget constraint** (free-tier/local CPU only, modest GPU/Colab, or paid LLM API credits like Gemini/OpenAI)?
4. **Timeline** (e.g., 6 weeks, 12 weeks, 1 semester / 16 weeks) and whether a **written academic thesis paper** is also required alongside the working repo.
