# Finance Research Agent

A Databricks-based multi-agent AI system for financial research using SEC filings, LangGraph orchestration, and semantic search.

## Overview

This project builds an AI-powered finance research agent that can answer complex questions about publicly traded companies by:
- Processing SEC filings (10K, 10Q, 8K, Earnings Reports) through a multi-layer data pipeline
- Enabling semantic search via Vector Search indexes
- Orchestrating multiple specialized agents with a supervisor pattern
- Supporting stateful multi-turn conversations via Lakebase

## Pipeline Architecture

```mermaid
flowchart TB
    subgraph Input["Input Data"]
        PDF[("SEC Filing PDFs")]
        ENT[("Entity Mappings")]
        EVAL[("Evaluation Data")]
        GENIE[("Financial Data")]
    end

    subgraph Setup["Setup Stage"]
        S1["01_upload_pdfs_to_volume.py"]
        S2["02_ingest_entities_and_evals.py"]
        S3["03_ingest_genie_data.py"]
        S4["04_create_genie_space.py"]
    end

    subgraph Bronze["Bronze Layer"]
        B1["01_extract_file_metadata.py"]
        TB[("sec_docs_bronze")]
    end

    subgraph Silver["Silver Layer"]
        SV1["02_parse_documents.py"]
        TS1[("sec_docs_silver_parsed_docs_raw")]
        TS2[("sec_docs_silver_pages")]
        TS3[("sec_docs_silver_elements")]
    end

    subgraph Gold["Gold Layer"]
        G1["03_aggregate_pages.py"]
        TG[("sec_docs_gold_pages")]
    end

    subgraph Platinum["Platinum Layer"]
        P1["04_summarize_pages.py"]
        TP[("sec_docs_platinum")]
    end

    subgraph VectorSearch["Vector Search"]
        VS1["05_create_vector_search_index.py"]
        IDX[["sec_docs_platinum_index"]]
    end

    subgraph Agent["Research Agent"]
        A1["00_agent.py"]

        subgraph Workers["Worker Agents"]
            W1["Document Agent"]
            W2["Deep Research Agent"]
        end

        SUP["Supervisor Agent"]
        FINAL["Final Answer Node"]
    end

    subgraph Deploy["Deployment"]
        D1["01_evaluate_agent.py"]
        D2["02_deploy_agent.py"]
        MS[["Model Serving Endpoint"]]
    end

    PDF --> S1
    ENT --> S2
    EVAL --> S2
    GENIE --> S3
    S3 --> S4

    S1 -->|"ai_extract + ai_classify"| B1
    B1 --> TB

    TB -->|"ai_parse_document v2"| SV1
    SV1 --> TS1
    TS1 --> TS2
    TS1 --> TS3

    TS2 --> G1
    TS3 --> G1
    G1 -->|"ai_query quality rating"| TG

    TG -->|"ai_query summarization"| P1
    P1 --> TP

    TP --> VS1
    VS1 --> IDX

    IDX --> W1
    W1 --> SUP
    W2 --> SUP
    SUP --> FINAL

    A1 --> D1
    D1 --> D2
    D2 --> MS
```

## Directory Structure

```
finance_research_agent/
├── README.md
├── requirements.txt
├── data/
│   ├── pdfs/                           # SEC filing PDFs (75+ files)
│   ├── sec_entities.csv                # Company entity mappings
│   ├── finance_bench_evals.tsv         # Evaluation test cases
│   └── genie_data/                     # Structured financial data
│       ├── balance_sheet.parquet
│       └── income_statement.parquet
├── setup/
│   ├── config.yaml                     # Setup configuration
│   ├── 01_upload_pdfs_to_volume.py     # Upload PDFs to volume
│   ├── 02_ingest_entities_and_evals.py # Load entities & evals
│   ├── 03_ingest_genie_data.py         # Load financial data
│   └── 04_create_genie_space.py        # Create Genie Space
├── 00_document_ingestion/
│   ├── config.yaml                     # Ingestion pipeline config
│   ├── 01_extract_file_metadata.py     # Bronze: metadata extraction
│   ├── 02_parse_documents.py           # Silver: document parsing
│   ├── 03_aggregate_pages.py           # Gold: page aggregation
│   ├── 04_summarize_pages.py           # Platinum: summarization
│   └── 05_create_vector_search_index.py # Vector search index
└── 01_research_agent/
    ├── agent_config.yaml               # Agent configuration
    ├── 00_agent.py                     # Multi-agent implementation
    ├── 01_evaluate_agent.py            # Agent evaluation
    ├── 02_deploy_agent.py              # Model serving deployment
    └── vectorsearch_utils/
        └── self_querying_retriever.py  # Self-querying retriever
```

## Data Pipeline (Medallion Architecture)

### Bronze Layer: Metadata Extraction

**Script:** `00_document_ingestion/01_extract_file_metadata.py`

Extracts metadata from PDF filenames using AI functions:

| AI Function | Purpose |
|-------------|---------|
| `ai_extract()` | Extract year from filename |
| `ai_query()` | Classify company name against entities |
| `ai_classify()` | Identify document type |

**Output Table:** `sec_docs_bronze`
| Column | Type | Description |
|--------|------|-------------|
| file_name | STRING | PDF filename |
| path | STRING | Volume path |
| year | STRING | Filing year |
| company | STRING | Company name |
| doc_type | STRING | Document type (10K, 10Q, 8K, Earnings) |

### Silver Layer: Document Parsing

**Script:** `00_document_ingestion/02_parse_documents.py`

Parses PDF structure using `ai_parse_document` v2:

**Output Tables:**
| Table | Description |
|-------|-------------|
| `sec_docs_silver_parsed_docs_raw` | Raw parsed content (VARIANT) |
| `sec_docs_silver_pages` | Page metadata with image URIs |
| `sec_docs_silver_elements` | Individual elements (text, tables, figures) |

### Gold Layer: Page Aggregation

**Script:** `00_document_ingestion/03_aggregate_pages.py`

Aggregates elements by page and rates quality:
- Formats titles with `#`, headers with `##`
- Combines elements into page content
- Rates page quality using LLM (0/1 score)
- Filters low-quality pages

**Output Table:** `sec_docs_gold_pages`

### Platinum Layer: Summarization

**Script:** `00_document_ingestion/04_summarize_pages.py`

Creates searchable summaries:
- Filters to quality_score=1 pages
- Enriches with metadata (company, doc_type, year)
- Summarizes using `ai_query()` with Claude Sonnet
- Adds unique `chunk_id` (UUID)
- Concatenates original + summary as `page_content_final`

**Output Table:** `sec_docs_platinum`
| Column | Type | Description |
|--------|------|-------------|
| chunk_id | STRING | Unique identifier (UUID) |
| page_id | STRING | Page identifier |
| resolved_company | STRING | Company name |
| document_type | STRING | Filing type |
| year | STRING | Filing year |
| page_content | STRING | Original content |
| summary | STRING | AI-generated summary |
| page_content_final | STRING | Combined content for embedding |

### Vector Search Index

**Script:** `00_document_ingestion/05_create_vector_search_index.py`

Creates Delta Sync index for semantic search:
- **Endpoint:** `financebench_vs_endpoint`
- **Index:** `sec_docs_platinum_index`
- **Embedding model:** `databricks-gte-large-en`
- **Source column:** `page_content_final`
- **Primary key:** `chunk_id`

## Multi-Agent Research System

### Architecture

```mermaid
flowchart LR
    USER[User Query] --> SUP[Supervisor Agent]

    SUP -->|Simple Query| DOC[Document Agent]
    SUP -->|Complex Query| DEEP[Deep Research Agent]

    DOC -->|Vector Search| IDX[(Vector Index)]
    DEEP -->|Parallel Queries| IDX

    DOC --> FINAL[Final Answer]
    DEEP --> FINAL

    FINAL --> RESP[Response]

    subgraph Memory["Stateful Memory"]
        LB[(Lakebase)]
    end

    SUP <--> LB
```

### Agent Components

#### 1. Supervisor Agent
- **Routing:** Decides between Document Agent (simple) or Deep Research Agent (complex)
- **Research Planning:** Breaks complex questions into 2-5 subqueries
- **Context Awareness:** Tracks current date, fiscal year (Sep-Aug), fiscal quarter

#### 2. Document Agent
- Uses LangChain ReAct pattern with vector search
- **Self-Querying Retriever:** Translates natural language to structured filters
  - Filters: `resolved_company`, `document_type`, `year`
  - Supports 40+ companies (APPLE, NETFLIX, MICROSOFT, etc.)
- Hybrid search (keyword + semantic)

#### 3. Deep Research Agent
- Executes multiple retrieval queries **in parallel** using asyncio
- Synthesizes results from parallel execution
- Handles complex multi-faceted questions

#### 4. Final Answer Node
- Synthesizes all agent outputs into coherent response
- Consistent formatting via system prompts

### Stateful Conversations

Uses Lakebase for multi-turn memory:
- Thread-based checkpointing
- Conversation continuity across requests
- Supports conversation branching

## Deployment & Evaluation

### Evaluation

**Script:** `01_research_agent/01_evaluate_agent.py`

MLflow evaluation with scorers:
- Correctness
- RelevanceToQuery
- Safety
- RetrievalRelevance

### Deployment

**Script:** `01_research_agent/02_deploy_agent.py`

Deploys to Model Serving:
- Logs agent to MLflow
- Registers in Unity Catalog
- Deploys with `databricks.agents.deploy()`
- Declares dependencies (LLM, Vector Search, Lakebase)
- Provides Review App for feedback

## Configuration

### Document Ingestion (`00_document_ingestion/config.yaml`)

```yaml
global:
  catalog: your_catalog
  schema: research_agent_hackathon

ingestion:
  bronze_layer:
    metadata_extraction_llm: databricks-claude-haiku-4-5
    bronze_table: sec_docs_bronze
  silver_layer:
    parsed_document_table: sec_docs_silver_parsed_docs_raw
    document_elements_table: sec_docs_silver_elements
    document_pages_table: sec_docs_silver_pages
  gold_layer:
    aggregated_pages_table: sec_docs_gold_pages
    page_quality_rater_llm: databricks-claude-sonnet-4
  platinum_layer:
    summarization_llm: databricks-claude-sonnet-4
    platinum_table: sec_docs_platinum

vector_search:
  endpoint_name: financebench_vs_endpoint
  index_name: sec_docs_platinum_index
  embedding_model_endpoint: databricks-gte-large-en
```

### Agent (`01_research_agent/agent_config.yaml`)

```yaml
llm:
  endpoint: databricks-claude-sonnet-4-5
  temperature: 0.0

retriever:
  index_name: sec_doc_chunks_index
  k: 10
  search_type: hybrid

lakebase:
  database_instance_name: doan-langgraph-memory
```

## Running the Pipeline

### Prerequisites
- Databricks workspace with Unity Catalog
- Access to Foundation Model APIs
- SQL Warehouse (Pro or Serverless)
- Lakebase instance for stateful conversations

### Execution Order

```bash
# Setup
python setup/01_upload_pdfs_to_volume.py
python setup/02_ingest_entities_and_evals.py
python setup/03_ingest_genie_data.py
python setup/04_create_genie_space.py

# Document Ingestion Pipeline
python 00_document_ingestion/01_extract_file_metadata.py
python 00_document_ingestion/02_parse_documents.py
python 00_document_ingestion/03_aggregate_pages.py
python 00_document_ingestion/04_summarize_pages.py
python 00_document_ingestion/05_create_vector_search_index.py

# Agent Deployment
python 01_research_agent/01_evaluate_agent.py
python 01_research_agent/02_deploy_agent.py
```

## Key Technologies

| Technology | Purpose |
|------------|---------|
| LangGraph | Multi-agent orchestration with supervisor pattern |
| LangChain | LLM framework, retrievers, ReAct agents |
| `ai_parse_document` | Document parsing (PDF structure extraction) |
| `ai_query` | LLM calls for classification, summarization |
| `ai_extract` / `ai_classify` | Metadata extraction |
| Vector Search | Semantic search with Delta Sync |
| Lakebase | Stateful conversation memory |
| MLflow | Model tracking, evaluation, deployment |
| Unity Catalog | Data governance |

## LLM Models Used

| Model | Purpose |
|-------|---------|
| `databricks-claude-haiku-4-5` | Metadata extraction (fast, cheap) |
| `databricks-claude-sonnet-4` | Quality rating, summarization |
| `databricks-claude-sonnet-4-5` | Agent reasoning |
| `databricks-gte-large-en` | Embeddings for vector search |

## Output Artifacts

| Artifact | Type | Description |
|----------|------|-------------|
| `sec_docs_bronze` | Delta Table | File metadata |
| `sec_docs_silver_*` | Delta Tables | Parsed document structure |
| `sec_docs_gold_pages` | Delta Table | Quality-rated pages |
| `sec_docs_platinum` | Delta Table | Summarized pages |
| `sec_docs_platinum_index` | Vector Index | Semantic search index |
| Genie Space | AI/BI | NL to SQL for financial data |
| Model Serving Endpoint | Endpoint | Deployed research agent |

## Sample Queries

The agent can answer questions like:
- "What was Apple's revenue in fiscal year 2023?"
- "Compare the gross margins of Netflix and Disney"
- "What are the key risk factors mentioned in Microsoft's latest 10K?"
- "How did Amazon's AWS segment perform in Q3 2023?"
- "Summarize the major acquisitions mentioned in Google's 8K filings"
