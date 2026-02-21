# Loan Automation Agent

A Databricks-based document ingestion and AI-powered data extraction pipeline for mortgage loan automation.

## Overview

This project processes mortgage-related documents (loan limits, product documentation) and makes them available for AI-powered querying through:
- Structured data extraction using multimodal AI (vision models)
- Document parsing with `ai_parse_document`
- Vector search for semantic retrieval
- Genie Spaces for natural language data exploration

## Pipeline Architecture

```mermaid
flowchart TB
    subgraph Input["Input Documents"]
        PDF1[("Loan Limits PDFs")]
        PDF2[("Product Documentation PDFs")]
    end

    subgraph Setup["Setup"]
        S1["01_upload_documents_to_volume.py"]
    end

    subgraph LoanLimits["Loan Limits Pipeline"]
        LL1["01_ingest_loan_limits.py"]
        LL2["01b_create_genie_space.py"]

        subgraph LL_Tables["Tables"]
            T1[("loan_limits_extracted_raw")]
            T2[("loan_limits")]
        end

        G1[["Genie Space: Loan Limits Explorer"]]
    end

    subgraph ProductDocs["Product Documentation Pipeline"]
        PD1["02_ingest_product_documentation.py"]
        PD2["03_create_vector_search_index.py"]

        subgraph PD_Tables["Tables"]
            T3[("product_docs_parsed_raw")]
            T4[("product_docs_elements")]
            T5[("product_docs_pages")]
        end

        VS1[["Vector Search Index"]]
    end

    PDF1 --> S1
    PDF2 --> S1
    S1 -->|"Upload to Volume"| PDF1
    S1 -->|"Upload to Volume"| PDF2

    PDF1 -->|"READ_FILES + ai_query"| LL1
    LL1 -->|"Raw extraction"| T1
    T1 -->|"Explode JSON"| T2
    T2 --> LL2
    LL2 --> G1

    PDF2 -->|"READ_FILES + ai_parse_document"| PD1
    PD1 -->|"Raw parsed content"| T3
    T3 -->|"VARIANT_EXPLODE"| T4
    T4 -->|"GROUP BY page"| T5
    T5 --> PD2
    PD2 --> VS1
```

## Directory Structure

```
loan_automation_agent/
├── README.md
├── setup/
│   ├── config.yaml                      # Setup configuration
│   └── 01_upload_documents_to_volume.py # Upload docs to Unity Catalog volume
├── 00_document_ingestion/
│   ├── config.yaml                      # Ingestion pipeline configuration
│   ├── schemas/
│   │   └── schemas.py                   # JSON schemas for extraction
│   ├── 01_ingest_loan_limits.py         # Loan limits extraction pipeline
│   ├── 01b_create_genie_space.py        # Create Genie Space for loan limits
│   ├── 02_ingest_product_documentation.py # Product docs parsing pipeline
│   └── 03_create_vector_search_index.py # Vector search index creation
└── data/
    ├── loan_limits/                     # Source loan limit PDFs
    └── product_documentation/           # Source product documentation PDFs
```

## Pipeline Components

### 1. Setup: Upload Documents to Volume

**Script:** `setup/01_upload_documents_to_volume.py`

Uploads source PDF documents from local directories to Unity Catalog volumes:
- Loan limits PDFs → `/Volumes/{catalog}/{schema}/{volume}/loan_limits/`
- Product documentation → `/Volumes/{catalog}/{schema}/{volume}/product_documentation/`

### 2. Loan Limits Ingestion

**Script:** `00_document_ingestion/01_ingest_loan_limits.py`

Processes loan limit PDFs using multimodal AI:

| Step | Description | Output |
|------|-------------|--------|
| 1 | Convert PDF pages to PNG images | PNG files in volume |
| 2 | Extract data using `ai_query` with vision model | Raw JSON extraction |
| 3 | Write raw extraction to intermediate table | `loan_limits_extracted_raw` |
| 4 | Parse and explode JSON array | Structured rows |
| 5 | Write to final table | `loan_limits` |

**Output Schema (`loan_limits`):**
| Column | Type | Description |
|--------|------|-------------|
| source_pdf | STRING | Source PDF filename |
| page_number | INT | Page number in source |
| year | INT | Loan limit year |
| agency | STRING | Agency (Fannie Mae, Freddie Mac, FHA, VA) |
| number_units | INT | Property units (1-4) |
| region | STRING | Geographic region |
| loan_category | STRING | Loan category |
| max_loan_amount | DOUBLE | Maximum loan amount |
| floor_loan_amount | DOUBLE | Floor loan amount |
| extracted_at | TIMESTAMP | Extraction timestamp |

### 3. Genie Space Creation

**Script:** `00_document_ingestion/01b_create_genie_space.py`

Creates an AI/BI Genie Space for natural language querying of loan limits data:
- Configures sample questions
- Sets up table instructions for AI
- Enables SQL warehouse integration

### 4. Product Documentation Ingestion

**Script:** `00_document_ingestion/02_ingest_product_documentation.py`

Parses product documentation PDFs using `ai_parse_document` v2:

| Step | Description | Output Table |
|------|-------------|--------------|
| 1 | Parse PDFs with `ai_parse_document` | `product_docs_parsed_raw` |
| 2 | Explode elements from VARIANT | `product_docs_elements` |
| 3 | Group elements by page | `product_docs_pages` |

**Output Schema (`product_docs_pages`):**
| Column | Type | Description |
|--------|------|-------------|
| page_id | STRING | Unique page identifier (UUID) |
| filename | STRING | Source PDF filename |
| path | STRING | Full volume path |
| page_number | INT | Page number |
| element_types | ARRAY<STRING> | Types of elements on page |
| page_content | STRING | Concatenated page content |
| element_count | INT | Number of elements |
| parsed_at | TIMESTAMP | Parse timestamp |

### 5. Vector Search Index

**Script:** `00_document_ingestion/03_create_vector_search_index.py`

Creates a Delta Sync Vector Search index for semantic search:
- Endpoint: `loan_automation_vs_endpoint`
- Index: `product_docs_pages_index`
- Embedding model: `databricks-gte-large-en`
- Source column: `page_content`

## Configuration

All pipeline settings are centralized in `config.yaml`:

```yaml
global:
  catalog: your_catalog
  schema: your_schema
  workspace_url: your_workspace.cloud.databricks.com

ingestion:
  input_volume: claims_docs
  loan_limits_dir: loan_limits
  production_documentation_dir: product_documentation

  loan_limits_extraction:
    llm_endpoint: databricks-claude-sonnet-4-5
    raw_output_table: loan_limits_extracted_raw
    output_table: loan_limits

  product_documentation_ingestion:
    raw_output_table: product_docs_parsed_raw
    elements_table: product_docs_elements
    output_table: product_docs_pages

vector_search:
  endpoint_name: loan_automation_vs_endpoint
  index_name: product_docs_pages_index
  embedding_model_endpoint: databricks-gte-large-en
```

## Running the Pipeline

### Prerequisites
- Databricks workspace with Unity Catalog enabled
- SQL warehouse (Pro or Serverless) for Genie Spaces
- Access to Foundation Model APIs (`ai_query`, `ai_parse_document`)

### Execution Order

```bash
# 1. Upload documents to volume
python setup/01_upload_documents_to_volume.py

# 2. Ingest loan limits
python 00_document_ingestion/01_ingest_loan_limits.py

# 3. Create Genie Space for loan limits
python 00_document_ingestion/01b_create_genie_space.py

# 4. Ingest product documentation
python 00_document_ingestion/02_ingest_product_documentation.py

# 5. Create vector search index
python 00_document_ingestion/03_create_vector_search_index.py
```

### Local Development

Scripts support both Databricks runtime and local execution via Databricks Connect:

```python
if "DATABRICKS_RUNTIME_VERSION" in os.environ:
    # Running in Databricks
    config_path = "config.yaml"
else:
    # Running locally with Databricks Connect
    from databricks.connect import DatabricksSession
    spark = DatabricksSession.builder.getOrCreate()
```

## Key Technologies

| Technology | Purpose |
|------------|---------|
| `ai_query` | Multimodal extraction with vision models |
| `ai_parse_document` | Document parsing (PDF, images) |
| Unity Catalog | Data governance and volumes |
| Vector Search | Semantic search over documents |
| Genie Spaces | Natural language data exploration |
| Delta Lake | Table storage with Change Data Feed |

## Output Artifacts

| Artifact | Type | Description |
|----------|------|-------------|
| `loan_limits` | Delta Table | Structured loan limit data |
| `product_docs_pages` | Delta Table | Parsed document pages |
| `product_docs_pages_index` | Vector Index | Semantic search index |
| Loan Limits Explorer | Genie Space | NL query interface |
