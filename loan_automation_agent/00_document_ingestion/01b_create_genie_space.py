# Databricks notebook source
# MAGIC %md
# MAGIC # Create Genie Space for Loan Limits
# MAGIC
# MAGIC This notebook creates a Genie Space for natural language querying of the loan_limits table.
# MAGIC
# MAGIC **Input:** `loan_limits` Delta table
# MAGIC **Output:** Genie Space for AI-powered data exploration

# COMMAND ----------

import os
import yaml

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Configuration

# COMMAND ----------

if "DATABRICKS_RUNTIME_VERSION" in os.environ:
    config_path = "config.yaml"
    IN_DATABRICKS = True
else:
    notebook_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(notebook_dir, "config.yaml")
    IN_DATABRICKS = False

with open(config_path, "r") as f:
    config = yaml.safe_load(f)

catalog = config["global"]["catalog"]
schema = config["global"]["schema"]
workspace_url = config["global"]["workspace_url"]

# Extraction config
extraction_config = config["ingestion"]["loan_limits_extraction"]
output_table = extraction_config["output_table"]

# Genie Space config
genie_config = config["ingestion"]["genie_space"]
genie_space_name = genie_config["name"]
genie_space_description = genie_config["description"]
sample_questions = genie_config["sample_questions"]
table_instructions = genie_config["table_instructions"]
table_description = genie_config["table_description"]
column_configs_raw = genie_config["column_configs"]

# Full table path
table_full_name = f"{catalog}.{schema}.{output_table}"

print(f"Configuration loaded.")
print(f"  Catalog: {catalog}")
print(f"  Schema: {schema}")
print(f"  Table: {table_full_name}")
print(f"  Genie Space Name: {genie_space_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Initialize Workspace Client

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

# Get current user for warehouse selection
current_user = w.current_user.me()
print(f"Current user: {current_user.user_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Get SQL Warehouse
# MAGIC
# MAGIC Genie Spaces require a SQL warehouse for query execution.

# COMMAND ----------

# List available SQL warehouses and select one
warehouses = list(w.warehouses.list())

if not warehouses:
    raise ValueError("No SQL warehouses available. Please create a SQL warehouse first.")

# Prefer serverless warehouses, otherwise use the first available
serverless_warehouses = [wh for wh in warehouses if wh.enable_serverless_compute]
selected_warehouse = serverless_warehouses[0] if serverless_warehouses else warehouses[0]

print(f"Available warehouses: {[wh.name for wh in warehouses]}")
print(f"Selected warehouse: {selected_warehouse.name} (ID: {selected_warehouse.id})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build Serialized Space Configuration

# COMMAND ----------

import json
import uuid

def generate_hex_id() -> str:
    """Generate a 32-character lowercase hex ID."""
    return uuid.uuid4().hex

# Build the serialized_space JSON structure
# Convert column configs from config format to API format
# Config format: [{"column_name": "x", "description": "y"}, ...]
# API format: [{"column_name": "x", "description": ["y"]}, ...]
column_configs = [
    {"column_name": col["column_name"], "description": [col["description"]]}
    for col in column_configs_raw
]

serialized_space_dict = {
    "version": 2,
    "config": {
        "sample_questions": [
            {
                "id": generate_hex_id(),
                "question": [q]
            }
            for q in sample_questions
        ]
    },
    "data_sources": {
        "tables": [
            {
                "identifier": table_full_name,
                "description": [table_description],
                "column_configs": column_configs
            }
        ],
        "metric_views": []
    },
    "instructions": {
        "text_instructions": [
            {
                "id": generate_hex_id(),
                "content": [table_instructions]
            }
        ],
        "example_question_sqls": [],
        "sql_functions": [],
        "join_specs": [],
        "sql_snippets": {
            "filters": [],
            "expressions": [],
            "measures": []
        }
    },
    "benchmarks": {
        "questions": []
    }
}

# Sort tables by identifier as required by the API
serialized_space_dict["data_sources"]["tables"].sort(key=lambda x: x["identifier"])

# Sort sample questions by id as required by the API
serialized_space_dict["config"]["sample_questions"].sort(key=lambda x: x["id"])

# Convert to JSON string
serialized_space = json.dumps(serialized_space_dict)

print("Serialized space configuration built successfully.")
print(f"  Tables: {[t['identifier'] for t in serialized_space_dict['data_sources']['tables']]}")
print(f"  Sample questions: {len(serialized_space_dict['config']['sample_questions'])}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Genie Space

# COMMAND ----------

# Check if a Genie Space with this name already exists
existing_spaces = w.genie.list_spaces()
existing_space = next((s for s in existing_spaces.spaces or [] if s.title == genie_space_name), None)

if existing_space:
    print(f"Genie Space '{genie_space_name}' already exists (ID: {existing_space.space_id})")
    genie_space_id = existing_space.space_id
else:
    # Create the Genie Space
    print(f"Creating Genie Space '{genie_space_name}'...")

    # Get current user's workspace path for parent_path
    user_name = current_user.user_name
    parent_path = f"/Workspace/Users/{user_name}"

    genie_space = w.genie.create_space(
        warehouse_id=selected_warehouse.id,
        serialized_space=serialized_space,
        title=genie_space_name,
        description=genie_space_description,
        parent_path=parent_path,
    )

    genie_space_id = genie_space.space_id
    print(f"Genie Space created successfully!")
    print(f"  ID: {genie_space_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Get Genie Space Details

# COMMAND ----------

# Retrieve the Genie Space details
genie_details = w.genie.get_space(space_id=genie_space_id)

print("=" * 60)
print("GENIE SPACE DETAILS")
print("=" * 60)
print(f"Name: {genie_details.title}")
print(f"ID: {genie_details.space_id}")
print(f"Description: {genie_details.description[:100] if genie_details.description else 'N/A'}...")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generate Genie Space URL

# COMMAND ----------

# Construct the Genie Space URL
genie_url = f"https://{workspace_url}/genie/rooms/{genie_space_id}"

print("=" * 60)
print("GENIE SPACE ACCESS")
print("=" * 60)
print(f"Genie Space URL: {genie_url}")
print(f"\nSample questions to try:")
for i, question in enumerate(sample_questions, 1):
    print(f"  {i}. {question}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

print("=" * 60)
print("GENIE SPACE CREATION SUMMARY")
print("=" * 60)
print(f"Genie Space: {genie_space_name}")
print(f"Genie Space ID: {genie_space_id}")
print(f"Source Table: {table_full_name}")
print(f"SQL Warehouse: {selected_warehouse.name}")
print(f"URL: {genie_url}")
print("\nGenie Space is ready for natural language queries!")
