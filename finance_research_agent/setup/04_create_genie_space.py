# Databricks notebook source
# MAGIC %md
# MAGIC # Create Genie Space
# MAGIC
# MAGIC This notebook creates a Genie space using the Databricks REST API.
# MAGIC The space is configured using parameters from `config.yaml`.

# COMMAND ----------

import os
import yaml
import json
import uuid

# COMMAND ----------

# MAGIC %md
# MAGIC ## Detect Environment

# COMMAND ----------

def is_running_in_databricks() -> bool:
    """Check if code is running in Databricks."""
    return "DATABRICKS_RUNTIME_VERSION" in os.environ

IN_DATABRICKS = is_running_in_databricks()
print(f"Running in Databricks: {IN_DATABRICKS}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Configuration

# COMMAND ----------

if IN_DATABRICKS:
    notebook_dir = os.getcwd()
    config_path = "config.yaml"
else:
    notebook_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(notebook_dir, "config.yaml")

with open(config_path, "r") as f:
    config = yaml.safe_load(f)

# Global config
catalog = config["global"]["catalog"]
schema = config["global"]["schema"]
workspace_url = config["global"]["workspace_url"]

# Genie config
genie_config = config["genie"]
genie_space_name = genie_config["genie_space_name"]
sql_warehouse_id = genie_config["sql_warehouse_id"]
description = genie_config.get("description", "")
parent_path = genie_config.get("path", "/Workspace/Shared")
general_instructions = genie_config.get("general_instructions", "")

print(f"Catalog: {catalog}")
print(f"Schema: {schema}")
print(f"Genie Space Name: {genie_space_name}")
print(f"SQL Warehouse ID: {sql_warehouse_id}")
print(f"Parent Path: {parent_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup Databricks Client

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Get Tables for Genie Space

# COMMAND ----------

# Get the genie tables from the catalog
genie_tables = []

# List tables in the schema that start with 'genie_'
tables = list(w.tables.list(catalog_name=catalog, schema_name=schema))
for table in tables:
    if table.name.startswith("genie_"):
        table_identifier = f"{catalog}.{schema}.{table.name}"
        # Description must be an array per API spec
        table_desc = table.comment or f"Table: {table.name}"
        genie_tables.append({
            "identifier": table_identifier,
            "description": [table_desc]
        })
        print(f"Found table: {table_identifier}")

if not genie_tables:
    print("Warning: No genie_ tables found. Make sure to run 03_ingest_genie_data.py first.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build Serialized Space Configuration

# COMMAND ----------

def generate_hex_id():
    """Generate a 32-character lowercase hex ID (no hyphens)."""
    return uuid.uuid4().hex.lower()

# Sort tables by identifier as required by the API
sorted_tables = sorted(genie_tables, key=lambda x: x["identifier"])

# Build the serialized space structure per API specification
# Reference: https://docs.databricks.com/aws/en/genie/conversation-api
serialized_space_obj = {
    "version": 2,
    "config": {
        "sample_questions": [
            {
                "id": generate_hex_id(),
                "question": ["What is the total revenue for Apple in FY2022?"]
            },
            {
                "id": generate_hex_id(),
                "question": ["Show me the balance sheet for Microsoft in 2021"]
            },
            {
                "id": generate_hex_id(),
                "question": ["Compare net income between Amazon and Google for 2022"]
            }
        ]
    },
    "data_sources": {
        "tables": sorted_tables,
        "metric_views": []
    },
    "instructions": {
        "text_instructions": [
            {
                "id": generate_hex_id(),
                "content": [general_instructions]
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

serialized_space = json.dumps(serialized_space_obj)
print("Serialized space configuration created")
print(f"  Tables: {len(sorted_tables)}")
print(f"  Sample questions: {len(serialized_space_obj['config']['sample_questions'])}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Genie Space via SDK API Client

# COMMAND ----------

# Request payload
payload = {
    "title": genie_space_name,
    "description": description,
    "warehouse_id": sql_warehouse_id,
    "parent_path": parent_path,
    "serialized_space": serialized_space
}

print(f"Creating Genie space: {genie_space_name}")
print(f"Warehouse ID: {sql_warehouse_id}")
print(f"Parent path: {parent_path}")

# Use the SDK's api_client which handles authentication automatically
try:
    response = w.api_client.do(
        method="POST",
        path="/api/2.0/genie/spaces",
        body=payload
    )
    space_id = response.get("space_id", "N/A")
    print(f"\nGenie space created successfully!")
    print(f"Space ID: {space_id}")
    print(f"Full response: {json.dumps(response, indent=2)}")
except Exception as e:
    error_msg = str(e)
    if "already exists" in error_msg.lower() or "409" in error_msg:
        print(f"\nGenie space may already exist (conflict).")
        print(f"Error: {error_msg}")
    else:
        print(f"\nFailed to create Genie space.")
        print(f"Error: {error_msg}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify Space (List Existing Spaces)

# COMMAND ----------

try:
    list_response = w.api_client.do(
        method="GET",
        path="/api/2.0/genie/spaces",
        query={"parent_path": parent_path}
    )
    spaces = list_response.get("spaces", [])
    print(f"\nExisting Genie spaces in {parent_path}:")
    for space in spaces:
        print(f"  - {space.get('title', 'N/A')} (ID: {space.get('space_id', 'N/A')})")
except Exception as e:
    print(f"Could not list spaces: {e}")
