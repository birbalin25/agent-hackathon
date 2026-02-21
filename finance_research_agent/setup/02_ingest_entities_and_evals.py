# Databricks notebook source
# MAGIC %md
# MAGIC # Ingest Evaluation Data Tables
# MAGIC
# MAGIC This notebook ingests:
# MAGIC - `financebench_evals.tsv` → `evals` table
# MAGIC - `sec_entities.csv` → `entities` table

# COMMAND ----------

import os
import yaml
import pandas as pd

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

catalog = config["global"]["catalog"]
schema = config["global"]["schema"]

print(f"Catalog: {catalog}")
print(f"Schema: {schema}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup Spark Session

# COMMAND ----------

if IN_DATABRICKS:
    # spark is already available
    pass
else:
    # Use Databricks Connect for local development
    from databricks.connect import DatabricksSession

    spark = DatabricksSession.builder.getOrCreate()

# Ensure schema exists
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define Data Paths

# COMMAND ----------

if IN_DATABRICKS:
    data_dir = "../data"
else:
    data_dir = os.path.join(os.path.dirname(notebook_dir), "data")

evals_path = os.path.join(data_dir, "finance_bench_evals.tsv")
entities_path = os.path.join(data_dir, "sec_entities.csv")

print(f"Evals file: {evals_path}")
print(f"Entities file: {entities_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ingest Evals Table
# MAGIC
# MAGIC Transform eval data to match Databricks Agent Framework ResponsesAgent schema:
# MAGIC - `input`: Array of message objects with `role` and `content`
# MAGIC - `expected_response`: Array of message objects with `type`, `id`, `content`, and `role`

# COMMAND ----------

import json
import uuid

# COMMAND ----------

# Read the TSV file
evals_pdf = pd.read_csv(evals_path, sep='\t')
print(f"Loaded {len(evals_pdf)} evaluation records")
print(f"Original columns: {list(evals_pdf.columns)}")
# COMMAND ----------

# Convert to Spark DataFrame and write to table
evals_sdf = spark.createDataFrame(evals_pdf)
evals_table = f"{catalog}.{schema}.evals"

evals_sdf.show()

# COMMAND ----------

evals_sdf.write.mode("overwrite").saveAsTable(evals_table)
print(f"Written to table: {evals_table}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ingest Entities Table

# COMMAND ----------

# Read the CSV file
entities_pdf = pd.read_csv(entities_path)
print(f"Loaded {len(entities_pdf)} entity records")
print(f"Columns: {list(entities_pdf.columns)}")

# Convert to Spark DataFrame and write to table
entities_sdf = spark.createDataFrame(entities_pdf)
entities_table = f"{catalog}.{schema}.entities"

entities_sdf.write.mode("overwrite").saveAsTable(entities_table)
print(f"Written to table: {entities_table}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify Tables

# COMMAND ----------

print("\n=== Evals Table Schema ===")
spark.sql(f"DESCRIBE {evals_table}").show()

print("\n=== Evals Table Sample (truncated) ===")
spark.sql(f"SELECT * FROM {evals_table} LIMIT 3").show(truncate=80)

print("\n=== Entities Table ===")
spark.sql(f"SELECT * FROM {entities_table} LIMIT 10").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Table Counts

# COMMAND ----------

evals_count = spark.sql(f"SELECT COUNT(*) as cnt FROM {evals_table}").collect()[0].cnt
entities_count = spark.sql(f"SELECT COUNT(*) as cnt FROM {entities_table}").collect()[0].cnt

print(f"Evals table rows: {evals_count}")
print(f"Entities table rows: {entities_count}")
