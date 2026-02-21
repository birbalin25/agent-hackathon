# Databricks notebook source
# MAGIC %md
# MAGIC # Ingest Genie Data Tables
# MAGIC
# MAGIC This notebook ingests all parquet files from `data/genie_data/` directory.
# MAGIC Tables are created with a `genie_` prefix.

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
# MAGIC ## Discover Parquet Files

# COMMAND ----------

if IN_DATABRICKS:
    genie_data_dir = "../data/genie_data"
else:
    genie_data_dir = os.path.join(os.path.dirname(notebook_dir), "data", "genie_data")

# Find all parquet files
parquet_files = [
    f for f in os.listdir(genie_data_dir)
    if f.endswith('.parquet') and not f.startswith('.')
]

print(f"Found {len(parquet_files)} parquet files:")
for f in parquet_files:
    print(f"  - {f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ingest Parquet Files

# COMMAND ----------

ingested_tables = []

for parquet_file in parquet_files:
    # Derive table name from filename (remove .parquet extension, add genie_ prefix)
    base_name = parquet_file.replace('.parquet', '')
    table_name = f"genie_{base_name}"
    full_table_name = f"{catalog}.{schema}.{table_name}"

    # Read parquet file
    file_path = os.path.join(genie_data_dir, parquet_file)

    if IN_DATABRICKS:
        # In Databricks, read directly with Spark
        df = spark.read.parquet(file_path)
    else:
        # Locally, read with pandas first then convert to Spark
        # (Databricks Connect can't read local files directly)
        pdf = pd.read_parquet(file_path)
        df = spark.createDataFrame(pdf)

    row_count = df.count()
    print(f"\nIngesting: {parquet_file}")
    print(f"  Rows: {row_count}")
    print(f"  Columns: {df.columns}")

    # Write to table
    df.write.mode("overwrite").saveAsTable(full_table_name)
    print(f"  Written to: {full_table_name}")

    ingested_tables.append((full_table_name, row_count))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify Tables

# COMMAND ----------

print("\n=== Ingested Tables Summary ===\n")

for table_name, row_count in ingested_tables:
    print(f"\n--- {table_name} ({row_count} rows) ---")
    spark.sql(f"SELECT * FROM {table_name} LIMIT 5").show(truncate=30)
