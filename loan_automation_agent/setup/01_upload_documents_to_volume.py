# Databricks notebook source
# MAGIC %md
# MAGIC # Upload Mortgage Documents to Volume
# MAGIC
# MAGIC This notebook uploads mortgage-related documents from the local data directory
# MAGIC to the configured Unity Catalog volume with the appropriate subdirectory structure:
# MAGIC - Product documentation → `product_documentation/`
# MAGIC - Loan limits → `loan_limits/`

# COMMAND ----------

import io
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
input_volume = config["global"]["input_volume"]
product_docs_dir = config["global"]["production_documentation_dir"]
loan_limits_dir = config["global"]["loan_limit_dir"]

print(f"Configuration loaded.")
print(f"  Catalog: {catalog}")
print(f"  Schema: {schema}")
print(f"  Volume: {input_volume}")
print(f"  Product documentation dir: {product_docs_dir}")
print(f"  Loan limits dir: {loan_limits_dir}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define Paths

# COMMAND ----------

# Volume base path
volume_base_path = f"/Volumes/{catalog}/{schema}/{input_volume}"

# Subdirectory paths in the volume
volume_product_docs_path = f"{volume_base_path}/{product_docs_dir}"
volume_loan_limits_path = f"{volume_base_path}/{loan_limits_dir}"

# Local data directory paths
if IN_DATABRICKS:
    local_data_dir = "../data"
else:
    local_data_dir = os.path.join(os.path.dirname(notebook_dir), "data")

local_product_docs_path = os.path.join(local_data_dir, product_docs_dir)
local_loan_limits_path = os.path.join(local_data_dir, loan_limits_dir)

print(f"\nVolume paths:")
print(f"  Base: {volume_base_path}")
print(f"  Product docs: {volume_product_docs_path}")
print(f"  Loan limits: {volume_loan_limits_path}")

print(f"\nLocal data paths:")
print(f"  Product docs: {local_product_docs_path}")
print(f"  Loan limits: {local_loan_limits_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup Spark Session (for local development)

# COMMAND ----------

if not IN_DATABRICKS:
    from databricks.connect import DatabricksSession
    spark = DatabricksSession.builder.getOrCreate()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Volume and Subdirectories

# COMMAND ----------

# Create schema if it doesn't exist
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
print(f"Schema '{catalog}.{schema}' ready.")

# Create volume if it doesn't exist
spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.{input_volume}")
print(f"Volume '{catalog}.{schema}.{input_volume}' ready.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Upload Documents

# COMMAND ----------

from databricks.sdk import WorkspaceClient

# Initialize workspace client for file operations
w = WorkspaceClient()

def upload_directory_to_volume(local_dir: str, volume_dir: str, description: str):
    """
    Upload all files from a local directory to a volume directory.

    Args:
        local_dir: Path to local directory containing files
        volume_dir: Target path in the volume
        description: Description for logging
    """
    if not os.path.exists(local_dir):
        print(f"Warning: Local directory '{local_dir}' does not exist. Skipping {description}.")
        return 0

    files = [f for f in os.listdir(local_dir) if os.path.isfile(os.path.join(local_dir, f))]

    if not files:
        print(f"No files found in '{local_dir}'. Skipping {description}.")
        return 0

    print(f"\nUploading {description}...")
    print(f"  Source: {local_dir}")
    print(f"  Destination: {volume_dir}")
    print(f"  Files to upload: {len(files)}")

    uploaded_count = 0
    for filename in files:
        local_file_path = os.path.join(local_dir, filename)
        volume_file_path = f"{volume_dir}/{filename}"

        try:
            # Read file content
            with open(local_file_path, "rb") as f:
                file_content = f.read()

            # Wrap bytes in BytesIO for upload (API expects file-like object)
            file_obj = io.BytesIO(file_content)

            # Upload to volume using workspace client
            w.files.upload(
                file_path=volume_file_path,
                contents=file_obj,
                overwrite=True
            )

            file_size_kb = len(file_content) / 1024
            print(f"    ✓ Uploaded: {filename} ({file_size_kb:.1f} KB)")
            uploaded_count += 1

        except Exception as e:
            print(f"    ✗ Failed to upload {filename}: {e}")

    return uploaded_count

# COMMAND ----------

# Upload product documentation
product_docs_count = upload_directory_to_volume(
    local_dir=local_product_docs_path,
    volume_dir=volume_product_docs_path,
    description="product documentation"
)

# COMMAND ----------

# Upload loan limits documentation
loan_limits_count = upload_directory_to_volume(
    local_dir=local_loan_limits_path,
    volume_dir=volume_loan_limits_path,
    description="loan limits documentation"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify Uploads

# COMMAND ----------

def list_volume_files(volume_path: str, description: str):
    """List files in a volume directory."""
    print(f"\n{description} ({volume_path}):")
    try:
        files = w.files.list_directory_contents(volume_path)
        file_list = list(files)
        if file_list:
            for f in file_list:
                print(f"  - {f.path.split('/')[-1]}")
            return len(file_list)
        else:
            print("  (empty)")
            return 0
    except Exception as e:
        print(f"  Error listing files: {e}")
        return 0

# COMMAND ----------

# List uploaded files
product_files = list_volume_files(volume_product_docs_path, "Product Documentation")
loan_limit_files = list_volume_files(volume_loan_limits_path, "Loan Limits")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

print("=" * 50)
print("UPLOAD SUMMARY")
print("=" * 50)
print(f"Volume: {volume_base_path}")
print(f"\nProduct documentation:")
print(f"  Uploaded: {product_docs_count} files")
print(f"  In volume: {product_files} files")
print(f"\nLoan limits:")
print(f"  Uploaded: {loan_limits_count} files")
print(f"  In volume: {loan_limit_files} files")
print(f"\nTotal files in volume: {product_files + loan_limit_files}")

# COMMAND ----------

print("\nDocument upload complete!")
