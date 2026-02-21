# Databricks notebook source
# MAGIC %md
# MAGIC # Upload PDF Documents to Volume
# MAGIC
# MAGIC This notebook uploads PDF files from the data/pdfs directory to a Unity Catalog volume.
# MAGIC Works both locally (using Databricks SDK) and in Databricks notebooks.

# COMMAND ----------

import os
import yaml

# COMMAND ----------

# MAGIC %md
# MAGIC ## Detect Environment and Setup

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

# Get the directory where this notebook is located
if IN_DATABRICKS:
    # In Databricks, use the current notebook path
    notebook_dir = os.getcwd()
    config_path = "config.yaml"
else:
    # Locally, use __file__
    notebook_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(notebook_dir, "config.yaml")

# Load config
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

catalog = config["global"]["catalog"]
schema = config["global"]["schema"]
volume_name = config["ingestion"]["document_volume"]

print(f"Catalog: {catalog}")
print(f"Schema: {schema}")
print(f"Volume: {volume_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Volume (if not exists)

# COMMAND ----------

if IN_DATABRICKS:
    # Use spark directly in Databricks
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.{volume_name}")
else:
    # Use Databricks SDK locally
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.catalog import VolumeType

    w = WorkspaceClient()

    # Create schema if not exists
    try:
        w.schemas.create(name=schema, catalog_name=catalog)
        print(f"Created schema: {catalog}.{schema}")
    except Exception as e:
        if "already exists" in str(e).lower():
            print(f"Schema already exists: {catalog}.{schema}")
        else:
            raise

    # Create volume if not exists
    try:
        w.volumes.create(
            catalog_name=catalog,
            schema_name=schema,
            name=volume_name,
            volume_type=VolumeType.MANAGED
        )
        print(f"Created volume: {catalog}.{schema}.{volume_name}")
    except Exception as e:
        if "already exists" in str(e).lower():
            print(f"Volume already exists: {catalog}.{schema}.{volume_name}")
        else:
            raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## Upload PDFs from Directory

# COMMAND ----------

# Paths
if IN_DATABRICKS:
    data_dir = "../data"
else:
    data_dir = os.path.join(os.path.dirname(notebook_dir), "data")

pdfs_dir = os.path.join(data_dir, "pdfs")
volume_path = f"/Volumes/{catalog}/{schema}/{volume_name}"

print(f"Source directory: {pdfs_dir}")
print(f"Destination volume: {volume_path}")

# COMMAND ----------

# Get list of PDF files, filtering out macOS resource fork files (._*)
pdf_files = [
    f for f in os.listdir(pdfs_dir)
    if f.lower().endswith('.pdf') and not f.startswith('._')
]
print(f"Found {len(pdf_files)} PDF files in directory")

# COMMAND ----------

if IN_DATABRICKS:
    # In Databricks, write directly to volume path
    for i, filename in enumerate(pdf_files):
        src_path = os.path.join(pdfs_dir, filename)
        dest_path = os.path.join(volume_path, filename)

        with open(src_path, 'rb') as src_file:
            pdf_content = src_file.read()

        with open(dest_path, 'wb') as dest_file:
            dest_file.write(pdf_content)

        print(f"Uploaded ({i+1}/{len(pdf_files)}): {filename}")
else:
    # Locally, use Databricks SDK to upload files
    from databricks.sdk import WorkspaceClient
    from io import BytesIO

    w = WorkspaceClient()

    for i, filename in enumerate(pdf_files):
        src_path = os.path.join(pdfs_dir, filename)

        with open(src_path, 'rb') as f:
            pdf_content = f.read()

        dest_path = f"{volume_path}/{filename}"

        # Upload using the Files API
        w.files.upload(dest_path, BytesIO(pdf_content), overwrite=True)
        print(f"Uploaded ({i+1}/{len(pdf_files)}): {filename}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify Upload

# COMMAND ----------

if IN_DATABRICKS:
    # In Databricks, list files directly
    uploaded_files = os.listdir(volume_path)
    pdf_count = len([f for f in uploaded_files if f.lower().endswith('.pdf')])
    print(f"\nTotal PDFs in volume: {pdf_count}")

    print("\nFirst 10 files:")
    for f in sorted(uploaded_files)[:10]:
        file_path = os.path.join(volume_path, f)
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        print(f"  {f} ({size_mb:.2f} MB)")
else:
    # Locally, use SDK to list files
    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()
    files = list(w.files.list_directory_contents(volume_path))
    pdf_files_uploaded = [f for f in files if f.path.lower().endswith('.pdf')]
    print(f"\nTotal PDFs in volume: {len(pdf_files_uploaded)}")

    print("\nFirst 10 files:")
    for f in sorted(pdf_files_uploaded, key=lambda x: x.path)[:10]:
        size_mb = (f.file_size or 0) / (1024 * 1024)
        print(f"  {os.path.basename(f.path)} ({size_mb:.2f} MB)")
