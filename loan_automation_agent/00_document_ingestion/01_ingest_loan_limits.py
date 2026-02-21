# Databricks notebook source
# MAGIC %md
# MAGIC # Ingest Loan Limits Documents
# MAGIC
# MAGIC This notebook processes loan limits PDFs:
# MAGIC 1. Convert PDF pages to PNG images
# MAGIC 2. Write PNGs to volume
# MAGIC 3. Extract structured data using ai_query with multimodal inputs
# MAGIC 4. Write raw extracted data to intermediate table
# MAGIC 5. Expand JSON array into individual rows with typed columns
# MAGIC 6. Write expanded loan limits to final Delta table
# MAGIC
# MAGIC **Input:** PDF files in `loan_limits/` volume directory
# MAGIC **Output:** Expanded loan limits in `loan_limits` table

# COMMAND ----------

# MAGIC %pip install pdf2image pymupdf pillow
# MAGIC %restart_python

# COMMAND ----------

import os
import io
import json
import yaml
import fitz  # PyMuPDF
from PIL import Image

from schemas.schemas import loan_limits as loan_limits_schema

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

# Ingestion config
ingestion_config = config["ingestion"]
input_volume = ingestion_config["input_volume"]
loan_limits_dir = ingestion_config["loan_limits_dir"]
loan_limits_png_dir = ingestion_config["loan_limits_png_dir"]

# Extraction config
extraction_config = ingestion_config["loan_limits_extraction"]
llm_endpoint = extraction_config["llm_endpoint"]
extraction_prompt = extraction_config["extraction_prompt"]
raw_output_table = extraction_config["raw_output_table"]
output_table = extraction_config["output_table"]

print(f"Configuration loaded.")
print(f"  Catalog: {catalog}")
print(f"  Schema: {schema}")
print(f"  Input volume: {input_volume}")
print(f"  Loan limits dir: {loan_limits_dir}")
print(f"  PNG output dir: {loan_limits_png_dir}")
print(f"  LLM endpoint: {llm_endpoint}")
print(f"  Raw output table: {raw_output_table}")
print(f"  Output table: {output_table}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define Paths

# COMMAND ----------

# Volume paths
volume_base_path = f"/Volumes/{catalog}/{schema}/{input_volume}"
loan_limits_pdf_path = f"{volume_base_path}/{loan_limits_dir}"
loan_limits_png_path = f"{volume_base_path}/{loan_limits_png_dir}"

print(f"PDF source path: {loan_limits_pdf_path}")
print(f"PNG output path: {loan_limits_png_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup Spark Session

# COMMAND ----------

if not IN_DATABRICKS:
    from databricks.connect import DatabricksSession
    spark = DatabricksSession.builder.getOrCreate()

# Ensure schema exists
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Initialize Workspace Client

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

# Create PNG output directory in volume if it doesn't exist
try:
    w.files.create_directory(loan_limits_png_path)
    print(f"Created directory: {loan_limits_png_path}")
except Exception as e:
    if "already exists" in str(e).lower():
        print(f"Directory already exists: {loan_limits_png_path}")
    else:
        print(f"Note: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Convert PDFs to PNGs
# MAGIC
# MAGIC Use PyMuPDF (fitz) to convert each page of the PDF to a PNG image.

# COMMAND ----------

def convert_pdf_to_pngs(pdf_path: str, output_dir: str, dpi: int = 150) -> list:
    """
    Convert a PDF file to PNG images (one per page).

    Args:
        pdf_path: Path to the PDF file in the volume
        output_dir: Directory to write PNG files
        dpi: Resolution for rendering (default 150)

    Returns:
        List of output PNG file paths
    """
    # Get PDF filename without extension
    pdf_filename = os.path.basename(pdf_path)
    base_name = os.path.splitext(pdf_filename)[0]

    # Read PDF content from volume
    try:
        file_response = w.files.download(pdf_path)
        pdf_bytes = file_response.contents.read()
    except Exception as e:
        print(f"Error reading PDF {pdf_path}: {e}")
        return []

    # Open PDF with PyMuPDF
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    num_pages = len(doc)
    print(f"  Processing '{pdf_filename}' ({num_pages} pages)...")

    output_files = []

    for page_num in range(num_pages):
        page = doc[page_num]

        # Render page to image
        # zoom factor for DPI (72 is default PDF DPI)
        zoom = dpi / 72
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)

        # Convert to PNG bytes
        png_bytes = pix.tobytes("png")

        # Create output filename
        png_filename = f"{base_name}_page_{page_num + 1:03d}.png"
        png_path = f"{output_dir}/{png_filename}"

        # Upload to volume
        try:
            w.files.upload(
                file_path=png_path,
                contents=io.BytesIO(png_bytes),
                overwrite=True
            )
            output_files.append(png_path)
            print(f"    ✓ Created: {png_filename}")
        except Exception as e:
            print(f"    ✗ Failed to create {png_filename}: {e}")

    doc.close()
    return output_files

# COMMAND ----------

# MAGIC %md
# MAGIC ## Process All PDFs

# COMMAND ----------

# List PDF files in the loan limits directory
try:
    files = list(w.files.list_directory_contents(loan_limits_pdf_path))
    pdf_files = [f.path for f in files if f.path.lower().endswith('.pdf')]
    print(f"Found {len(pdf_files)} PDF files in {loan_limits_pdf_path}")
except Exception as e:
    print(f"Error listing files: {e}")
    pdf_files = []

# COMMAND ----------

# Convert all PDFs to PNGs
all_png_files = []

for pdf_path in pdf_files:
    png_files = convert_pdf_to_pngs(pdf_path, loan_limits_png_path)
    all_png_files.extend(png_files)

print(f"\nTotal PNG files created: {len(all_png_files)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Extract Data Using ai_query with Multimodal Input
# MAGIC
# MAGIC Use `ai_query` with the `files` parameter to pass images to a vision-capable LLM.

# COMMAND ----------

from pyspark.sql import functions as F

# Escape single quotes in the prompt for SQL
escaped_prompt = extraction_prompt.replace("'", "''")

# Convert response format schema to JSON string for SQL
response_format_json = json.dumps(loan_limits_schema).replace("'", "''")

# Build query to extract data from PNG images
extraction_query = f"""
SELECT
    regexp_extract(path, '[^/]+$', 0) AS image_filename,
    regexp_extract(path, '([^/]+)_page_', 1) AS source_pdf,
    CAST(regexp_extract(path, '_page_(\\\\d+)\\\\.png', 1) AS INT) AS page_number,
    path AS image_path,
    ai_query(
        '{llm_endpoint}',
        '{escaped_prompt}',
        responseFormat => '{response_format_json}',
        files => content
    ) AS extracted_data,
    current_timestamp() AS extracted_at
FROM READ_FILES('{loan_limits_png_path}/*.png')
"""

print("Executing extraction query...")
print(f"Processing images from: {loan_limits_png_path}")

extracted_df = spark.sql(extraction_query)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Preview Extracted Data

# COMMAND ----------

# Show sample of extracted data
extracted_df.select(
    "source_pdf",
    "page_number",
    F.substring("extracted_data", 1, 500).alias("extracted_preview")
).orderBy("source_pdf", "page_number").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write Raw Extracted Data to Intermediate Table

# COMMAND ----------

raw_output_table_path = f"{catalog}.{schema}.{raw_output_table}"

extracted_df.write \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(raw_output_table_path)

print(f"Raw extracted data written to: {raw_output_table_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Expand JSON Array into Individual Rows
# MAGIC
# MAGIC Parse the extracted JSON, explode the loan_limits array, and extract each field into typed columns.

# COMMAND ----------

from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, ArrayType

# Define schema for the loan_limits array items
loan_limit_schema = StructType([
    StructField("year", IntegerType(), True),
    StructField("agency", StringType(), True),
    StructField("number_units", IntegerType(), True),
    StructField("region", StringType(), True),
    StructField("loan_category", StringType(), True),
    StructField("max_loan_amount", DoubleType(), True),
    StructField("floor_loan_amount", DoubleType(), True),
])

# Define schema for the full JSON response
response_schema = StructType([
    StructField("loan_limits", ArrayType(loan_limit_schema), True)
])

# Read the raw extracted data
raw_df = spark.table(raw_output_table_path)

# Parse JSON and explode the loan_limits array
expanded_df = raw_df \
    .withColumn("parsed_json", F.from_json(F.col("extracted_data"), response_schema)) \
    .withColumn("loan_limit", F.explode("parsed_json.loan_limits")) \
    .select(
        F.col("source_pdf"),
        F.col("page_number"),
        F.col("loan_limit.year").alias("year"),
        F.col("loan_limit.agency").alias("agency"),
        F.col("loan_limit.number_units").alias("number_units"),
        F.col("loan_limit.region").alias("region"),
        F.col("loan_limit.loan_category").alias("loan_category"),
        F.col("loan_limit.max_loan_amount").alias("max_loan_amount"),
        F.col("loan_limit.floor_loan_amount").alias("floor_loan_amount"),
        F.col("extracted_at"),
    )

print(f"Expanded {expanded_df.count()} loan limit records from extracted data.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Preview Expanded Data

# COMMAND ----------

expanded_df.show(20, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write Expanded Data to Final Table

# COMMAND ----------

output_table_path = f"{catalog}.{schema}.{output_table}"

expanded_df.write \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(output_table_path)

print(f"Expanded loan limits written to: {output_table_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

result_df = spark.table(output_table_path)

total_records = result_df.count()
unique_pdfs = result_df.select("source_pdf").distinct().count()
unique_agencies = result_df.select("agency").distinct().count()

print("=" * 50)
print("LOAN LIMITS INGESTION SUMMARY")
print("=" * 50)
print(f"PDFs processed: {unique_pdfs}")
print(f"Total loan limit records: {total_records}")
print(f"Unique agencies: {unique_agencies}")
print(f"Raw output table: {raw_output_table_path}")
print(f"Final output table: {output_table_path}")

# COMMAND ----------

# Show records by agency and year
print("\nRecords by agency:")
result_df.groupBy("agency").count().orderBy("agency").show()

print("\nRecords by year:")
result_df.groupBy("year").count().orderBy("year").show()

# COMMAND ----------

print("\nLoan limits ingestion complete!")
