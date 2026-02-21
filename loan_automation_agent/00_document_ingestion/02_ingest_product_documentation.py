# Databricks notebook source
# MAGIC %md
# MAGIC # Ingest Product Documentation
# MAGIC
# MAGIC This notebook processes product documentation PDFs using ai_parse_document:
# MAGIC 1. Read PDF files from the product_documentation volume directory
# MAGIC 2. Parse documents using ai_parse_document to extract text, tables, and structure
# MAGIC 3. Write parsed content to a Delta table
# MAGIC
# MAGIC **Input:** PDF files in `product_documentation/` volume directory
# MAGIC **Output:** Parsed document content in `product_docs_parsed` table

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

# Ingestion config
ingestion_config = config["ingestion"]
input_volume = ingestion_config["input_volume"]
product_docs_dir = ingestion_config["production_documentation_dir"]

# Product documentation config
product_docs_config = ingestion_config["product_documentation_ingestion"]
raw_output_table = product_docs_config["raw_output_table"]
elements_table = product_docs_config["elements_table"]
output_table = product_docs_config["output_table"]

print(f"Configuration loaded.")
print(f"  Catalog: {catalog}")
print(f"  Schema: {schema}")
print(f"  Input volume: {input_volume}")
print(f"  Product docs dir: {product_docs_dir}")
print(f"  Raw output table: {raw_output_table}")
print(f"  Elements table: {elements_table}")
print(f"  Output table: {output_table}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define Paths

# COMMAND ----------

# Volume paths
volume_base_path = f"/Volumes/{catalog}/{schema}/{input_volume}"
product_docs_path = f"{volume_base_path}/{product_docs_dir}"

print(f"Product documentation path: {product_docs_path}")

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
# MAGIC ## List PDF Files

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

# List PDF files in the product documentation directory
try:
    files = list(w.files.list_directory_contents(product_docs_path))
    pdf_files = [f.path for f in files if f.path.lower().endswith('.pdf')]
    print(f"Found {len(pdf_files)} PDF files in {product_docs_path}")
    for pdf in pdf_files:
        print(f"  - {os.path.basename(pdf)}")
except Exception as e:
    print(f"Error listing files: {e}")
    pdf_files = []

# COMMAND ----------

# MAGIC %md
# MAGIC ## Parse Documents Using ai_parse_document v2
# MAGIC
# MAGIC Use `ai_parse_document` with version 2.0 to extract structured content from PDF files.
# MAGIC This function parses documents and returns content including text, tables, and document structure.
# MAGIC Version 2.0 returns content in an `elements` array with improved structure.

# COMMAND ----------

from pyspark.sql import functions as F

# Build query to parse PDF documents using ai_parse_document v2
# Use map('version', '2.0') to specify version 2.0 schema
parse_query = f"""
SELECT
    path,
    regexp_extract(path, '[^/]+$', 0) AS filename,
    ai_parse_document(content, map('version', '2.0')) AS parsed_content,
    current_timestamp() AS parsed_at
FROM READ_FILES('{product_docs_path}/*.pdf')
"""

print("Executing document parsing query (v2.0)...")
print(f"Processing PDFs from: {product_docs_path}")

parsed_df = spark.sql(parse_query)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write Raw Parsed Content to Intermediate Table

# COMMAND ----------

raw_output_table_path = f"{catalog}.{schema}.{raw_output_table}"

parsed_df.write \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(raw_output_table_path)

print(f"Raw parsed content written to: {raw_output_table_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Explode Elements Array
# MAGIC
# MAGIC Read from the intermediate table and extract individual elements using SQL for VARIANT handling.

# COMMAND ----------

elements_query = f"""
SELECT
    filename,
    path,
    elem.value:id::INT AS element_id,
    elem.value:type::STRING AS element_type,
    elem.value:content::STRING AS content,
    elem.value:bbox[0]:page_id::INT AS page_number,
    parsed_at
FROM {raw_output_table_path},
LATERAL VARIANT_EXPLODE(parsed_content:document:elements) AS elem
"""

elements_df = spark.sql(elements_query)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write Elements to Table

# COMMAND ----------

elements_table_path = f"{catalog}.{schema}.{elements_table}"

elements_df.write \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(elements_table_path)

print(f"Document elements written to: {elements_table_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Group Elements by Filename and Page
# MAGIC
# MAGIC Aggregate all element content by filename and page number.

# COMMAND ----------

# Read from elements table and group by filename and page
pages_query = f"""
SELECT
    UUID() AS page_id,
    filename,
    path,
    page_number,
    COLLECT_LIST(element_type) AS element_types,
    CONCAT_WS('\\n\\n', COLLECT_LIST(content)) AS page_content,
    COUNT(*) AS element_count,
    MIN(parsed_at) AS parsed_at
FROM {elements_table_path}
GROUP BY filename, path, page_number
ORDER BY filename, page_number
"""

pages_df = spark.sql(pages_query)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write Pages to Output Table

# COMMAND ----------

output_table_path = f"{catalog}.{schema}.{output_table}"

pages_df.write \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(output_table_path)

print(f"Document pages written to: {output_table_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

result_df = spark.table(output_table_path)

total_elements = result_df.count()
unique_docs = result_df.select("filename").distinct().count()

print("=" * 50)
print("DOCUMENT PARSING SUMMARY")
print("=" * 50)
print(f"Documents processed: {unique_docs}")
print(f"Total elements extracted: {total_elements}")
print(f"Output table: {output_table_path}")

# COMMAND ----------

# Show documents processed
print("\nDocuments parsed:")
result_df.select("filename").distinct().show(truncate=False)

# COMMAND ----------

# Show elements per document
print("\nElements per document:")
result_df.groupBy("filename").count().orderBy("filename").show(truncate=False)

# COMMAND ----------

print("\nProduct documentation ingestion complete!")
