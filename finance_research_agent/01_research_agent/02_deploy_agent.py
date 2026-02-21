# Databricks notebook source
# MAGIC %md
# MAGIC # Deploy Research Agent to Model Serving
# MAGIC
# MAGIC This notebook registers and deploys the LangGraph research agent using the Databricks Agent Framework:
# MAGIC 1. Log the agent to MLflow with its configuration
# MAGIC 2. Register the model in Unity Catalog
# MAGIC 3. Deploy to Model Serving using `databricks-agents`
# MAGIC
# MAGIC **Prerequisites:**
# MAGIC - MLflow 3.1.3+ and databricks-agents 1.1.0+
# MAGIC - Agent code in `00_agent.py`
# MAGIC - Configuration in `agent_config.yaml`

# COMMAND ----------

# MAGIC %pip install -U -qqq mlflow>=3.1.3 databricks-agents>=1.1.0
# MAGIC %restart_python

# COMMAND ----------

import os
import sys

# Add the current directory to the path for local imports
notebook_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
if notebook_dir not in sys.path:
    sys.path.insert(0, notebook_dir)

# COMMAND ----------

import yaml

# Load config using path relative to this notebook's location
config_path = os.path.join(notebook_dir, "agent_config.yaml")
with open(config_path, 'r') as file:
    config = yaml.safe_load(file)

databricks_config = config['databricks_config']
catalog = databricks_config['catalog']
schema = databricks_config['schema']
model_name = databricks_config['model']
experiment_name = databricks_config['mlflow_experiment_name']

print(f"Configuration loaded:")
print(f"  Catalog: {catalog}")
print(f"  Schema: {schema}")
print(f"  Model name: {model_name}")
print(f"  Experiment: {experiment_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup MLflow

# COMMAND ----------

import mlflow
from databricks.sdk import WorkspaceClient

# Configure MLflow for Databricks
mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")

# Get current user to construct the experiment path
w = WorkspaceClient()
current_user = w.current_user.me().user_name
experiment_path = f"/Users/{current_user}/{experiment_name}"

# Set or create the experiment
experiment = mlflow.get_experiment_by_name(experiment_path)
if experiment is None:
    print(f"Creating new MLflow experiment: {experiment_path}")
    mlflow.create_experiment(experiment_path)
else:
    print(f"Using existing MLflow experiment: {experiment_path}")

mlflow.set_experiment(experiment_path)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define Model Path in Unity Catalog

# COMMAND ----------

# Unity Catalog model path
uc_model_name = f"{catalog}.{schema}.{model_name}"
print(f"Unity Catalog model path: {uc_model_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log the Agent to MLflow
# MAGIC
# MAGIC We log the agent code along with its configuration file.
# MAGIC The agent will be loaded from `00_agent.py` which defines `AGENT`.

# COMMAND ----------

from mlflow.models.resources import (
    DatabricksServingEndpoint,
    DatabricksVectorSearchIndex,
    DatabricksLakebase,
)

# Define resources the agent depends on
# These are declared for governance and lineage tracking
agent_configs = config.get("agent_configs", {})
retriever_config = config.get("retriever_config", {})

llm_endpoint = agent_configs.get("llm", {}).get("endpoint_name", "databricks-claude-sonnet-4-5")
vector_search_endpoint = retriever_config.get("vector_search_endpoint", "")
vector_search_index = retriever_config.get("vector_search_index", "")
lakebase_instance_name = databricks_config.get("lakebase_instance_name", "")

resources = [
    DatabricksServingEndpoint(endpoint_name=llm_endpoint),
]

# Add vector search resources if configured
if vector_search_endpoint and vector_search_index:
    vs_index_name = f"{catalog}.{schema}.{vector_search_index}"
    resources.append(
        DatabricksVectorSearchIndex(index_name=vs_index_name)
    )

# Add Lakebase resource for stateful conversation memory
if lakebase_instance_name:
    resources.append(
        DatabricksLakebase(database_instance_name=lakebase_instance_name)
    )

print(f"Declared resources:")
for r in resources:
    print(f"  - {r}")

# COMMAND ----------

# Path to agent code and config
agent_code_path = os.path.join(notebook_dir, "00_agent.py")
agent_config_path = os.path.join(notebook_dir, "agent_config.yaml")

print(f"Agent code path: {agent_code_path}")
print(f"Agent config path: {agent_config_path}")

# Verify files exist
assert os.path.exists(agent_code_path), f"Agent code not found at {agent_code_path}"
assert os.path.exists(agent_config_path), f"Agent config not found at {agent_config_path}"

# COMMAND ----------

# Log the agent to MLflow
with mlflow.start_run(run_name="deploy_research_agent") as run:
    print(f"MLflow Run ID: {run.info.run_id}")

    # Log the agent using models.log_model with code-based logging
    model_info = mlflow.pyfunc.log_model(
        artifact_path="agent",
        python_model=agent_code_path,
        model_config=agent_config_path,
        code_paths=[os.path.join(notebook_dir, "vectorsearch_utils")],
        resources=resources,
        pip_requirements=[
            "mlflow>=3.1.3",
            "databricks-agents>=1.1.0",
            "databricks-langchain[memory]",
            "langgraph",
            "langchain-core",
            "pydantic",
            "nest_asyncio",
            "lark"
        ],
    )

    print(f"Model logged successfully!")
    print(f"  Model URI: {model_info.model_uri}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Register Model in Unity Catalog

# COMMAND ----------

from mlflow import MlflowClient

client = MlflowClient()

# Register the model to Unity Catalog
uc_model_info = mlflow.register_model(
    model_uri=model_info.model_uri,
    name=uc_model_name,
)

print(f"Model registered in Unity Catalog:")
print(f"  Name: {uc_model_info.name}")
print(f"  Version: {uc_model_info.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Deploy the Agent to Model Serving
# MAGIC
# MAGIC Using `databricks.agents.deploy()` which:
# MAGIC - Creates a Model Serving endpoint
# MAGIC - Sets up authentication automatically
# MAGIC - Enables the Review App for stakeholder feedback
# MAGIC - Configures monitoring and logging

# COMMAND ----------

from databricks import agents

# Deploy the agent
# Note: Deployment can take up to 15 minutes to complete
print(f"Deploying agent {uc_model_name} version {uc_model_info.version}...")
print("This may take up to 15 minutes...")

deployment = agents.deploy(
    model_name=uc_model_name,
    model_version=uc_model_info.version,
)

print(f"\nDeployment initiated successfully!")
print(f"  Query Endpoint: {deployment.query_endpoint}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Deployment Information

# COMMAND ----------

# Get deployment details
deployment_info = agents.get_deployments(
    model_name=uc_model_name,
    model_version=uc_model_info.version,
)

print("=" * 60)
print("DEPLOYMENT SUMMARY")
print("=" * 60)
print(f"Model: {uc_model_name}")
print(f"Version: {uc_model_info.version}")
print(f"Query Endpoint: {deployment.query_endpoint}")
print(f"\nReview App URL: {deployment.review_app_url if hasattr(deployment, 'review_app_url') else 'Check Databricks UI'}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test the Deployed Endpoint (Optional)
# MAGIC
# MAGIC Uncomment and run the cell below to test the deployed endpoint.

# COMMAND ----------

# # Test the deployed endpoint
# import requests
# import json

# # Get the endpoint URL
# endpoint_url = deployment.query_endpoint

# # Prepare test request
# test_request = {
#     "input": [
#         {"role": "user", "content": "What was Apple's revenue in 2023?"}
#     ]
# }

# # Make request (authentication is handled automatically in Databricks)
# response = requests.post(
#     endpoint_url,
#     headers={"Content-Type": "application/json"},
#     json=test_request,
# )

# print("Test Response:")
# print(json.dumps(response.json(), indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Managing Deployments
# MAGIC
# MAGIC Use these commands to manage your deployments:
# MAGIC
# MAGIC ```python
# MAGIC # List all deployments
# MAGIC from databricks.agents import list_deployments
# MAGIC deployments = list_deployments()
# MAGIC
# MAGIC # Get specific deployment
# MAGIC from databricks.agents import get_deployments
# MAGIC deployment = get_deployments(model_name="catalog.schema.model", model_version=1)
# MAGIC
# MAGIC # Delete a deployment
# MAGIC from databricks.agents import delete_deployment
# MAGIC delete_deployment(model_name="catalog.schema.model", model_version=1)
# MAGIC ```

# COMMAND ----------

print("\nAgent deployment complete!")
print(f"You can now query your agent at: {deployment.query_endpoint}")
