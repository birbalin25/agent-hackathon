# Databricks notebook source
# MAGIC %md
# MAGIC # Evaluate Research Agent
# MAGIC
# MAGIC This notebook loads the LangGraph research agent and runs sample predictions
# MAGIC to verify the agent is working correctly.

# COMMAND ----------

# MAGIC %pip install -U -qqq -r ../requirements.txt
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

# COMMAND ----------
import mlflow
from databricks.sdk import WorkspaceClient

# Configure MLflow for Databricks
mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")  # Use Unity Catalog for model registry

# Set up MLflow experiment from config
# Experiment name must be an absolute path in Databricks workspace
experiment_base_name = config['databricks_config']['mlflow_experiment_name']

# Get current user to construct the experiment path
w = WorkspaceClient()
current_user = w.current_user.me().user_name
experiment_name = f"/Users/{current_user}/{experiment_base_name}"

# Check if experiment exists, create if it doesn't
experiment = mlflow.get_experiment_by_name(experiment_name)
if experiment is None:
    print(f"Creating new MLflow experiment: {experiment_name}")
    mlflow.create_experiment(experiment_name)
else:
    print(f"Using existing MLflow experiment: {experiment_name}")

mlflow.set_experiment(experiment_name)
# COMMAND ----------

# MAGIC %md
# MAGIC ## Load the Agent

# COMMAND ----------

from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
)

# Import the agent from the agent module
from importlib import import_module

# Load the agent module - this will execute the module and create the AGENT
agent_module = import_module("00_agent")
AGENT = agent_module.AGENT

print(f"Agent loaded: {type(AGENT).__name__}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define Sample Questions
# MAGIC
# MAGIC Test the agent with various financial research questions of different complexity levels.

# COMMAND ----------

example_input_simple = {"input": [{"role": "user", "content": "What was Apple's total revenue in 2023?"}]}
example_input_complex = {"input": [{"role": "user", "content": "Compare the profitability metrics (gross margin, operating margin, net margin) of Amazon and Microsoft for fiscal years 2020-2022."}]}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run Predictions

# COMMAND ----------

result = AGENT.predict(example_input_complex)
print(result.model_dump(exclude_none=True)['output'][-1]['content'][0]['text'])

# COMMAND ----------

# for r in AGENT.predict_stream(example_input_complex):
#     print(r)
#     print("="*10)

# COMMAND ----------

# MAGIC %md
# MAGIC # Run Evaluation

# COMMAND ----------

catalog=databricks_config = config['databricks_config']['catalog']
schema=config['databricks_config']['schema']
eval_table=config['databricks_config']['eval_table_name']

#evaluation_table = spark.table(f"{catalog}.{schema}.{eval_table}").limit(2)
evaluation_table = spark.table(f"vdm_classic_hkbucz_catalog.research_agent_hackathon.evals").limit(2)

# COMMAND ----------

evaluation_table.printSchema()
# COMMAND ----------

from mlflow.genai.scorers import (
    Correctness,
    RelevanceToQuery,
    Safety,
    RetrievalRelevance
)
# COMMAND ----------

def my_predict_fn(request: str):
    """
    Predict function for mlflow.genai.evaluate.

    Args:
        request: The user's question as a plain string

    Returns:
        The agent's response text
    """
    # Convert the request string to the agent's expected input format
    agent_input = {"input": [{"role": "user", "content": request}]}

    # Call the agent and extract the response text
    result = AGENT.predict(agent_input)

    # Extract the text from the response
    # Response format: {"output": [{"content": [{"text": "..."}], ...}]}
    try:
        output = result.model_dump(exclude_none=True)
        response_text = output['output'][-1]['content'][0]['text']
        return response_text
    except (KeyError, IndexError, TypeError):
        # Fallback: return the raw result
        return str(result)

# COMMAND ----------

# Transform the evaluation data to match mlflow.genai.evaluate expected format
# The data needs an "inputs" column containing dicts with keys matching predict_fn params
eval_pdf = evaluation_table.toPandas()

# Create the inputs column as a dict with "request" key matching the predict_fn parameter
eval_pdf["inputs"] = eval_pdf["request"].apply(lambda x: {"request": x})

# Create expectations column as a dict for mlflow scorers
# The Correctness scorer looks for "expected_response" key in the expectations dict
eval_pdf["expectations"] = eval_pdf["expected_response"].apply(
    lambda x: {"expected_response": x}
)

print(f"Evaluation data shape: {eval_pdf.shape}")
print(f"Columns: {list(eval_pdf.columns)}")
print(f"\nSample inputs structure: {eval_pdf['inputs'].iloc[0]}")
print(f"\nSample expected_response: {eval_pdf['expected_response'].iloc[0][:100]}...")

# COMMAND ----------

# Run evaluation with predefined scorers
eval_results = mlflow.genai.evaluate(
    data=eval_pdf,
    predict_fn=my_predict_fn,
    scorers=[
        Correctness(),
        RelevanceToQuery(),
        Safety(),
        RetrievalRelevance(),
    ],
)

# COMMAND ----------


