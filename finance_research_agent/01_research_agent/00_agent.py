import asyncio
import functools
import os
import uuid
from datetime import datetime
from typing import Any, Dict, Generator, List, Literal, Optional
from zoneinfo import ZoneInfo

import logging
import mlflow
from databricks.sdk import WorkspaceClient
from databricks_langchain import ChatDatabricks, CheckpointSaver
from langchain_core.runnables import RunnableLambda, RunnableConfig
from langgraph.graph import END, StateGraph, add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import create_react_agent
from mlflow.entities import SpanType
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
    to_chat_completions_input,
    output_to_responses_items_stream,
)

from vectorsearch_utils.self_querying_retriever import load_self_querying_retriever

from pydantic import BaseModel
from typing_extensions import Annotated, TypedDict

mlflow.set_tracking_uri("databricks")

#########################################
## Load variables from the config file ##
#########################################

# Get the directory where this script is located for reliable config path resolution
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_CONFIG_PATH = os.path.join(_SCRIPT_DIR, "agent_config.yaml")

configs = mlflow.models.ModelConfig(development_config=_CONFIG_PATH)

databricks_config = configs.get('databricks_config')
agent_configs = configs.get("agent_configs")
retriever_config = configs.get('retriever_config')

LLM_ENDPOINT_NAME = agent_configs.get("llm").get("endpoint_name")
LLM_TEMPERATURE = agent_configs.get("llm").get("temperature")
DOC_AGENT_DESCRIPTION = agent_configs.get("document_agent").get("description")
DEEP_RESEARCH_DESCRIPTION = agent_configs.get("deep_research_agent").get(
    "description"
)

MAX_ITERATIONS = agent_configs.get("supervisor_agent").get("max_iterations")

SYSTEM_PROMPT = agent_configs.get("supervisor_agent").get("system_prompt")
RESEARCH_PROMPT = agent_configs.get("supervisor_agent").get("research_prompt")
FINAL_ANSWER_PROMPT = agent_configs.get("supervisor_agent").get("final_answer_prompt")

# Lakebase configuration for stateful conversations
LAKEBASE_INSTANCE_NAME = databricks_config.get("lakebase_instance_name")


############################################
# Define your LLM endpoint and system prompt
############################################
llm = ChatDatabricks(
    endpoint=LLM_ENDPOINT_NAME,
    temperature=LLM_TEMPERATURE,
)

###################################################
## Create a Document Agent with access to a VS index
###################################################

sq_retriever = load_self_querying_retriever(llm, databricks_config, retriever_config)

doc_retrieval_agent = create_react_agent(
    model=llm,
    tools=[sq_retriever.as_tool()],
    prompt=DOC_AGENT_DESCRIPTION,
    name="document_agent",
)

################################################
# Create calendar functions for temporal context
################################################


def get_temporal_context() -> Dict[str, str]:
    """Return current date, fiscal year, and fiscal quarter.

    Fiscal year runs Sep 1 -> Aug 31, labeled by end year.
    Quarters: Q1=Sep-Nov, Q2=Dec-Feb, Q3=Mar-May, Q4=Jun-Aug
    """
    now = datetime.now(ZoneInfo("America/New_York"))
    today_iso = now.date().isoformat()

    # Fiscal year calculation (Sep-Aug, labeled by end year)
    fy_end_year = now.year + 1 if now.month >= 9 else now.year
    fy = f"FY{fy_end_year}"

    # Fiscal quarter calculation
    if now.month in (1, 2, 3):
        fq = "Q1"
    elif now.month in (4, 5, 6):
        fq = "Q2"
    elif now.month in (7, 8, 9):
        fq = "Q3"
    else:  # Jun, Jul, Aug
        fq = "Q4"

    return {
        "today_iso": today_iso,
        "fy": fy,
        "fq": fq,
    }


#################################################################
# Define the supervisor agent with research planning capabilities
#################################################################

worker_descriptions = {
    "document_agent": DOC_AGENT_DESCRIPTION,
    "deep_research_agent": DEEP_RESEARCH_DESCRIPTION,
}

formatted_descriptions = "\n".join(
    f"- {name}: {desc}" for name, desc in worker_descriptions.items()
)

options = ["FINISH"] + list(worker_descriptions.keys())
FINISH = {"next_node": "FINISH"}


class NextNode(BaseModel):
    next_node: Literal[tuple(options)]


class ResearchPlan(BaseModel):
    queries: List[str]
    rationale: str


class ResearchPlanOutput(BaseModel):
    should_plan_research: bool
    research_plan: Optional[ResearchPlan] = None
    next_node: Literal[tuple(options)]


@mlflow.trace(span_type=SpanType.AGENT, name="supervisor_routing")
def supervisor_agent(state):
    """Supervisor agent node that prepends temporal org context to the system prompt
    and then decides whether to plan research or route normally.

    The injected context includes:
      - Current date (America/New_York)
      - Current fiscal year (FY named by end year, Sep→Aug)
      - Current fiscal quarter (Q1..Q4, with Q1 starting in September)
    """
    try:
        count = state.get("iteration_count", 0) + 1
        if count > MAX_ITERATIONS:
            return FINISH

        # Build dynamic system prompt
        temporal_ctx = get_temporal_context()

        # Keep the context compact and machine-friendly at the very top of the system prompt.
        temporal_prefix = (
            "Below is information on the current date and fiscal year/quarter information. You may or may not use this in your analysis.\n"
            f"- The current date is: {temporal_ctx['today_iso']}\n"
            f"- The current fiscal year is: {temporal_ctx['fy']}\n"
            f"- The current fiscal quarter is: {temporal_ctx['fq']}\n\n"
        )

        SYSTEM_PROMPT_WITH_CONTEXT = temporal_prefix + SYSTEM_PROMPT
        SYSTEM_PROMPT_WITH_CONTEXT_AND_RESEARCH = (
            temporal_prefix + SYSTEM_PROMPT + "\n\n" + RESEARCH_PROMPT
        )

        # Preprocessors that include the dynamic prefix
        preprocessor = RunnableLambda(
            lambda state: [{"role": "system", "content": SYSTEM_PROMPT_WITH_CONTEXT}]
            + state["messages"]
        )

        enhanced_preprocessor = RunnableLambda(
            lambda state: [
                {"role": "system", "content": SYSTEM_PROMPT_WITH_CONTEXT_AND_RESEARCH}
            ]
            + state["messages"]
        )

        # Decide routing / research planning as before
        supervisor_chain = enhanced_preprocessor | llm.with_structured_output(
            ResearchPlanOutput
        )
        decision = supervisor_chain.invoke(state)

        # If routed back to the same node, finish to prevent loops
        if state.get("next_node") == decision.next_node:
            return FINISH

        result = {"iteration_count": count, "next_node": decision.next_node}

        # Persist research plan if needed
        if decision.should_plan_research and decision.research_plan:
            result["research_plan"] = {
                "queries": decision.research_plan.queries,
                "rationale": decision.research_plan.rationale,
            }

        return result

    except Exception as e:
        # If supervisor fails, finish gracefully with error
        error_message = f"Supervisor routing failed: {str(e)}"
        print(f"[ERROR] {error_message}")
        return FINISH


##############################################
# Research Planner Node for Parallel Execution
##############################################


async def _research_planner_node_async(state) -> Dict[str, Any]:
    """Execute multiple queries in parallel based on the research plan using asyncio."""
    try:
        research_plan = state.get("research_plan")

        if not research_plan or not research_plan.get("queries"):
            return {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "No research plan found. Unable to execute parallel queries.",
                        "name": "deep_research_agent",
                    }
                ]
            }

        queries = research_plan["queries"]
        rationale = research_plan.get("rationale", "")

        @mlflow.trace(span_type=SpanType.AGENT, name="execute_vs_query")
        async def execute_doc_query_async(query: str) -> Dict[str, Any]:
            """Execute a single doc query using asyncio.to_thread to preserve MLflow context."""
            try:
                # Create a state with just this query
                query_state = {"messages": [{"role": "user", "content": query}]}
                # Use asyncio.to_thread to preserve contextvars including MLflow context
                result = await asyncio.to_thread(doc_retrieval_agent.invoke, query_state)
                return {
                    "query": query,
                    "success": True,
                    "response": (
                        result["messages"][-1].content
                        if result.get("messages")
                        else "No response"
                    ),
                    "error": None,
                }
            except Exception as e:
                return {
                    "query": query,
                    "success": False,
                    "response": None,
                    "error": str(e),
                }

        # Execute queries in parallel using asyncio.gather with error handling
        tasks = [execute_doc_query_async(query) for query in queries]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results and handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                # Convert exception to error result
                error_result = {
                    "query": queries[i],
                    "success": False,
                    "response": None,
                    "error": str(result),
                }
                processed_results.append(error_result)
                print(
                    f"[ERROR] Parallel execution failed for query '{queries[i]}': {str(result)}"
                )
            else:
                processed_results.append(result)

        # Results are already in order due to asyncio.gather preserving order
        ordered_results = processed_results

        # Format the consolidated response
        response_parts = [f"Research Plan: {rationale}\n"]
        response_parts.append("Parallel Research Results:\n")

        for i, result in enumerate(ordered_results, 1):
            response_parts.append(f"\n{i}. Query: {result['query']}")
            if result["success"]:
                response_parts.append(f"   Result: {result['response']}")
            else:
                response_parts.append(f"   Error: {result['error']}")

        # Add synthesis
        response_parts.append(
            f"\n\nSynthesis: The parallel research has gathered comprehensive data from {len(queries)} different angles. This information can now be used to provide a complete answer to the original question."
        )

        consolidated_response = "\n\n".join(response_parts)

        # Explicit cleanup of large objects
        del response_parts
        del processed_results
        import gc

        gc.collect()

        return {
            "messages": [
                {
                    "role": "assistant",
                    "content": consolidated_response,
                    "name": "deep_research_agent",
                }
            ],
            "research_results": ordered_results,  # Store detailed results for potential further processing
        }

    except Exception as e:
        # If entire parallel research fails, return error message
        error_message = f"Parallel research execution failed: {str(e)}"
        print(f"[ERROR] {error_message}")

        return {
            "messages": [
                {
                    "role": "assistant",
                    "content": f"I encountered an error during parallel research execution: {error_message}. Please try rephrasing your question or ask something simpler.",
                    "name": "deep_research_agent",
                }
            ]
        }


@mlflow.trace(span_type=SpanType.AGENT, name="research_planner")
def research_planner_node(state) -> Dict[str, Any]:
    """
    Synchronous wrapper for the async research planner node.

    LangGraph with checkpointer requires synchronous node functions when using
    the sync API (stream/invoke). This wrapper handles running the async
    implementation in the appropriate event loop context.
    """
    try:
        # Check if there's already a running event loop
        try:
            loop = asyncio.get_running_loop()
            # If we're in an async context, we need to use a different approach
            # Create a new thread to run the async function
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, _research_planner_node_async(state))
                return future.result()
        except RuntimeError:
            # No running event loop, safe to use asyncio.run()
            return asyncio.run(_research_planner_node_async(state))
    except Exception as e:
        error_message = f"Research planner execution failed: {str(e)}"
        print(f"[ERROR] {error_message}")
        return {
            "messages": [
                {
                    "role": "assistant",
                    "content": f"I encountered an error during research execution: {error_message}. Please try rephrasing your question.",
                    "name": "deep_research_agent",
                }
            ]
        }


#######################################
# Define our multiagent graph structure
#######################################


def agent_node(state, agent, name):
    """Agent node wrapper with error handling to prevent supervisor failures."""
    # Extract the user query for better trace visibility
    messages = state.get("messages", [])
    user_query = None
    if messages:
        # Find the most recent user message
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                user_query = msg.get("content")
                break
            elif hasattr(msg, "role") and msg.role == "user":
                user_query = msg.content
                break

    # Use a traced inner function with explicit query parameter for better MLflow visibility
    @mlflow.trace(span_type=SpanType.AGENT, name=f"{name}_agent_execution")
    def _execute_agent_with_query(query: str, agent_name: str):
        """Execute agent with explicit query parameter for MLflow tracing."""
        print(f"[{agent_name}] Processing query: {query[:100]}...")
        result = agent.invoke(state)
        return result, query

    try:
        if user_query:
            result, traced_query = _execute_agent_with_query(user_query, name)
        else:
            # Fallback if no user query found
            result = agent.invoke(state)

        # Validate result structure
        if not result or "messages" not in result or not result["messages"]:
            raise ValueError(f"Invalid result structure from {name} agent")

        return {
            "messages": [
                {
                    "role": "assistant",
                    "content": result["messages"][-1].content,
                    "name": name,
                }
            ]
        }
    except Exception as e:
        # Log error but don't crash the supervisor
        error_message = f"Error in {name} agent: {str(e)}"
        print(f"[ERROR] {error_message}")

        # Return error message as agent response so supervisor can continue
        return {
            "messages": [
                {
                    "role": "assistant",
                    "content": f"I encountered an error while processing your request: {error_message}. Please try rephrasing your question or ask something different.",
                    "name": name,
                }
            ]
        }


@mlflow.trace(span_type=SpanType.AGENT, name="final_answer")
def final_answer(state):
    """Generate final answer with error handling."""
    try:
        preprocessor = RunnableLambda(
            lambda state: state["messages"]
            + [{"role": "user", "content": FINAL_ANSWER_PROMPT}]
        )
        final_answer_chain = preprocessor | llm
        return {"messages": [final_answer_chain.invoke(state)]}

    except Exception as e:
        # If final answer generation fails, provide fallback response
        error_message = f"Final answer generation failed: {str(e)}"
        print(f"[ERROR] {error_message}")

        # Generate a fallback response based on available messages
        try:
            messages = state.get("messages", [])
            if messages:
                last_message = messages[-1]
                fallback_content = f"I apologize, but I encountered an error while generating my final response. Based on the information gathered, here's what I found: {last_message.get('content', 'Unable to retrieve previous response.')} Please try asking your question again."
            else:
                fallback_content = "I apologize, but I encountered an error and couldn't process your request. Please try asking your question again."
        except:
            fallback_content = "I apologize, but I encountered an error and couldn't process your request. Please try asking your question again."

        return {"messages": [{"role": "assistant", "content": fallback_content}]}


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    next_node: str
    iteration_count: int
    research_plan: Optional[Dict[str, Any]]
    research_results: Optional[List[Dict[str, Any]]]
    custom_inputs: Optional[Dict[str, Any]]
    custom_outputs: Optional[Dict[str, Any]]


doc_agent_node = functools.partial(agent_node, agent=doc_retrieval_agent, name="document_agent")


def create_workflow(checkpointer: Any = None) -> CompiledStateGraph:
    """Create and compile the multi-agent workflow with optional checkpointer for state persistence."""
    workflow = StateGraph(AgentState)
    workflow.add_node("document_agent", doc_agent_node)
    workflow.add_node("deep_research_agent", research_planner_node)
    workflow.add_node("supervisor", supervisor_agent)
    workflow.add_node("final_answer", final_answer)

    workflow.set_entry_point("supervisor")
    # We want our workers to ALWAYS "report back" to the supervisor when done
    for worker in ["document_agent", "deep_research_agent"]:
        workflow.add_edge(worker, "supervisor")

    # Let the supervisor decide which next node to go
    workflow.add_conditional_edges(
        "supervisor",
        lambda x: x["next_node"],
        {**{k: k for k in ["document_agent", "deep_research_agent"]}, "FINISH": "final_answer"},
    )
    workflow.add_edge("final_answer", END)

    return workflow.compile(checkpointer=checkpointer)


# Create a default workflow without checkpointer for non-stateful usage
multi_agent = create_workflow()


######################################
# Wrap our multi-agent in ResponsesAgent
######################################


class LangGraphResponsesAgent(ResponsesAgent):
    """
    Wraps the LangGraph multi-agent workflow with MLflow's ResponsesAgent interface.

    ResponsesAgent is the recommended interface for production-grade agents on Databricks,
    providing compatibility with the OpenAI Responses schema and enabling advanced features
    like streaming, tool-calling message history, and AI Gateway integration.

    This implementation supports stateful conversations using Lakebase for checkpoint storage,
    enabling multi-turn conversations with persistent memory across requests.
    """

    def __init__(self, lakebase_instance_name: Optional[str] = None):
        """
        Initialize the stateful agent.

        Args:
            lakebase_instance_name: Name of the Lakebase instance for state persistence.
                                   If None, the agent runs in stateless mode.
        """
        self.lakebase_instance_name = lakebase_instance_name
        self.workspace_client = WorkspaceClient()
        # Set up async environment once at initialization
        self._setup_async_environment()

    def _setup_async_environment(self):
        """Configure async environment for Databricks notebooks."""
        try:
            import nest_asyncio

            nest_asyncio.apply()
            self._use_nest_asyncio = True
        except ImportError:
            self._use_nest_asyncio = False

    def _get_or_create_thread_id(self, request: ResponsesAgentRequest) -> str:
        """
        Retrieve or generate thread identifier for conversation continuity.

        Priority:
        1. thread_id from custom_inputs
        2. conversation_id from request context
        3. Generate new UUID

        Args:
            request: The incoming request

        Returns:
            Thread ID string for checkpoint configuration
        """
        ci = dict(request.custom_inputs or {})

        # Check custom_inputs first
        if "thread_id" in ci:
            return ci["thread_id"]

        # Check conversation context
        if request.context and getattr(request.context, "conversation_id", None):
            return request.context.conversation_id

        # Generate new thread ID
        return str(uuid.uuid4())

    @mlflow.trace(span_type=SpanType.AGENT, name="user_interaction")
    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        """
        Handle non-streaming requests by collecting all streamed output items.

        Args:
            request: ResponsesAgentRequest containing input messages and optional custom_inputs

        Returns:
            ResponsesAgentResponse with output items and any custom_outputs
        """
        # Collect all completed output items from the stream
        output_items = [
            event.item
            for event in self.predict_stream(request)
            if event.type == "response.output_item.done"
        ]

        # Include thread_id in custom_outputs for client reference
        custom_outputs = dict(request.custom_inputs or {})
        if "thread_id" not in custom_outputs:
            custom_outputs["thread_id"] = self._get_or_create_thread_id(request)

        return ResponsesAgentResponse(
            output=output_items,
            custom_outputs=custom_outputs,
        )

    @mlflow.trace(span_type=SpanType.AGENT, name="user_interaction_stream")
    def predict_stream(
        self, request: ResponsesAgentRequest
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        """
        Handle streaming requests with stateful conversation support.

        Args:
            request: ResponsesAgentRequest containing input messages

        Yields:
            ResponsesAgentStreamEvent for each output item
        """
        # Get or create thread ID for stateful conversation
        thread_id = self._get_or_create_thread_id(request)

        # Update custom_inputs with thread_id
        ci = dict(request.custom_inputs or {})
        ci["thread_id"] = thread_id
        request.custom_inputs = ci

        # Convert ResponsesAgent input format to chat completions format for LangGraph
        cc_msgs = to_chat_completions_input([i.model_dump() for i in request.input])

        # Checkpoint configuration for stateful conversation
        checkpoint_config: Dict[str, Any] = {
            "configurable": {"thread_id": thread_id}
        }

        # Check for checkpoint_id for conversation branching
        if "checkpoint_id" in ci:
            checkpoint_config["configurable"]["checkpoint_id"] = ci["checkpoint_id"]

        # Handle async streaming with proper event loop management
        if self._use_nest_asyncio:
            yield from self._stream_sync(cc_msgs, checkpoint_config)
        else:
            try:
                asyncio.get_running_loop()
                # If there's an existing loop, use thread-based approach
                yield from self._stream_with_thread(cc_msgs, checkpoint_config)
            except RuntimeError:
                # No event loop - safe to use sync streaming
                yield from self._stream_sync(cc_msgs, checkpoint_config)

    def _stream_sync(
        self, cc_msgs: list, checkpoint_config: Dict[str, Any]
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        """Synchronous streaming with checkpoint support."""
        # Track which nodes we've seen for status updates
        seen_nodes = set()

        # Use CheckpointSaver if Lakebase is configured, otherwise run stateless
        if self.lakebase_instance_name:
            with CheckpointSaver(instance_name=self.lakebase_instance_name) as checkpointer:
                graph = create_workflow(checkpointer=checkpointer)
                yield from self._stream_graph(graph, cc_msgs, checkpoint_config, seen_nodes)
        else:
            # Stateless mode - use default workflow
            graph = create_workflow()
            yield from self._stream_graph(graph, cc_msgs, checkpoint_config, seen_nodes)

    def _stream_graph(
        self,
        graph: CompiledStateGraph,
        cc_msgs: list,
        checkpoint_config: Dict[str, Any],
        seen_nodes: set,
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        """Stream events from the graph execution."""
        for event in graph.stream(
            {"messages": cc_msgs},
            checkpoint_config,
            stream_mode="updates",
        ):
            for node_name, node_data in event.items():
                # Provide status updates for intermediate nodes
                if node_name not in seen_nodes and node_name != "final_answer":
                    seen_nodes.add(node_name)
                    # Yield a text delta as status indicator
                    status_item_id = str(uuid.uuid4())
                    yield ResponsesAgentStreamEvent(
                        type="response.output_item.done",
                        item=self.create_text_output_item(
                            text=f"Processing with {node_name}...",
                            id=status_item_id,
                        ),
                    )

                # Only emit final output from the final_answer node
                if node_name == "final_answer":
                    messages = node_data.get("messages", [])
                    yield from output_to_responses_items_stream(messages)

    def _stream_with_thread(
        self, cc_msgs: list, checkpoint_config: Dict[str, Any]
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        """Thread-based streaming for environments with existing event loops."""
        import queue
        import threading

        result_queue = queue.Queue()
        exception_queue = queue.Queue()

        def run_in_thread():
            try:
                events = list(self._stream_sync(cc_msgs, checkpoint_config))
                result_queue.put(events)
            except Exception as e:
                exception_queue.put(e)

        thread = threading.Thread(target=run_in_thread)
        thread.start()
        thread.join()

        if not exception_queue.empty():
            raise exception_queue.get()

        events = result_queue.get()
        for event in events:
            yield event


# Enable automatic LangChain/LangGraph tracing
mlflow.langchain.autolog()

# Create the stateful agent with Lakebase for conversation memory
# If LAKEBASE_INSTANCE_NAME is None, agent runs in stateless mode
AGENT = LangGraphResponsesAgent(lakebase_instance_name=LAKEBASE_INSTANCE_NAME)
mlflow.models.set_model(AGENT)