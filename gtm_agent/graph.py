"""Assemble and run the GTM ``StateGraph``.

Flow::

    START → intake → research → qualify

    after qualify
        qualified                         → recommend
        disqualified                      → guard
        needs_discovery, rounds left      → discovery
        needs_discovery, budget spent     → recommend

    after discovery
        the model asked for lookups       → discovery_tools → discovery   (its next turn)
        captured a new answer             → qualify      (re-evaluate with what was learned)
        nothing new                       → recommend

    recommend → guard → END

``intake`` validates and sanitizes the lead and resets the run's channels. A discovery round
is a conversation: ``discovery`` takes the model's turns and ``discovery_tools`` runs the
lookups it asks for, at most :data:`gtm_agent.discovery.MAX_TURNS` turns a round. The
discovery/qualify loop runs at most ``Settings.max_discovery_rounds`` times; after that the
account goes to ``recommend`` with whatever is known. ``guard`` always runs last: it removes
unapproved links and addresses from the draft and decides whether a person must review the
run.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite

from .config import Settings
from .errors import GTMAgentError
from .llm import ClaudeLLM, StructuredLLM
from .nodes import GTMNodes
from .state import GTMState
from .tools import AccountDataProvider, MockProvider, Toolkit

logger = logging.getLogger(__name__)

# intake, research and qualify, then per discovery round up to 6 model turns with 5 tool steps
# between them and a qualify, then recommend and guard: 125 steps at the largest allowed number
# of rounds. LangGraph's default limit is 25.
RECURSION_LIMIT = 200

NODE_NAMES = ("intake", "research", "qualify", "discovery", "discovery_tools", "recommend", "guard")

UpdateCallback = Callable[[str, dict[str, Any]], None]
"""Called as ``on_update(node_name, update)`` each time a node finishes."""


def build_graph(
    checkpointer: Any | None = None,
    *,
    settings: Settings | None = None,
    provider: AccountDataProvider | None = None,
    llm: StructuredLLM | None = None,
) -> Any:
    """Compile and return the GTM agent graph.

    Args:
        checkpointer: Where run state is saved. Defaults to an in-memory saver, which keeps a
            thread resumable within the process; pass a durable LangGraph checkpointer to
            resume across processes.
        settings: Model, limits, ICP and link allowlist. Defaults to ``Settings.from_env()``.
        provider: Where account data comes from. Defaults to the built-in mock accounts.
        llm: The model client. Defaults to :class:`~gtm_agent.llm.ClaudeLLM` with ``settings``.

    One compiled graph can serve many runs, concurrently, as long as each has its own
    ``thread_id``.
    """
    settings = settings or Settings.from_env()
    nodes = GTMNodes(
        settings,
        Toolkit(provider if provider is not None else MockProvider()),
        llm if llm is not None else ClaudeLLM(settings),
    )

    builder = StateGraph(GTMState)
    builder.add_node("intake", nodes.intake)
    builder.add_node("research", nodes.research)
    builder.add_node("qualify", nodes.qualify)
    builder.add_node("discovery", nodes.discovery)
    builder.add_node("discovery_tools", nodes.discovery_tools)
    builder.add_node("recommend", nodes.recommend)
    builder.add_node("guard", nodes.guard)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "research")
    builder.add_edge("research", "qualify")
    builder.add_conditional_edges(
        "qualify",
        nodes.route_after_qualify,
        {"discovery": "discovery", "recommend": "recommend", "guard": "guard"},
    )
    builder.add_conditional_edges(
        "discovery",
        nodes.route_after_discovery,
        {"discovery_tools": "discovery_tools", "qualify": "qualify", "recommend": "recommend"},
    )
    builder.add_edge("discovery_tools", "discovery")
    builder.add_edge("recommend", "guard")
    builder.add_edge("guard", END)

    return builder.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver())


def resolve_graph(
    graph: Any | None,
    settings: Settings | None,
    provider: AccountDataProvider | None,
    llm: StructuredLLM | None,
) -> Any:
    """Return ``graph``, or build one from the other arguments. Passing both is an error."""
    if graph is None:
        return build_graph(settings=settings, provider=provider, llm=llm)
    if settings is not None or provider is not None or llm is not None:
        raise ValueError(
            "settings, provider and llm configure a new graph; pass them to build_graph() "
            "instead of alongside an existing graph."
        )
    return graph


def forget_thread(graph: Any, thread_id: str) -> None:
    """Drop a thread's saved checkpoints, if the graph's checkpointer supports deleting them."""
    delete = getattr(getattr(graph, "checkpointer", None), "delete_thread", None)
    if not callable(delete):
        return
    try:
        delete(thread_id)
    except Exception:  # cleanup must never fail a run that already has its result
        logger.debug("Could not delete checkpoints for thread %s", thread_id, exc_info=True)


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}


def _plain(update: Mapping[str, Any]) -> dict[str, Any]:
    """A node's update with reducer-bypassing ``Overwrite`` wrappers removed."""
    return {key: (value.value if isinstance(value, Overwrite) else value) for key, value in update.items()}


def _drive(
    graph: Any,
    graph_input: Any,
    config: dict[str, Any],
    on_update: UpdateCallback | None,
    stop_before: Sequence[str] = (),
) -> GTMState:
    """Run the graph until it ends or reaches a node in ``stop_before``, and return the state.

    Each node's update is reported to ``on_update`` as it finishes.
    """
    final: Any = None
    stream = graph.stream(
        graph_input,
        config,
        stream_mode=["updates", "values"],
        interrupt_before=list(stop_before) or None,
    )
    for mode, chunk in stream:
        if mode == "values":
            final = chunk
        elif on_update is not None:
            for node, update in chunk.items():
                if isinstance(update, Mapping):
                    on_update(node, _plain(update))
    return final if final is not None else graph.get_state(config).values


def run_gtm_agent(
    lead: Mapping[str, Any],
    *,
    thread_id: str | None = None,
    graph: Any | None = None,
    on_update: UpdateCallback | None = None,
    stop_before: Sequence[str] = (),
    settings: Settings | None = None,
    provider: AccountDataProvider | None = None,
    llm: StructuredLLM | None = None,
) -> GTMState:
    """Run a lead through the pipeline and return the final state.

    Args:
        lead: The lead to work, with at least a ``company`` or a ``domain``.
        thread_id: Names the run in the checkpointer. Give one to be able to inspect the run or
            continue it with :func:`resume_gtm_agent` after a failure. Running another lead on
            the same id starts over; nothing carries across. Without one the run is private
            and its checkpoints are dropped when it ends.
        graph: A graph from :func:`build_graph`, to reuse across runs.
        on_update: Called as ``on_update(node, update)`` after each node, for progress output.
        stop_before: Node names to stop in front of. ``("recommend",)`` gives the verdict
            without paying for the outreach draft: the state comes back with its
            ``qualification`` and an empty ``recommendation`` and ``review``. With a
            ``thread_id``, :func:`resume_gtm_agent` runs the rest later.
        settings, provider, llm: Build a one-off graph with these, when ``graph`` is not given.

    Raises:
        GTMAgentError: The lead is unusable, or the model declined or returned unusable output.
        anthropic.APIError: The API call failed (authentication, rate limit, network).
    """
    graph = resolve_graph(graph, settings, provider, llm)
    stop_before = (stop_before,) if isinstance(stop_before, str) else tuple(stop_before)
    unknown = sorted(set(stop_before) - set(NODE_NAMES))
    if unknown:
        raise ValueError(
            f"stop_before names no such node: {', '.join(unknown)}. Nodes: {', '.join(NODE_NAMES)}."
        )
    # Anything that is not a mapping is passed through for intake to reject with a clear error.
    graph_input = {"lead": dict(lead) if isinstance(lead, Mapping) else lead}
    if thread_id is not None:
        return _drive(graph, graph_input, _config(thread_id), on_update, stop_before)

    private_id = f"run-{uuid.uuid4().hex}"
    try:
        return _drive(graph, graph_input, _config(private_id), on_update, stop_before)
    finally:
        forget_thread(graph, private_id)


def resume_gtm_agent(thread_id: str, *, graph: Any, on_update: UpdateCallback | None = None) -> GTMState:
    """Continue a run that stopped early, from where it stopped.

    That is the node that failed, for a run that raised, or the node named in ``stop_before``.
    Needs the same ``graph`` (or one built on the same durable checkpointer) and the
    ``thread_id`` the run was started with. A run that already finished is returned as is.
    """
    config = _config(thread_id)
    snapshot = graph.get_state(config)
    if not snapshot.values:
        raise GTMAgentError(f"No saved run for thread {thread_id!r}.")
    if not snapshot.next:
        return snapshot.values
    return _drive(graph, None, config, on_update)
