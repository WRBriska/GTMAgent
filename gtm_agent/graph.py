"""Assemble and run the GTM ``StateGraph``.

Flow::

    START → intake → research → qualify

    after qualify
        qualified                         → recommend
        disqualified                      → guard
        needs_discovery, rounds left      → discovery
        needs_discovery, budget spent     → recommend

    after discovery
        the model called tools            → discovery_tools → discovery   (its next turn)
        captured a new answer             → qualify      (re-evaluate with what was learned)
        nothing new                       → recommend

    recommend → guard → END

``intake`` validates and sanitizes the lead and resets the run's channels. ``research`` runs on
its own, cheaper model (``Settings.research_model``); every other stage runs on
``Settings.model``. A discovery round
is a conversation: ``discovery`` takes the model's turns and ``discovery_tools`` runs the
tools it calls, at most :data:`gtm_agent.discovery.MAX_TURNS` turns a round. The
discovery/qualify loop runs at most ``Settings.max_discovery_rounds`` times; after that the
account goes to ``recommend`` with whatever is known. ``guard`` always runs last: it removes
unapproved links and addresses from the draft and decides whether a person must review the
run.

One of discovery's tools puts a question to a person. ``discovery_tools`` then interrupts the
run (:func:`langgraph.types.interrupt`), and the run continues from that step when it is
resumed with the answer: at once if :func:`run_gtm_agent` was given an ``on_question``
callback, or whenever :func:`resume_gtm_agent` is called with an ``answer``.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Overwrite

from . import tracing
from .config import Settings
from .errors import GTMAgentError
from .llm import ClaudeLLM, StructuredLLM, stage_clients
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

QuestionCallback = Callable[[dict[str, Any]], "str | None"]
"""Called as ``on_question({"question": ..., "account": ...})`` when discovery asks a person.

Returns the answer. ``None`` or an empty string means there is none, and discovery goes on
with what is on file. The question was written by the model after it read account data, so it
is cleaned and its links are defanged before the callback sees it.
"""

_INTERRUPT = "__interrupt__"


def build_graph(
    checkpointer: Any | None = None,
    *,
    settings: Settings | None = None,
    provider: AccountDataProvider | None = None,
    llm: StructuredLLM | None = None,
    research_llm: StructuredLLM | None = None,
) -> Any:
    """Compile and return the GTM agent graph.

    Args:
        checkpointer: Where run state is saved. Defaults to an in-memory saver, which keeps a
            thread resumable within the process; pass a durable LangGraph checkpointer to
            resume across processes.
        settings: Model, limits, ICP and link allowlist. Defaults to ``Settings.from_env()``.
        provider: Where account data comes from. Defaults to the built-in mock accounts.
        llm: The model client. Defaults to :class:`~gtm_agent.llm.ClaudeLLM` with ``settings``,
            and a second one on ``settings.research_model`` for the research step.
        research_llm: The model client for the research step. Defaults to ``llm`` when that
            is given: a client you pass in serves every stage unless you pass two.

    One compiled graph can serve many runs, concurrently, as long as each has its own
    ``thread_id``.
    """
    settings = settings or Settings.from_env()
    if llm is None:
        llm, own_research_llm = stage_clients(settings, ClaudeLLM)
    else:
        own_research_llm = llm
    nodes = GTMNodes(
        settings,
        Toolkit(provider if provider is not None else MockProvider()),
        llm,
        research_llm if research_llm is not None else own_research_llm,
    )

    builder = StateGraph(GTMState)
    # Each execution of a node is a span, which costs nothing until a tracer provider is registered.
    for name in NODE_NAMES:
        builder.add_node(name, tracing.traced_node(name, getattr(nodes, name)))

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
    research_llm: StructuredLLM | None = None,
) -> Any:
    """Return ``graph``, or build one from the other arguments. Passing both is an error."""
    if graph is None:
        return build_graph(settings=settings, provider=provider, llm=llm, research_llm=research_llm)
    if any(given is not None for given in (settings, provider, llm, research_llm)):
        raise ValueError(
            "settings, provider, llm and research_llm configure a new graph; pass them to "
            "build_graph() instead of alongside an existing graph."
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


def _question(interrupts: Any) -> dict[str, Any] | None:
    """The question in a run's pending interrupts, or ``None`` if it is not waiting for an answer.

    A run stopped by ``stop_before`` has no interrupts of this kind, only a next node.
    """
    for item in interrupts or ():
        value = getattr(item, "value", None)
        return dict(value) if isinstance(value, Mapping) else {"question": str(value)}
    return None


def _reply(answer: Any) -> Command[Any]:
    """The graph input that resumes a run waiting for an answer. ``None`` means there is none."""
    return Command(resume={"answer": "" if answer is None else str(answer)})


def _drive(
    graph: Any,
    graph_input: Any,
    config: dict[str, Any],
    on_update: UpdateCallback | None,
    stop_before: Sequence[str] = (),
    on_question: QuestionCallback | None = None,
    *,
    thread_id: str | None = None,
    resumed: bool = False,
) -> GTMState:
    """Run the graph until it ends, reaches a node in ``stop_before`` or needs an answer nobody gives.

    Each node's update is reported to ``on_update`` as it finishes. When discovery asks a person
    and there is an ``on_question`` callback, its answer resumes the run; without one the state
    comes back with the question in ``pending_question``.

    The whole of it is one ``gtm.run`` span. ``thread_id`` and ``resumed`` only describe the run
    on that span: the id the caller named it by, and whether this continues an earlier run.
    """
    described = {"gtm.thread_id": thread_id, "gtm.resumed": resumed}
    with tracing.span(tracing.RUN_SPAN, described) as run_span:
        while True:
            final: Any = None
            waiting: dict[str, Any] | None = None
            stream = graph.stream(
                graph_input,
                config,
                stream_mode=["updates", "values"],
                interrupt_before=list(stop_before) or None,
            )
            for mode, chunk in stream:
                if mode == "values":
                    final = chunk
                    continue
                for node, update in chunk.items():
                    if node == _INTERRUPT:
                        waiting = _question(update)
                    elif on_update is not None and isinstance(update, Mapping):
                        on_update(node, _plain(update))
            if waiting is None or on_question is None:
                break
            graph_input = _reply(on_question(waiting))

        state = final if final is not None else graph.get_state(config).values
        if run_span.is_recording():
            run_span.set_attributes(tracing.run_attributes(state, waiting=waiting is not None))
        # A run that stopped to ask carries LangGraph's own interrupt record next to its channels.
        return cast(GTMState, {key: value for key, value in state.items() if key != _INTERRUPT})


def run_gtm_agent(
    lead: Mapping[str, Any],
    *,
    thread_id: str | None = None,
    graph: Any | None = None,
    on_update: UpdateCallback | None = None,
    stop_before: Sequence[str] = (),
    on_question: QuestionCallback | None = None,
    ask_human: bool | None = None,
    settings: Settings | None = None,
    provider: AccountDataProvider | None = None,
    llm: StructuredLLM | None = None,
    research_llm: StructuredLLM | None = None,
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
        on_question: Lets discovery ask a person. Called as ``on_question({"question": ...,
            "account": ...})`` when it does, and the run goes on with the answer it returns
            (``None`` or ``""`` for no answer). At most ``Settings.max_human_questions``
            questions a run.
        ask_human: Whether discovery may ask a person at all. Defaults to whether there is an
            ``on_question``. ``True`` without one makes the run stop at its first question:
            the state comes back with the question in ``pending_question``, and
            ``resume_gtm_agent(thread_id, graph=graph, answer=...)`` continues it. That needs
            a ``thread_id``.
        settings, provider, llm, research_llm: Build a one-off graph with these, when ``graph``
            is not given. See :func:`build_graph`.

    Raises:
        GTMAgentError: The lead is unusable, or the model declined or returned unusable output.
        anthropic.APIError: The API call failed (authentication, rate limit, network).
    """
    graph = resolve_graph(graph, settings, provider, llm, research_llm)
    stop_before = (stop_before,) if isinstance(stop_before, str) else tuple(stop_before)
    unknown = sorted(set(stop_before) - set(NODE_NAMES))
    if unknown:
        raise ValueError(
            f"stop_before names no such node: {', '.join(unknown)}. Nodes: {', '.join(NODE_NAMES)}."
        )
    may_ask = on_question is not None if ask_human is None else bool(ask_human)
    if may_ask and on_question is None and thread_id is None:
        raise ValueError(
            "ask_human=True without on_question stops the run at its first question, and a run "
            "without a thread_id cannot be resumed with the answer. Pass a thread_id or an "
            "on_question callback."
        )
    # Anything that is not a mapping is passed through for intake to reject with a clear error.
    graph_input = {"lead": dict(lead) if isinstance(lead, Mapping) else lead, "ask_human": may_ask}
    if thread_id is not None:
        return _drive(
            graph, graph_input, _config(thread_id), on_update, stop_before, on_question, thread_id=thread_id
        )

    private_id = f"run-{uuid.uuid4().hex}"
    try:
        return _drive(graph, graph_input, _config(private_id), on_update, stop_before, on_question)
    finally:
        forget_thread(graph, private_id)


def resume_gtm_agent(
    thread_id: str,
    *,
    graph: Any,
    on_update: UpdateCallback | None = None,
    answer: str | None = None,
    on_question: QuestionCallback | None = None,
) -> GTMState:
    """Continue a run that stopped early, from where it stopped.

    That is the node that failed, for a run that raised; the node named in ``stop_before``; or
    the question discovery put to a person. Needs the same ``graph`` (or one built on the same
    durable checkpointer) and the ``thread_id`` the run was started with. A run that already
    finished is returned as is.

    Args:
        answer: The answer to the question the run is waiting on (its ``pending_question``).
            An empty string says there is no answer, and discovery goes on without one.
        on_question: Answers the pending question when no ``answer`` is given, and any later
            question of the run. Without it, a later question stops the run again.

    Raises:
        GTMAgentError: No run is saved under ``thread_id``; the run is waiting for an answer and
            got none; or it got an answer it is not waiting for.
    """
    config = _config(thread_id)
    snapshot = graph.get_state(config)
    if not snapshot.values:
        raise GTMAgentError(f"No saved run for thread {thread_id!r}.")

    waiting = _question(getattr(snapshot, "interrupts", ()))
    if waiting is None:
        if answer is not None:
            raise GTMAgentError(f"The run on thread {thread_id!r} is not waiting for an answer.")
        if not snapshot.next:
            return cast(GTMState, snapshot.values)
        return _drive(
            graph, None, config, on_update, on_question=on_question, thread_id=thread_id, resumed=True
        )

    if answer is None:
        if on_question is None:
            raise GTMAgentError(
                f"The run on thread {thread_id!r} is waiting for an answer to: {waiting.get('question')!r}. "
                'Pass answer="..." (an empty string if there is none) or an on_question callback.'
            )
        answer = on_question(waiting)
    return _drive(
        graph, _reply(answer), config, on_update, on_question=on_question, thread_id=thread_id, resumed=True
    )
