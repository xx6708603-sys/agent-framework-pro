"""agent-framework-pro: a deterministic, zero-dependency multi-agent
framework for Python 3.11+.

Plan tasks as DAGs, execute them with topological scheduling,
sandbox every tool call, remember across three memory tiers,
evaluate with rule scorers, replay full traces, and stay inside a
token/call budget -- all offline, all reproducible.
"""

from .agent import Agent, builtin_handlers
from .budget import Budget, BudgetExceeded, CostReport
from .clock import ManualClock, TickClock
from .evaluation import (
    SCORERS, EvalCase, EvalReport, Evaluator, ScoreResult,
)
from .executor import (
    ExecutionReport, Executor, NodeResult,
)
from .memory import (
    EMBED_DIM, EpisodicMemory, Episode, MemorySystem, SemanticMemory,
    WorkingMemory, cosine_similarity, embed_text,
)
from .planner import (
    DAG, CycleError, DuplicateNodeError, Node, RulePlanner, UnknownNodeError,
)
from .sandbox import (
    PermissionDeniedError, Sandbox, SandboxError, SecurityError,
    ToolExecutionError, ToolNotAllowedError, ToolRegistry, ToolSpec,
    ToolTimeoutError, ValidationError, validate,
)
from .trace import (
    ReplayResult, TraceEvent, TraceRecorder, replay_trace,
)

__version__ = "1.0.0"

__all__ = [
    "Agent", "builtin_handlers",
    "Budget", "BudgetExceeded", "CostReport",
    "ManualClock", "TickClock",
    "SCORERS", "EvalCase", "EvalReport", "Evaluator", "ScoreResult",
    "ExecutionReport", "Executor", "NodeResult",
    "EMBED_DIM", "EpisodicMemory", "Episode", "MemorySystem",
    "SemanticMemory", "WorkingMemory", "cosine_similarity", "embed_text",
    "DAG", "CycleError", "DuplicateNodeError", "Node", "RulePlanner",
    "UnknownNodeError",
    "PermissionDeniedError", "Sandbox", "SandboxError", "SecurityError",
    "ToolExecutionError", "ToolNotAllowedError", "ToolRegistry",
    "ToolSpec", "ToolTimeoutError", "ValidationError", "validate",
    "ReplayResult", "TraceEvent", "TraceRecorder", "replay_trace",
    "__version__",
]
