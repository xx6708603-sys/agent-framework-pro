"""Tool sandbox: registry, schema validation, permissions, timeouts.

Defence layers, in order, for every invocation:

1. **Whitelist** -- the tool must be registered *and* on the
   sandbox's allow-list.
2. **Permissions** -- the caller must hold every permission the tool
   requires.
3. **Parameter interception** -- path-traversal and similar hostile
   strings are rejected anywhere inside the parameter tree.
4. **Schema validation** -- a JSON-Schema subset (types, required,
   properties, items, enum, ranges, lengths, pattern,
   additionalProperties) with error paths such as ``$.address.zip``.
5. **Timeout** -- simulated latency is checked against the tool's
   timeout on the injected clock; an over-time tool is refused
   *before* its handler runs, so no partial side effects occur.

A handler that raises is wrapped in :class:`ToolExecutionError`;
the sandbox itself never propagates raw handler exceptions.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set

from .clock import ManualClock

Handler = Callable[[Dict[str, Any]], Any]


class SandboxError(RuntimeError):
    """Base class for sandbox refusals."""


class ToolNotAllowedError(SandboxError):
    """Tool is unregistered or not on the whitelist."""


class PermissionDeniedError(SandboxError):
    """Caller lacks a permission the tool requires."""


class SecurityError(SandboxError):
    """Parameter interception rejected a hostile value."""


class ToolTimeoutError(SandboxError):
    """Simulated latency exceeds the tool timeout."""


class ToolExecutionError(SandboxError):
    """The handler raised; the original exception is chained."""


class ValidationError(SandboxError):
    """Schema validation failed; ``path`` locates the bad value."""

    def __init__(self, path: str, message: str) -> None:
        self.path = path
        self.message = message
        super().__init__(f"{path}: {message}")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    handler: Handler
    schema: Dict[str, Any] = field(default_factory=dict)
    permissions: FrozenSet[str] = frozenset()
    simulated_latency: float = 0.0
    timeout_seconds: float = 30.0
    description: str = ""


# ---------------------------------------------------------------------------
# JSON-Schema subset validation
# ---------------------------------------------------------------------------

_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: (isinstance(v, (int, float)) and not isinstance(v, bool)),
    "boolean": lambda v: isinstance(v, bool),
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "null": lambda v: v is None,
}


def validate(value: Any, schema: Dict[str, Any], path: str = "$") -> None:
    """Validate ``value`` against the schema subset. Raises
    :class:`ValidationError` with a precise ``path`` on failure."""
    if not schema:
        return
    expected_type = schema.get("type")
    if expected_type is not None:
        check = _TYPE_CHECKS.get(str(expected_type))
        if check is None:
            raise ValidationError(path, f"unsupported schema type {expected_type!r}")
        if not check(value):
            raise ValidationError(path, f"expected {expected_type}, got {type(value).__name__}")

    if "enum" in schema and value not in schema["enum"]:
        raise ValidationError(path, f"value {value!r} not in enum {schema['enum']!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ValidationError(path, f"value {value} below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ValidationError(path, f"value {value} above maximum {schema['maximum']}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ValidationError(path, f"string shorter than minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ValidationError(path, f"string longer than maxLength {schema['maxLength']}")
        if "pattern" in schema and not re.search(str(schema["pattern"]), value):
            raise ValidationError(path, f"string does not match pattern {schema['pattern']!r}")

    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                raise ValidationError(f"{path}.{key}", "required property missing")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for key in sorted(value):
                if key not in properties:
                    raise ValidationError(f"{path}.{key}", "additional property not allowed")
        for key in sorted(properties):
            if key in value:
                validate(value[key], properties[key], f"{path}.{key}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise ValidationError(path, f"array shorter than minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ValidationError(path, f"array longer than maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if item_schema:
            for i, item in enumerate(value):
                validate(item, item_schema, f"{path}[{i}]")


# ---------------------------------------------------------------------------
# Parameter interception
# ---------------------------------------------------------------------------

_PATH_LIKE_KEYS = ("path", "file", "dir", "directory", "filename", "filepath")


def _scan_for_traversal(value: Any, path: str, key_hint: str = "") -> None:
    if isinstance(value, str):
        if "\x00" in value:
            raise SecurityError(f"{path}: null byte in parameter")
        normalised = value.replace("\\", "/")
        segments = normalised.split("/")
        if ".." in segments:
            raise SecurityError(f"{path}: path traversal segment '..' rejected")
        if key_hint and any(k in key_hint.lower() for k in _PATH_LIKE_KEYS):
            if normalised.startswith("/") or re.match(r"^[A-Za-z]:/", normalised):
                raise SecurityError(f"{path}: absolute paths are not allowed")
    elif isinstance(value, dict):
        for key in sorted(value):
            _scan_for_traversal(value[key], f"{path}.{key}", str(key))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _scan_for_traversal(item, f"{path}[{i}]", key_hint)


# ---------------------------------------------------------------------------
# Registry + sandbox
# ---------------------------------------------------------------------------

class ToolRegistry:
    """Named collection of tools. Registration is explicit; there is
    no auto-discovery, which keeps the attack surface reviewable."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"tool already registered: {spec.name!r}")
        self._tools[spec.name] = spec
        return spec

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return sorted(self._tools)


class Sandbox:
    """Executes tools under whitelist, permission, schema, security
    and timeout controls. Time is simulated on the injected clock."""

    def __init__(self, registry: ToolRegistry,
                 allowed_tools: Optional[Set[str]] = None,
                 clock: Optional[ManualClock] = None) -> None:
        self.registry = registry
        self.allowed_tools = set(allowed_tools) if allowed_tools is not None else None
        self.clock = clock if clock is not None else ManualClock()
        self.call_counts: Dict[str, int] = {}
        self.refused_counts: Dict[str, int] = {}

    def _refuse(self, name: str, error: SandboxError) -> SandboxError:
        self.refused_counts[name] = self.refused_counts.get(name, 0) + 1
        return error

    def invoke(self, tool_name: str, params: Optional[Dict[str, Any]] = None,
               caller_permissions: Optional[Set[str]] = None) -> Any:
        params = params if params is not None else {}
        if not isinstance(params, dict):
            raise self._refuse(tool_name, ValidationError("$", "params must be an object"))

        spec = self.registry.get(tool_name)
        if spec is None:
            raise self._refuse(tool_name, ToolNotAllowedError(f"unknown tool: {tool_name!r}"))
        if self.allowed_tools is not None and tool_name not in self.allowed_tools:
            raise self._refuse(tool_name, ToolNotAllowedError(f"tool not whitelisted: {tool_name!r}"))

        held = set(caller_permissions or set())
        missing = sorted(set(spec.permissions) - held)
        if missing:
            raise self._refuse(tool_name, PermissionDeniedError(
                f"missing permissions for {tool_name!r}: {', '.join(missing)}"))

        try:
            _scan_for_traversal(params, "$")
        except SecurityError as exc:
            raise self._refuse(tool_name, exc) from None

        try:
            validate(params, spec.schema)
        except ValidationError as exc:
            raise self._refuse(tool_name, exc) from None

        if spec.simulated_latency > spec.timeout_seconds:
            self.clock.advance(spec.timeout_seconds)
            raise self._refuse(tool_name, ToolTimeoutError(
                f"tool {tool_name!r} timed out: latency {spec.simulated_latency}s "
                f"> timeout {spec.timeout_seconds}s"))

        self.clock.advance(spec.simulated_latency)
        self.call_counts[tool_name] = self.call_counts.get(tool_name, 0) + 1
        try:
            return spec.handler(copy.deepcopy(params))
        except Exception as exc:  # isolation boundary: wrap, never leak raw
            raise ToolExecutionError(f"tool {tool_name!r} failed: {exc}") from exc
