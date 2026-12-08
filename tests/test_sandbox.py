import unittest

import _bootstrap  # noqa: F401
from agent_framework_pro import (
    ManualClock, PermissionDeniedError, Sandbox, SecurityError,
    ToolExecutionError, ToolNotAllowedError, ToolRegistry, ToolSpec,
    ToolTimeoutError, ValidationError,
)

ECHO_SCHEMA = {
    "type": "object",
    "required": ["text"],
    "properties": {
        "text": {"type": "string", "minLength": 1, "maxLength": 50},
        "count": {"type": "integer", "minimum": 0, "maximum": 10},
        "mode": {"type": "string", "enum": ["fast", "slow"]},
        "address": {
            "type": "object",
            "required": ["zip"],
            "properties": {"zip": {"type": "integer"}},
            "additionalProperties": False,
        },
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
    "additionalProperties": False,
}


def make_sandbox(allowed=None, clock=None) -> Sandbox:
    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="echo", handler=lambda p: {"echoed": p["text"]},
        schema=ECHO_SCHEMA, description="echo text"))
    registry.register(ToolSpec(
        name="read_file", handler=lambda p: f"contents of {p['path']}",
        schema={"type": "object", "required": ["path"],
                "properties": {"path": {"type": "string"}}},
        permissions=frozenset({"fs:read"})))
    registry.register(ToolSpec(
        name="slow", handler=lambda p: "done",
        simulated_latency=10.0, timeout_seconds=2.0))
    registry.register(ToolSpec(
        name="explodes", handler=lambda p: (_ for _ in ()).throw(ValueError("bad"))))
    return Sandbox(registry, allowed_tools=allowed, clock=clock)


class TestWhitelistAndPermissions(unittest.TestCase):
    def test_happy_path(self):
        sandbox = make_sandbox()
        self.assertEqual(sandbox.invoke("echo", {"text": "hi"}), {"echoed": "hi"})
        self.assertEqual(sandbox.call_counts["echo"], 1)

    def test_unknown_tool_refused(self):
        sandbox = make_sandbox()
        with self.assertRaises(ToolNotAllowedError):
            sandbox.invoke("rm_rf", {})

    def test_whitelist_excludes_registered_tool(self):
        sandbox = make_sandbox(allowed={"echo"})
        with self.assertRaises(ToolNotAllowedError):
            sandbox.invoke("read_file", {"path": "data.txt"},
                           caller_permissions={"fs:read"})

    def test_missing_permission_refused(self):
        sandbox = make_sandbox()
        with self.assertRaises(PermissionDeniedError) as ctx:
            sandbox.invoke("read_file", {"path": "data.txt"})
        self.assertIn("fs:read", str(ctx.exception))

    def test_permission_granted(self):
        sandbox = make_sandbox()
        out = sandbox.invoke("read_file", {"path": "data.txt"},
                             caller_permissions={"fs:read"})
        self.assertEqual(out, "contents of data.txt")


class TestSchemaValidation(unittest.TestCase):
    def setUp(self):
        self.sandbox = make_sandbox()

    def test_missing_required_reports_path(self):
        with self.assertRaises(ValidationError) as ctx:
            self.sandbox.invoke("echo", {})
        self.assertEqual(ctx.exception.path, "$.text")

    def test_wrong_type_reports_nested_path(self):
        with self.assertRaises(ValidationError) as ctx:
            self.sandbox.invoke("echo", {"text": "x", "address": {"zip": "abc"}})
        self.assertEqual(ctx.exception.path, "$.address.zip")
        self.assertIn("integer", str(ctx.exception))

    def test_enum_range_and_length(self):
        with self.assertRaises(ValidationError):
            self.sandbox.invoke("echo", {"text": "x", "mode": "medium"})
        with self.assertRaises(ValidationError):
            self.sandbox.invoke("echo", {"text": "x", "count": 99})
        with self.assertRaises(ValidationError):
            self.sandbox.invoke("echo", {"text": ""})

    def test_additional_properties_rejected(self):
        with self.assertRaises(ValidationError) as ctx:
            self.sandbox.invoke("echo", {"text": "x", "surprise": 1})
        self.assertEqual(ctx.exception.path, "$.surprise")

    def test_array_items_and_size(self):
        with self.assertRaises(ValidationError) as ctx:
            self.sandbox.invoke("echo", {"text": "x", "tags": ["ok", 3]})
        self.assertEqual(ctx.exception.path, "$.tags[1]")
        with self.assertRaises(ValidationError):
            self.sandbox.invoke("echo", {"text": "x", "tags": ["a", "b", "c", "d"]})

    def test_bool_is_not_an_integer(self):
        with self.assertRaises(ValidationError):
            self.sandbox.invoke("echo", {"text": "x", "count": True})


class TestSecurityInterception(unittest.TestCase):
    def setUp(self):
        self.sandbox = make_sandbox()

    def test_path_traversal_rejected(self):
        with self.assertRaises(SecurityError):
            self.sandbox.invoke("read_file", {"path": "../secret.txt"},
                                caller_permissions={"fs:read"})

    def test_nested_traversal_rejected(self):
        with self.assertRaises(SecurityError):
            self.sandbox.invoke("read_file", {"path": "docs/../../etc/passwd"},
                                caller_permissions={"fs:read"})

    def test_windows_traversal_rejected(self):
        with self.assertRaises(SecurityError):
            self.sandbox.invoke("read_file", {"path": "..\\secret.txt"},
                                caller_permissions={"fs:read"})

    def test_absolute_path_rejected_for_path_params(self):
        with self.assertRaises(SecurityError):
            self.sandbox.invoke("read_file", {"path": "/etc/passwd"},
                                caller_permissions={"fs:read"})

    def test_null_byte_rejected(self):
        with self.assertRaises(SecurityError):
            self.sandbox.invoke("echo", {"text": "a\x00b"})

    def test_relative_path_allowed(self):
        out = self.sandbox.invoke("read_file", {"path": "docs/readme.txt"},
                                  caller_permissions={"fs:read"})
        self.assertEqual(out, "contents of docs/readme.txt")


class TestTimeoutAndIsolation(unittest.TestCase):
    def test_timeout_refuses_before_handler_runs(self):
        clock = ManualClock()
        sandbox = make_sandbox(clock=clock)
        with self.assertRaises(ToolTimeoutError):
            sandbox.invoke("slow", {})
        # Clock advanced by the timeout, handler never counted as called.
        self.assertEqual(clock.now(), 2.0)
        self.assertNotIn("slow", sandbox.call_counts)

    def test_handler_exception_is_wrapped_and_isolated(self):
        sandbox = make_sandbox()
        with self.assertRaises(ToolExecutionError) as ctx:
            sandbox.invoke("explodes", {})
        self.assertIsInstance(ctx.exception.__cause__, ValueError)
        # Sandbox remains usable afterwards.
        self.assertEqual(sandbox.invoke("echo", {"text": "alive"}),
                         {"echoed": "alive"})

    def test_refusals_are_counted(self):
        sandbox = make_sandbox()
        for _ in range(2):
            with self.assertRaises(ToolNotAllowedError):
                sandbox.invoke("ghost", {})
        self.assertEqual(sandbox.refused_counts["ghost"], 2)


if __name__ == "__main__":
    unittest.main()
