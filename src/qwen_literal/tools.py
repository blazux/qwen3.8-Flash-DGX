"""Explicit JSON tool arguments for the opt-in Qwen literal Chat mode.

The client schema remains authoritative. Only the model-facing declaration and
native grammar use an ``arguments`` envelope. Existing schema-first parser
normalization unwraps that envelope once; this module never unescapes XML or
decodes arbitrary string values.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Mapping, Sequence

FLAG = "literal_encoding"
_STATE_ATTRIBUTE = "_qwen_literal_tools_adjustment"
WIRE_INSTRUCTION = (
    "All tool calls in this conversation use one wire parameter named arguments. "
    "Its value is the original argument object serialized as standard JSON, "
    "without quotes around the complete object. Escape less-than characters in "
    "JSON string data as \\u003c. JSON escapes decode once to the original values."
)


class LiteralToolError(ValueError):
    """The declared literal tool protocol cannot be applied without ambiguity."""


@dataclass(frozen=True)
class _Adjustment:
    tools_sha256: str
    grammar_sha256: str
    choice_sha256: str


def _dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=False)
    return copy.deepcopy(value)


def _json(value: Any) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False,
                          sort_keys=True, separators=(",", ":"))
        text.encode("utf-8", errors="strict")
        return text
    except (ValueError, TypeError, UnicodeError, RecursionError) as error:
        raise LiteralToolError("Literal tool data must be finite, valid UTF-8 JSON") from error


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def is_enabled(kwargs: Mapping[str, Any] | None) -> bool:
    """An omitted/false flag retains the ordinary path; truthy strings do not."""
    if kwargs is None or FLAG not in kwargs:
        return False
    value = kwargs[FLAG]
    if type(value) is not bool:
        raise LiteralToolError("chat_template_kwargs.literal_encoding must be a boolean")
    return value


def _choice(value: Any) -> str:
    # ChatParams/count rendering has no choice when the API omitted it. The
    # actual request adapter below rejects an explicit nullable request choice.
    if value is None:
        return "auto"
    if isinstance(value, str) and value in {"auto", "required", "none"}:
        return value
    dumped = _dump(value)
    if isinstance(dumped, dict) and dumped.get("type") == "function":
        function = dumped.get("function")
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            return function["name"]
    raise LiteralToolError("Literal tool mode supports auto, required, none or a named function")


def _schema_children(node: dict[str, Any]):
    """Walk schema positions, never literal const/enum/example instance data."""
    for key in ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas"):
        value = node.get(key)
        if isinstance(value, dict):
            yield from value.values()
    for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
        value = node.get(key)
        if isinstance(value, list):
            yield from value
    for key in ("items", "additionalItems", "additionalProperties", "unevaluatedProperties",
                "contains", "not", "if", "then", "else", "propertyNames", "unevaluatedItems", "contentSchema"):
        value = node.get(key)
        if isinstance(value, dict):
            yield value
        elif key == "items" and isinstance(value, list):
            yield from value
    dependencies = node.get("dependencies")
    if isinstance(dependencies, dict):
        yield from (value for value in dependencies.values() if isinstance(value, dict))


def _scan_schema(schema: dict[str, Any]) -> None:
    """Reject reference scopes that cannot be rebased into the wire schema."""
    stack = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if any(key in node for key in ("$id", "$anchor", "$dynamicRef", "$dynamicAnchor", "$recursiveRef")):
                raise LiteralToolError("Literal tool schemas do not support nested reference scopes")
            if "$ref" in node:
                ref = node["$ref"]
                if not isinstance(ref, str) or not (ref == "#" or ref.startswith("#/")):
                    raise LiteralToolError("Literal tool schemas support local JSON-pointer references only")
            stack.extend(_schema_children(node))


@lru_cache(maxsize=256)
def _check_schema_json(serialized: str) -> None:
    from jsonschema.validators import validator_for

    schema = json.loads(serialized)
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise LiteralToolError("Literal tool parameters must declare an object schema")
    # A draft-07 root $ref can ignore sibling required/properties, so it cannot
    # authorize the non-ambiguity proof below.
    if "$ref" in schema:
        raise LiteralToolError("Literal tool parameters do not support a root $ref")
    _scan_schema(schema)
    required = schema.get("required", [])
    properties = schema.get("properties", {})
    if not isinstance(required, list) or not all(isinstance(key, str) for key in required):
        raise LiteralToolError("Literal tool required fields must be strings")
    if not isinstance(properties, dict):
        raise LiteralToolError("Literal tool properties must be an object")
    # The normalizer preserves an already-valid original serialization first.
    # Prove a sole {arguments: ...} cannot satisfy the original schema. This
    # protects BOTH raw-JSON-string and parsed-object wrapper representations.
    missing_required = any(key != "arguments" for key in required)
    forbidden_wrapper_key = (schema.get("additionalProperties") is False
                             and "arguments" not in properties
                             and not schema.get("patternProperties"))
    if not (missing_required or forbidden_wrapper_key):
        raise LiteralToolError(
            "Original tool schema may accept an arguments envelope; literal mode is ambiguous")
    try:
        validator = validator_for(schema, default=None) if "$schema" in schema else validator_for(schema)
        if validator is None:
            raise LiteralToolError("Unsupported tool schema dialect")
        validator.check_schema(schema)
    except LiteralToolError:
        raise
    except Exception as error:
        raise LiteralToolError("Invalid literal tool parameter schema") from error


def _tools(tools: Sequence[Any] | None) -> list[dict[str, Any]]:
    if tools is None:
        return []
    if not isinstance(tools, (list, tuple)) or not tools:
        raise LiteralToolError("Literal tool declarations must be a nonempty list")
    result = []
    names = set()
    for item in tools:
        tool = _dump(item)
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise LiteralToolError("Literal tool mode supports function tools only")
        function = tool.get("function")
        if not isinstance(function, dict):
            raise LiteralToolError("Malformed literal tool function")
        name = function.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise LiteralToolError("Literal tool names must use ASCII letters, digits, underscore or hyphen")
        if name in names:
            raise LiteralToolError("Duplicate tool names cannot authorize literal tool parsing")
        names.add(name)
        schema = function.get("parameters")
        _check_schema_json(_json(schema))
        result.append(tool)
    return result


def _selected(tools: Sequence[dict[str, Any]], choice: str) -> list[dict[str, Any]]:
    if choice == "none":
        return []
    if choice in {"auto", "required"}:
        return list(tools)
    selected = [tool for tool in tools if tool["function"]["name"] == choice]
    if not selected:
        raise LiteralToolError("Named literal tool is not in the offered tools")
    return selected


def _rebase_refs(value: Any) -> Any:
    """Rebase local pointers when embedding the original schema as a property."""
    result = copy.deepcopy(value)
    stack = [result]
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        if "$ref" in node:
            node["$ref"] = "#/properties/arguments" + node["$ref"][1:]
        stack.extend(_schema_children(node))
    return result


def wire_tools(tools: Sequence[Any] | None, tool_choice: Any = "auto") -> list[dict[str, Any]] | None:
    """Return immutable model-facing copies; original parser schemas stay put.

    The shared format instruction is appended only once, avoiding repetition for
    every offered tool. The wire schema itself still adds tokens to each tool.
    """
    if tools is None:
        return None
    if isinstance(tools, (list, tuple)) and not tools:
        return []
    choice = _choice(tool_choice)
    if choice == "none":
        return [_dump(tool) for tool in tools]
    result = _tools(tools)
    _selected(result, choice)
    for index, tool in enumerate(result):
        function = tool["function"]
        original = function["parameters"]
        function["parameters"] = {"type": "object", "properties": {
            "arguments": _rebase_refs(original)}, "required": ["arguments"],
            "additionalProperties": False}
        function["strict"] = True
        if index == 0:
            description = function.get("description") or ""
            if not isinstance(description, str):
                raise LiteralToolError("Tool descriptions must be strings")
            function["description"] = description + ("\n" if description else "") + WIRE_INSTRUCTION
    return result


def _loads_object(value: str) -> dict[str, Any]:
    def unique(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise LiteralToolError("Duplicate JSON keys in historical tool arguments")
            result[key] = item
        return result
    def finite(value):
        raise LiteralToolError("Nonfinite JSON number in historical tool arguments")
    try:
        result = json.loads(value, object_pairs_hook=unique, parse_constant=finite)
    except (ValueError, TypeError) as error:
        raise LiteralToolError("Historical tool arguments must be a JSON object") from error
    if not isinstance(result, dict):
        raise LiteralToolError("Historical tool arguments must be a JSON object")
    return result


def wire_messages(messages: Sequence[Any], tools: Sequence[Any] | None,
                  tool_choice: Any = "auto") -> list[dict[str, Any]]:
    """Encode assistant tool history as the same declared JSON wire protocol."""
    result = [_dump(message) for message in messages]
    if not any(isinstance(message, dict) and message.get("tool_calls") for message in result):
        return result
    original_tools = _tools(tools)
    by_name = {tool["function"]["name"]: tool["function"]["parameters"] for tool in original_tools}
    from jsonschema.validators import validator_for
    from referencing import Registry
    for message in result:
        if not isinstance(message, dict):
            raise LiteralToolError("Literal Chat messages must be mappings")
        calls = message.get("tool_calls")
        if not calls:
            continue
        if message.get("role") != "assistant" or not isinstance(calls, list):
            raise LiteralToolError("Only assistant messages may contain tool-call history")
        for call in calls:
            if not isinstance(call, dict) or call.get("type", "function") != "function":
                raise LiteralToolError("Unsupported historical tool call")
            function = call.get("function")
            if not isinstance(function, dict) or function.get("name") not in by_name:
                raise LiteralToolError("Historical tool name is not in the offered tools")
            value = function.get("arguments")
            parsed = _loads_object(value) if isinstance(value, str) else copy.deepcopy(value)
            if not isinstance(parsed, dict):
                raise LiteralToolError("Historical tool arguments must be a JSON object")
            schema = by_name[function["name"]]
            try:
                validator_for(schema)(schema, registry=Registry()).validate(parsed)
            except Exception as error:
                raise LiteralToolError("Historical tool arguments violate the original tool schema") from error
            safe_inner = _json(parsed).replace("<", r"\u003c")
            wrapper = {"arguments": safe_inner}
            function["arguments"] = _json(wrapper) if isinstance(value, str) else wrapper
    return result


def _strict_like(item: Any) -> Any:
    if hasattr(item, "model_copy"):
        return item.model_copy(deep=True, update={"function": item.function.model_copy(
            deep=True, update={"strict": True})})
    result = _dump(item)
    result["function"]["strict"] = True
    return result


def rewrite_native_grammar(structural_tag: str, schemas: Sequence[dict[str, Any]]) -> str:
    """Keep native call choice/repetition framing, replacing argument nodes only."""
    from xgrammar import StructuralTag
    from xgrammar.structural_tag import JSONSchemaFormat, TagFormat

    if "excludes" not in JSONSchemaFormat.model_fields:
        raise LiteralToolError("Installed XGrammar does not support literal JSON exclusions")
    allowed = [_json(schema) for schema in schemas]
    seen = []
    try:
        native = json.loads(structural_tag)
        def visit(node):
            if isinstance(node, dict):
                if node.get("type") == "json_schema" and node.get("style") == "qwen_xml":
                    schema = node.get("json_schema")
                    encoded = _json(schema)
                    if encoded not in allowed:
                        raise LiteralToolError("Native grammar contains an unexpected argument schema")
                    seen.append(encoded)
                    return TagFormat(begin="<parameter=arguments>",
                        content=JSONSchemaFormat(json_schema=schema, style="json", excludes=["<"]),
                        end="</parameter>").model_dump(mode="json")
                return {key: visit(value) for key, value in node.items()}
            if isinstance(node, list):
                return [visit(value) for value in node]
            return node
        result = visit(native)
        if sorted(seen) != sorted(allowed):
            raise LiteralToolError("Native grammar did not expose each selected function schema exactly once")
        return json.dumps(StructuralTag.model_validate(result).model_dump(mode="json"),
                          ensure_ascii=False, allow_nan=False)
    except LiteralToolError:
        raise
    except Exception as error:
        raise LiteralToolError("Unable to construct the explicit literal tool grammar") from error


def adjust_chat_request(parser: Any, request: Any,
                        original_adjust: Callable[[Any], Any]) -> Any:
    """Adjust the ORIGINAL live request; serving does not retain returned copies.

    Native grammar construction uses an isolated copy with strict original
    schemas. Only grammar/format/detokenization fields are copied back. Tools and
    messages always remain the client originals for response parsing.
    """
    if not is_enabled(getattr(request, "chat_template_kwargs", None)):
        return original_adjust(request)
    if not hasattr(request, "messages"):
        raise LiteralToolError("Literal encoding is currently supported only for Chat Completions")
    original_tools = getattr(request, "tools", None)
    state = request.__dict__.get(_STATE_ATTRIBUTE)
    if isinstance(state, _Adjustment):
        dumped = [_dump(tool) for tool in original_tools] if original_tools is not None else None
        fingerprints = (_hash(dumped), _hash(_dump(request.tool_choice)))
        current = getattr(request, "structured_outputs", None)
        grammar = getattr(current, "structural_tag", None)
        if (state.tools_sha256 != fingerprints[0] or state.choice_sha256 != fingerprints[1]
                or not isinstance(grammar, str) or state.grammar_sha256 != _hash(grammar)
                or getattr(request, "response_format", None) is not None
                or getattr(request, "skip_special_tokens", None) is not False):
            raise LiteralToolError("Literal tool request was modified after grammar adjustment")
        return request
    if not original_tools or getattr(request, "tool_choice", "none") == "none":
        return original_adjust(request)
    if request.extract_structured_outputs() is not None:
        raise LiteralToolError("Literal tool mode cannot combine user structured output constraints with tools")
    if request.tool_choice is None:
        raise LiteralToolError("Set an explicit auto, required or named tool_choice in literal tool mode")
    choice = _choice(request.tool_choice)
    tools = _tools(original_tools)
    selected = _selected(tools, choice)
    fingerprints = (_hash(tools), _hash(_dump(request.tool_choice)))
    tool_parser = getattr(parser, "tool_parser", None)
    if getattr(tool_parser, "structural_tag_model", None) != "qwen_3_coder":
        raise LiteralToolError("Literal tool mode requires the native qwen3_coder parser")
    work = request.model_copy(deep=True) if hasattr(request, "model_copy") else copy.deepcopy(request)
    work.tools = [_strict_like(tool) for tool in original_tools]
    adjusted = original_adjust(work)
    if adjusted is None:
        raise LiteralToolError("Native parser returned no adjusted literal request")
    params = adjusted.extract_structured_outputs()
    grammar = getattr(params, "structural_tag", None)
    if not isinstance(grammar, str):
        raise LiteralToolError("Native parser did not construct a literal tool grammar")
    rewritten = rewrite_native_grammar(grammar, [tool["function"]["parameters"] for tool in selected])
    if getattr(adjusted, "skip_special_tokens", None) is not False:
        raise LiteralToolError("Native Qwen literal parser must preserve control-token text")
    request.structured_outputs = type(params)(structural_tag=rewritten)
    request.response_format = None
    request.skip_special_tokens = False
    object.__setattr__(request, _STATE_ATTRIBUTE, _Adjustment(
        fingerprints[0], _hash(rewritten), fingerprints[1]))
    return request
