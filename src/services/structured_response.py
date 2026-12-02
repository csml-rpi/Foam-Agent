"""Bounded correction of model output, without retrying provider failures."""

import json
import re

from pydantic import BaseModel, ValidationError

from logger import log_review


def requirement_excerpt(evidence, requirement):
    """Return the original matching text, accepting ordinary quotation marks and whitespace."""
    excerpt = evidence.strip()
    for opening, closing in [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")]:
        if excerpt.startswith(opening) and excerpt.endswith(closing):
            excerpt = excerpt[1:-1].strip()
            break
    words = excerpt.split()
    if not words:
        return None
    match = re.search(r"\s+".join(re.escape(word) for word in words), requirement)
    return match[0] if match else None


def parse_response(raw, schema, *, context=None):
    if isinstance(raw, BaseModel):
        raw = raw.model_dump()
    if isinstance(raw, str):
        raw = raw.strip().removeprefix("\ufeff").strip()
        fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", raw,
                             flags=re.DOTALL | re.IGNORECASE)
        if fence:
            raw = fence[1]
    if isinstance(raw, (str, bytes, bytearray)):
        return schema.model_validate_json(raw, context=context)
    return schema.model_validate(raw, context=context)


def invoke_validated_response(client, user, system, schema, label, *, invoke_kwargs=None,
                              record=None, validation_context=None):
    """Keep the same evidence and image arguments for one schema correction."""
    request = user
    expected_title = schema.model_config.get("title") or schema.__name__
    for attempt in range(2):
        raw = None
        try:
            raw = client.invoke(request, system, **(invoke_kwargs or {}))
            log_review(raw if isinstance(raw, str) else json.dumps(
                raw.model_dump() if isinstance(raw, BaseModel) else raw, default=str), label + "_raw")
            return parse_response(raw, schema, context=validation_context), None
        except ValidationError as error:
            # An SDK/authentication model error is not a malformed answer to
            # this schema. Transport and refusal exceptions also propagate.
            if error.title != expected_title:
                raise
            if raw is None:
                raw = getattr(error, "response_text", None)
            rejected = {
                "schema": schema.__name__, "attempt": attempt + 1,
                "response": raw.model_dump() if isinstance(raw, BaseModel) else raw,
                "validation_errors": error.errors(include_input=True, include_url=False),
            }
            rejected = json.loads(json.dumps(rejected, ensure_ascii=False, default=str))
            details = json.dumps(rejected, ensure_ascii=False)
            log_review(details, label + "_validation_error")
            if record is not None:
                record("structured_response_rejected", label=label, **rejected)
            if attempt:
                return None, details
            instruction = (
                "Correct the response to satisfy the supplied schema and decision constraints. "
                "Use the same case evidence; return one complete JSON object, without prose "
                "or code fences. Preserve the proposed action and its valid arguments when correcting a nested field. Do not omit required fields or invent fallback repair tasks."
            )
            try:
                context = json.loads(user)
            except (TypeError, json.JSONDecodeError):
                context = None
            if isinstance(context, dict):
                request = json.dumps({**context, "structured_response_correction": {
                    **rejected, "instruction": instruction}}, ensure_ascii=False)
            else:
                request = (user + "\n<invalid_review_response>" + details
                           + "</invalid_review_response>\n" + instruction)
