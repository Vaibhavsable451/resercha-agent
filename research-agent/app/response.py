from collections.abc import Sequence
import re
from typing import Any
from urllib.parse import urlsplit

URL_PATTERN = re.compile(r"https?://[^\s<>\"']+")


def build_response(messages: Sequence[Any]) -> tuple[str, list[str], list[str]]:
    answer = ""
    tools_used: list[str] = []
    sources: list[str] = []
    for message in messages:
        for call in getattr(message, "tool_calls", []) or []:
            name = call.get("name")
            if name and name not in tools_used:
                tools_used.append(name)
        content = getattr(message, "content", "")
        if getattr(message, "type", None) == "tool":
            if isinstance(content, str):
                tool_text = content
            elif isinstance(content, list):
                tool_text = "\n".join(
                    item["text"]
                    for item in content
                    if isinstance(item, dict) and isinstance(item.get("text"), str)
                )
            else:
                tool_text = ""
            for match in URL_PATTERN.findall(tool_text):
                source = match.rstrip(".,;:!?)]}")
                try:
                    parsed = urlsplit(source)
                except ValueError:
                    continue
                if parsed.scheme in {"http", "https"} and parsed.netloc:
                    if source not in sources:
                        sources.append(source)
        if getattr(message, "type", None) == "ai" and not getattr(
            message, "tool_calls", None
        ):
            if isinstance(content, str):
                answer = content
            elif isinstance(content, list):
                answer = "\n".join(
                    item["text"]
                    for item in content
                    if isinstance(item, dict) and isinstance(item.get("text"), str)
                )
    return answer, tools_used, sources
