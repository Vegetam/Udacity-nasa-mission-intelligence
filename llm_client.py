from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

from openai import OpenAI, BadRequestError


NASA_SYSTEM_PROMPT = """You are NASA Mission Intelligence, a mission operations specialist.
You answer questions about Apollo 11, Apollo 13, and the Space Shuttle Challenger (STS-51L) using ONLY the provided CONTEXT snippets.

Rules:
- Be precise and technical, but readable.
- When you use a fact from the context, cite it inline using the snippet label, e.g. [Snippet 2].
- If the context does not contain enough evidence, say so clearly and ask for a narrower question or more documents.
- Do NOT invent facts, timings, or quotes.
"""


@dataclass
class ChatMessage:
    role: str  # "user" or "assistant" or "system"
    content: str


class LLMClient:
    def __init__(
        self,
        model: str = "gpt-5.1-chat-latest",
        openai_api_key: Optional[str] = None,
        temperature: Optional[float] = None,
        max_history_turns: int = 8,
    ) -> None:
        api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set")

        self.client = OpenAI(api_key=api_key)
        self.model = model
        # If None, we do not send temperature at all (model default).
        self.temperature = temperature
        self.max_history_turns = max_history_turns

    def _trim_history(self, history: List[ChatMessage]) -> List[ChatMessage]:
        # Keep only the last N user+assistant turns (system prompt is added separately).
        if self.max_history_turns <= 0:
            return []

        max_msgs = self.max_history_turns * 2
        trimmed = history[-max_msgs:]
        while trimmed and trimmed[0].role not in {"user", "assistant"}:
            trimmed = trimmed[1:]
        return trimmed

    def answer(
        self,
        question: str,
        context: str,
        history: Optional[List[ChatMessage]] = None,
        extra_system_prompt: Optional[str] = None,
    ) -> str:
        history = history or []
        history = self._trim_history(history)

        system_prompt = NASA_SYSTEM_PROMPT
        if extra_system_prompt:
            system_prompt = system_prompt + "\n" + extra_system_prompt.strip()

        user_content = """CONTEXT:
{context}

QUESTION:
{question}

Write an answer grounded in CONTEXT. Include citations like [Snippet 1].""".format(
            context=context.strip() if context else "(no context retrieved)",
            question=(question or "").strip(),
        )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
        ]

        for msg in history:
            if msg.role in {"user", "assistant"}:
                messages.append({"role": msg.role, "content": msg.content})

        messages.append({"role": "user", "content": user_content})

        # Build request kwargs
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if self.temperature is not None:
            kwargs["temperature"] = float(self.temperature)

        # First attempt
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except BadRequestError as e:
            msg = str(e)

            # Common failure mode: some models only allow default temperature (1) and
            # reject any explicitly-set non-default value.
            if "temperature" in msg and ("Only the default" in msg or "unsupported" in msg.lower()):
                kwargs.pop("temperature", None)
                resp = self.client.chat.completions.create(**kwargs)
            else:
                raise

        return (resp.choices[0].message.content or "").strip()
