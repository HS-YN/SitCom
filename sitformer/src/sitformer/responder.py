"""On-demand text response. No audio inference or automatic network calls."""

from dataclasses import dataclass
from typing import Callable

from .rst import RST


@dataclass
class Responder:
    """Answer questions from an RST with a configured text generator."""

    generate: Callable[[list[dict[str, str]]], str]
    system_prompt: str
    model_id: str

    def __post_init__(self):
        if not callable(self.generate):
            raise TypeError("generate must be callable")
        if not self.system_prompt.strip() or not self.model_id.strip():
            raise ValueError("Explicit system_prompt and model_id are required")

    @classmethod
    def from_chat_client(
        cls, client, *, model_id, system_prompt, generation_options=None
    ):
        """Use an already configured chat-completions client, without creating one."""
        options = dict(generation_options or {})
        if {"model", "messages"} & options.keys():
            raise ValueError(
                "model/messages cannot be overridden in generation_options"
            )

        def generate(messages):
            result = client.chat.completions.create(
                model=model_id, messages=messages, **options
            )
            content = result.choices[0].message.content
            if not isinstance(content, str):
                raise ValueError("Responder returned no text content")
            return content

        return cls(generate=generate, system_prompt=system_prompt, model_id=model_id)

    def messages(self, rst: RST, question: str, *, as_of: float | None = None):
        if not isinstance(rst, RST):
            raise TypeError("Responder consumes RST, not raw audio or logits")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("A nonempty question is required")
        context = rst if as_of is None else rst.before(as_of)
        timing = "" if as_of is None else f"\nQuestion time: {as_of:.2f} seconds."
        return [
            dict(role="system", content=self.system_prompt),
            dict(
                role="user",
                content=f"Conversation record (RST):\n{context.to_prompt()}\n\nQuestion: {question}{timing}",
            ),
        ]

    def answer(self, rst: RST, question: str, *, as_of: float | None = None):
        answer = self.generate(self.messages(rst, question, as_of=as_of))
        if not isinstance(answer, str):
            raise TypeError("Text generator must return a string")
        return answer
