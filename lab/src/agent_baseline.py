from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model

_RECALL_KEYWORDS = (
    "tên gì",
    "ở đâu",
    "nghề",
    "đồ uống",
    "món ăn",
    "style",
    "nuôi",
    "nhắc lại",
    "tóm tắt",
    "mối quan tâm",
    "là ai",
)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting for a single thread."""
        del user_id  # Baseline does not share memory across threads or persist profiles.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Handle a turn deterministically using only messages in `thread_id`."""
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        thread_facts: dict[str, str] = {}
        for msg in session.messages:
            if msg["role"] == "user":
                thread_facts.update(extract_profile_updates(msg["content"]))

        lower_msg = message.strip().casefold()
        is_question = lower_msg.endswith("?") or any(kw in lower_msg for kw in _RECALL_KEYWORDS)

        if is_question:
            if thread_facts:
                details = "; ".join(
                    f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in thread_facts.items()
                )
                response_text = f"Trong hội thoại hiện tại: {details}."
            else:
                response_text = "Mình chưa có thông tin đó trong hội thoại hiện tại."
        else:
            response_text = "Đã ghi nhận thông tin trong phiên hiện tại."

        session.messages.append({"role": "assistant", "content": response_text})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
