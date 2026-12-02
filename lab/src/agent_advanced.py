from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model

_RECALL_KEYWORDS = (
    "nhắc lại",
    "tóm tắt",
    "tên gì",
    "tên mình",
    "ở đâu",
    "đang ở",
    "sống ở",
    "nghề",
    "đồ uống",
    "món ăn",
    "style",
    "nuôi",
    "mối quan tâm",
    "là ai",
    "hiện tại",
)

_FIELD_QUERY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "name": ("tên", "là ai"),
    "location": ("ở đâu", "sống ở", "đang ở", "nơi ở", "đang sống", "nơi mình", "sống", "còn ở"),
    "profession": ("nghề", "làm gì", "công việc"),
    "response_style": ("style", "trả lời", "kiểu trả lời"),
    "interests": ("mối quan tâm", "quan tâm", "thích"),
    "favorite_drink": ("đồ uống", "uống"),
    "favorite_food": ("món ăn", "ăn"),
    "pet": ("nuôi", "thú cưng", "con gì"),
}


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """TODO CP3: implement Agent B / Advanced Agent.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.thread_keys: dict[str, set[str]] = {}
        self.turn_counter: int = 0

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(
            self.compact_memory.compaction_count(scoped_key)
            for scoped_key in self.thread_keys.get(thread_id, ())
        )

    def apply_memory_decay(
        self,
        user_id: str,
        max_age: int,
        min_mentions: int = 2,
        protected_keys: tuple[str, ...] = ("name",),
    ) -> list[str]:
        """Prune stale, low-frequency facts from `User.md` using logical turn age."""
        return self.profile_store.decay_facts(
            user_id,
            current_step=self.turn_counter,
            max_age=max_age,
            min_mentions=min_mentions,
            protected_keys=protected_keys,
        )

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path with persistent profile + compact memory."""
        self.turn_counter += 1
        updates = extract_profile_updates(
            message,
            min_confidence=self.config.confidence_threshold,
        )
        if updates:
            self.profile_store.upsert_facts(user_id, updates, step=self.turn_counter)

        scoped = self._scoped_thread_id(user_id, thread_id)
        self.thread_keys.setdefault(thread_id, set()).add(scoped)
        self.compact_memory.append(scoped, "user", message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response_text = self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(scoped, "assistant", response_text)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response_text)
        )

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate context carried into one turn: User.md + summary + recent messages."""
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(self._scoped_thread_id(user_id, thread_id))
        messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]
        return (
            estimate_tokens(profile_text)
            + estimate_tokens(str(ctx["summary"]))
            + sum(estimate_tokens(m["content"]) for m in messages)
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer using persisted memory."""
        del thread_id  # Persisted profile is keyed by user_id and read from disk.
        facts = self.profile_store.facts(user_id)
        lower_msg = message.strip().casefold()
        is_question = lower_msg.endswith("?") or any(kw in lower_msg for kw in _RECALL_KEYWORDS)

        if is_question:
            if not facts:
                return "Mình chưa có thông tin hồ sơ lưu trữ cho câu hỏi này."

            matched_fields: list[str] = []
            for field_name, keywords in _FIELD_QUERY_KEYWORDS.items():
                if field_name in facts and any(kw in lower_msg for kw in keywords):
                    matched_fields.append(field_name)

            selected_keys = matched_fields if matched_fields else list(facts.keys())
            lines = [
                f"- {PROFILE_FIELDS.get(k, k)}: {facts[k]}"
                for k in selected_keys
                if k in facts
            ]
            return "\n".join(lines)

        if extract_profile_updates(message, min_confidence=self.config.confidence_threshold):
            return "Đã cập nhật hồ sơ và ghi nhận thông tin."
        return "Đã ghi nhận thông tin."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
