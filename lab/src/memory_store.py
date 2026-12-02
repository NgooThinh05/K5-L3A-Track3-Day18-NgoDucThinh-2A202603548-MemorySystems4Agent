from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_QUESTION_MARKERS = (
    "có phải",
    "phải không",
    "không?",
    "là gì",
    "ở đâu",
    "tên gì",
    "làm nghề gì",
    "như thế nào",
    "nhắc lại",
    "bạn có biết",
    "cho mình hỏi",
    "đâu mới là",
)

_NEGATED_LOCATION_MARKERS = (
    "không còn ở",
    "không sống ở",
    "không phải nơi ở",
    "chỉ là nơi đi họp",
    "chỉ là nơi mình vừa bay ra họp",
    "nhắc lại",
    "ví dụ cũ",
)

_NOISE_PROFESSION_MARKERS = (
    "chỉ là câu đùa",
    "câu đùa",
    "không còn làm",
    "đừng nói",
    "thông tin cũ",
)

_PROFESSION_PATTERNS = (
    r"(?:đang làm|làm nghề|nghề nghiệp(?: hiện tại)?(?: vẫn)? là|nghề của mình(?: vẫn)? là|chuyển sang|làm)\s+(MLOps engineer|backend engineer|product manager|data scientist|software engineer|AI engineer)",
    r"nghề\s+(MLOps engineer|backend engineer|product manager|data scientist|software engineer|AI engineer)",
)

_LOW_CONFIDENCE_MARKERS = (
    "có thể sẽ",
    "có thể là",
    "chắc là",
    "hình như",
    "đang cân nhắc",
    "tính chuyển",
    "có lẽ",
    "chưa chắc",
    "dự định",
    "nghĩ đến việc",
)

_HIGH_CONFIDENCE_MARKERS = (
    "đính chính",
    "hiện tại",
    "chắc chắn",
    "không còn",
    "chuyển sang",
    "vẫn là",
    "tên là",
    "yêu thích",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path
    fact_meta: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)

    def path_for(self, user_id: str) -> Path:
        cleaned = (user_id or "").strip()
        if (
            not cleaned
            or cleaned in {".", ".."}
            or any(sep in cleaned for sep in ("/", "\\", ":", "\x00"))
            or ".." in cleaned
        ):
            raise ValueError(f"Invalid user_id: {user_id!r}")
        root_resolved = self.root_dir.resolve()
        candidate = (self.root_dir / cleaned / "User.md").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"User path escapes root_dir: {user_id!r}")
        return self.root_dir / cleaned / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse structured `- **key**: value` facts from `User.md`."""
        text = self.read_text(user_id)
        parsed: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*-\s+\*\*([a-zA-Z0-9_]+)\*\*:\s*(.+?)\s*$", line)
            if match:
                parsed[match.group(1)] = match.group(2)
        return parsed

    def upsert_facts(
        self,
        user_id: str,
        updates: dict[str, str],
        step: int | None = None,
    ) -> Path | None:
        """Merge new facts into `User.md` without losing existing unrelated facts."""
        if not updates:
            return None
        current_facts = self.facts(user_id)
        merged = dict(current_facts)
        user_meta = self.fact_meta.setdefault(user_id, {})
        for key, value in updates.items():
            if key in {"interests", "response_style"} and key in merged and merged[key]:
                existing_items = [x.strip() for x in merged[key].split(",") if x.strip()]
                for item in [x.strip() for x in value.split(",") if x.strip()]:
                    if item.casefold() not in {e.casefold() for e in existing_items}:
                        existing_items.append(item)
                merged[key] = ", ".join(existing_items)
            else:
                merged[key] = value
            entry = user_meta.setdefault(key, {"last_seen_step": 0, "mentions": 0})
            entry["mentions"] += 1
            entry["last_seen_step"] = step if step is not None else entry["mentions"]
        lines = [f"# User Profile: {user_id}", ""]
        for key, value in merged.items():
            lines.append(f"- **{key}**: {value}")
        return self.write_text(user_id, "\n".join(lines) + "\n")

    def decay_facts(
        self,
        user_id: str,
        current_step: int,
        max_age: int,
        min_mentions: int = 2,
        protected_keys: tuple[str, ...] = ("name",),
    ) -> list[str]:
        """Prune stale, low-frequency facts from `User.md` and return removed keys."""
        current_facts = self.facts(user_id)
        if not current_facts:
            return []
        user_meta = self.fact_meta.get(user_id, {})
        removed: list[str] = []
        kept: dict[str, str] = {}
        for key, value in current_facts.items():
            meta = user_meta.get(key, {"last_seen_step": 0, "mentions": 1})
            age = current_step - meta.get("last_seen_step", 0)
            mentions = meta.get("mentions", 1)
            if key not in protected_keys and age > max_age and mentions < min_mentions:
                removed.append(key)
            else:
                kept[key] = value
        if removed:
            for key in removed:
                user_meta.pop(key, None)
            lines = [f"# User Profile: {user_id}", ""]
            for key, value in kept.items():
                lines.append(f"- **{key}**: {value}")
            self.write_text(user_id, "\n".join(lines) + "\n")
        return sorted(removed)


def _is_question(sentence: str) -> bool:
    lower = sentence.casefold().strip()
    if lower.endswith("?"):
        return True
    return any(lower.startswith(marker) or f" {marker}" in lower for marker in _QUESTION_MARKERS)


def _extract_location(sentence: str) -> str | None:
    lower = sentence.casefold()
    locations = find_known_locations(sentence)
    if not locations:
        return None
    if any(marker in lower for marker in ("không sống ở đó", "chỉ là nơi đi họp", "chỉ là nơi mình vừa bay ra họp")):
        return None
    if "đừng lấy" in lower or "ví dụ cũ" in lower:
        return None

    # Handle explicit transition: "từ <old> sang <new>" or "không còn ở <old>... ở <new>"
    for loc, pos in reversed(locations):
        prefix = lower[max(0, pos - 28) : pos]
        if any(neg in prefix for neg in ("không còn ở", "không sống ở", "từ ", "nhắc lại ")):
            continue
        if any(
            pos_marker in prefix
            for pos_marker in (
                "ở ",
                "sống ở ",
                "hiện ở ",
                "sang ",
                "làm việc ở ",
                "hiện tại là ",
                "cập nhật ",
            )
        ):
            return loc
    return None


def _extract_profession(sentence: str) -> str | None:
    clauses = re.split(r"[,;]+", sentence)
    found: str | None = None
    for clause in clauses:
        lower = clause.casefold()
        if any(marker in lower for marker in _NOISE_PROFESSION_MARKERS):
            continue
        for pattern in _PROFESSION_PATTERNS:
            match = re.search(pattern, clause, flags=re.IGNORECASE)
            if match:
                found = normalize_text(match.group(1))
    return found


def _extract_name(sentence: str) -> str | None:
    patterns = (
        r"(?:mình tên là|tên mình là|tên là)\s+([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
        r"(?:^|[,:]\s*)tên\s+([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})(?=[,.!?]|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence)
        if match:
            candidate = normalize_text(match.group(1))
            # Trim trailing filler words if matched
            candidate = re.split(r"\s+(?:và|hiện|đang|ở|làm)\b", candidate, maxsplit=1)[0].strip()
            if candidate:
                return candidate
    return None


def _sentence_confidence(sentence: str) -> float:
    """Assign a deterministic confidence score in [0, 1] to a statement."""
    lower = sentence.casefold()
    if any(marker in lower for marker in _LOW_CONFIDENCE_MARKERS):
        return 0.45
    if any(marker in lower for marker in _HIGH_CONFIDENCE_MARKERS):
        return 0.95
    return 0.85


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract profile facts along with per-fact confidence scores."""
    updates: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        lower = sentence.casefold()
        conf = _sentence_confidence(sentence)

        name = _extract_name(sentence)
        if name:
            updates["name"] = (name, conf)

        location = _extract_location(sentence)
        if location:
            updates["location"] = (location, conf)

        profession = _extract_profession(sentence)
        if profession:
            updates["profession"] = (profession, conf)

        if any(k in lower for k in ("style trả lời", "trả lời", "giải thích", "cách trình bày")) and any(
            s in lower for s in ("ngắn gọn", "3 bullet", "bullet", "ví dụ thực tế", "ví dụ thực chiến", "trade-off")
        ):
            style_parts: list[str] = []
            if "3 bullet" in lower:
                style_parts.append("3 bullet ngắn gọn")
            elif "ngắn gọn" in lower or "ngắn" in lower:
                style_parts.append("ngắn gọn")
            if "bullet" in lower and "3 bullet" not in lower:
                style_parts.append("có bullet")
            if "ví dụ thực chiến" in lower:
                style_parts.append("có ví dụ thực chiến")
            elif "ví dụ thực tế" in lower:
                style_parts.append("có ví dụ thực tế")
            if "trade-off" in lower:
                style_parts.append("nhấn trade-off")
            if style_parts:
                updates["response_style"] = (", ".join(style_parts), conf)

        drink_match = re.search(
            r"(?:đồ uống yêu thích(?: của mình)? là|vẫn uống)\s+([^,.!?]+)",
            sentence,
            flags=re.IGNORECASE,
        )
        if drink_match:
            drink = normalize_text(drink_match.group(1))
            drink = re.sub(r"\s+(?:như cũ|nhưng.*)$", "", drink, flags=re.IGNORECASE).strip()
            if drink:
                updates["favorite_drink"] = (drink, conf)

        food_match = re.search(
            r"(?:món ăn yêu thích(?: của mình)? là)\s+([^,.!?]+)",
            sentence,
            flags=re.IGNORECASE,
        )
        if food_match:
            updates["favorite_food"] = (normalize_text(food_match.group(1)), conf)

        pet_match = re.search(
            r"nuôi\s+(?:một\s+bé\s+)?([^,.!?]+)",
            sentence,
            flags=re.IGNORECASE,
        )
        if pet_match:
            updates["pet"] = (normalize_text(pet_match.group(1)), conf)

        if any(k in lower for k in ("mình thích ", "quan tâm nhiều đến ")) and not any(
            skip in lower for skip in ("chạy bộ", "lo-fi", "món ăn", "đồ uống", "lan man", "trade-off")
        ):
            tech_terms = [
                term
                for term in ("Python", "AI ứng dụng", "AI agent", "MLOps", "RAG", "benchmark memory")
                if term.casefold() in lower
            ]
            if tech_terms:
                existing_val = updates["interests"][0] if "interests" in updates else ""
                merged = [x.strip() for x in existing_val.split(",") if x.strip()]
                for term in tech_terms:
                    if term.casefold() not in {m.casefold() for m in merged}:
                        merged.append(term)
                updates["interests"] = (", ".join(merged), conf)

    return updates


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Convert raw user text into stable profile facts filtered by confidence."""
    scored = extract_profile_updates_with_confidence(message)
    return {
        key: value
        for key, (value, conf) in scored.items()
        if conf >= min_confidence
    }


def _condense_message(content: str, max_chars: int = 120) -> str:
    text = normalize_text(content)
    if len(text) <= max_chars:
        return text
    first_sentence = split_sentences(text)[0] if split_sentences(text) else text
    if len(first_sentence) <= max_chars:
        return first_sentence
    return first_sentence[: max_chars - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages."""
    if not messages:
        return ""
    items: list[str] = []
    seen: set[str] = set()
    for msg in messages:
        content = msg.get("content", "")
        if not content.strip():
            continue
        snippet = _condense_message(content)
        key = snippet.casefold()
        if key in seen:
            continue
        seen.add(key)
        role = msg.get("role", "user")
        items.append(f"- {role}: {snippet}")

    if len(items) > max_items:
        # Keep earliest items (often identity/setup) and most recent items
        head = max(1, max_items // 2)
        tail = max_items - head
        items = items[:head] + items[-tail:]
    return "\n".join(items)


@dataclass
class CompactMemoryManager:
    """Compact memory for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _merge_summary(self, existing: str, addition: str, max_lines: int = 8) -> str:
        combined_lines: list[str] = []
        seen: set[str] = set()
        for block in (existing, addition):
            for line in block.splitlines():
                cleaned = line.strip()
                if not cleaned:
                    continue
                key = cleaned.casefold()
                if key not in seen:
                    seen.add(key)
                    combined_lines.append(cleaned)
        if len(combined_lines) <= max_lines:
            return "\n".join(combined_lines)
        head = max(2, max_lines // 2)
        tail = max_lines - head
        return "\n".join(combined_lines[:head] + combined_lines[-tail:])

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary = str(thread["summary"])
        total_tokens = estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in messages)
        if total_tokens > self.threshold_tokens and len(messages) > self.keep_messages:
            if self.keep_messages > 0:
                older = messages[: -self.keep_messages]
                recent = messages[-self.keep_messages :]
            else:
                older = list(messages)
                recent = []
            if older:
                new_summary = summarize_messages(older)
                thread["summary"] = self._merge_summary(summary, new_summary)
                thread["messages"] = recent
                thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if not thread:
            return {"messages": [], "summary": "", "compactions": 0}
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if not thread:
            return 0
        return int(thread["compactions"])
