from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of conversations in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""
    if not expected:
        return 0.0
    normalized_answer = _norm(answer)
    matched = sum(1 for item in expected if _norm(str(item)) in normalized_answer)
    if matched == 0:
        return 0.0
    if matched == len(expected):
        return 1.0
    return 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Compute a deterministic lightweight quality score in [0, 5] for offline mode."""
    stripped = (answer or "").strip()
    if not stripped:
        return 0.0
    recall = recall_points(stripped, expected)
    score = 3.5 * recall + 0.5
    if 10 <= len(stripped) <= 300:
        score += 0.5
    if recall == 1.0 or ":" in stripped or "- " in stripped:
        score += 0.5
    return round(max(0.0, min(5.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over many conversations."""
    del config
    users = list(dict.fromkeys(str(conv["user_id"]) for conv in conversations))
    initial_sizes = {user_id: agent.memory_file_size(user_id) for user_id in users}

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", conv_idx))
        train_thread = f"{conv_id}-train-{conv_idx}"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{conv_idx}-{q_idx}"
            used_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, str(item["question"]))
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(t) for t in used_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(t) for t in used_threads)
    compactions = sum(agent.compaction_count(t) for t in used_threads)
    memory_growth_bytes = sum(agent.memory_file_size(u) - initial_sizes[u] for u in users)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a Markdown table with the 6 required metrics."""
    lines = [
        "| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} "
            f"| {row.recall_score:.3f} | {row.response_quality:.2f} | {row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, dataset_path: Path, base_config) -> None:
    conversations = load_conversations(dataset_path)
    with tempfile.TemporaryDirectory() as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)
        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]
    print(f"## {title}")
    print(format_rows(rows))
    print()


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites."""
    root = Path(__file__).resolve().parents[2]
    base_config = load_config(root)
    raw_dir = root / "lab" / "raw-data"

    _run_suite("Standard Benchmark (conversations.json)", raw_dir / "conversations.json", base_config)
    _run_suite("Long-Context Stress Benchmark (advanced_long_context.json)", raw_dir / "advanced_long_context.json", base_config)


if __name__ == "__main__":
    main()
