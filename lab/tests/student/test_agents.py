from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated config for student tests."""
    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=100,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, edited, and isolated per user."""
    store = UserProfileStore(tmp_path / "profiles")

    assert store.read_text("user_a") == ""
    assert store.file_size("user_a") == 0

    initial_content = "# Profile\n- location: Huế\n- note: Huế và Huế\n"
    written_path = store.write_text("user_a", initial_content)
    store.write_text("user_b", "# Profile\n- location: Nha Trang\n")

    assert written_path == store.path_for("user_a")
    assert store.read_text("user_a") == initial_content
    assert store.edit_text("user_a", "Huế", "Đà Lạt") is True
    assert store.read_text("user_a") == "# Profile\n- location: Đà Lạt\n- note: Huế và Huế\n"
    assert store.edit_text("user_a", "chuỗi không tồn tại", "x") is False
    assert store.file_size("user_a") == len(store.path_for("user_a").read_bytes())
    assert store.file_size("user_a") > 0
    assert "Nha Trang" in store.read_text("user_b")

    with pytest.raises(ValueError):
        store.path_for("../outside")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction and preserve recent messages."""
    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    for idx in range(10):
        long_turn = ("Ghi chú kiến trúc hệ thống và nhật ký thử nghiệm memory dài. " * 6) + f"#{idx}"
        agent.reply("u1", "long", long_turn)

    assert agent.compaction_count("long") > 0
    ctx = agent.compact_memory.context(agent._scoped_thread_id("u1", "long"))
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip() != ""
    assert len(ctx["messages"]) <= cfg.compact_keep_messages + 1


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions/restarts and baseline forgets."""
    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    fact_turn = "Mình tên là Minh Anh. Mình đang sống ở Đà Lạt."
    baseline.reply("u1", "t1", fact_turn)
    advanced.reply("u1", "t1", fact_turn)

    question = "Tên mình và nơi mình đang sống là gì?"
    base_ans = _norm(baseline.reply("u1", "t2", question)["response"])

    restarted_adv = AdvancedAgent(cfg, force_offline=True)
    adv_ans = _norm(restarted_adv.reply("u1", "t2", question)["response"])

    assert "minh anh" in adv_ans and "đà lạt" in adv_ans
    assert "minh anh" not in base_ans and "đà lạt" not in base_ans
    assert baseline.memory_file_size("u1") == 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""
    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        text = ("Nội dung bối cảnh kỹ thuật dài để kiểm tra compact memory. " * 8) + f"turn-{idx}"
        baseline.reply("reader", "stress", text)
        advanced.reply("reader", "stress", text)

    assert advanced.compaction_count("stress") > 0
    assert 0 < advanced.prompt_token_usage("stress") < baseline.prompt_token_usage("stress")


def test_correction_and_noise_outside_dataset(tmp_path: Path) -> None:
    """Out-of-dataset check for location/profession corrections, noise, and questions."""
    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("minhthu", "s1", "Mình đang sống ở Cần Thơ. Mình làm data scientist.")
    agent.reply(
        "minhthu",
        "s1",
        "Mình không còn ở Cần Thơ, giờ chuyển sang sống ở Đà Lạt. "
        "Mình không còn làm data scientist nữa, giờ chuyển sang AI engineer.",
    )
    agent.reply("minhthu", "s1", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("minhthu", "s1", "Product manager chỉ là câu đùa.")
    agent.reply("minhthu", "s2", "Mình đang ở Cần Thơ phải không?")

    restarted = AdvancedAgent(cfg, force_offline=True)
    answer = _norm(restarted.reply("minhthu", "s3", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"])

    assert "đà lạt" in answer and "ai engineer" in answer
    assert "cần thơ" not in answer
    assert "tokyo" not in answer
    assert "data scientist" not in answer
    assert "product manager" not in answer


def test_bonus_confidence_threshold_blocks_low_confidence(tmp_path: Path) -> None:
    """Bonus B1: compare confidence_threshold=0.0 (before) vs 0.7 (after)."""
    base_cfg = make_config(tmp_path)

    cfg_unfiltered = replace(base_cfg, state_dir=tmp_path / "unfiltered", confidence_threshold=0.0)
    agent_before = AdvancedAgent(cfg_unfiltered, force_offline=True)
    agent_before.reply("u_conf", "t1", "Mình đang sống ở Huế.")
    agent_before.reply("u_conf", "t1", "Mình đang cân nhắc chuyển sang sống ở Singapore.")
    before_ans = _norm(agent_before.reply("u_conf", "t2", "Hiện tại mình đang ở đâu?")["response"])
    assert "singapore" in before_ans

    cfg_filtered = replace(base_cfg, state_dir=tmp_path / "filtered", confidence_threshold=0.7)
    agent_after = AdvancedAgent(cfg_filtered, force_offline=True)
    agent_after.reply("u_conf", "t1", "Mình đang sống ở Huế.")
    agent_after.reply("u_conf", "t1", "Mình đang cân nhắc chuyển sang sống ở Singapore.")
    after_ans = _norm(agent_after.reply("u_conf", "t2", "Hiện tại mình đang ở đâu?")["response"])
    assert "huế" in after_ans
    assert "singapore" not in after_ans


def test_bonus_memory_decay_prunes_stale_low_frequency_facts(tmp_path: Path) -> None:
    """Bonus B2: controlled decay prunes stale unreinforced facts while keeping reinforced/protected ones."""
    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply(
        "decay_user",
        "t1",
        "Mình tên là Lan Anh. Mình đang sống ở Huế. Món ăn yêu thích là mì Quảng. Đồ uống yêu thích là cà phê sữa đá.",
    )
    agent.reply("decay_user", "t1", "Mình vẫn ở Huế.")
    for idx in range(7):
        agent.reply("decay_user", "t1", f"Hôm nay mình đọc tài liệu về memory lượt {idx}.")

    size_before = agent.memory_file_size("decay_user")
    removed = agent.apply_memory_decay("decay_user", max_age=4, min_mentions=2)

    assert "favorite_food" in removed
    assert "favorite_drink" in removed
    assert "name" not in removed
    assert "location" not in removed
    assert agent.memory_file_size("decay_user") < size_before

    recalled = _norm(agent.reply("decay_user", "t2", "Tên mình và nơi ở hiện tại là gì?")["response"])
    assert "lan anh" in recalled and "huế" in recalled
    assert "mì quảng" not in recalled and "cà phê sữa đá" not in recalled
