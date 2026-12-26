"""插话好感度载体（行内可选 fav）：解析、整轮 clamp、落库回调与幂等。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.dialogue_interject import api as interject_api
from services.dialogue_interject import item_actions
from services.dialogue_interject.item_actions import stream_action_direct
from services.dialogue_interject.item_claims import ITEM_CLAIMS
from services.dialogue_interject.parser import JSONLStreamParser, ParseOptions
from services.dialogue_interject.prompts import (
    build_daily_system_prompt,
    build_task_system_prompt,
)
from services.npc.manager import NPCState
from tests.dialogue_interject import fixtures as fx
from tests.dialogue_interject.helpers import (
    collect_events,
    make_orchestrator,
    make_request,
    parse_sse,
)
from tests.dialogue_interject.test_item_actions import _blocks, _item_request


def _daily_parser() -> JSONLStreamParser:
    return JSONLStreamParser(ParseOptions(mode="daily", npc=fx.NPC))


def _task_parser() -> JSONLStreamParser:
    from services.dialogue_interject.schemas import RemainingLine

    return JSONLStreamParser(ParseOptions(
        mode="task",
        npc=fx.NPC,
        remaining={1: RemainingLine(index=1, name=fx.NPC, text="原句", emotion="普通")},
    ))


class _FakeApplier:
    def __init__(self, favorability: int = 30, relationship_level: str = "熟悉"):
        self.calls: list[int] = []
        self.favorability = favorability
        self.relationship_level = relationship_level

    async def __call__(self, delta: int):
        self.calls.append(delta)
        self.favorability += delta
        return SimpleNamespace(
            favorability=self.favorability,
            relationship_level=self.relationship_level,
        )


def _done(events) -> dict:
    return next(event.data for event in events if event.event == "done")


# ---------------------------------------------------------------------------
# 解析器
# ---------------------------------------------------------------------------


def test_daily_parser_reads_fav_and_clamps_single_line():
    parser = _daily_parser()
    entries = parser.feed(
        '{"add":"第一句","emo":"普通","fav":2}\n'
        '{"closing":"最后一句","emo":"微笑","fav":99}\n'
    )
    assert [entry.fav for entry in entries] == [2, 5]


@pytest.mark.parametrize("bad", ['true', '"3"', '1.5', 'null'])
def test_parser_rejects_non_integer_fav_as_zero(bad):
    parser = _daily_parser()
    entries = parser.feed('{"add":"台词","emo":"普通","fav":' + bad + '}\n')
    assert entries[0].fav == 0
    assert any("fav 不是整数" in issue.reason for issue in parser.issues)


def test_daily_parser_missing_fav_defaults_to_zero():
    entries = _daily_parser().feed('{"add":"台词","emo":"普通"}\n')
    assert entries[0].fav == 0


def test_task_parser_counts_only_current_npc_fav():
    parser = _task_parser()
    entries = parser.feed(
        '{"type":"add","name":"Andy Law","text":"新台词","emo":"普通","fav":3}\n'
        '{"type":"add","name":"调酒师","text":"别人说的话","emo":"普通","fav":4}\n'
        '{"type":"keep","no":1,"name":"Andy Law","fav":5}\n'
    )
    assert entries[0].fav == 3
    assert entries[1].fav == 0
    assert entries[2].fav == 0
    assert any("非当前 NPC" in issue.reason for issue in parser.issues)


# ---------------------------------------------------------------------------
# 编排器：求和、clamp、done 字段
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_daily_turn_sums_fav_and_clamps_total_to_five():
    applier = _FakeApplier(favorability=30)
    events = await collect_events(make_orchestrator(
        fx.daily_request(),
        chunks=[
            '{"add":"不错。","emo":"微笑","fav":3}\n',
            '{"add":"我很满意。","emo":"开心","fav":4}\n',
            '{"closing":"就这样吧。","emo":"普通","fav":0}\n',
        ],
        apply_favorability=applier,
    ))

    assert applier.calls == [5]
    done = _done(events)
    assert done["favorability_change"] == 5
    assert done["favorability"] == 35
    assert done["relationship_level"] == "熟悉"


@pytest.mark.asyncio
async def test_no_fav_does_not_call_applier_or_add_done_fields():
    applier = _FakeApplier()
    events = await collect_events(make_orchestrator(
        fx.daily_request(),
        chunks=fx.F01_JSONL,
        apply_favorability=applier,
    ))

    assert applier.calls == []
    done = _done(events)
    assert "favorability_change" not in done
    assert "favorability" not in done
    assert "relationship_level" not in done


@pytest.mark.asyncio
async def test_task_turn_applies_only_current_npc_add_and_edit_fav():
    applier = _FakeApplier(favorability=40, relationship_level="熟悉")
    events = await collect_events(make_orchestrator(
        fx.task_request(),
        chunks=[
            '{"type":"add","name":"Andy Law","text":"你倒是爽快。","emo":"普通","fav":2}\n'
            '{"type":"add","name":"调酒师","text":"插一句别人的话。","emo":"普通","fav":5}\n'
            '{"type":"edit","no":1,"name":"Andy Law","text":"你先别急着答应。","emo":"普通","fav":-1}\n'
            '{"type":"continue","no":2,"name":"Andy Law"}\n',
        ],
        apply_favorability=applier,
    ))

    assert applier.calls == [1]
    done = _done(events)
    assert done["favorability_change"] == 1
    assert done["favorability"] == 41


@pytest.mark.asyncio
async def test_failed_turn_does_not_apply_fav():
    applier = _FakeApplier()
    events = await collect_events(make_orchestrator(
        fx.daily_request(),
        chunks=['{"add":"不错。","emo":"普通","fav":2}\n'],
        error=RuntimeError("connection reset"),
        apply_favorability=applier,
    ))

    assert applier.calls == []
    assert events[-1].event == "error"
    assert not any(event.event == "done" for event in events)


@pytest.mark.asyncio
async def test_zero_entry_repair_turn_fav_applied_once():
    applier = _FakeApplier()
    events = await collect_events(make_orchestrator(
        fx.daily_request(),
        chunks=["```json\n```\n"],  # 零有效行，触发修复
        repair_chunks=['{"add":"补一句。","emo":"普通","fav":2}\n'],
        apply_favorability=applier,
    ))
    assert applier.calls == [2]
    done = _done(events)
    assert done["favorability_change"] == 2


@pytest.mark.asyncio
async def test_applier_failure_does_not_break_stream():
    async def _boom(_delta: int):
        raise RuntimeError("db busy")

    events = await collect_events(make_orchestrator(
        fx.daily_request(),
        chunks=['{"add":"不错。","emo":"普通","fav":2}\n'],
        apply_favorability=_boom,
    ))
    assert events[-1].event == "done"
    done = _done(events)
    assert "favorability_change" not in done


# ---------------------------------------------------------------------------
# 选项直连（物品接受/拒绝）也能带 fav
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_item_take_accept_direct_final_round_can_change_fav(monkeypatch):
    claim = ITEM_CLAIMS.create(
        fx.DAILY_DIALOGUE_ID, npc=fx.NPC, item_name="M4A1", quantity=1, turn_no=1,
    )
    request = _item_request(
        "item_take_accept",
        action_id="act-fav-accept",
        claim_id=claim.claim_id,
        item_name="M4A1",
        quantity=1,
    )

    async def _final(*_args, **_kwargs):
        yield '{"add":"这件东西我收下了。","emo":"满意","fav":3}\n'
        yield '{"closing":"算你有心。","emo":"满意","fav":0}\n'

    monkeypatch.setattr(item_actions, "stream_final_llm", _final)

    async def factory(_request):
        async for chunk in stream_action_direct(
            request, blocks=_blocks(), client=object(),
        ):
            yield chunk

    from services.dialogue_interject.orchestrator import InterjectOrchestrator

    applier = _FakeApplier(favorability=10, relationship_level="陌生")
    orchestrator = InterjectOrchestrator(
        request,
        session_id="session-test",
        stream_factory=factory,
        npc_emotions=("普通", "满意"),
        apply_favorability=applier,
    )
    events = await collect_events(orchestrator)

    assert applier.calls == [3]
    done = _done(events)
    assert done["favorability_change"] == 3
    assert done["favorability"] == 13
    assert done["relationship_level"] == "陌生"


# ---------------------------------------------------------------------------
# 提示词
# ---------------------------------------------------------------------------


def test_prompts_describe_fav_for_daily_and_task():
    daily = build_daily_system_prompt(npc_name=fx.NPC, state=NPCState())
    task = build_task_system_prompt(npc_name=fx.NPC, state=NPCState())
    assert "【好感度变化（可选字段 fav）】" in daily
    assert "add / closing" in daily
    assert "【好感度变化（可选字段 fav）】" in task
    assert "add / edit" in task
    assert "其他 NPC 的台词不要填 fav" in task
    # 无工具提示词（选项直连轮用）同样要带口径
    tool_free = build_daily_system_prompt(
        npc_name=fx.NPC, state=NPCState(), include_tool_guide=False,
    )
    assert "【好感度变化（可选字段 fav）】" in tool_free


# ---------------------------------------------------------------------------
# 后端落库 + 同一 turn 幂等
# ---------------------------------------------------------------------------


class _FakeNPCManager:
    def __init__(self):
        self.calls: list[tuple[str, int]] = []

    async def update_favorability(self, npc_name: str, change_value: int) -> NPCState:
        self.calls.append((npc_name, change_value))
        total = 30 + sum(change for _, change in self.calls)
        return NPCState(favorability=total, relationship_level="熟悉")


@pytest.mark.asyncio
async def test_memory_favorability_claim_and_release(memory_store):
    assert await memory_store.dialogue_favorability_claim("s1", "t1", fx.NPC, 2) is True
    assert await memory_store.dialogue_favorability_claim("s1", "t1", fx.NPC, 2) is False
    await memory_store.dialogue_favorability_release("s1", "t1")
    assert await memory_store.dialogue_favorability_claim("s1", "t1", fx.NPC, 2) is True


def test_endpoint_applies_fav_once_per_turn_and_returns_done_fields(memory_store, monkeypatch):
    manager = _FakeNPCManager()

    async def _get_manager():
        return manager

    monkeypatch.setattr(interject_api, "get_npc_manager", _get_manager)

    async def _stream(request):
        yield '{"add":"这还差不多。","emo":"普通","fav":2}\n'
        yield '{"closing":"就这样。","emo":"普通","fav":0}\n'

    interject_api.set_stream_factories(_stream, None)
    app = FastAPI()
    app.include_router(interject_api.router, prefix="/game")
    client = TestClient(app)
    try:
        first = parse_sse(client.post("/game/dialogue-interject", json=fx.daily_request()).text)
        first_done = next(data for name, data in first if name == "done")
        assert first_done["favorability_change"] == 2
        assert first_done["favorability"] == 32
        assert first_done["relationship_level"] == "熟悉"
        assert manager.calls == [(fx.NPC, 2)]

        # 同一 turn_id 重发：不重复加减，done 不再回传变化字段
        second = parse_sse(client.post("/game/dialogue-interject", json=fx.daily_request()).text)
        second_done = next(data for name, data in second if name == "done")
        assert "favorability_change" not in second_done
        assert manager.calls == [(fx.NPC, 2)]
    finally:
        interject_api.set_stream_factories(None, None)
