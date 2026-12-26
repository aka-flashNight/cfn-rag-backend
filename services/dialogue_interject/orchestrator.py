"""插话编排骨架：LLM 流 → 逐行解析 → SSE 事件（P0 不接真模型）。

数据流（协议 §5.2 / §5.7）：
1. 流式 chunk 进解析器，凑齐一行立即校验/拆分；
2. 首条有效 add/closing 立即推 `line`，不等 plan/done；
3. 任务模式在流正常结束后归一化 `plan`；前缀 add 不重复进入 plan，后续 add 按序进入 steps；
4. 零有效可做一次修复性重试；仍零 → `error(no_valid_lines)`，不补台词；
5. 部分有效后断流 → 已发 `line` 保留，`error(stream_failed)`，不发 plan。

P0 的真实 LLM 接线由调用方注入 `stream_factory`（测试用假流）；P1 换成
`services/llm/client.py` 的 chat_stream。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Mapping, Sequence

from services.dialogue_interject.parser import (
    JSONLStreamParser,
    ParsedEntry,
    ParseOptions,
)
from services.dialogue_interject.item_claims import ITEM_CLAIMS
from services.dialogue_interject.plan import (
    NormalizedPlan,
    PlanRejection,
    normalize_task_plan,
)
from services.dialogue_interject.schemas import (
    DonePayload,
    InterjectRequest,
    ItemClaimPayload,
    LinePayload,
    SSEEvent,
    StreamSSE,
    StreamStatus,
    StreamTaskPublish,
    StreamToolBoundary,
    TaskPublishPayload,
    done_event,
    error_event,
    item_claim_event,
    line_event,
    mute_event,
    plan_event,
    status_event,
)
from services.llm.meta import DEFAULT_EMOTION

logger = logging.getLogger(__name__)

#: 假流/真流统一接口：给请求，返回文本增量/旁路事件迭代器
StreamFactory = Callable[[InterjectRequest], AsyncIterator[str | StreamStatus | StreamSSE]]

#: 好感度落库回调：入参为本轮合计变化（已 clamp 到 ±5），返回更新后的 NPCState（或 None）
FavorabilityApplier = Callable[[int], Awaitable[Any]]

#: valid_lines 只统计“已接受的有效正文行”（协议 5.2）：日常 add/closing，任务 add/edit
_TEXT_KINDS = ("add", "closing", "edit")
#: 单轮好感度变化上限，与终端 meta.fav 同量级
_TURN_FAV_LIMIT = 5

#: 任务模式「动到原剩余台词」的指令：工具轮误出这些会截断最终轮输出
_TASK_ORIGINAL_KINDS = ("edit", "keep", "remove", "continue", "end")


@dataclass
class _DriveState:
    """一次流回放的结果汇总。"""

    entries: list[ParsedEntry] = field(default_factory=list)
    valid_rows: int = 0
    failed: bool = False
    error: Exception | None = None
    error_code: str = ""
    # 自动接取模式：发布成功但本轮不产出台词，终态改由 done.task_publish 表达
    task_publish: TaskPublishPayload | None = None
    # 任务模式已开始处理原编号：之后的 add 不再即时发送，改由有序 plan 携带
    original_started: bool = False
    # 本轮打开了待处理索取（item_claim.state=pending）：确认句之外不动原剩余
    claim_opened: bool = False
    # 本轮有物品动作（赠送/索取/取消/选项直连）：end 不得放弃未处理原剩余
    item_round: bool = False


class InterjectOrchestrator:
    """一次插话请求的编排器（P0：假流可完整跑通协议链路）。"""

    def __init__(
        self,
        request: InterjectRequest,
        *,
        session_id: str,
        stream_factory: StreamFactory,
        repair_factory: StreamFactory | None = None,
        npc_emotions: Sequence[str] = (DEFAULT_EMOTION,),
        speaker_emotions: Mapping[str, Sequence[str]] | None = None,
        apply_favorability: FavorabilityApplier | None = None,
    ) -> None:
        self.request = request
        self.session_id = session_id
        self._stream_factory = stream_factory
        self._repair_factory = repair_factory
        self._apply_favorability = apply_favorability
        self._options = ParseOptions(
            mode=request.mode,
            npc=request.npc,
            npc_emotions=tuple(npc_emotions) or (DEFAULT_EMOTION,),
            speaker_emotions=dict(speaker_emotions or {}),
            remaining={line.index: line for line in request.dialogue.remaining},
            hard_max=request.limits.line_hard_max,
        )
        self._seq = 0
        self._mute_sent = False
        self._last_status: tuple[str, str] = ("thinking", "")

    async def run(self) -> AsyncIterator:
        """产出 SSEEvent 序列（调用方负责编码/取消）。"""
        yield status_event("thinking")

        state = _DriveState()
        async for event in self._drive(self._stream_factory, state):
            yield event

        if state.failed:
            closed = self._claim_closed_event()
            if closed is not None:
                yield closed
            yield error_event(
                state.error_code or "stream_failed",
                self._error_message(state.error),
                valid_lines=state.valid_rows,
            )
            return

        # 协议 5.4-8：整轮零条有效输出，可做一次修复性重试（不阻塞已收到的句子）
        if not state.entries and state.task_publish is None and self._repair_factory is not None:
            logger.warning(
                "[interject] 零有效输出，做一次修复性重试 dialogue=%s turn=%s",
                self.request.dialogue_instance_id, self.request.turn_id,
            )
            repair_state = _DriveState()
            async for event in self._drive(self._repair_factory, repair_state):
                yield event
            if repair_state.failed:
                closed = self._claim_closed_event()
                if closed is not None:
                    yield closed
                yield error_event(
                    repair_state.error_code or "stream_failed",
                    self._error_message(repair_state.error),
                    valid_lines=repair_state.valid_rows,
                )
                return
            state = repair_state

        if not state.entries and state.task_publish is None:
            closed = self._claim_closed_event()
            if closed is not None:
                yield closed
            yield error_event(
                "no_valid_lines",
                "模型没有产出可解析的 JSONL 行",
                valid_lines=0,
            )
            return

        if self.request.mode == "task" and state.task_publish is None:
            remaining_count = len(self.request.dialogue.remaining)
            if state.claim_opened:
                # 索取确认轮：新增台词已由 line 即时推送，原剩余从第 1 条原样接回。
                # 不采纳本轮任何原编号操作，也不让 end 放弃整段后续对话。
                plan = NormalizedPlan(
                    mute=any(entry.kind == "mute" for entry in state.entries),
                    resume=1,
                    steps=[],
                    rejected=[PlanRejection(
                        "continue", None, "索取确认轮：原剩余从第 1 条原样接回",
                    )],
                )
            else:
                # 物品轮里模型若用 end 收尾，会把整段未处理原剩余判为放弃；
                # 降级为「从最后处理编号之后接回原文」，主干不破。
                action = self.request.action
                item_round = state.item_round or (
                    action is not None and action.kind.startswith("item_")
                )
                plan = normalize_task_plan(
                    state.entries, remaining_count, suppress_end=item_round,
                )
            logger.info(
                "[interject] plan dialogue=%s turn=%s resume=%s steps=%d fallback_continue=%s rejected=%s",
                self.request.dialogue_instance_id, self.request.turn_id,
                plan.resume, len(plan.steps), plan.fallback_continue,
                [(item.kind, item.n, item.reason) for item in plan.rejected],
            )
            yield plan_event(plan.to_payload())

        # 好感度只在正常完成轮落库：累计本轮所有有效台词的 fav，整轮合计 clamp 到 ±5。
        favor_fields = await self._apply_turn_favorability(state.entries)

        yield done_event(
            DonePayload(
                dialogue_instance_id=self.request.dialogue_instance_id,
                session_id=self.session_id,
                usage={},
                task_publish=(
                    state.task_publish.to_wire() if state.task_publish is not None else None
                ),
                **favor_fields,
            )
        )

    # ------------------------------------------------------------------

    async def _drive(self, factory: StreamFactory, state: _DriveState) -> AsyncIterator:
        """回放一次流：增量解析并即时推送可播事件。"""
        parser = JSONLStreamParser(self._options)

        def accept(entry: ParsedEntry) -> bool:
            # 索取确认轮只播新增台词；模型若仍按编号收尾，忽略该操作，
            # 避免它把后续 add 挤进 plan.steps 而不再即时推送。
            if (
                self.request.mode == "task"
                and state.claim_opened
                and entry.kind in _TASK_ORIGINAL_KINDS
            ):
                logger.info(
                    "[interject] 索取确认轮忽略 %s，原剩余原样接回", entry.kind,
                )
                return False
            return True

        try:
            async for chunk in factory(self.request):
                if isinstance(chunk, StreamStatus):
                    # 工具轮/子 Agent 的旁路状态：不进解析器、不占 seq；
                    # stage 与 ui_hint 都相同才不重复推（ui_hint 会多次变化）。
                    signature = (chunk.stage, chunk.ui_hint)
                    if chunk.stage and signature != self._last_status:
                        self._last_status = signature
                        yield status_event(chunk.stage, chunk.ui_hint)
                    continue
                if isinstance(chunk, StreamTaskPublish):
                    # 自动接取标记：只折叠进 done，不单独成 SSE 事件
                    state.task_publish = chunk.payload
                    continue
                if isinstance(chunk, StreamToolBoundary):
                    # 工具轮正文到此为止。误出的原编号操作/终止符会让 plan 提前终止，
                    # 把最终台词轮整体判为「收尾之后」；此处剔除并复位即时推送边界。
                    if self.request.mode == "task":
                        kept = [
                            entry for entry in state.entries
                            if entry.kind not in _TASK_ORIGINAL_KINDS
                        ]
                        if len(kept) != len(state.entries):
                            logger.warning(
                                "[interject] 工具轮输出 %d 条原编号操作/终止符，已剔除",
                                len(state.entries) - len(kept),
                            )
                            state.entries = kept
                            state.original_started = False
                    continue
                if isinstance(chunk, StreamSSE):
                    # action/item_claim：旁路事件，不进入 JSONL/seq；也不是终态。
                    if chunk.event == "item_claim":
                        state.item_round = True
                        if chunk.data.get("state") == "pending":
                            state.claim_opened = True
                    elif chunk.event == "action" and chunk.data.get("kind") in (
                        "item_grant", "task_reward_adjust",
                    ):
                        # 任务前临时新增奖励同样要走 end 降级，保住按编号的主干。
                        state.item_round = True
                    yield chunk.to_event()
                    continue
                for entry in parser.feed(chunk):
                    if not accept(entry):
                        continue
                    state.entries.append(entry)
                    async for event in self._entry_event(entry, state):
                        yield event
            for entry in parser.finish():
                if not accept(entry):
                    continue
                state.entries.append(entry)
                async for event in self._entry_event(entry, state):
                    yield event
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 流失败统一降级，不向 Host 抛栈
            logger.warning("[interject] 流中断: %s", exc, exc_info=True)
            state.failed = True
            state.error = exc
            # 配置/上下文类错误带自己的 code（如 llm_not_configured），其余按流中断
            state.error_code = str(getattr(exc, "code", "") or "")
            return
        if parser.plain_text_fallbacks:
            logger.info(
                "[interject] 裸台词兜底 %d 行（无 JSON 特征，按 add 接收）：%s",
                len(parser.plain_text_fallbacks),
                [line[:80] for line in parser.plain_text_fallbacks],
            )
        if parser.issues:
            logger.info(
                "[interject] 跳过 %d 行无效输出：%s",
                len(parser.issues),
                [(issue.reason, issue.raw[:80]) for issue in parser.issues],
            )

    async def _entry_event(self, entry: ParsedEntry, state: _DriveState) -> AsyncIterator:
        if entry.kind == "mute":
            if not self._mute_sent:
                self._mute_sent = True
                yield mute_event()
            return

        # valid_lines 只计有效正文行（拆分前）；mute/keep/remove/continue/end 是控制标记，不计
        if entry.kind in _TEXT_KINDS:
            state.valid_rows += 1

        if self.request.mode == "task" and entry.kind in ("edit", "keep", "remove", "continue", "end"):
            state.original_started = True

        if entry.kind in ("add", "closing"):
            # 任务模式只即时推前缀 add；原编号操作之后的 add 由 plan.steps 按位置播放。
            if self.request.mode == "task" and state.original_started:
                return
            for segment in entry.segments:
                payload = LinePayload(
                    kind=entry.kind,
                    text=segment.text,
                    emotion=segment.emotion,
                    speaker=segment.speaker,
                    seq=self._seq,
                    split=segment.split,
                    interim=segment.interim,
                )
                self._seq += 1
                yield line_event(payload)

    async def _apply_turn_favorability(
        self, entries: Sequence[ParsedEntry],
    ) -> dict[str, Any]:
        """累计本轮 fav 并落库；只在真正写入成功时返回 done 附加字段。

        单行已在解析器 clamp 到 ±5，这里按整轮总和再 clamp 一次；0 不触发回调，
        避免无变化轮调用 NPCManager 置脏落盘。落库失败只记日志，不破坏已产出的台词流。
        """
        total = sum(entry.fav for entry in entries if entry.fav)
        delta = max(-_TURN_FAV_LIMIT, min(_TURN_FAV_LIMIT, total))
        if not delta or self._apply_favorability is None:
            return {}
        try:
            state = await self._apply_favorability(delta)
        except Exception:  # noqa: BLE001 - 好感度是旁路副作用，不拖垮本轮流
            logger.exception(
                "[interject] 好感度落库失败 dialogue=%s turn=%s delta=%s",
                self.request.dialogue_instance_id, self.request.turn_id, delta,
            )
            return {}
        if state is None:
            return {}
        fields: dict[str, Any] = {
            "favorability_change": delta,
            "favorability": getattr(state, "favorability", None),
            "relationship_level": getattr(state, "relationship_level", None),
        }
        return {key: value for key, value in fields.items() if value is not None}

    def _claim_closed_event(self) -> SSEEvent | None:
        """本轮在最终台词前以 error 收尾：补发 closed 并清 claim（协议 21.8）。"""
        claim = ITEM_CLAIMS.close(self.request.dialogue_instance_id)
        if claim is None:
            return None
        return item_claim_event(ItemClaimPayload(
            state="closed",
            claim_id=claim.claim_id,
            npc=claim.npc,
            item_name=claim.item_name,
            quantity=claim.quantity,
        ))

    @staticmethod
    def _error_message(exc: Exception | None) -> str:
        if exc is None:
            return "流中断"
        text = str(exc).strip()
        return text[:200] or exc.__class__.__name__
