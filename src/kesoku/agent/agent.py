"""Autonomous Agent loop for Kesoku AI Agent framework.

Orchestrates polling pending messages from the gateway, invoking LLM, executing
tool calls, and returning responses using SessionWorker concurrency and
anti-stall mechanisms.
"""

import asyncio
import os
from typing import Any, Literal

from kesoku.agent.llm import BaseLLM
from kesoku.agent.memory_consolidator import MemoryConsolidator
from kesoku.agent.namer import SessionNamer
from kesoku.agent.tool_runner import ToolRunner
from kesoku.agent.tools import ToolContext
from kesoku.agent.turn_executor import TurnExecutor
from kesoku.agent.turn_logger import TurnLogger
from kesoku.constants import MessageStatus
from kesoku.context import KesokuContext
from kesoku.db import Message
from kesoku.gateway.gateway import Gateway
from kesoku.logger import setup_logger
from kesoku.utils.async_fs import (
    async_makedirs,
    async_realpath,
)
from kesoku.utils.tasks import spawn_background

logger = setup_logger(__name__)


class SessionWorker:
    """Dedicated asynchronous worker handling message queues and tool execution for a single conversational session."""

    def __init__(
        self,
        session_id: str,
        gateway: Gateway,
        context: KesokuContext | None = None,
    ) -> None:
        """Initialize SessionWorker.

        Args:
            session_id: Internal session identifier.
            gateway: Gateway instance.
            context: Optional runtime context container.
        """
        self.session_id = session_id
        self.gateway = gateway
        self.context = context or getattr(gateway, "context", KesokuContext())
        self.queue: asyncio.Queue[Message] = asyncio.Queue()
        self._enqueued = asyncio.Event()
        self._compaction_pending: Literal["failed", "deferred"] | None = None
        self._running = False
        self.task: asyncio.Task[None] | None = None
        self._processing_turn = False
        self._turn_finished_event = asyncio.Event()
        self.active_cache_name: str | None = None
        self.active_cache_llm: BaseLLM | None = None
        self.cached_messages_len: int = 0
        self.cache_expires_at: float = 0.0
        self.explicit_caches: dict[str, Any] = {}
        self._auto_naming_in_progress = False
        self.namer: SessionNamer | None = None
        self.session_staging_dir: str | None = None

    async def clear_explicit_caches(self) -> None:
        """Delete all explicit context caches tracked by this session worker."""
        deleted: set[str] = set()
        caches_map = self.explicit_caches if isinstance(self.explicit_caches, dict) else {}
        for entry in list(caches_map.values()):
            c_name = getattr(entry, "cache_name", None)
            c_llm = getattr(entry, "llm", None)
            if isinstance(c_name, str) and c_name and c_name not in deleted and c_llm is not None:
                deleted.add(c_name)
                try:
                    await c_llm.delete_cache(c_name)
                except Exception as e:
                    logger.warning(f"Failed to delete context cache {c_name} for session {self.session_id}: {e}")
        if isinstance(self.explicit_caches, dict):
            self.explicit_caches.clear()

        if isinstance(self.active_cache_name, str) and self.active_cache_name and self.active_cache_name not in deleted:
            if self.active_cache_llm is not None:
                try:
                    await self.active_cache_llm.delete_cache(self.active_cache_name)
                except Exception as e:
                    logger.warning(f"Failed to delete context cache on worker cleanup: {e}")
        self.active_cache_name = None
        self.active_cache_llm = None
        self.cached_messages_len = 0
        self.cache_expires_at = 0.0

    @property
    def running(self) -> bool:
        """Check if the session worker is currently running.

        Returns:
            True if running, False otherwise.
        """
        return self._running

    def start(self) -> None:
        """Start the session worker background processing loop."""
        self._running = True
        self.task = asyncio.create_task(self._worker_loop())
        logger.info(f"Started SessionWorker for session {self.session_id}")

    async def enqueue(self, msg: Message) -> None:
        """Enqueue a user message for processing.

        Args:
            msg: The user Message.
        """
        await self.queue.put(msg)
        self._enqueued.set()

    async def wait_for_enqueue(self) -> None:
        """Wait until at least one message is queued in this worker.

        Clears the wakeup event before checking `queue.empty()` so a concurrent
        `enqueue()` cannot slip between the emptiness check and `wait()`.
        """
        self._enqueued.clear()
        if not self.queue.empty():
            return
        await self._enqueued.wait()

    async def stop(self, grace_period: float = 5.0, immediate: bool = False) -> None:
        """Stop the worker loop gracefully, waiting up to grace_period seconds for the current turn.

        Args:
            grace_period: Maximum seconds to wait for active turn to complete.
            immediate: Whether to cancel the worker immediately without waiting.
        """
        self._running = False
        if self.task and not self.task.done():
            if self._processing_turn and not immediate:
                try:
                    async with asyncio.timeout(grace_period):
                        await self._turn_finished_event.wait()
                except TimeoutError:
                    logger.warning(
                        f"SessionWorker graceful stop timed out after {grace_period} seconds "
                        f"for session {self.session_id}"
                    )
            if not self.task.done():
                self.task.cancel()

        await self.clear_explicit_caches()

    def queue_empty(self) -> bool:
        """Check if the message queue is empty.

        Returns:
            True if empty, False otherwise.
        """
        return self.queue.empty()

    async def drain_queue_and_pivot(self, current_msg: Message) -> Message:
        """Drain pending messages from the queue and pivot to the latest one.

        Marks earlier messages in the queue as interrupted.

        Args:
            current_msg: The message currently being processed.

        Returns:
            The latest message to process.
        """
        if self.queue.empty():
            return current_msg

        new_msgs = []
        while True:
            try:
                new_msgs.append(self.queue.get_nowait())
            except asyncio.QueueEmpty:
                break

        for m in new_msgs[:-1]:
            await self.context.db.update_message_status(m.id, MessageStatus.INTERRUPTED)
        await self.context.db.update_message_status(current_msg.id, MessageStatus.INTERRUPTED)
        latest_msg = new_msgs[-1]
        logger.info(f"Thought interruption detected in session {self.session_id}! Pivoting to {latest_msg.id}")
        return latest_msg

    async def _worker_loop(self) -> None:
        while self._running:
            try:
                msg = await self.queue.get()
                self._processing_turn = True
                self._turn_finished_event.clear()
                try:
                    await self._process_turn(msg)
                finally:
                    self._processing_turn = False
                    self._turn_finished_event.set()
            except asyncio.CancelledError:
                self._running = False
                break
            except Exception as e:
                logger.error(f"Error in SessionWorker for session {self.session_id}: {e}", exc_info=True)
                await asyncio.sleep(1.0)

    async def _process_turn(self, current_msg: Message) -> None:
        try:
            session = await self.context.db.get_session(self.session_id)
            if not session:
                logger.error(f"Session {self.session_id} not found in database. Aborting message processing.")
                await self.context.db.update_message_status(current_msg.id, MessageStatus.ERROR)
                return

            supports_deferred_fn = getattr(self.gateway, "supports_deferred_media", None)
            supports_deferred = bool(
                callable(supports_deferred_fn) and supports_deferred_fn(current_msg.chatbot_id) is True
            )
            folder_name = session.workspace_name
            tool_context = ToolContext(
                session_id=self.session_id,
                session_workspace=folder_name,
                original_msg_id=current_msg.id,
                active_jobs=self.context.active_jobs,
                gateway=self.gateway,
                supports_deferred_media=supports_deferred,
                kesoku_context=self.context,
            )

            cfg = self.context.config
            session_staging_dir = await async_realpath(os.path.join(cfg.workspace.sessions_dir, folder_name))
            await async_makedirs(session_staging_dir)
            self.session_staging_dir = session_staging_dir

            tool_runner = ToolRunner(self.context.tool_registry, tool_context)
            turn_logger = TurnLogger(self.session_id, session_staging_dir)
            turn_executor = TurnExecutor(
                session_id=self.session_id,
                gateway=self.gateway,
                tool_runner=tool_runner,
                turn_logger=turn_logger,
                context=self.context,
            )

            await turn_executor.process_turn(
                current_msg=current_msg,
                worker=self,
                session_staging_dir=session_staging_dir,
            )
            # Trigger auto session naming asynchronously while worker is still running
            if self._running:
                spawn_background(
                    self._auto_rename_session(session_staging_dir), name=f"auto_rename:{self.session_id}"
                )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Unhandled error in _process_turn for session {self.session_id}: {e}", exc_info=True)
            try:
                await self.context.db.update_message_status(current_msg.id, MessageStatus.ERROR)
            except Exception as db_err:
                logger.error(f"Failed to update message status to ERROR: {db_err}")

    def _namer_llm(self) -> tuple[BaseLLM, BaseLLM | None]:
        """Resolve a lightweight LLM (and optional fallback) for session naming.

        Uses the active provider's `context_model_name` with `thinking_level="low"` when configured
        (universally supported across Gemini and Claude, avoiding `THINKING_LEVEL_MINIMAL` 400 errors),
        with the session LLM as a fallback if `context_model_name` fails.
        """
        cfg = self.context.config
        provider = str(getattr(cfg.agent, "llm", "") or "").lower()
        provider_cfg = getattr(cfg, provider, None) if provider else None
        model_name = getattr(provider_cfg, "context_model_name", None)
        session_llm = self.context.get_llm()
        if model_name:
            try:
                namer_llm = self.context.get_llm(model_name=model_name, thinking_level="low")
                fallback = session_llm if namer_llm is not session_llm else None
                return namer_llm, fallback
            except Exception as e:
                logger.warning(f"Failed to resolve naming LLM '{model_name}', using session LLM: {e}")
        return session_llm, None

    async def _auto_rename_session(self, staging_dir: str | None = None) -> None:
        """Run `SessionNamer` after a turn (manual / initial-context titles are locked inside the namer)."""
        if self._auto_naming_in_progress:
            return
        self._auto_naming_in_progress = True
        try:
            if self.namer is None:
                llm, fallback_llm = self._namer_llm()
                self.namer = SessionNamer(
                    db=self.context.db,
                    gateway=self.gateway,
                    llm=llm,
                    fallback_llm=fallback_llm,
                )
            await self.namer.auto_rename_session(self.session_id, staging_dir=staging_dir or self.session_staging_dir)
        except Exception as e:
            logger.error(f"Auto-naming failed for session {self.session_id}: {e}", exc_info=True)
        finally:
            self._auto_naming_in_progress = False


class Agent:
    """Core autonomous agent dispatcher loop orchestrating SessionWorkers."""

    def __init__(
        self,
        gateway: Gateway,
        context: KesokuContext | None = None,
    ) -> None:
        """Initialize the Agent dispatcher.

        Args:
            gateway: The Gateway instance providing message queues and persistence.
            context: Optional runtime context container.
        """
        self.context = context or getattr(gateway, "context", None) or KesokuContext()
        self.gateway = gateway
        self.workers: dict[str, SessionWorker] = {}
        self._running = False
        self._master_task: asyncio.Task[None] | None = None
        existing_consolidator = getattr(self.context, "memory_consolidator", None)
        self.consolidator: MemoryConsolidator = (
            existing_consolidator
            if isinstance(existing_consolidator, MemoryConsolidator)
            else MemoryConsolidator(self.context)
        )
        self.gateway.register_agent(self)

    async def start(self) -> None:
        """Start the master listener loop dispatching messages to SessionWorkers."""
        self._running = True
        self._master_task = asyncio.current_task()
        logger.info("Kesoku Agent master dispatcher loop started.")
        await self.consolidator.start()

        # Recover orphaned processing messages at startup
        recovered_count = await self.gateway.db.recover_orphaned_processing_messages(threshold_seconds=0.0)
        if recovered_count > 0:
            logger.info(f"Recovered {recovered_count} orphaned processing messages back to pending_agent status.")

        try:
            async for msg in self.gateway.listen(status=MessageStatus.PENDING_AGENT):
                logger.info(f"Dispatcher loop got message: {msg.id} with status {msg.status}")
                if not self._running:
                    break

                if msg.status == MessageStatus.PENDING_AGENT:
                    # Atomically claim the message to prevent duplicate delivery/processing
                    success = await self.gateway.db.claim_message(
                        msg.id, MessageStatus.PROCESSING, [MessageStatus.PENDING_AGENT]
                    )
                    if not success:
                        logger.debug(
                            f"Message {msg.id} already claimed by another process/worker or already processed."
                        )
                        continue

                    logger.debug(f"Dispatcher dispatching message {msg.id} for session {msg.session_id}")

                    worker = self.workers.get(msg.session_id)
                    if worker is None or not worker.running:
                        worker = SessionWorker(
                            session_id=msg.session_id,
                            gateway=self.gateway,
                            context=self.context,
                        )
                        self.workers[msg.session_id] = worker
                        worker.start()

                    await worker.enqueue(msg)
        except asyncio.CancelledError:
            logger.info("Agent master dispatcher loop cancelled.")
        finally:
            self._running = False
            await self.stop_all_workers(shutdown_consolidator=True)

    async def stop_session_worker(
        self, session_id: str, immediate: bool = False, skip_memory_close: bool = False
    ) -> None:
        """Stop the active session worker for the given session ID.

        Args:
            session_id: Unique identifier for the session worker.
            immediate: Whether to stop the worker immediately.
            skip_memory_close: Skip the T2 memory `notify_close` (episode extraction). Set when the session is
                about to be deleted, so no extraction job races the row deletion (FK failures, wasted tokens).
        """
        try:
            await self.context.active_jobs.stop_all_for_session(session_id)
        except Exception as e:
            logger.warning(f"Failed to clean up background jobs in stop_session_worker: {e}")

        worker = self.workers.get(session_id)
        if worker:
            await worker.stop(immediate=immediate)
            self.workers.pop(session_id, None)

        if skip_memory_close:
            return
        try:
            await self.consolidator.notify_close(session_id, reason="worker_stop")
        except Exception as e:
            logger.warning(f"Failed to trigger T2 memory close in stop_session_worker: {e}")

    async def stop_all_workers(self, *, shutdown_consolidator: bool = False) -> None:
        """Stop all active session workers and optionally drain `MemoryConsolidator`."""
        worker_ids = list(self.workers.keys())
        workers = list(self.workers.values())
        if workers:
            await asyncio.gather(*(worker.stop() for worker in workers), return_exceptions=True)
        self.workers.clear()

        for sid in worker_ids:
            try:
                await self.consolidator.notify_close(sid, reason="shutdown")
            except Exception as e:
                logger.warning(f"Failed to trigger T2 memory close during stop_all_workers for '{sid}': {e}")

        if shutdown_consolidator:
            try:
                await self.consolidator.stop(wait_seconds=20.0)
            except Exception as e:
                logger.warning(f"Failed stopping MemoryConsolidator cleanly: {e}")

    def stop(self) -> None:
        """Signal the agent dispatcher to stop and cancel worker tasks."""
        self._running = False
        if self._master_task and not self._master_task.done():
            self._master_task.cancel()
        else:
            spawn_background(self.stop_all_workers(), name="agent.stop_all_workers")
