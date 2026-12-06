"""In-memory single-job store (spec §7.1).

One job is in flight at a time. There is no DB and no queue: history lives in
a dict and is lost on restart (the ``outputs/{job_id}/metadata.json`` files
remain on disk). The generate endpoints reserve a job through
:meth:`JobStore.create_if_idle` / :meth:`JobStore.create_chain_if_idle`,
which create one only while no job is active and otherwise return ``None``
so the endpoint answers 409 (JOB_BUSY).
"""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from api.models import (
    AlphaOutputsInfo,
    AlphaThresholds,
    GenerateChainRequest,
    GenerateRequest,
    JobResponse,
    JobResult,
    JobStatus,
)
from services import alpha_outputs_record


def now_iso() -> str:
    """UTC timestamp like ``2026-06-25T12:00:00Z`` (spec examples)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _thresholds_model(
    thresholds: alpha_outputs_record.AlphaThresholds | None,
) -> AlphaThresholds | None:
    if thresholds is None:
        return None
    return AlphaThresholds(
        transparent_threshold=thresholds.transparent,
        opaque_threshold=thresholds.opaque,
    )


class JobRecord:
    def __init__(
        self,
        job_id: str,
        request: GenerateRequest,
        chain_request: GenerateChainRequest | None = None,
        *,
        resolved_seed: int | None = None,
        dynamic_prompts_meta: dict[str, Any] | None = None,
    ):
        self.job_id = job_id
        # ``request`` is always a GenerateRequest because JobResponse.request is
        # typed as one. For a chain job it is the clip-0 request (representative;
        # its ``prompt`` is the chain's shared prompt, not clip 0's stage-1
        # prompt); ``chain_request`` carries the full multi-clip spec for the
        # orchestrator.
        self.request = request
        self.chain_request = chain_request
        # Pre-resolved seed (Dynamic Prompts seed-linking keeps request.seed==-1
        # untouched while ensuring generation uses the exact seed that drove
        # prompt expansion) and optional original template metadata block.
        self.resolved_seed: int | None = resolved_seed
        self.dynamic_prompts_meta: dict[str, Any] | None = dynamic_prompts_meta
        self.status: JobStatus = JobStatus.queued
        self.progress: float = 0.0
        self.current_step: int | None = None
        self.total_steps: int | None = None
        # Pipeline phase of the latest progress event (see JobResponse.stage).
        self.stage: str | None = None
        # Chain clip progress (see JobResponse.clip / clip_count): 1-based
        # current stage-1 segment + clip total. None until a chain stage-1 event
        # reports one; run_chain_job keeps the last value through stage 2 / decode.
        self.clip: int | None = None
        self.clip_count: int | None = None
        self.created_at: str = now_iso()
        self.started_at: str | None = None
        self.completed_at: str | None = None
        self.error: str | None = None
        self.result: JobResult | None = None
        self.cancel_requested: bool = False

    @property
    def is_active(self) -> bool:
        return self.status in (JobStatus.queued, JobStatus.running)

    def to_response(self, output_dir: Path | None = None) -> JobResponse:
        # V2V: a job is joinable iff it is a chain continuation of an
        # uploaded source video. ``joined`` needs the output root to look for the
        # sidecar; callers without it (unit tests) get False.
        is_v2v = (
            self.chain_request is not None
            and self.chain_request.source_video is not None
        )
        joined = (
            output_dir is not None
            and (output_dir / self.job_id / "joined.mp4").exists()
        )
        # Alpha Gen: the lossless grey matte a POST /generate/alpha job writes
        # next to its output.mp4. Same file-existence rule as ``joined``.
        matte = (
            output_dir is not None
            and (output_dir / self.job_id / "matte.mkv").exists()
        )
        # Alpha Gen exit: only a job with a matte has one. An output counts
        # when both its record entry and its file exist (alpha_outputs_record).
        alpha = None
        if matte:
            outputs = alpha_outputs_record.existing(output_dir / self.job_id)
            alpha = AlphaOutputsInfo(
                rgba=_thresholds_model(outputs.rgba),
                chroma={
                    color: _thresholds_model(t) for color, t in outputs.chroma.items()
                },
            )
        return JobResponse(
            job_id=self.job_id,
            status=self.status,
            progress=self.progress,
            current_step=self.current_step,
            total_steps=self.total_steps,
            stage=self.stage,
            clip=self.clip,
            clip_count=self.clip_count,
            is_v2v=is_v2v,
            joined=joined,
            matte=matte,
            alpha=alpha,
            created_at=self.created_at,
            started_at=self.started_at,
            completed_at=self.completed_at,
            error=self.error,
            request=self.request,
            result=self.result,
        )


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.Lock()

    def create(self, request: GenerateRequest) -> JobRecord:
        record = JobRecord(str(uuid.uuid4()), request)
        with self._lock:
            self._jobs[record.job_id] = record
        return record

    def create_if_idle(
        self,
        request: GenerateRequest,
        *,
        resolved_seed: int | None = None,
        dynamic_prompts_meta: dict[str, Any] | None = None,
    ) -> JobRecord | None:
        """Atomically create a job only if none is active (single-job guard).

        Returns the new record, or ``None`` if a job is already queued/running
        (the caller should respond 409 JOB_BUSY).
        """
        with self._lock:
            if any(r.is_active for r in self._jobs.values()):
                return None
            record = JobRecord(
                str(uuid.uuid4()),
                request,
                resolved_seed=resolved_seed,
                dynamic_prompts_meta=dynamic_prompts_meta,
            )
            self._jobs[record.job_id] = record
            return record

    def create_chain_if_idle(
        self,
        chain_request: GenerateChainRequest,
        *,
        resolved_seed: int | None = None,
        dynamic_prompts_meta: dict[str, Any] | None = None,
    ) -> JobRecord | None:
        """Atomically create a chain job only if none is active (single-job guard).

        Stores the clip-0 :class:`GenerateRequest` as the record's ``request``
        (keeps the JobResponse contract intact; its ``prompt`` is the chain's
        shared prompt as sent) and the full
        :class:`GenerateChainRequest` as ``chain_request`` for the orchestrator.
        Returns ``None`` if a job is already queued/running (respond 409).
        """
        with self._lock:
            if any(r.is_active for r in self._jobs.values()):
                return None
            record = JobRecord(
                str(uuid.uuid4()),
                chain_request.to_clip_request(0),
                chain_request=chain_request,
                resolved_seed=resolved_seed,
                dynamic_prompts_meta=dynamic_prompts_meta,
            )
            self._jobs[record.job_id] = record
            return record

    def has_active(self) -> bool:
        with self._lock:
            return any(r.is_active for r in self._jobs.values())

    # ------------------------------------------------- atomic state transitions
    # DELETE /jobs/{id} (queued -> cancelled) and the worker's queued -> running
    # promotion race each other from different threads. Both transitions go
    # through these compare-and-set helpers under the SAME store lock, so exactly
    # one side wins: a cancelled job can never be resurrected to running, and a
    # started job can never be flipped to cancelled-in-place (it falls back to
    # the best-effort cancel_requested path). The helpers take the record itself
    # (not an id) so a worker can promote a record even in tests that construct
    # one without registering it in the store.

    def start_job(self, record: JobRecord) -> bool:
        """Atomically promote ``queued`` -> ``running`` (sets ``started_at``).

        Returns False — leaving the record untouched — if the job is no longer
        queued (e.g. a concurrent DELETE already cancelled it) or a cancel was
        requested while it waited. The caller must then finalize/skip the job.
        """
        with self._lock:
            if record.status != JobStatus.queued or record.cancel_requested:
                return False
            record.status = JobStatus.running
            record.started_at = now_iso()
            return True

    def cancel_if_queued(self, record: JobRecord) -> bool:
        """Atomically cancel a still-queued job in place (terminal, guard freed).

        Returns False — leaving the record untouched — if the job already left
        the queued state (running/terminal); DELETE then falls back to the
        best-effort ``cancel_requested`` flag for running jobs.
        """
        with self._lock:
            if record.status != JobStatus.queued:
                return False
            record.cancel_requested = True
            record.status = JobStatus.cancelled
            record.progress = 1.0
            record.completed_at = now_iso()
            return True

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[JobRecord]:
        with self._lock:
            return list(self._jobs.values())

    def remove(self, job_id: str) -> bool:
        with self._lock:
            return self._jobs.pop(job_id, None) is not None

    def counts(self) -> dict[str, int]:
        with self._lock:
            records = list(self._jobs.values())
        return {
            "pending": sum(1 for r in records if r.status == JobStatus.queued),
            "running": sum(1 for r in records if r.status == JobStatus.running),
            "completed": sum(1 for r in records if r.status == JobStatus.completed),
            "failed": sum(1 for r in records if r.status == JobStatus.failed),
        }
