from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from pydantic import BaseModel, Field

from core.factory import build_capabilities, build_knowledge_pack
from core.orchestrator import Orchestrator, PipelineResult, peak_resident_mb
from core.state_manager import JobRecord, JobStatus, StateManager
from utils import shutdown

logger = logging.getLogger(__name__)

_BATCH_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class BatchConfig(BaseModel):
    """Configuration for a batch run."""

    batch_id: str = ""
    input_folder: str
    output_dir: str
    confirmed_labels: list[str]
    confirmed_children: dict[str, list[str]] = {}
    output_mode: str = "vector+bitmap"
    corner_threshold: int = 60
    speckle: int = 8
    length_threshold: float = 4.0
    vtracer_quality: str = "balanced"
    vlm_backend: str = "ollama"  # "ollama" | "llamacpp"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5vl:3b"
    llamacpp_url: str = "http://localhost:8080"
    llamacpp_model: str = "Qwen3-VL-8B-Instruct"
    box_threshold: float = 0.35
    text_threshold: float = 0.25
    bilateral_d: int = 9
    max_workers: int = 0  # 0 = os.cpu_count()
    guide_path: str | None = None
    interrogation_profile: str = "balanced"
    fallback_mode: str = "adaptive_auto"
    preferred_vlm: str | None = None
    fallback_vlms: list[str] = Field(default_factory=lambda: ["gemma4:e4b", "minicpm-v"])
    text_reasoner_model: str = "gemma4:e4b"
    enable_tiled_fallback: bool = True
    max_aliases_per_object: int = 4
    models_directory: str = ""
    segmentation_backend: str = "auto"
    sam3_confidence: float = 0.2
    local_primary_model: str = "Qwen3-VL-8B-Instruct"
    local_fallback_model: str = "gemma-4-12B-it"
    quality_profile: str = "balanced"
    preserve_path_detail: bool = True
    object_prompt: str = ""
    selection_request: str = ""
    discover_parts: bool = True
    # GUI batches freeze this exact list after interrogation.  A resume must
    # never discover a newly-added folder file that did not pass Triage.
    input_images: list[str] | None = None
    # The human-approved labels and instance policies are image-specific.
    # Keeping them in the worker config preserves GUI Triage semantics when
    # BatchRunner resumes an interrupted run.
    labels_by_image: dict[str, list[str]] = Field(default_factory=dict)
    selections_by_image: dict[str, dict[str, str]] = Field(default_factory=dict)

    def model_post_init(self, __context: object) -> None:
        if not self.batch_id:
            self.batch_id = uuid.uuid4().hex[:12]
        elif not _BATCH_ID_RE.fullmatch(self.batch_id):
            raise ValueError("Batch ID must use only letters, numbers, underscores, or hyphens.")
        if self.max_workers <= 0:
            self.max_workers = os.cpu_count() or 4


class BatchProgress(BaseModel):
    """Progress snapshot for UI updates."""

    total: int
    completed: int
    failed: int
    remaining: int
    images_per_min: float
    current_image: str = ""
    eta_seconds: float = 0.0


class BatchRunSummary(BaseModel):
    """Persisted output metrics reconstructed from successful state records."""

    total: int = 0
    completed: int = 0
    failed: int = 0
    svg_count: int = 0
    all_objects_count: int = 0
    avg_layers: float = 0.0
    failed_image_paths: list[str] = Field(default_factory=list)
    status_by_image: dict[str, str] = Field(default_factory=dict)
    # Set when the run ended for a reason that is not the images' fault, so
    # a caller can say "a worker kept dying" rather than "N images failed".
    stop_reason: str = ""


def _process_single(
    image_path: str,
    config_dict: dict,
) -> PipelineResult:
    """Worker function -- runs in a separate process.

    Rebuilds model clients from scratch in each worker process (model weights
    cannot be shared across process boundaries).
    """
    labels = config_dict.get("labels_by_image", {}).get(
        image_path, config_dict.get("confirmed_labels")
    )
    # Checked before a worker builds its models: with an empty list the
    # interrogator reports "user-confirmed labels" and returns none of them,
    # and the run goes on to write an unlabelled all-objects file.
    if not labels:
        raise ValueError(
            f"No labels were confirmed for {Path(image_path).name}, so there is "
            "nothing to separate. Interrogate the batch, or confirm a label."
        )
    orchestrator = _worker_orchestrator(json.dumps(config_dict, sort_keys=True))
    selections = config_dict.get("selections_by_image", {}).get(image_path, {})
    orchestrator.set_confirmed_selections(selections)
    result = orchestrator.process(image_path, labels)
    # Measured in the worker, because the worker is where the memory is.
    # After it dies this is the only evidence of how large it had grown.
    result.worker_peak_rss_mb = peak_resident_mb()
    logger.info(
        "%s finished in a worker holding %.0f MB",
        Path(image_path).name, result.worker_peak_rss_mb,
    )
    return result


@functools.lru_cache(maxsize=1)
def _worker_orchestrator(config_json: str) -> Orchestrator:
    """Keep model weights resident for successive images in this worker."""
    config = BatchConfig.model_validate_json(config_json)

    # Build prefs-like dict from BatchConfig for the factory
    prefs_from_config: dict = {
        **config.model_dump(),
        "vlm_backend": config.vlm_backend,
        "ollama_url": config.ollama_url,
        "ollama_model": config.ollama_model,
        "llamacpp_url": config.llamacpp_url,
        "llamacpp_model": config.llamacpp_model,
        "preferred_fallback_vlm": config.fallback_vlms[0] if config.fallback_vlms else "gemma4:e4b",
        "preferred_text_reasoner": config.text_reasoner_model,
        "interrogation_profile": config.interrogation_profile,
        "interrogation_fallback_mode": config.fallback_mode,
        "enable_tiled_fallback": config.enable_tiled_fallback,
        "max_aliases_per_object": config.max_aliases_per_object,
        "vtracer_corner_threshold": config.corner_threshold,
        "vtracer_speckle": config.speckle,
        "vtracer_length_threshold": config.length_threshold,
    }

    caps = build_capabilities(
        prefs_from_config,
        corner_threshold=config.corner_threshold,
        length_threshold=config.length_threshold,
        filter_speckle=config.speckle,
        knowledge_pack_path=config.guide_path,
        interrogation_overrides={
            "preferred_vlm": config.preferred_vlm,
            "selection_request": config.selection_request,
        },
    )
    return Orchestrator(
        capabilities=caps,
        quality=config.quality_profile,
        output_dir=Path(config.output_dir) / config.batch_id,
        output_mode=config.output_mode,
        bilateral_d=config.bilateral_d,
        box_threshold=config.box_threshold,
        text_threshold=config.text_threshold,
        knowledge_pack=build_knowledge_pack(config.guide_path),
    )


def _new_pool(workers: int) -> ProcessPoolExecutor:
    """A pool whose workers go away with this process, models included."""
    return ProcessPoolExecutor(max_workers=workers, initializer=shutdown.install)


class BatchRunner:
    """ProcessPoolExecutor batch coordinator.

    Manages parallel processing of images with state persistence.
    """

    # How many times a pool may be rebuilt without a single image finishing
    # in between. A one-off death recovers long before this; a pool that
    # cannot get anywhere stops instead of rebuilding for ever.
    MAX_FRUITLESS_REBUILDS = 3

    def __init__(
        self,
        config: BatchConfig,
        progress_callback: Callable[[BatchProgress], None] | None = None,
        completion_callback: Callable[[BatchProgress], None] | None = None,
        job_callback: Callable[[str, str, JobStatus], None] | None = None,
    ) -> None:
        self._config = config
        self._progress_cb = progress_callback
        self._completion_cb = completion_callback
        self._job_cb = job_callback

        batch_dir = Path(config.output_dir) / config.batch_id
        batch_dir.mkdir(parents=True, exist_ok=True)
        self._state = StateManager(batch_dir / "state.db")

        self._image_paths: list[Path] = []
        self._image_ids: dict[str, str] = {}
        self._start_time: float = 0.0
        # What was already finished when this run began: a resume must not
        # count a previous attempt's pages as work it did.
        self._done_before_run = 0
        self._executor: ProcessPoolExecutor | None = None
        self._futures: dict[str, Future] = {}
        self._running = False
        # A worker death breaks the whole pool: every future still queued
        # raises at once. The callback only raises this flag -- rebuilding
        # from there means calling shutdown() on the executor whose callback
        # thread is running, which waits for itself.
        self._pool_died = threading.Event()
        self._recovered = threading.Event()
        self._recovered.set()
        self._supervisor: threading.Thread | None = None
        self._pool_workers = 1
        self._pool_generation = 0
        self._submission_order: list[str] = []
        self._completed_this_generation = 0
        self._last_worker_rss_mb: float | None = None
        self._fruitless_rebuilds = 0
        self._stop_reason = ""
        self._closed_summary: BatchRunSummary | None = None

    def discover_images(self) -> list[Path]:
        """Scan input folder for supported image files."""
        folder = Path(self._config.input_folder)
        extensions = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}
        if self._config.input_images is not None:
            if not self._config.input_images:
                raise ValueError(
                    "This batch was frozen to no images. Triage kept none of them, "
                    "which is not the same as keeping all of them."
                )
            self._image_paths = [Path(path) for path in self._config.input_images]
            invalid = [
                path
                for path in self._image_paths
                if not path.is_file() or path.suffix.lower() not in extensions
            ]
            if invalid:
                raise ValueError(
                    "Frozen batch inputs are missing or are no longer supported images."
                )
        else:
            self._image_paths = sorted(
                p for p in folder.iterdir()
                if p.suffix.lower() in extensions and p.is_file()
            )
        logger.info("Discovered %d images in %s", len(self._image_paths), folder)

        stem_counts: dict[str, int] = {}
        for image_path in self._image_paths:
            stem_counts[image_path.stem] = stem_counts.get(image_path.stem, 0) + 1

        # Initialise state records for new images
        for img_path in self._image_paths:
            image_id = self._state_id_for(img_path, stem_counts)
            self._image_ids[str(img_path)] = image_id
            if self._state.get(image_id) is None:
                self._state.put(
                    image_id,
                    JobRecord(
                        image_path=str(img_path),
                        labels=list(self._config.labels_by_image.get(str(img_path), [])),
                    ),
                )
        return self._image_paths

    def _state_id_for(self, image_path: Path, stem_counts: dict[str, int]) -> str:
        """Keep legacy simple IDs unless same-stem source files need separation."""
        if stem_counts[image_path.stem] == 1:
            return image_path.stem
        digest = hashlib.sha256(str(image_path).encode("utf-8")).hexdigest()[:10]
        return f"{image_path.stem}-{digest}"

    def start(self) -> None:
        """Launch batch processing with ProcessPoolExecutor."""
        if not self._image_paths:
            self.discover_images()

        self._running = True
        self._start_time = time.time()
        counts = self._state.count_by_status()
        self._done_before_run = (
            counts.get(JobStatus.COMPLETE, 0)
            + counts.get(JobStatus.FAILED, 0)
            + counts.get(JobStatus.SKIPPED, 0)
        )
        config_dict = self._config.model_dump()

        # The model stages share one GPU; parallel model replicas multiply
        # memory and contend for Metal. Reuse one warm worker on this path.
        workers = 1 if sys.platform == "darwin" or self._config.vlm_backend == "local" else self._config.max_workers
        self._pool_workers = workers
        self._executor = _new_pool(workers)

        for img_path in self._image_paths:
            image_id = self._image_ids[str(img_path)]
            record = self._state.get(image_id)
            if record and record.status in (JobStatus.COMPLETE, JobStatus.SKIPPED):
                continue

            self._state.update_status(image_id, JobStatus.MASKING)
            self._emit_job(image_id, str(img_path), JobStatus.MASKING)
            future = self._executor.submit(
                _process_single, str(img_path), config_dict
            )
            self._futures[image_id] = future
            self._submission_order.append(image_id)

        logger.info(
            "Batch started: %d images, %d workers",
            len(self._futures),
            workers,
        )

        # Callbacks are attached only once every future is tracked. A job that
        # finishes while the loop is still submitting would otherwise fire
        # _on_complete against a half-filled _futures -- clearing the last
        # entry and reporting the whole batch finished before it had started.
        submitted_any = bool(self._futures)
        for image_id, future in list(self._futures.items()):
            future.add_done_callback(
                functools.partial(self._on_complete, image_id, self._pool_generation)
            )

        if submitted_any and self._supervisor is None:
            self._supervisor = threading.Thread(
                target=self._supervise, name="batch-pool-supervisor", daemon=True
            )
            self._supervisor.start()

        if not submitted_any:
            self._running = False
            progress = self._get_progress()
            if self._progress_cb:
                self._progress_cb(progress)
            if self._completion_cb:
                self._completion_cb(progress)

    def _on_complete(self, image_id: str, generation: int, future: Future) -> None:
        """Handle completion of a single image.

        Runs on the executor's own callback thread, so it must never block
        and never tear the executor down.
        """
        # A future from a pool that has already died and been replaced: the
        # echo of one death, not news about this image.
        if generation != self._pool_generation:
            return
        # Left as it stands in the state, for a resume to pick up.
        if shutdown.leaving.is_set():
            return
        try:
            result = future.result()
            # Kept for both outcomes: a run that errored late can still have
            # said something useful about what it managed first.
            warnings = [str(warning) for warning in getattr(result, "warnings", [])]
            record = self._state.get(image_id)
            if result.error:
                if record:
                    self._state.put(image_id, record.model_copy(update={
                        "status": JobStatus.FAILED,
                        "error": result.error,
                        "warnings": warnings,
                    }))
                else:
                    self._state.update_status(
                        image_id, JobStatus.FAILED, error=result.error
                    )
            elif record:
                updated = record.model_copy(
                    update={
                        "status": JobStatus.COMPLETE,
                        "output_svg": result.svg_path,
                        "output_tiff": result.tiff_path,
                        "output_all_objects_tiff": result.all_objects_tiff_path,
                        "layer_count": len(result.layers),
                        "warnings": warnings,
                    }
                )
                self._state.put(image_id, updated)
        except BrokenProcessPool:
            # The worker died and took the pool with it. Every future still
            # queued raises this, so it says nothing about THIS image. Raise
            # the flag and return at once: the supervisor rebuilds, on a
            # thread this executor does not own.
            self._recovered.clear()
            self._pool_died.set()
            return
        except Exception as exc:
            self._state.update_status(
                image_id, JobStatus.FAILED, error=str(exc)
            )
            logger.exception("Image %s failed: %s", image_id, exc)
        else:
            self._completed_this_generation += 1
            reported = getattr(result, "worker_peak_rss_mb", None)
            if reported:
                self._last_worker_rss_mb = reported

        self._futures.pop(image_id, None)

        record = self._state.get(image_id)
        if record is not None:
            self._emit_job(image_id, record.image_path, record.status)

        progress = self._get_progress()
        if self._progress_cb:
            self._progress_cb(progress)

        if not self._futures:
            self._running = False
            if self._completion_cb:
                self._completion_cb(progress)

    def _supervise(self) -> None:
        """Rebuild a broken pool, on a thread the executor does not own.

        #28 did this inside the completion callback. `shutdown()` there
        waits for the machinery that is running the callback, so the run
        sat at 0% CPU for 65 minutes with 34 pages to go.
        """
        while self._running:
            if not self._pool_died.wait(timeout=0.2):
                continue
            self._pool_died.clear()
            try:
                self._rebuild_after_pool_death()
            except Exception:
                logger.exception("Could not rebuild the pool after a worker died")
                self._running = False
            finally:
                self._recovered.set()

    def wait_for_recovery(self, timeout: float = 30.0) -> bool:
        """Block until any in-progress pool rebuild has finished."""
        return self._recovered.wait(timeout=timeout)

    def _rebuild_after_pool_death(self) -> None:
        """Lose the page that was running; give the rest of the queue a new pool."""
        self._pool_generation += 1
        outstanding = list(self._futures)
        self._futures.clear()

        # With one worker -- what macOS and the local VLM backend force --
        # the page in flight is the earliest submitted one not yet finished.
        # With more, this names one of the several that were running: the
        # executor cannot tell them apart either, and charging one page is
        # far closer than charging the whole queue.
        victim = next(
            (image_id for image_id in self._submission_order if image_id in outstanding),
            None,
        )
        if victim is not None:
            outstanding.remove(victim)
            footprint = (
                f"it was holding {self._last_worker_rss_mb:.0f} MB after "
                f"{self._completed_this_generation} images"
                if self._last_worker_rss_mb
                else "its size is not known: no image finished in it"
            )
            self._state.update_status(
                victim,
                JobStatus.FAILED,
                error=(
                    "The worker processing this image died, which stopped the "
                    f"pool; {footprint}. Other images were not affected."
                ),
            )
            record = self._state.get(victim)
            if record is not None:
                self._emit_job(victim, record.image_path, JobStatus.FAILED)
            logger.error("Worker died on %s; rebuilding the pool", victim)

        if self._completed_this_generation == 0:
            self._fruitless_rebuilds += 1
        else:
            self._fruitless_rebuilds = 0
        self._completed_this_generation = 0
        self._last_worker_rss_mb = None

        if not outstanding or self._fruitless_rebuilds >= self.MAX_FRUITLESS_REBUILDS:
            self._stop_reason = (
                f"A worker died {self._fruitless_rebuilds} times without finishing "
                f"an image, so the run stopped with {len(outstanding)} images "
                "unattempted."
            ) if outstanding else "A worker died on the last image in the queue."
            if outstanding:
                logger.error("%s", self._stop_reason)
            self._running = False
            progress = self._get_progress()
            if self._progress_cb:
                self._progress_cb(progress)
            if self._completion_cb:
                self._completion_cb(progress)
            return

        self._stop_reason = ""
        old_executor, self._executor = self._executor, None
        if old_executor is not None:
            old_executor.shutdown(wait=False)
        self._executor = _new_pool(self._pool_workers)
        config_dict = self._config.model_dump()
        for image_id in self._submission_order:
            if image_id not in outstanding:
                continue
            record = self._state.get(image_id)
            if record is None:
                continue
            self._futures[image_id] = self._executor.submit(
                _process_single, record.image_path, config_dict
            )
        for image_id, future in list(self._futures.items()):
            future.add_done_callback(
                functools.partial(self._on_complete, image_id, self._pool_generation)
            )
        logger.info("Pool rebuilt; %d images requeued", len(self._futures))

    def _emit_job(self, image_id: str, image_path: str, status: JobStatus) -> None:
        if self._job_cb is None:
            return
        try:
            self._job_cb(image_id, image_path, status)
        except Exception:
            logger.exception("Batch job callback failed for %s", image_id)

    def _get_progress(self) -> BatchProgress:
        counts = self._state.count_by_status()
        total = len(self._image_paths)
        completed = counts.get(JobStatus.COMPLETE, 0)
        failed = counts.get(JobStatus.FAILED, 0)
        done = completed + failed + counts.get(JobStatus.SKIPPED, 0)
        remaining = total - done

        # Rate this run's own work, not the work it inherited. A resume
        # counts every page a previous attempt finished as done the moment
        # it starts; dividing all of them by the seconds since start made
        # the 178-page resume report 8.9 pages/min and 8 minutes left while
        # it was really doing 2.15 pages/min with 34 minutes to go.
        progressed = max(0, done - self._done_before_run)
        elapsed = time.time() - self._start_time
        rate = progressed / elapsed * 60 if elapsed > 0 else 0.0
        # No estimate until this run has finished something. A number
        # derived from no measurement is worse than no number.
        eta = remaining / (rate / 60) if rate > 0 else 0.0

        return BatchProgress(
            total=total,
            completed=completed,
            failed=failed,
            remaining=remaining,
            images_per_min=round(rate, 1),
            eta_seconds=round(eta, 1),
        )

    def stop(self) -> None:
        """Stop batch processing gracefully.

        Cancels what has not started and returns immediately, so a UI stays
        responsive. Work already running in a worker is NOT waited for --
        close() does that.
        """
        self._running = False
        if self._executor:
            self._executor.shutdown(wait=False, cancel_futures=True)
            logger.info("Batch stopped")

    def close(self) -> None:
        """Shut down the executor and close the state store, in that order.

        WAITS for in-flight work before closing the store. A future that is
        already running is not cancelled by stop(), and when it finishes
        concurrent.futures invokes its done-callback from the executor's own
        thread -- that callback writes the job's final status through this
        shared SQLite connection. Closing the connection first made every
        such write raise sqlite3.ProgrammingError, which Future's callback
        machinery logs and SWALLOWS: the image kept whatever status it had
        mid-flight, so a later resume treated finished work as pending and
        summary() undercounted it.
        """
        self.stop()
        if self._executor:
            self._executor.shutdown(wait=True)
        # Taken before the store shuts: reading the result of a finished run
        # is the ordinary next thing to do, and the records are only in the
        # database this is about to close.
        self._closed_summary = self.summary()
        self._state.close()

    def summary(self) -> BatchRunSummary:
        """Reconstruct output metrics and failed paths from durable state."""
        if self._closed_summary is not None:
            return self._closed_summary
        records = self._state.all_records()
        completed_records = [
            record for record in records.values() if record.status == JobStatus.COMPLETE
        ]
        failed_records = [
            record for record in records.values() if record.status == JobStatus.FAILED
        ]
        total_layers = sum(record.layer_count for record in completed_records)
        return BatchRunSummary(
            total=len(records),
            completed=len(completed_records),
            failed=len(failed_records),
            svg_count=sum(record.output_svg is not None for record in completed_records),
            all_objects_count=sum(
                record.output_all_objects_tiff is not None
                for record in completed_records
            ),
            avg_layers=(total_layers / len(completed_records)) if completed_records else 0.0,
            failed_image_paths=sorted(record.image_path for record in failed_records),
            status_by_image={
                record.image_path: record.status.value for record in records.values()
            },
            stop_reason=self._stop_reason,
        )

    @property
    def is_running(self) -> bool:
        return self._running
