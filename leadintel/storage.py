"""Single writer for ordered, restartable domain results and a derived report."""

import asyncio
import errno
import json
import os
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from pydantic import TypeAdapter

from .schemas import CompanyResult
from .scoring import missing
from .usage import total


@contextmanager
def output_lock(folder: Path):
    """Hold an OS lock from checkpoint load through the last report replacement."""
    folder.mkdir(parents=True, exist_ok=True)
    # Closing releases the lock, even after process termination. Keep the inode
    # in place so a third writer cannot lock a different file at the same path.
    with (folder / ".leadintel.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise
            raise OSError("Output directory in use. Choose another OUTPUT_DIRECTORY.") from exc
        yield


def validate_checkpoint(rows: list[CompanyResult]) -> None:
    if len({r.domain for r in rows}) != len(rows):
        raise OSError("Duplicate domain in checkpoint")
    for r in rows:
        if r.status == "success" and (r.errors or missing(r) - {"profiles"}):
            raise OSError("Incomplete success row in checkpoint")
        for field in ("company_name", "company_overview", "target_audience", "industry"):
            if getattr(r, field) and not r.evidence.get(field):
                raise OSError("Uncited claim in checkpoint")
        if any(not r.evidence.get("product/" + v) for v in r.products_and_services):
            raise OSError("Uncited product in checkpoint")
        for person in r.leadership:
            proof = person.linkedin_evidence
            if not person.evidence or bool(person.linkedin_url) != bool(proof):
                raise OSError("Missing leadership evidence in checkpoint")
            refs = person.evidence + ([proof] if proof else [])
            if any(r.sources[c.source_id].url not in person.source_urls for c in refs):
                raise OSError("Inconsistent leadership citations in checkpoint")
            if proof:
                src = r.sources[proof.source_id]
                if src.source_type == "search_result" and src.url != person.linkedin_url:
                    raise OSError("Mismatched profile in checkpoint")


def atomic(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        temp = Path(f.name)
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        except OSError:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def report(results: list[CompanyResult], requested: int, seconds: float, resumed: int) -> dict:
    counts = Counter(r.status for r in results)
    metrics = [r.execution_metrics for r in results]
    requests = [req for m in metrics for req in m.requests]
    return {
        "total_domains_requested": requested,
        "completed": len(results),
        "resumed": resumed,
        **{
            s + "_domains": counts[s]
            for s in ("success", "partial", "failed", "blocked", "crawl_only")
        },
        **{
            "total_" + field: sum(getattr(m, field) for m in metrics)
            for field in (
                "pages_scraped",
                "input_tokens",
                "output_tokens",
                "search_requests",
                "directory_requests",
            )
        },
        "total_tokens": sum(m.total_tokens for m in metrics),
        "estimated_llm_cost_usd": total(
            [r.estimated_cost_usd for r in requests if r.provider == "groq"]
        ),
        "estimated_search_cost_usd": total(
            [r.estimated_cost_usd for r in requests if r.provider == "tavily"]
        ),
        "estimated_total_cost_usd": total([r.estimated_cost_usd for r in requests]),
        "execution_time_seconds": round(seconds, 3),
        "average_confidence": round(sum(r.confidence_score for r in results) / len(results), 4)
        if results
        else None,
        "failure_summaries": {
            r.domain: r.errors or r.warnings
            for r in results
            if r.errors or r.status in {"failed", "blocked", "partial"}
        },
        "agent_decisions": {r.domain: r.decisions for r in results},
    }


class Store:
    def __init__(self, folder: Path, domains: list[str], resume: bool):
        self.output = folder / "output.json"
        self.report_path = folder / "execution_report.json"
        self.domains = domains
        self.started = time.monotonic()
        self.lock = asyncio.Lock()
        self.done: dict[str, CompanyResult] = {}
        if resume and self.output.exists():
            old = TypeAdapter(list[CompanyResult]).validate_json(self.output.read_bytes())
            validate_checkpoint(old)
            self.done = {r.domain: r for r in old if r.domain in domains}
        self.resumed = len(self.done)

    def ordered(self) -> list[CompanyResult]:
        return [self.done[d] for d in self.domains if d in self.done]

    def _write(self) -> None:
        results = self.ordered()
        atomic(self.output, [r.model_dump(mode="json") for r in results])
        atomic(
            self.report_path,
            report(results, len(self.domains), time.monotonic() - self.started, self.resumed),
        )

    async def save_output(self, r: CompanyResult | None = None) -> None:
        async with self.lock:
            if r is not None:
                self.done[r.domain] = r
            writer = asyncio.create_task(asyncio.to_thread(self._write))
            try:
                await asyncio.shield(writer)
            except asyncio.CancelledError:
                # A worker thread keeps running after its awaiter is cancelled.
                await writer
                raise
