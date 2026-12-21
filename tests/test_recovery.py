"""Exercise real process boundaries without connecting to external services."""

import asyncio
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from leadintel.schemas import CompanyResult
from leadintel.storage import Store, atomic, output_lock


def invoke(folder, code):
    env = dict(
        os.environ,
        OUTPUT_DIRECTORY=str(folder),
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
    )
    return subprocess.run(
        [sys.executable, "-c", code, "--domains", "one.org", "--resume", "--crawl-only"],
        env=env,
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=25,
    )


CLI = "from leadintel.cli import main; main()"


def test_concurrent_process_and_crash_recovery(tmp_path):
    with output_lock(tmp_path):
        result = invoke(tmp_path, CLI)
        assert result.returncode == 2 and "directory in use" in result.stdout
        assert not (tmp_path / "output.json").exists()

    result = invoke(
        tmp_path,
        """
from leadintel.storage import output_lock, atomic, Path
import os
with output_lock(Path.cwd()):
    atomic(Path("output.json"), [{"domain": "one.org", "status": "crawl_only"}])
    os._exit(17)
""",
    )
    assert result.returncode == 17
    assert not (tmp_path / "execution_report.json").exists()
    result = invoke(tmp_path, CLI)
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / "execution_report.json").read_bytes())
    assert report["resumed"] == report["completed"] == 1


def test_interrupt_cli_after_checkpoint(tmp_path):
    result = invoke(
        tmp_path,
        """
import signal, asyncio
from leadintel import cli
async def interrupt(urls, cfg, store, progress):
    await store.save_output(cli.CompanyResult(domain="one.org", status="crawl_only"))
    signal.raise_signal(signal.SIGINT)
    await asyncio.sleep(0.1)
cli.run_batch = interrupt
cli.main()
""",
    )
    assert result.returncode == 130, (result.returncode, result.stderr)
    assert "--resume" in result.stdout
    assert Store(tmp_path, ["one.org"], True).resumed == 1


@pytest.mark.parametrize(
    "rows",
    [
        [{"domain": "one.org"}] * 2,
        [{"domain": "one.org", "status": "success"}],
        [{"domain": "one.org", "company_name": "Uncited"}],
        [{"domain": "one.org", "products_and_services": ["Uncited"]}],
    ],
)
def test_inconsistent_checkpoint_is_rejected(tmp_path, rows):
    atomic(tmp_path / "output.json", rows)
    with pytest.raises(OSError):
        Store(tmp_path, ["one.org"], True)


async def test_cancellation_holds_lock_until_writer_exits(tmp_path, monkeypatch):
    store = Store(tmp_path, ["one.org"], False)
    entered = threading.Event()
    release = threading.Event()
    write = store._write

    def slow_write():
        entered.set()
        assert release.wait(5)
        write()

    monkeypatch.setattr(store, "_write", slow_write)
    pending = asyncio.create_task(store.save_output(CompanyResult(domain="one.org")))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        pending.cancel()
        await asyncio.sleep(0.02)
        assert store.lock.locked()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert Store(tmp_path, ["one.org"], True).resumed == 1
