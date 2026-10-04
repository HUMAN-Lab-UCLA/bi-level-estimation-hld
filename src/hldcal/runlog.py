"""Run directory: a timestamped log, an atomically rewritten run.json and the accepted iterates."""
from __future__ import annotations

import json
import logging
import os
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("hldcal")


class _Formatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return f"[{time.strftime('%H:%M:%S', time.localtime(record.created))}] {record.getMessage()}"


def setup_console(level: int = logging.INFO) -> None:
    """Print the package log on stdout (the CLI calls this; library use stays silent by default)."""
    if not any(getattr(h, "_hldcal_console", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_Formatter())
        handler._hldcal_console = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.setLevel(level)


def peak_rss_gib() -> float:
    """Peak resident set size of this process so far in GiB: everything it did, instance building included
    (ru_maxrss is KiB on Linux, bytes on macOS)."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / (1024**3 if sys.platform == "darwin" else 1024**2)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return value.name
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=_json_default))
    os.replace(tmp, path)


RUN_FILES = ("run.json", "run.log", "iterates")


class RunRecorder:
    """Owns one output directory: run.log, run.json and iterates/it<k>.npz.

    A directory that already holds a run (run.json or iterates/) is refused (FileExistsError) unless overwrite is
    set, which first removes the old run files (other files in the directory are kept). A run.log left alone by a
    run that failed before its first record is replaced.
    """

    def __init__(self, out_dir: str | Path, *, console: bool = False, overwrite: bool = False) -> None:
        self.out = Path(out_dir)
        found = [name for name in RUN_FILES if (self.out / name).exists()]
        if not overwrite and any(name != "run.log" for name in found):
            raise FileExistsError(f"{self.out} already holds a run ({', '.join(found)}): choose another output "
                                  "directory or pass --overwrite to replace it")
        for name in found:
            path = self.out / name
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
        self.out.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, Any] = {}
        self._handler = logging.FileHandler(self.out / "run.log", mode="w")
        self._handler.setFormatter(_Formatter())
        logger.addHandler(self._handler)
        if logger.level == logging.NOTSET or logger.level > logging.INFO:
            logger.setLevel(logging.INFO)
        if console:
            setup_console()

    def log(self, message: str) -> None:
        logger.info(message)

    def update(self, **values: Any) -> None:
        self.data.update(values)
        self.save()

    def save(self) -> None:
        write_json(self.out / "run.json", self.data)

    def save_iterate(self, k: int, z: np.ndarray, s: np.ndarray) -> Path:
        """iterates/it<k>.npz with z and the log scales s."""
        path = self.out / "iterates" / f"it{k}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"it{k}.npz.tmp")  # a name the it*.npz readers never match
        with open(tmp, "wb") as fh:
            np.savez(fh, z=np.asarray(z, float), s=np.asarray(s, float))
        os.replace(tmp, path)
        return path

    def close(self) -> None:
        logger.removeHandler(self._handler)
        self._handler.close()

    def __enter__(self) -> "RunRecorder":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
