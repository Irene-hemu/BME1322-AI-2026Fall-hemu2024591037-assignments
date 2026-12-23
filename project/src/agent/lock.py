from contextlib import contextmanager
import os
import json
from pathlib import Path

from ..config import load_config
from .llm_client import canonical


@contextmanager
def run_lock(artifact):
    """One audit writer at a time, including independent CLI processes."""
    lock = Path(artifact) / "audit.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                original = lock.read_bytes()
                pid = json.loads(original)["pid"]
                if type(pid) is not int or pid <= 0 or _pid_alive(pid):
                    raise RuntimeError("Audit run lock exists; owner is alive or cannot be verified")
                if lock.read_bytes() == original:
                    lock.unlink()
            except FileNotFoundError:
                continue
            except (ValueError, KeyError):
                raise RuntimeError("Audit run lock exists; invalid owner metadata") from None
    try:
        os.write(descriptor, canonical({"pid": os.getpid()}).encode("utf-8"))
        yield
    finally:
        os.close(descriptor)
        lock.unlink(missing_ok=True)


def _pid_alive(pid):
    if os.name == "nt":
        import subprocess
        try:
            command = (f"try {{ $owner = [System.Diagnostics.Process]::GetProcessById({pid}); "
                       "if ($owner.HasExited) { exit 11 }; exit 10 } "
                       "catch [System.ArgumentException] { exit 11 } catch { exit 12 }")
            result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                capture_output=True, timeout=load_config().model.budget_lock_timeout_sec)
            return result.returncode != 11
        except (OSError, subprocess.TimeoutExpired):
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
