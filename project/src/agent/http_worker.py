"""Private one-shot HTTP worker. All inputs stay in memory; stderr stays empty."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agent.llm_client import ConnectionFailure, Secrets, _http_once


def main():
    try:
        args = json.loads(sys.stdin.buffer.read())
        secrets = Secrets({"API_KEY": args["headers"].get("Authorization", "").removeprefix("Bearer ")})
        raw = _http_once(**args, secrets=secrets)
        sys.stdout.buffer.write(raw)
        return 0
    except ConnectionFailure as exc:
        sys.stdout.buffer.write(str(exc).encode("utf-8"))
        return 1
    except Exception:
        sys.stdout.buffer.write(b"Network connection failed; details suppressed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
