import json
import select
import subprocess
import sys
import time


def inspect(runtime, container):
    result = subprocess.run(
        [runtime, "inspect", container], capture_output=True, timeout=5,
    )
    if result.returncode:
        if b"no such" in result.stderr.lower():
            return None
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    return json.loads(result.stdout)[0]


def main():
    config = json.loads(sys.stdin.buffer.readline(16384))
    runtime, container = config["runtime"], config["container"]
    details = inspect(runtime, container)
    if details is None:
        raise RuntimeError("Episode container disappeared before watchdog startup")
    labels = details["Config"].get("Labels") or {}
    if labels.get("boonta.terminal.lease") != config["lease"]:
        raise RuntimeError("Refusing to watch a container with a different lease")
    container = details["Id"]
    print("ready", flush=True)
    while True:
        remaining = config["deadline"] - time.monotonic()
        if remaining <= 0:
            reason = "deadline"
            break
        readable, _, _ = select.select([sys.stdin.buffer], [], [], min(remaining, 1))
        if readable and not sys.stdin.buffer.read(1):
            reason = "driver disconnected"
            break
    print(f"Removing {container} after {reason}", file=sys.stderr, flush=True)
    for attempt in range(12):
        try:
            result = subprocess.run(
                [runtime, "rm", "--force", container], capture_output=True, timeout=5,
            )
            if result.returncode == 0 or b"no such" in result.stderr.lower():
                return
            print(result.stderr.decode("utf-8", errors="replace"), file=sys.stderr, flush=True)
        except (OSError, subprocess.TimeoutExpired) as error:
            print(str(error), file=sys.stderr, flush=True)
        time.sleep(1)
    raise RuntimeError("Unable to remove episode container after repeated cleanup attempts")


if __name__ == "__main__":
    main()
