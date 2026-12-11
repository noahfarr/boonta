import os
import subprocess
import time


def main():
    deadline = time.monotonic() + float(os.environ["BOONTA_EPISODE_SECONDS"])
    subprocess.run(
        ["tmux", "-f", "/dev/null", "new-session", "-d", "-s", "agent", "-x", "120", "-y", "40",
         "/bin/bash --noprofile --norc"],
        check=True, timeout=5,
    )
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            os._exit(124)
        time.sleep(min(remaining, 1))


if __name__ == "__main__":
    main()
