import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import jax

from boonta.environments.terminal import Terminal
from hangar.scripts.terminal import load_task


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=15)


def details(container):
    result = docker("inspect", container)
    if result.returncode:
        if "no such" in result.stderr.lower():
            return None
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)[0]


def wait_for(predicate, seconds=15):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.1)
    raise AssertionError("Validation deadline exceeded")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs/terminal_validation/report.json"))
    args = parser.parse_args()
    task_path = Path(__file__).resolve().parents[1] / "tasks/terminal/find_value.json"
    task = load_task(task_path)
    checks = {}

    def passed(name, value=True):
        checks[name] = value
        print("PASS", name, flush=True)

    env = Terminal(task, episode_seconds=60)
    state = None
    try:
        state, timestep = env.init(jax.random.key(0))
        container = env.sessions[int(state.handle)].container
        config = details(container)
        host = config["HostConfig"]
        assert config["Config"]["User"] == "1000:1000"
        assert host["ReadonlyRootfs"] and host["NetworkMode"] == "none"
        assert "ALL" in host["CapDrop"] and "no-new-privileges" in host["SecurityOpt"]
        assert host["Memory"] == 512 * 1024**2 and host["PidsLimit"] == 128
        assert host["NanoCpus"] == 1_000_000_000 and host["LogConfig"]["Type"] == "none"
        assert all(mount["Type"] == "tmpfs" for mount in config["Mounts"])
        passed("docker_isolation_configuration")
        probe = '''import os,pathlib,socket,json
assert os.getuid()==1000
assert not pathlib.Path('/var/run/docker.sock').exists()
assert not pathlib.Path('/home/farr').exists()
status=pathlib.Path('/proc/self/status').read_text()
fields=dict(line.split(':',1) for line in status.splitlines() if ':' in line)
assert int(fields['CapEff'].strip(),16)==0
assert fields['NoNewPrivs'].strip()=='1'
try:
 pathlib.Path('/etc/boonta-write-probe').write_text('blocked')
except OSError:
 pass
else:
 raise AssertionError('Root filesystem was writable')
sock=socket.socket()
sock.settimeout(0.5)
try:
 sock.connect(('198.51.100.1',443))
except OSError:
 pass
else:
 raise AssertionError('External network connection succeeded')
finally:
 sock.close()
for name,expected in [('memory.max','536870912'),('pids.max','128')]:
 assert pathlib.Path('/sys/fs/cgroup',name).read_text().strip()==expected
print('filesystem, identity, privileges, network and cgroups checked')
'''
        result = docker("exec", container, "/usr/local/bin/python", "-I", "-c", probe)
        assert result.returncode == 0, result.stderr
        passed("runtime_filesystem_privileges_network_and_cgroups")
        state, timestep = env.step(jax.random.key(1), state, env.encode_action("not JSON"))
        assert bool(timestep.info["invalid_action"]) and not bool(timestep.done)
        passed("invalid_action_rejected")
        state, timestep = env.step(jax.random.key(2), state, env.encode_action({
            "commands": [{"keystrokes": "mkdir nested; cd nested; export BOONTA_VALUE=47\n", "duration": 0.2}],
        }))
        state, timestep = env.step(jax.random.key(3), state, env.encode_action({
            "commands": [{"keystrokes": "printf '%s\\n' \"$BOONTA_VALUE\" > ../answer.txt\n", "duration": 0.2}],
            "task_complete": True,
        }))
        assert float(timestep.reward) == 1 and bool(timestep.info["success"])
        passed("persistent_shell_and_independent_success_verifier")
        env.close(state)
        jax.effects_barrier()
        state = None
        assert details(container) is None
        passed("explicit_cleanup")
    finally:
        if state is not None:
            env.close(state)
            jax.effects_barrier()
        env.shutdown()

    env = Terminal(task, episode_seconds=5)
    try:
        handle, _ = env._open(1)
        container = env.sessions[int(handle)].container
        wait_for(lambda: details(container) is None, seconds=10)
        result = env._advance(handle, env.encode_action({}), 2)
        assert bool(result[4]) and bool(result[-1]["deadline_expired"]) and result[2] == 0
        passed("idle_deadline_removes_container_without_steps")
    finally:
        env.shutdown()

    env = Terminal(task, episode_seconds=5)
    try:
        handle, _ = env._open(1)
        session = env.sessions[int(handle)]
        session.watchdog.kill()
        session.watchdog.wait(timeout=5)
        wait_for(lambda: not details(session.container)["State"]["Running"], seconds=10)
        assert details(session.container)["State"]["ExitCode"] == 124
        passed("container_deadline_stops_processes_if_host_watchdog_dies")
    finally:
        env.shutdown()

    env = Terminal(task, episode_seconds=30, auto_reset=True)
    try:
        handle, _ = env._open(1)
        old_container = env.sessions[int(handle)].container
        result = env._advance(handle, env.encode_action({"task_complete": True}), 2)
        assert result[2] == 0 and bool(result[3])
        assert int(result[0]) != int(handle) and details(old_container) is None
        passed("false_completion_and_same_step_reset")
    finally:
        env.shutdown()

    child = None
    container = None
    with tempfile.TemporaryDirectory() as directory:
        record = Path(directory) / "child.json"
        program = '''import json,sys,time
from pathlib import Path
from boonta.environments.terminal import Terminal
from hangar.scripts.terminal import load_task
env=Terminal(load_task(sys.argv[1]),episode_seconds=60)
handle,_=env._open(1)
session=env.sessions[int(handle)]
Path(sys.argv[2]).write_text(json.dumps({'container':session.container}))
time.sleep(60)
'''
        try:
            child = subprocess.Popen(
                [sys.executable, "-c", program, str(task_path), str(record)],
                env={**os.environ, "JAX_PLATFORMS": "cpu"}, start_new_session=True,
            )
            wait_for(record.exists, seconds=15)
            container = json.loads(record.read_text())["container"]
            child.send_signal(signal.SIGKILL)
            child.wait(timeout=5)
            wait_for(lambda: details(container) is None, seconds=10)
            passed("driver_sigkill_triggers_independent_cleanup")
        finally:
            if child is not None and child.poll() is None:
                child.kill()
                child.wait(timeout=5)
            if container is not None and details(container) is not None:
                docker("rm", "--force", container)

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "image_id": json.loads(docker("image", "inspect", "boonta-terminal:latest").stdout)[0]["Id"],
        "docker_security_options": json.loads(docker("info", "--format", "{{json .SecurityOptions}}").stdout),
        "checks": checks,
        "scope": "Trusted probes of configured isolation and cleanup. No model-generated actions or container escape exploits were run.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Report", args.output, flush=True)


if __name__ == "__main__":
    main()
