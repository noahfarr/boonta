import time

import jax
import numpy as np


class SystemMonitor:
    def __init__(self, interval: float = 1.0):
        import psutil
        import pynvml

        self.psutil, self.pynvml = psutil, pynvml
        self.compilation_time = 0.0
        self.reported_compilation_time = 0.0
        self.process = psutil.Process()
        self.interval = interval
        self.time = time.monotonic()
        self.work = 0.0
        self.num_steps = 0
        jax.monitoring.register_event_duration_secs_listener(self.record_compilation)
        try:
            pynvml.nvmlInit()
            self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        except pynvml.NVMLError:
            self.gpu = None
        self.device = jax.local_devices()[0]

    def start(self):
        self.mark = time.monotonic()

    def stop(self, num_steps: int = 0):
        self.work += time.monotonic() - self.mark
        self.num_steps += num_steps

    def due(self) -> bool:
        return time.monotonic() >= self.time + self.interval

    def record_compilation(self, event: str, duration: float, **kwargs) -> None:
        if event.startswith("/jax/core/compile/"):
            self.compilation_time += duration

    def metrics(self) -> dict[str, np.ndarray]:
        now = time.monotonic()
        memory_stats = self.device.memory_stats() or {}
        compiling = self.compilation_time - self.reported_compilation_time
        data = {
            "monitor/compilation_time": self.compilation_time,
            "monitor/SPS": self.num_steps / max(now - self.time - compiling, 1e-9),
            "monitor/overhead": max(now - self.time - self.work, 0.0),
            "cpu/utilization": self.psutil.cpu_percent() / 100,
            "cpu/memory_consumption": self.process.memory_info().rss / 2**30,
            "gpu/memory_consumption": memory_stats.get("bytes_in_use", 0) / 2**30,
        }
        if self.gpu is not None:
            data["gpu/utilization"] = (
                self.pynvml.nvmlDeviceGetUtilizationRates(self.gpu).gpu / 100
            )
            data["gpu/power_consumption"] = (
                self.pynvml.nvmlDeviceGetPowerUsage(self.gpu) / 1000
            )
        self.time, self.work, self.num_steps = now, 0.0, 0
        self.reported_compilation_time = self.compilation_time
        return {k: np.full((1, 1), v) for k, v in data.items()}
