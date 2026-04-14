#!/usr/bin/env python3
"""
iCare AI Edge — Unified Entrypoint
====================================
Quản lý toàn bộ lifecycle của 3 sub-processes:
  1. DeepStream Pipeline (GPU inference)
  2. AI Consumer (Qdrant search + attendance)
  3. Web Dashboard (Flask + RTSP viewer)

Usage:
  python3 src/entrypoint.py

Signals:
  SIGTERM/SIGINT → graceful shutdown tất cả processes
"""

import os
import sys
import time
import signal
import logging
import multiprocessing
from typing import Optional, Dict

# ============================================
# Configuration
# ============================================
MAX_RESTART_ATTEMPTS = 5
RESTART_COOLDOWN = 10          # Seconds between restart attempts
HEALTH_CHECK_INTERVAL = 30     # Seconds between health checks
DEEPSTREAM_WARMUP = 10         # Seconds to wait for DeepStream before starting Consumer
SHUTDOWN_TIMEOUT = 15          # Seconds to wait for graceful shutdown

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# ============================================
# Logging
# ============================================
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("Entrypoint")


# ============================================
# Sub-process Target Functions
# ============================================
def run_deepstream():
    """Run DeepStream Pipeline in isolated process."""
    try:
        from src.modules.deepstream.main import DeepStreamApp
        app = DeepStreamApp()
        app.run()
    except Exception as e:
        logger.error(f"[DeepStream] Fatal error: {e}")
        sys.exit(1)


def run_consumer():
    """Run AI Consumer in isolated process."""
    try:
        import asyncio
        from src.modules.consumer.redis_consumer import main as consumer_main
        asyncio.run(consumer_main())
    except Exception as e:
        logger.error(f"[Consumer] Fatal error: {e}")
        sys.exit(1)


def run_dashboard():
    """Run Web Dashboard in isolated process."""
    try:
        from src.modules.web_dashboard.app import start_dashboard
        start_dashboard()
    except Exception as e:
        logger.error(f"[Dashboard] Fatal error: {e}")
        sys.exit(1)


# ============================================
# Process Manager
# ============================================
class ManagedProcess:
    """Wrapper around multiprocessing.Process with auto-restart."""

    def __init__(self, name: str, target, restart: bool = True):
        self.name = name
        self.target = target
        self.restart = restart
        self.process: Optional[multiprocessing.Process] = None
        self.restart_count = 0
        self.last_start_time = 0.0
        self.is_stopping = False

    def start(self):
        """Start or restart the process."""
        if self.is_stopping:
            return

        self.process = multiprocessing.Process(
            target=self.target,
            name=self.name,
            daemon=False
        )
        self.process.start()
        self.last_start_time = time.time()
        logger.info(f"[{self.name}] Started (PID={self.process.pid})")

    def is_alive(self) -> bool:
        return self.process is not None and self.process.is_alive()

    def stop(self, timeout: float = SHUTDOWN_TIMEOUT):
        """Gracefully stop the process."""
        self.is_stopping = True
        if self.process and self.process.is_alive():
            logger.info(f"[{self.name}] Sending SIGTERM (PID={self.process.pid})...")
            self.process.terminate()
            self.process.join(timeout=timeout)

            if self.process.is_alive():
                logger.warning(f"[{self.name}] Force killing (PID={self.process.pid})...")
                self.process.kill()
                self.process.join(timeout=5)

            logger.info(f"[{self.name}] Stopped")

    def check_and_restart(self) -> bool:
        """Check if process died and restart if allowed. Returns True if restarted."""
        if self.is_stopping or self.is_alive():
            return False

        if not self.restart:
            return False

        if self.restart_count >= MAX_RESTART_ATTEMPTS:
            logger.error(
                f"[{self.name}] Max restart attempts ({MAX_RESTART_ATTEMPTS}) reached. Giving up."
            )
            return False

        # Cooldown between restarts
        elapsed = time.time() - self.last_start_time
        if elapsed < RESTART_COOLDOWN:
            return False

        self.restart_count += 1
        exit_code = self.process.exitcode if self.process else "?"
        logger.warning(
            f"[{self.name}] Process died (exit={exit_code}). "
            f"Restarting ({self.restart_count}/{MAX_RESTART_ATTEMPTS})..."
        )
        self.start()
        return True


class EntrypointManager:
    """Main orchestrator — starts and monitors all sub-processes."""

    def __init__(self):
        self.processes: Dict[str, ManagedProcess] = {}
        self.is_running = False

    def _wait_for_redis(self, timeout: int = 60):
        """Block until Redis is reachable."""
        import redis as redis_lib
        host = os.getenv("REDIS_HOST", "redis")
        port = int(os.getenv("REDIS_PORT", "6379"))

        logger.info(f"Waiting for Redis at {host}:{port}...")
        start = time.time()
        while time.time() - start < timeout:
            try:
                r = redis_lib.Redis(host=host, port=port, socket_timeout=3)
                r.ping()
                logger.info("[OK] Redis is ready")
                return
            except Exception:
                time.sleep(2)

        logger.error(f"[ERROR] Redis not available after {timeout}s. Starting anyway...")

    def start(self):
        """Start all managed processes in order."""
        self.is_running = True

        logger.info("=" * 60)
        logger.info("   iCare AI Edge — Unified Entrypoint")
        logger.info("=" * 60)

        # 1. Wait for Redis
        self._wait_for_redis()

        # 2. Start DeepStream Pipeline
        ds = ManagedProcess("DeepStream", run_deepstream, restart=True)
        self.processes["deepstream"] = ds
        ds.start()

        # 3. Wait for pipeline warm-up
        logger.info(f"Waiting {DEEPSTREAM_WARMUP}s for DeepStream warm-up...")
        time.sleep(DEEPSTREAM_WARMUP)

        # 4. Start AI Consumer
        consumer = ManagedProcess("Consumer", run_consumer, restart=True)
        self.processes["consumer"] = consumer
        consumer.start()

        # 5. Start Web Dashboard
        dashboard = ManagedProcess("Dashboard", run_dashboard, restart=True)
        self.processes["dashboard"] = dashboard
        dashboard.start()

        logger.info("=" * 60)
        logger.info("   All services started!")
        logger.info("   Dashboard: http://0.0.0.0:8888")
        logger.info("   RTSP:      rtsp://localhost:8554/ds-output")
        logger.info("=" * 60)

        # 6. Health monitoring loop
        self._monitor_loop()

    def _monitor_loop(self):
        """Main monitoring loop — checks health and restarts dead processes."""
        while self.is_running:
            time.sleep(HEALTH_CHECK_INTERVAL)

            if not self.is_running:
                break

            alive_count = 0
            for name, mp in self.processes.items():
                if mp.is_alive():
                    alive_count += 1
                else:
                    mp.check_and_restart()

            # If DeepStream dies permanently, stop everything
            ds = self.processes.get("deepstream")
            if ds and not ds.is_alive() and ds.restart_count >= MAX_RESTART_ATTEMPTS:
                logger.error("[FATAL] DeepStream cannot recover. Shutting down all services.")
                self.shutdown()
                break

    def shutdown(self):
        """Gracefully shutdown all processes."""
        if not self.is_running:
            return

        self.is_running = False
        logger.info("=" * 60)
        logger.info("   Shutting down all services...")
        logger.info("=" * 60)

        # Stop in reverse order: Dashboard → Consumer → DeepStream
        for name in reversed(list(self.processes.keys())):
            self.processes[name].stop()

        logger.info("[OK] All services stopped. Goodbye!")


# ============================================
# Main
# ============================================
def main():
    manager = EntrypointManager()

    def signal_handler(sig, frame):
        sig_name = signal.Signals(sig).name
        logger.info(f"Received {sig_name}. Initiating shutdown...")
        manager.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        manager.start()
    except Exception as e:
        logger.error(f"Entrypoint fatal error: {e}")
        manager.shutdown()
        sys.exit(1)


if __name__ == "__main__":
    main()
