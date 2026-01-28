import os
import sys
from contextlib import contextmanager

@contextmanager
def suppress_stderr():
    """Chặn mọi log rác từ thư viện C++ (FFmpeg, ALSA)"""
    stderr_fd = sys.stderr.fileno()
    with os.fdopen(os.dup(stderr_fd), 'wb') as saved_stderr:
        with open(os.devnull, 'wb') as devnull:
            sys.stderr.flush()
            os.dup2(devnull.fileno(), stderr_fd)
        try:
            yield
        finally:
            sys.stderr.flush()
            os.dup2(saved_stderr.fileno(), stderr_fd)