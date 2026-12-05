"""Bounded asynchronous JSONL diagnostics; never write files on the servo thread."""
import json
import queue
import threading
import time

import numpy as np


class ControlTrace:
    def __init__(self, path):
        self.path = path
        self.queue = queue.Queue(maxsize=8192)
        self.dropped = 0
        self.error = None
        self.thread = threading.Thread(target=self._write, name='control-trace', daemon=True)
        self.thread.start()

    def emit(self, kind, **fields):
        try:
            self.queue.put_nowait(dict(kind=kind, monotonic_s=time.monotonic(), **fields))
        except queue.Full:
            self.dropped += 1

    def _write(self):
        try:
            with self.path.open('w') as f:
                while True:
                    item = self.queue.get()
                    if item is None:
                        f.write(json.dumps(dict(kind='trace_end', dropped=self.dropped))+'\n')
                        return
                    f.write(json.dumps(item, default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x)+'\n')
        except Exception as exc:
            self.error = exc

    def close(self):
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=.1)
                break
            except queue.Full:
                continue
        self.thread.join(timeout=5)
        if self.error is not None or self.thread.is_alive():
            raise RuntimeError('Control trace incomplete') from self.error
