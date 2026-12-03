"""Route requests using estimated local KV reuse and outstanding Prefill cost."""
from __future__ import annotations

import hashlib
import os
import socket
import sys
import time
from array import array
from collections import OrderedDict

def feedback_address(instance_id: str) -> str | None:
    if (sys.platform != "linux"
            or os.environ.get("SGLANG_ENABLE_PREFIX_QUOTA_ROUTING") != "1"):
        return None
    identifier = hashlib.blake2b(str(instance_id).encode(), digest_size=12).hexdigest()
    return f"\0sglang-prefill-route-{identifier}"


class FirstOutputNotifier:
    def __init__(self, address: str):
        self.address = address
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.socket.setblocking(False)

    def notify(self, rid: str, has_output: bool) -> None:
        try:
            self.socket.sendto(bytes([has_output]) + rid.encode(), self.address)
        except OSError:
            # A lost notification leaves a bounded reservation.
            pass


class PrefixQuotaRouter:
    def __init__(self, size: int, address: str):
        self.events = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.events.bind(address)
        self.events.setblocking(False)
        self.pending = OrderedDict()
        self.debt = [0.0] * size
        self.cache = [OrderedDict() for _ in range(size)]
        self.cursor = 0

    def flush(self):
        for index in self.cache:
            index.clear()
        self.pending.clear()
        self.debt = [0.0] * len(self.debt)

    def release(self, rid, now, remember):
        row = self.pending.pop(rid, None)
        if row is None:
            return
        rank, cost, keys, _ = row
        self.debt[rank] = max(0, self.debt[rank] - cost)
        if remember:
            index = self.cache[rank]
            for key in keys:
                index[key] = now
                index.move_to_end(key)
            while len(index) > 16384:
                index.popitem(last=False)

    def choose(self, req, active):
        now = time.monotonic()
        while True:
            try:
                message = self.events.recv(65536)
            except BlockingIOError:
                break
            if message and message[0] in (0, 1):
                try:
                    rid = message[1:].decode()
                except UnicodeDecodeError:
                    continue
                self.release(rid, now, bool(message[0]))
        while self.pending:
            rid, row = next(iter(self.pending.items()))
            if now - row[3] < 840:
                break
            self.release(rid, now, False)
        if req.rid in self.pending:
            return self.pending[req.rid][0]
        ids = req.input_ids
        data = memoryview(array("I", ids)).cast("B")
        digest = hashlib.blake2b(digest_size=16)
        keys = []
        for end in range(4096, len(data) + 1, 4096):
            digest.update(data[end - 4096:end])
            keys.append(digest.copy().digest())
        costs = {}
        for rank in active:
            index = self.cache[rank]
            hit = 0
            for i, key in enumerate(keys):
                if now - index.get(key, -float("inf")) > 120:
                    break
                hit = (i + 1) * 1024
            suffix = max(1, len(ids) - hit)
            costs[rank] = suffix * (40149.5228 + 0.0301082156 * (2 * hit + suffix))
        size = len(self.debt)
        rank = min(active, key=lambda i: (self.debt[i] + costs[i], (i - self.cursor) % size))
        self.cursor = (rank + 1) % size
        self.pending[req.rid] = rank, costs[rank], keys, now
        self.debt[rank] += costs[rank]
        return rank
