"""Minimal reader for W&B offline `.wandb` datastore files. wandb>=0.2x moved the writer/reader into the Go `wandb-core`, so the old
Python `wandb.sdk.internal.datastore` no longer exists. Format: 7-byte file header, then LevelDB-style log blocks (32768 B), each chunk
header = crc32 (4 B), length (2 B), type (1 B: 1=full, 2=first, 3=middle, 4=last); payloads are wandb_internal_pb2.Record protobufs."""
import struct
BLOCK, HDR = 32768, 7
def scan(path):
    """Yield raw record payloads of a .wandb datastore file (LevelDB-style log; wandb-core no longer ships a Python reader)."""
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:4] != b":W&B": return
    i, pending = 7, b""
    while i + HDR <= len(buf):
        left = BLOCK - (i % BLOCK)
        if left < HDR: i += left; continue
        _crc, n, t = struct.unpack("<IHB", buf[i:i + HDR]); i += HDR
        chunk = buf[i:i + n]; i += n
        if t == 1: yield chunk
        elif t == 2: pending = chunk
        elif t == 3: pending += chunk
        elif t == 4: yield pending + chunk; pending = b""