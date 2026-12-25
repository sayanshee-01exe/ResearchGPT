"""A provider on a loopback socket that misbehaves on purpose."""

import json
import socket
import ssl
import struct
import threading
import time

GIVES_UP_S = 6  # a client that should have left long ago fails its test, never hangs it
SSE = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"


def reply(status, body=b"{}", *headers):
    head = [f"HTTP/1.1 {status} X", "Content-Type: application/json", f"Content-Length: {len(body)}", *headers]
    return "\r\n".join(head).encode() + b"\r\n\r\n" + body


def token(text):
    return b"data: " + json.dumps({
        "id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
    }).encode() + b"\n\n"


ANSWER = reply(200, json.dumps({
    "id": "c", "object": "chat.completion", "created": 0, "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hello"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode())


class FakeProvider:
    """Each request takes the next of `replies` (the last repeats): bytes to
    send, or a function(connection, stopped) that may stall until `stopped`."""

    def __init__(self, *replies, tls: ssl.SSLContext | None = None, read_requests=True):
        self.replies, self.tls, self.read_requests = list(replies), tls, read_requests
        self.requests: list[bytes] = []
        self.connections = 0
        self.stopped = threading.Event()
        self._lock = threading.Lock()
        self._open: list[socket.socket] = []
        self._socket = socket.create_server(("127.0.0.1", 0))
        self.port = self._socket.getsockname()[1]
        self.url = f"{'https' if tls else 'http'}://127.0.0.1:{self.port}"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                connection, _ = self._socket.accept()
            except OSError:
                return
            with self._lock:
                self.connections += 1
                self._open.append(connection)
            threading.Thread(target=self._serve, args=(connection,), daemon=True).start()

    def _serve(self, connection):
        try:
            if self.tls:
                connection = self.tls.wrap_socket(connection, server_side=True)
            if not self.read_requests:
                self.stopped.wait(GIVES_UP_S)
            while True:
                request = self.read_one(connection)
                if not request:
                    return
                with self._lock:
                    self.requests.append(request)
                    answer = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
                if callable(answer):
                    answer(connection, self.stopped)
                    return
                connection.sendall(answer)
                if b"Connection: close" in answer:
                    return
        except OSError:
            pass
        finally:
            connection.close()

    @staticmethod
    def read_one(connection) -> bytes:
        data = b""
        while b"\r\n\r\n" not in data:
            more = connection.recv(65536)
            if not more:
                return b""
            data += more
        head, _, body = data.partition(b"\r\n\r\n")
        length = next((int(line.split(b":")[1]) for line in head.split(b"\r\n")
                       if line.lower().startswith(b"content-length:")), 0)
        while len(body) < length:
            more = connection.recv(65536)
            if not more:
                break
            body += more
        return head + b"\r\n\r\n" + body

    def close(self):
        self.stopped.set()
        self._socket.close()
        for connection in self._open:
            connection.close()


class TunnelProxy(FakeProvider):
    """A proxy that opens CONNECT tunnels, itself behind TLS or not. What comes
    back passes in pieces of `size` bytes every `pause` seconds."""

    def __init__(self, tls=None, size=65536, pause=0.0, relays=True, reads=True):
        self.size, self.pause, self.relays, self.reads = size, pause, relays, reads
        super().__init__(self._tunnel, tls=tls)

    def _tunnel(self, connection, stopped):
        connection.sendall(b"HTTP/1.1 200 OK\r\n\r\n")
        if not self.relays:
            return stall(connection, stopped)
        gives_up = time.monotonic() + GIVES_UP_S
        port = int(self.requests[-1].split()[1].split(b":")[1])
        with socket.create_connection(("127.0.0.1", port)) as target:
            threading.Thread(target=self._upstream, args=(connection, target), daemon=True).start()
            while data := target.recv(65536):
                for start in range(0, len(data), self.size):
                    if stopped.wait(self.pause) or time.monotonic() > gives_up:
                        return
                    connection.sendall(data[start:start + self.size])

    def _upstream(self, connection, target):
        try:
            while data := connection.recv(65536):
                target.sendall(data)
                if not self.reads and len(data) > 10_000:  # past the handshake: the request's body
                    self.stopped.wait(GIVES_UP_S)
                    return target.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def stall(connection, stopped):
    stopped.wait(GIVES_UP_S)


def drip(start, piece):
    """`start`, then `piece` every 50 ms: never silent, never done."""
    def run(connection, stopped):
        connection.sendall(start)
        for _ in range(GIVES_UP_S * 20):
            if stopped.wait(0.05):
                return
            connection.sendall(piece)
    return run


def drop(start=b""):
    """`start`, then the connection breaks (RST)."""
    def run(connection, stopped):
        connection.sendall(start)
        stopped.wait(0.05)
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    return run


def slowly(data, pause):
    """`data` in three parts with `pause` seconds before each."""
    def run(connection, stopped):
        third = len(data) // 3 + 1
        for at in range(0, len(data), third):
            stopped.wait(pause)
            connection.sendall(data[at:at + third])
    return run


BROKEN = {
    "silent": stall,
    "keep-alive comments": drip(SSE, b": ping\n\n"),
    "endless tokens": drip(SSE, token("a")),
    "endless headers": drip(b"HTTP/1.1 200 OK\r\nX-A: ", b"a"),
}
