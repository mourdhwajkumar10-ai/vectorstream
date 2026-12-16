"""A real local HTTP server speaking enough of vLLM's streaming API to exercise clients."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress

SVG = '<svg viewBox="0 0 10 10"><g id="walls"><rect width="5" height="5"/></g></svg>'


class FakeVLLM:
    """Streams `text` one piece at a time and records what clients did.

    Nothing is answered until `hold_until` requests have been in progress together, so tests of
    parallelism don't depend on how quickly clients get going.
    """

    def __init__(
        self,
        text: str = SVG,
        *,
        delay: float = 0.0,
        status: int = 200,
        drop_after: int | None = None,
        fail_requests: frozenset[int] = frozenset(),
        hold_until: int = 1,
    ) -> None:
        self.text = text
        self.delay = delay
        self.status = status
        self.drop_after = drop_after
        self.fail_requests = fail_requests
        self.hold_until = hold_until
        self._released = asyncio.Event()
        self.running = 0
        self.peak_running = 0
        self.completed = 0
        self.aborted = 0
        self.images: list[str] = []
        self.started = asyncio.Event()

    async def __aenter__(self) -> FakeVLLM:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}/v1"
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._server.close()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").lower()
        length = int(head.split("content-length:")[1].split("\r\n")[0])
        body = json.loads(await reader.readexactly(length))
        index = len(self.images)
        self.images.append(body["messages"][0]["content"][0]["image_url"]["url"])
        self.running += 1
        self.peak_running = max(self.peak_running, self.running)
        self.started.set()
        if self.running >= self.hold_until:
            self._released.set()
        try:
            with suppress(TimeoutError):
                await asyncio.wait_for(self._released.wait(), timeout=10)
            self._released.set()  # after a timeout, carry on and let the test's assertion fail
            await self._respond(reader, writer, 400 if index in self.fail_requests else self.status)
        finally:
            self.running -= 1
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()

    async def _respond(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, status: int
    ) -> None:
        if status != 200:
            payload = b'{"error": {"message": "engine is unhappy"}}'
            writer.write(
                f"HTTP/1.1 {status} Error\r\ncontent-type: application/json\r\n"
                f"content-length: {len(payload)}\r\nconnection: close\r\n\r\n".encode()
                + payload
            )
            await writer.drain()
            return

        # Chunked so that dropping the connection early is visible as a truncated response.
        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
            b"transfer-encoding: chunked\r\nconnection: close\r\n\r\n"
        )
        disconnected = asyncio.create_task(reader.read())
        pieces = [self.text[i : i + 8] for i in range(0, len(self.text), 8)]
        for n, piece in enumerate(pieces, start=1):
            if self.drop_after is not None and n > self.drop_after:
                return
            await asyncio.wait([disconnected], timeout=self.delay)
            if disconnected.done():
                self.aborted += 1
                return
            self._send(writer, [{"index": 0, "delta": {"content": piece}}], n)
            await writer.drain()
        self._send(writer, [], len(pieces))
        self._chunk(writer, b"data: [DONE]\n\n")
        writer.write(b"0\r\n\r\n")
        await writer.drain()
        self.completed += 1
        disconnected.cancel()

    def _send(self, writer: asyncio.StreamWriter, choices: list[dict], tokens: int) -> None:
        event = {
            "id": "x",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": choices,
            "usage": {"prompt_tokens": 7, "completion_tokens": tokens, "total_tokens": 7 + tokens},
        }
        self._chunk(writer, f"data: {json.dumps(event)}\n\n".encode())

    @staticmethod
    def _chunk(writer: asyncio.StreamWriter, data: bytes) -> None:
        writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
