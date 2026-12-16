"""URL fetching must not reach private networks, directly, via DNS, or via redirects."""

from __future__ import annotations

import asyncio
import unittest
from unittest import mock

import httpx

from vectorstream.imaging import PublicOnlyTransport, fetch_image_bytes, public_addresses


def fake_dns(table: dict[str, list[str]]):
    async def getaddrinfo(self, host, port, **kwargs):
        return [(0, 0, 0, "", (ip, port)) for ip in table[host]]

    return mock.patch("asyncio.base_events.BaseEventLoop.getaddrinfo", getaddrinfo)


class PublicAddressTests(unittest.IsolatedAsyncioTestCase):
    async def test_non_public_hosts_are_refused(self) -> None:
        for host in (
            "127.0.0.1", "localhost", "10.0.0.1", "192.168.1.1", "169.254.169.254", "0.0.0.0",
            "::1", "fd00::1", "fe80::1", "::ffff:127.0.0.1", "100.64.0.1", "224.0.0.1",
            "64:ff9b::a9fe:a9fe",
        ):  # fmt: skip
            with self.subTest(host=host), self.assertRaisesRegex(ValueError, "non-public"):
                await public_addresses(host, 80)

    async def test_public_hosts_are_allowed(self) -> None:
        self.assertEqual(await public_addresses("8.8.8.8", 443), ["8.8.8.8"])
        self.assertEqual(await public_addresses("64:ff9b::808:808", 443), ["64:ff9b::808:808"])

    async def test_any_private_answer_refuses_the_host(self) -> None:
        with fake_dns({"mixed.example": ["8.8.8.8", "10.0.0.1"]}):
            with self.assertRaisesRegex(ValueError, "non-public"):
                await public_addresses("mixed.example", 80)


class TransportTests(unittest.IsolatedAsyncioTestCase):
    def client(self, handler) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=PublicOnlyTransport(httpx.MockTransport(handler)), follow_redirects=True
        )

    async def test_connects_to_the_checked_address_but_keeps_the_hostname(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, content=b"img")

        with fake_dns({"cdn.example": ["8.8.8.8"]}):
            async with self.client(handler) as client:
                body = await fetch_image_bytes(client, "https://cdn.example/a.png?q=1")
        self.assertEqual(body, b"img")
        self.assertEqual(str(seen[0].url), "https://8.8.8.8/a.png?q=1")
        self.assertEqual(seen[0].headers["host"], "cdn.example")
        self.assertEqual(seen[0].extensions["sni_hostname"], "cdn.example")

    async def test_relative_redirects_still_work(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/a":
                return httpx.Response(302, headers={"location": "/b"})
            self.assertEqual(request.headers["host"], "cdn.example")
            return httpx.Response(200, content=b"moved")

        with fake_dns({"cdn.example": ["8.8.8.8"]}):
            async with self.client(handler) as client:
                self.assertEqual(await fetch_image_bytes(client, "https://cdn.example/a"), b"moved")

    async def test_redirect_to_private_address_is_refused(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.host, "8.8.8.8")
            return httpx.Response(302, headers={"location": "http://meta.example/latest"})

        with fake_dns({"cdn.example": ["8.8.8.8"], "meta.example": ["169.254.169.254"]}):
            async with self.client(handler) as client:
                with self.assertRaisesRegex(ValueError, "non-public"):
                    await fetch_image_bytes(client, "https://cdn.example/a")

    async def test_falls_back_to_the_next_address(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "8.8.8.8":
                raise httpx.ConnectError("down")
            return httpx.Response(200, content=b"ok")

        with fake_dns({"cdn.example": ["8.8.8.8", "1.1.1.1"]}):
            async with self.client(handler) as client:
                self.assertEqual(await fetch_image_bytes(client, "http://cdn.example/a"), b"ok")

    async def test_size_cap_applies_without_content_length(self) -> None:
        async def body():
            for _ in range(4):
                yield b"x" * 10
                await asyncio.sleep(0)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=body())

        with fake_dns({"cdn.example": ["8.8.8.8"]}):
            async with self.client(handler) as client:
                with self.assertRaisesRegex(ValueError, "size limit"):
                    await fetch_image_bytes(client, "http://cdn.example/a", max_bytes=25)


if __name__ == "__main__":
    unittest.main()
