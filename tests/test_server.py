"""End to end: a real MCP client talking to the server process over stdio."""

from __future__ import annotations

import asyncio
import base64
import os
import re
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters


def test_full_session_over_stdio(scenes: Path) -> None:
    async def session() -> None:
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "playhead.server"],
            env={**os.environ, "PLAYHEAD_SPEECH": "0"},
        )
        async with Client(server, read_timeout_seconds=60) as client:
            listed = await client.list_tools()
            assert [t.name for t in listed.tools] == ["open_video", "watch", "look", "skim"]
            assert all(t.annotations and t.annotations.read_only_hint for t in listed.tools)

            opened = await client.call_tool("open_video", {"path": str(scenes)})
            assert not opened.is_error
            match = re.search(r"video_id: (v[0-9a-f]{8})", opened.content[0].text)
            assert match
            video_id = match.group(1)

            for name, arguments in (
                ("watch", {"video_id": video_id, "seconds": 6}),
                ("look", {"video_id": video_id, "time": 5, "region": [0, 0, 0.5, 0.5]}),
                ("skim", {"video_id": video_id, "frames": 4}),
            ):
                result = await client.call_tool(name, arguments)
                assert not result.is_error, result.content
                assert [block.type for block in result.content] == ["text", "image"]
                assert result.content[1].mime_type == "image/jpeg"
                assert base64.b64decode(result.content[1].data).startswith(b"\xff\xd8")

            missing = await client.call_tool("open_video", {"path": "nope.mp4"})
            assert missing.is_error and "No such file" in missing.content[0].text
            unknown = await client.call_tool("watch", {"video_id": "v00000000"})
            assert unknown.is_error and "open_video" in unknown.content[0].text

    asyncio.run(session())
