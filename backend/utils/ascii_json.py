"""The JSON of every answer."""

import json
from typing import Any

from fastapi.responses import JSONResponse


class AsciiJSON(JSONResponse):
    """With escapes: UTF-8 cannot write half an emoji, and one in a name must not make every answer fail that holds it."""

    def render(self, content: Any) -> bytes:
        return json.dumps(content, allow_nan=False, separators=(",", ":")).encode("ascii")
