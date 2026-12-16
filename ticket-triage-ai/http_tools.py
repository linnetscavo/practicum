"""Небольшой клиент локального стенда для воспроизводимых проверок."""
import json
from urllib.request import Request, urlopen


def call(base, method, path, body=None):
    raw = None if body is None else json.dumps(body).encode("utf-8")
    request = Request(base.rstrip("/") + path, data=raw, method=method,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        return response.status, json.load(response)
