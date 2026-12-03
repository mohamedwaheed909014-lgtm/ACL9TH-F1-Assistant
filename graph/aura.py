"""Neo4j Aura Query API transport for networks where Bolt routing fails."""
from datetime import date
from urllib.parse import quote, urlsplit

import requests


def typed_parameter(value):
    # Dates must reach Neo4j as DATE properties for pre-race cutoffs to work.
    if isinstance(value, dict):
        kind, data = "Map", {k: typed_parameter(v) for k, v in value.items()}
    elif isinstance(value, list):
        kind, data = "List", [typed_parameter(v) for v in value]
    elif isinstance(value, date):
        kind, data = "Date", value.isoformat()
    elif value is None:
        kind, data = "Null", None
    elif isinstance(value, bool):
        kind, data = "Boolean", value
    elif isinstance(value, (int, float)):
        kind, data = ("Integer" if isinstance(value, int) else "Float"), str(value)
    elif isinstance(value, str):
        kind, data = "String", value
    else:
        raise TypeError(f"Unsupported Neo4j parameter type: {type(value).__name__}")
    return {"$type": kind, "_value": data}


class AuraQueryAPI:
    @classmethod
    def for_uri(cls, uri, user, password, database):
        address = urlsplit(uri)
        host = address.hostname or ""
        if address.scheme != "neo4j+s" or not host.endswith(".databases.neo4j.io"):
            return None
        return cls(host, user, password, database or "neo4j")

    def __init__(self, host, user, password, database):
        self.url = f"https://{host}/db/{quote(database, safe='')}/query/v2"
        self.auth = (user, password)
        self.bookmarks = []

    def run(self, statement, parameters=None, *, read_only=False):
        payload = {
            "statement": statement,
            "parameters": {k: typed_parameter(v) for k, v in (parameters or {}).items()},
            "accessMode": "Read" if read_only else "Write",
        }
        if self.bookmarks:
            payload["bookmarks"] = self.bookmarks
        try:
            response = requests.post(
                self.url, auth=self.auth, json=payload, allow_redirects=False,
                headers={"Content-Type": "application/vnd.neo4j.query",
                         "Accept": "application/json"}, timeout=(8, 120),
            )
        except requests.RequestException as exc:
            raise ConnectionError(f"Aura HTTPS connection failed: {exc}") from exc
        try:
            result = response.json()
        except ValueError as exc:
            raise ConnectionError(f"Aura HTTPS returned HTTP {response.status_code} without a JSON reply.") from exc
        errors = result.get("errors") or result.get("otherErrors")
        if errors:
            error = errors[0]
            raise ConnectionError(f"Aura HTTPS: {error.get('code', '')} {error.get('message', '')}".strip())
        if not (200 <= response.status_code < 300 and "data" in result):
            raise ConnectionError(f"Aura HTTPS returned HTTP {response.status_code} without query data.")
        if not read_only:
            self.bookmarks = result.get("bookmarks", [])
        data = result["data"]
        return [dict(zip(data["fields"], row, strict=True)) for row in data["values"]]
