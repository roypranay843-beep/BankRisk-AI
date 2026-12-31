"""Run HTTP checks from the host or from the API container."""
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

api = os.getenv("API_URL", "http://127.0.0.1:8000")
ui = os.getenv("DASHBOARD_URL", "http://127.0.0.1:8501")


def get(url):
    with urlopen(url, timeout=30) as response:
        return response.read()


def score(payload):
    return json.loads(get(Request(api + "/score", data=json.dumps(payload).encode(),
                                  headers={"Content-Type": "application/json"})))


def main():
    health = json.loads(get(api + "/health"))
    assert health["status"] == "ready", health
    record = json.loads(Path("example.json").read_text())
    result = score(record)
    assert result["selected_model"] == health["selected"]
    for metric in ("selected_probability", "hybrid_probability", "lightgbm_probability"):
        assert 0 <= result[metric] <= 1, metric
    assert 0 <= result["dropout_sd"] <= 1
    record["status"].pop()
    try:
        score(record)
    except HTTPError as exc:
        if exc.code != 422:
            raise
    else:
        raise AssertionError("A five-month record was accepted")
    assert get(ui + "/_stcore/health").strip() == b"ok"
    assert b"<html" in get(ui + "/").lower()
    print("PASS: API readiness, scoring, rejection of invalid input, dashboard health and HTML")


if __name__ == "__main__":
    main()
