"""Durable local model/HTTP journal and a browser-readable table."""
from contextvars import ContextVar
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import threading
import time
from uuid import uuid4

import httpx

ACTIVE_CALL = ContextVar("tapay_active_call", default=None)


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def table_page(title, headers, rows):
    head = "".join("<th>" + escape(h) + "</th>" for h in headers)
    body = "".join("<tr>" + "".join("<td>" + c + "</td>" for c in row) + "</tr>" for row in rows)
    return ("<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
            "<title>" + escape(title) + "</title><style>"
            "body{font:15px system-ui;margin:24px;color:#182537}"
            "table{border-collapse:collapse;width:100%}th,td{padding:9px;border:1px solid #ccd5df;text-align:left;vertical-align:top}"
            "th{background:#eaf0f7;position:sticky;top:0}tr:nth-child(even){background:#f7f9fc}"
            "td{max-width:420px;overflow-wrap:anywhere}input{padding:9px;width:320px}a{color:#1758a8}</style>"
            "<h1>" + escape(title) + "</h1><p>每次事件即时保存。刷新查看进展；running 表示尚无终止记录，可能仍在运行或已中断。"
            "时间为 UTC；空用量表示未知。完整文本见详情链接。浏览器页面不连接外部服务。</p>"
            "<input id='q' placeholder='筛选角色、状态、错误等'><button onclick='location.reload()'>刷新</button>"
            "<table><thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table>"
            "<script>document.getElementById('q').oninput=function(){let q=this.value.toLowerCase();"
            "document.querySelectorAll('tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q))}</script></html>")


def run_overview(root):
    root = Path(root)
    rows = []
    for path in sorted(root.glob("cases/*/attempts/*/call_audit/**/index.html")):
        rel = path.relative_to(root).as_posix()
        rows.append([escape(path.parts[path.parts.index("cases") + 1]),
                     "<a href='" + escape(rel, quote=True) + "'>" + escape(rel) + "</a>"])
    atomic_text(root / "calls.html", table_page("TAPay 模型调用总入口", ["案例", "调用明细"], rows))


class CallJournal:
    def __init__(self, directory, secrets=()):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.secrets = tuple(s for s in secrets if s)
        self.lock = threading.RLock()
        self.calls = {}
        self.http = []
        self._publish()
        # Standard runner: <run>/cases/<case>/attempts/<attempt>/call_audit.
        for parent in self.directory.parents:
            if parent.name == "cases":
                run_overview(parent.parent)
                break

    def clean(self, value):
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        if isinstance(value, dict):
            return {str(k): ("[REDACTED]" if str(k).lower() in {
                "api_key", "openai_api_key", "authorization", "proxy-authorization",
                "x-api-key", "password", "secret", "access_token", "refresh_token"
            } else self.clean(v)) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.clean(v) for v in value]
        if value is None or isinstance(value, (int, float, bool)):
            return value
        text = str(value)
        for secret in self.secrets:
            text = text.replace(secret, "[REDACTED]")
        return text

    def save(self, name, value):
        atomic_text(self.directory / name, json.dumps(self.clean(value), ensure_ascii=False, indent=2) + "\n")

    def event(self, kind, value):
        record = self.clean({"event": kind, "recorded_at": now(), **value})
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    def start(self, call_id, role, messages, parameters):
        with self.lock:
            self.calls[call_id] = {"id": call_id, "role": role, "status": "running", "started_at": now()}
            self.save(call_id + ".input.json", {"messages": messages, "parameters": parameters})
            self.event("model_start", self.calls[call_id])
            self._publish()

    def finish(self, call_id, record, response=None, error=None):
        with self.lock:
            self.calls[call_id].update(self.clean(record))
            last = next((item for item in reversed(self.http) if item["call_id"] == call_id), None)
            if last and "request_metrics" in last:
                self.calls[call_id]["provider_request"] = self.clean(last["request_metrics"])
                self.calls[call_id]["observed_retries"] = last["request_metrics"]["retry_count"]
            if response is not None:
                self.save(call_id + ".output.json", response)
            if error is not None:
                self.save(call_id + ".error.json", exception_info(error))
            self.event("model_end", self.calls[call_id])
            self._publish()

    def failure(self, call_id, role, attempt, error):
        with self.lock:
            info = {"call_id": call_id, "role": role, "node_attempt": attempt, **exception_info(error)}
            if call_id in self.calls:
                self.calls[call_id]["node_failure"] = info
            self.event("structured_failure", info)
            self._publish()

    def structured_parse(self, call_id, success):
        with self.lock:
            self.calls[call_id]["structured_parse_success"] = success
            self.event("structured_parse", {"call_id": call_id, "success": success})
            self._publish()

    def http_start(self, call_id, request, *, request_metrics=None):
        with self.lock:
            ident = uuid4().hex
            row = {"id": ident, "call_id": call_id, "status": "running", "started_at": now(),
                   "sdk_retry_count": request.headers.get("x-stainless-retry-count", "unknown")}
            if request_metrics is not None:
                row["request_metrics"] = dict(request_metrics)
            self.http.append(row)
            try:
                body = json.loads(request.content)
            except Exception:
                body = {"note": "Request body not available as JSON"}
            # Headers and URL query strings may contain credentials; do not record them.
            self.save(ident + ".http-input.json", {"method": request.method, "path": request.url.path, "body": body})
            self.event("http_start", row)
            self._publish()
            return row

    def http_finish(self, row, start, response=None, error=None, *, request_metrics=None):
        with self.lock:
            row.update(finished_at=now(), wall_seconds=round(time.monotonic() - start, 6),
                       status="error" if error is not None else "response_headers")
            if request_metrics is not None:
                row["request_metrics"] = self.clean(request_metrics)
                if request_metrics["request_status"] == "success":
                    row["status"] = "completed"
            if response is not None:
                row["http_status"] = response.status_code
                row["request_id"] = response.headers.get("x-request-id")
                try:
                    body = response.json()
                except httpx.ResponseNotRead:
                    body = {"note": "Streaming body not consumed here; see model output when complete"}
                except ValueError:
                    body = response.text
                self.save(row['id'] + '.http-output.json', {
                    'http_status': response.status_code, 'request_id': row['request_id'], 'body': body})
            if error is not None:
                row["error"] = exception_info(error)
            self.event("http_end", row)
            self._publish()

    def _publish(self):
        self.save("calls.json", {"calls": list(self.calls.values()), "http_attempts": self.http})
        rows = []
        for cid, row in self.calls.items():
            usage = row.get("tokens") or {}
            details = []
            for suffix, label in [("input", "输入"), ("output", "输出"), ("error", "错误")]:
                name = cid + "." + suffix + ".json"
                if (self.directory / name).exists():
                    details.append("<a href='" + name + "'>" + label + "</a>")
            attempts = sum(h["call_id"] == cid for h in self.http)
            failure = row.get("node_failure", {})
            rows.append([escape(cid[:8]), escape(row["role"]), escape(row["status"]),
                         escape(row.get("started_at", "")), str(row.get("wall_seconds", "")),
                         str(usage.get("prompt_tokens", usage.get("input_tokens", ""))),
                         str(usage.get("completion_tokens", usage.get("output_tokens", ""))),
                         str(attempts), escape(str(row.get("error_type") or "")),
                         escape(str(failure.get("node_attempt", ""))),
                         escape(str(failure.get("message", ""))), " · ".join(details)])
        page = table_page("TAPay 模型调用明细", ["调用", "角色", "状态", "开始时间", "耗时秒", "输入 tokens", "输出 tokens", "HTTP 尝试数", "调用错误", "节点失败尝试号", "节点失败原因", "完整数据"], rows)
        http_rows = []
        for row in self.http:
            ident = row["id"]
            http_rows.append([escape(row["call_id"][:8]), escape(row["status"]),
                              escape(str(row["sdk_retry_count"])), str(row.get("http_status", "")),
                              str(row.get("wall_seconds", "")), escape(str(row.get("error", {}).get("message", ""))),
                              "<a href='" + ident + ".http-input.json'>HTTP 请求体</a>" +
                              (" · <a href='" + ident + ".http-output.json'>HTTP 响应</a>" if (self.directory / (ident + '.http-output.json')).exists() else "")])
        http_table = "<table>" + table_page("HTTP 尝试", ["所属调用", "状态", "SDK 重试号", "HTTP 状态码", "响应头耗时秒", "传输错误", "请求"], http_rows).split("<table>", 1)[1].split("<script>", 1)[0]
        page = page.replace("</html>", "<h2>HTTP 尝试</h2><p>SDK 重试号 0 为首次请求。HTTP 耗时截至响应头返回，模型耗时还包含读取响应体和处理；响应头返回不代表整个模型调用完成。完整事件见 events.jsonl。</p>" + http_table + "</html>")
        # Sanitize rendered text too, including exception strings and provider metadata.
        atomic_text(self.directory / "index.html", self.clean(page))


def exception_info(error):
    chain, seen = [], set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append({"type": type(current).__name__, "message": str(current)})
        current = current.__cause__ or current.__context__
    return {"error_type": type(error).__name__, "message": str(error), "chain": chain}


class JournalHTTPClient(httpx.Client):
    """Observe SDK attempts without changing retries, proxies, or response bodies."""
    def send(self, request, *args, **kwargs):
        active = ACTIVE_CALL.get()
        if active is None:
            return super().send(request, *args, **kwargs)
        journal, call_id = active
        row = journal.http_start(call_id, request)
        start = time.monotonic()
        try:
            response = super().send(request, *args, **kwargs)
        except Exception as error:
            journal.http_finish(row, start, error=error)
            raise
        journal.http_finish(row, start, response=response)
        return response
