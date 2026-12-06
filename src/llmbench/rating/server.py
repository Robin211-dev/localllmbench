"""Lokaler HTTP-Server für blinde Paarvergleiche (nur 127.0.0.1, nur Standardbibliothek)."""

from __future__ import annotations

import secrets
import threading
from collections.abc import Sequence
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

from llmbench.rating.pairs import Candidate
from llmbench.rating.store import VOTES, RatingStore

ALLOWED_HOSTS = ("127.0.0.1", "localhost")
MAX_BODY = 4096

CSS = (
    ":root{color-scheme:light dark;--bg:#fff;--fg:#1a1a1a;--bd:#bbb;--mut:#666}"
    "@media(prefers-color-scheme:dark){:root{--bg:#161616;--fg:#e8e8e8;--bd:#555;--mut:#999}}"
    "body{background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif;"
    "margin:0 auto;max-width:72rem;padding:1rem}"
    "pre{white-space:pre-wrap;word-break:break-word;border:1px solid var(--bd);"
    "padding:.6rem;border-radius:6px;margin:0}"
    ".cols{display:grid;grid-template-columns:1fr 1fr;gap:1rem}"
    "@media(max-width:700px){.cols{grid-template-columns:1fr}}"
    "button{font:inherit;padding:.5rem 1rem;margin:.5rem .5rem .5rem 0;cursor:pointer}"
    ".mut{color:var(--mut)}"
)

_VOTE_LABELS = {"a": "A", "b": "B", "tie": "gleich", "skip": "übersprungen"}


class RatingState:
    """Gemeinsamer Zustand des Servers (offene Paare, letzte Stimme)."""

    def __init__(self, candidates: Sequence[Candidate], store: RatingStore) -> None:
        self.store = store
        self.pending = list(candidates)
        self.total = len(self.pending)
        self.last: tuple[Candidate, str] | None = None
        self.lock = threading.Lock()
        self.token = secrets.token_urlsafe(24)

    def current(self) -> Candidate | None:
        return self.pending[0] if self.pending else None

    def vote(self, pair_id: str, vote: str) -> bool:
        with self.lock:
            for i, c in enumerate(self.pending):
                if c.pair_id == pair_id:
                    self.store.append(
                        {
                            "run_ids": list(c.run_ids),
                            "item_id": c.item_id,
                            "content_hash": c.content_hash,
                            "area": c.area,
                            "model_a": c.model_a,
                            "model_b": c.model_b,
                            "vote": vote,
                        }
                    )
                    del self.pending[i]
                    self.last = (c, vote)
                    return True
        return False


def render_page(state: RatingState) -> str:
    done = state.total - len(state.pending)
    cur = state.current()
    parts = [
        '<!DOCTYPE html><html lang="de"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>llmbench rate</title><style>{CSS}</style></head><body>",
        "<h1>Blinde Bewertung</h1>",
        f'<p class="mut">Fortschritt: {done} von {state.total} Paaren, '
        f"{len(state.pending)} offen.</p>",
    ]
    if state.last is not None:
        c, v = state.last
        parts.append(
            f'<p class="mut">Letzte Stimme: {escape(_VOTE_LABELS[v])}; '
            f"A = {escape(c.model_a)}, B = {escape(c.model_b)}</p>"
        )
    if cur is None:
        parts.append("<p>Keine offenen Paare. Mit Strg+C im Terminal beenden.</p>")
    else:
        if cur.system:
            parts.append(f"<h2>System</h2><pre>{escape(cur.system)}</pre>")
        parts += [
            "<h2>Aufgabe</h2>",
            f"<pre>{escape(cur.prompt)}</pre>",
            '<div class="cols">',
            f"<div><h2>Antwort A</h2><pre>{escape(cur.answer_a)}</pre></div>",
            f"<div><h2>Antwort B</h2><pre>{escape(cur.answer_b)}</pre></div>",
            "</div>",
            '<form method="post" action="/vote">',
            f'<input type="hidden" name="pair_id" value="{escape(cur.pair_id, quote=True)}">',
            f'<input type="hidden" name="token" value="{escape(state.token, quote=True)}">',
            '<button name="vote" value="a" accesskey="a">A besser (a)</button>',
            '<button name="vote" value="b" accesskey="b">B besser (b)</button>',
            '<button name="vote" value="tie" accesskey="g">Gleich (g)</button>',
            '<button name="vote" value="skip" accesskey="s">Überspringen (s)</button>',
            "</form>",
        ]
    parts.append("</body></html>")
    return "".join(parts)


def _host_ok(header: str | None, port: int) -> bool:
    if not header:
        return False
    host, _, p = header.rpartition(":")
    if not host:
        host, p = header, ""
    return host in ALLOWED_HOSTS and p in ("", str(port))


def make_server(
    candidates: Sequence[Candidate],
    store: RatingStore,
    host: str = "127.0.0.1",
    port: int = 11600,
) -> tuple[HTTPServer, RatingState]:
    if host not in ALLOWED_HOSTS:
        raise ValueError(f"Nur 127.0.0.1/localhost erlaubt, nicht {host!r}")
    state = RatingState(candidates, store)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send(self, code: int, body: str, ctype: str = "text/html; charset=utf-8") -> None:
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'",
            )
            self.end_headers()
            self.wfile.write(data)

        def _port(self) -> int:
            return int(self.server.server_port)  # type: ignore[attr-defined]

        def do_GET(self) -> None:  # noqa: N802
            if not _host_ok(self.headers.get("Host"), self._port()):
                self._send(403, "Verboten")
            elif self.path.split("?")[0] == "/":
                self._send(200, render_page(state))
            else:
                self._send(404, "Nicht gefunden")

        def do_POST(self) -> None:  # noqa: N802
            if not _host_ok(self.headers.get("Host"), self._port()):
                self._send(403, "Verboten")
                return
            if self.path != "/vote":
                self._send(404, "Nicht gefunden")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._send(400, "Ungültige Anfrage")
                return
            form = parse_qs(self.rfile.read(length).decode("utf-8", "replace"))

            def field(name: str) -> str:
                return form.get(name, [""])[0]

            if not secrets.compare_digest(field("token").encode(), state.token.encode()):
                self._send(403, "Verboten: ungültiges Token")
                return
            vote = field("vote")
            if vote not in VOTES or not state.vote(field("pair_id"), vote):
                self._send(400, "Ungültige Stimme oder unbekanntes Paar")
                return
            self.send_response(303)
            self.send_header("Location", "/")
            self.send_header("Content-Length", "0")
            self.end_headers()

    return HTTPServer((host, port), Handler), state


def serve(
    candidates: Sequence[Candidate],
    store: RatingStore,
    host: str = "127.0.0.1",
    port: int = 11600,
) -> None:
    """Blockiert bis Strg+C."""
    httpd, _ = make_server(candidates, store, host, port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
