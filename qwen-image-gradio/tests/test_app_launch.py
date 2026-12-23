"""The app's launch options: a gradio.live link (QWEN_SHARE=1, the notebook's default ACCESS = 'https') can be reached from
the internet, so the app refuses it without QWEN_APP_PASSWORD and then asks for a user name and password. The owner asked
for the app in its own browser tab over https, only for them, not inside the notebook cell."""
import http.cookiejar
import socket
import urllib.error
import urllib.parse
import urllib.request

import app
import gradio as gr
import pytest

NAMES = ("QWEN_SHARE", "QWEN_APP_PASSWORD", "QWEN_APP_USER", "GRADIO_SERVER_NAME", "GRADIO_SERVER_PORT")


def env(monkeypatch, **values):
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def test_a_link_without_a_password_is_refused(monkeypatch):
    env(monkeypatch, QWEN_SHARE="1")
    with pytest.raises(SystemExit, match="QWEN_SHARE=1 needs QWEN_APP_PASSWORD"):
        app.launch_options()


def test_a_link_asks_for_the_user_name_and_password(monkeypatch):
    env(monkeypatch, QWEN_SHARE="1", QWEN_APP_PASSWORD="pw-123")
    opts = app.launch_options()
    assert opts["share"] is True and opts["auth"] == ("qwen", "pw-123") and "step 9" in opts["auth_message"]
    env(monkeypatch, QWEN_SHARE="1", QWEN_APP_PASSWORD="pw-123", QWEN_APP_USER="me")
    assert app.launch_options()["auth"] == ("me", "pw-123")


def test_without_a_link_or_a_password_there_is_no_login(monkeypatch):
    env(monkeypatch, GRADIO_SERVER_NAME="127.0.0.1", GRADIO_SERVER_PORT="7861")
    assert app.launch_options() == {"server_name": "127.0.0.1", "server_port": 7861, "share": False}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_login_really_guards_the_app(monkeypatch):
    """A real Gradio server with the app's launch options (no link): nothing is served before the right password."""
    port = free_port()
    env(monkeypatch, QWEN_APP_PASSWORD="pw-123", GRADIO_SERVER_PORT=str(port))
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    with gr.Blocks() as demo:
        gr.Markdown("guarded")
    demo.launch(**app.launch_options(), prevent_thread_lock=True, quiet=True)
    try:
        base = f"http://127.0.0.1:{port}"
        with pytest.raises(urllib.error.HTTPError) as no_login:
            urllib.request.urlopen(base + "/config", timeout=10)
        assert no_login.value.code == 401
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        with pytest.raises(urllib.error.HTTPError):
            opener.open(base + "/login", urllib.parse.urlencode({"username": "qwen", "password": "wrong"}).encode(), timeout=10)
        ok = opener.open(base + "/login", urllib.parse.urlencode({"username": "qwen", "password": "pw-123"}).encode(), timeout=10)
        assert ok.status == 200
        assert opener.open(base + "/config", timeout=10).status == 200
    finally:
        demo.close()
