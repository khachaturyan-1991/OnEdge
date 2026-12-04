"""Reusable NiceGUI theme and layout helpers for the OnEdge local Web UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

TOKENS_PATH = Path(__file__).with_name("tokens.css")
STYLE_PATH = Path(__file__).with_name("style.css")


def load_theme_head_html() -> str:
    """Build the `<head>` style/meta block for OnEdge's Modern Dark Tactile theme."""
    tokens_text = TOKENS_PATH.read_text(encoding="utf-8")
    css_text = STYLE_PATH.read_text(encoding="utf-8")
    return (
        '<meta name="color-scheme" content="dark light">'
        '<meta name="theme-color" content="#121212">'
        f"<style>{tokens_text}\n{css_text}</style>"
    )


def inject_theme(ui_mod: Any) -> None:
    """Inject OnEdge design tokens and styles into the page `<head>` (offline-safe)."""
    ui_mod.add_head_html(load_theme_head_html())


def render_header(ui_mod: Any) -> Any:
    """Render the shared top bar matching ToEdge's header layout and return the connection badge."""
    with ui_mod.element("header").classes("onedge-header"):
        with ui_mod.element("div").classes("onedge-brand"):
            ui_mod.html(
                '<a href="/" class="onedge-logo" translate="no">On<span>Edge</span></a>'
            )
            ui_mod.label("Remote NPU Benchmarker").classes("onedge-companion-tag")
        with ui_mod.element("div").classes("onedge-header-right"):
            conn_badge = (
                ui_mod.label("● Disconnected")
                .classes("save-indicator")
                .props('role="status" aria-live="polite"')
            )
            ui_mod.button(
                icon="dark_mode",
                on_click=lambda: ui_mod.run_javascript(
                    "const light = document.body.classList.toggle('light-mode');"
                    "const meta = document.querySelector('meta[name=\"theme-color\"]');"
                    "if (meta) { meta.setAttribute('content', light ? '#f4f5f8' : '#121212'); }"
                ),
            ).props('flat round dense aria-label="Toggle color theme"').classes("theme-toggle")
    return conn_badge


def autoscroll_log_textarea(
    ui_mod: Any,
    widget: Any,
    text: str,
    *,
    force_bottom: bool = False,
) -> None:
    """Update a readonly terminal `<textarea>` and keep it scrolled to bottom unless user scrolled up."""
    if getattr(widget, "value", None) == text and not force_bottom:
        return
    widget.set_value(text)
    wid = getattr(widget, "id", None)
    if wid is None:
        return
    force_js = "true" if force_bottom else "false"
    try:
        ui_mod.run_javascript(
            f"requestAnimationFrame(() => {{ "
            f"const root = typeof getHtmlElement === 'function' ? getHtmlElement({wid}) : document.getElementById('c' + {wid}); "
            f"const ta = root ? (root.tagName === 'TEXTAREA' ? root : root.querySelector('textarea')) : null; "
            f"if (!ta) return; "
            f"const nearBottom = (ta.scrollHeight - ta.scrollTop - ta.clientHeight) < 80; "
            f"if ({force_js} || nearBottom) {{ ta.scrollTop = ta.scrollHeight; }} "
            f"}});"
        )
    except Exception:
        pass


__all__ = [
    "STYLE_PATH",
    "TOKENS_PATH",
    "autoscroll_log_textarea",
    "inject_theme",
    "load_theme_head_html",
    "render_header",
]
