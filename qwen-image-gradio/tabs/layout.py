"""The lab's tabs in groups: each group is an outer tab (a section of the lab), each tool an inner tab in it.

Both apps (the Space and the Qwen-Image Colab app) list their tools as groups of module names (see GROUPS in their
app.py). load() imports them: a module that cannot be imported is left out with the reason in the log, so one broken
tool does not take the app down. build() makes the tabs and returns a Layout, which the app uses to wire its
"Send this image to" buttons: a send selects the target's group and then the target's tab.
"""
from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field

import gradio as gr


@dataclass
class Group:
    id: str               # the outer tab's id; never the same as a tool's TAB_ID
    label: str            # the outer tab's text
    modules: list[str]    # the tool modules, in tab order
    tools: list = field(default_factory=list)   # the modules that imported


def load(groups: list[tuple[str, str, list[str]]]) -> list[Group]:
    """Import every group's tool modules. groups: [(group id, label, [module names])]."""
    out = []
    for group_id, label, modules in groups:
        group = Group(group_id, label, list(modules))
        for name in modules:
            try:
                group.tools.append(importlib.import_module(name))
            except Exception as e:   # noqa: BLE001 - any import failure leaves just this tab out
                print(f"[tabs] {name} left out: {e!r}", flush=True)
        out.append(group)
    return out


def tools(groups: list[Group]) -> list:
    """Every tool module that imported, in tab order."""
    return [tool for group in groups for tool in group.tools]


def senders(groups: list[Group], exclude: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    """[(tab id, label)] of the tools that take one image (TAKES_IMAGE), for a "Send this image to" row."""
    return [(t.TAB_ID, t.TAB_LABEL) for t in tools(groups)
            if getattr(t, "TAKES_IMAGE", False) and t.TAB_ID not in exclude]


@dataclass
class Layout:
    outer: gr.Tabs
    inner: dict[str, gr.Tabs]     # group id -> the group's tabs
    parts: dict[str, dict]        # tab id -> what the tab's build returned ({"image_in": ...} and so on)
    group_of: dict[str, str]      # tab id -> group id

    def tabs_for(self, tab_id: str) -> list:
        """The two Tabs components a send to tab_id updates (the outer tabs and its group's tabs)."""
        return [self.outer, self.inner[self.group_of[tab_id]]]

    def select(self, tab_id: str) -> tuple:
        """Updates for tabs_for(tab_id) that open that tab."""
        return gr.Tabs(selected=self.group_of[tab_id]), gr.Tabs(selected=tab_id)


def build(groups: list[Group], inline: dict[str, list[tuple[str, str, Callable[[], dict | None]]]] | None = None,
          build_kwargs: Callable[[object], dict] | None = None) -> Layout:
    """Make the tabs (call inside gr.Blocks).

    inline: tabs the app builds itself, placed first in a group: {group id: [(tab id, label, build function)]}.
    build_kwargs: extra keyword arguments for a tool's build(), by module (for example the Ideogram tab's send_to).
    A group with no tab at all is left out.
    """
    inline = inline or {}
    parts: dict[str, dict] = {}
    inner: dict[str, gr.Tabs] = {}
    group_of: dict[str, str] = {}
    with gr.Tabs(elem_classes=["sl-groups"]) as outer:
        for group in groups:
            own = inline.get(group.id, [])
            if not own and not group.tools:
                continue
            with gr.Tab(group.label, id=group.id), gr.Tabs(elem_classes=["sl-tools"]) as tabs:
                inner[group.id] = tabs
                for tab_id, label, make in own:
                    with gr.Tab(label, id=tab_id):
                        parts[tab_id] = make() or {}
                    group_of[tab_id] = group.id
                for tool in group.tools:
                    with gr.Tab(tool.TAB_LABEL, id=tool.TAB_ID):
                        parts[tool.TAB_ID] = tool.build(**(build_kwargs(tool) if build_kwargs else {})) or {}
                    group_of[tool.TAB_ID] = group.id
    return Layout(outer, inner, parts, group_of)
