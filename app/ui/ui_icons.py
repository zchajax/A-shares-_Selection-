r"""
UI 层 - 图标资源管理与富文本图文渲染组件 (Icon Registry & Rich Text Renderer)
=============================================================================
加载 G:\stock\resources\icons 下的 20x20 RGBA 高清抗锯齿图标，并提供：
  - init_icons(): 在 DearPyGui 启动时注册全部静态纹理；
  - add_icon(name, size=18): 在当前水平组内插入一枚高清图标；
  - add_icon_label(icon_name, text, color, ...): 插入「图标 + 彩色文字」组合；
  - set_rich_segments(container_tag, segments): 动态刷新多段「图标 + 多色文字」富文本栏。
"""
from __future__ import annotations

import os
from typing import Optional

import dearpygui.dearpygui as dpg

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ICON_DIR = os.path.join(_BASE_DIR, "resources", "icons")

ICON_NAMES = (
    "ai",
    "alert",
    "bank",
    "bolt",
    "buy",
    "chart_up",
    "coin",
    "refresh",
    "sell",
    "settings",
    "shield",
    "star",
    "target",
)

_LOADED_TEXTURES: dict[str, str] = {}


def tex_tag(name: str) -> str:
    return f"ui_icon_tex_{name}"


def init_icons():
    """在 DearPyGui 上下文中加载 resources/icons/*.png 到静态纹理注册表。"""
    global _LOADED_TEXTURES
    _LOADED_TEXTURES.clear()
    if not os.path.isdir(ICON_DIR):
        return
    with dpg.texture_registry():
        for name in ICON_NAMES:
            p = os.path.join(ICON_DIR, f"{name}.png")
            if not os.path.exists(p):
                continue
            try:
                loaded = dpg.load_image(p)
                if not loaded:
                    continue
                w, h, _channels, data = loaded
                t_tag = tex_tag(name)
                if dpg.does_item_exist(t_tag):
                    dpg.delete_item(t_tag)
                dpg.add_static_texture(width=w, height=h, default_value=data, tag=t_tag)
                _LOADED_TEXTURES[name] = t_tag
            except Exception as e:
                print(f"[warn] 加载图标 {name}.png 失败: {e}")


def has_icon(name: str) -> bool:
    t = _LOADED_TEXTURES.get(name) or tex_tag(name)
    return bool(t and dpg.does_item_exist(t))


def add_icon(name: str, size: int = 18, parent: Optional[str | int] = None):
    """在当前容器(或指定 parent)中添加一枚高清 PNG 图标。"""
    t = _LOADED_TEXTURES.get(name) or tex_tag(name)
    if not dpg.does_item_exist(t):
        return None
    kwargs = {"width": int(size), "height": int(size)}
    if parent is not None:
        kwargs["parent"] = parent
    return dpg.add_image(t, **kwargs)


def add_icon_label(
    icon_name: str,
    text: str,
    color: tuple = (235, 235, 240),
    size: int = 18,
    text_tag: Optional[str] = None,
    parent: Optional[str | int] = None,
):
    """在水平布局中渲染「图标 + 文字」(若处在非水平容器中，可包裹在 horizontal group 内调用)。"""
    add_icon(icon_name, size=size, parent=parent)
    tkw = {"color": color}
    if text_tag:
        tkw["tag"] = text_tag
    if parent is not None:
        tkw["parent"] = parent
    return dpg.add_text(text, **tkw)


def render_rich_line(container_tag: str, segments: list[tuple], spacing: int = 4):
    """
    在指定水平容器 container_tag 中清空并重新渲染「图标 + 多色文字」富文本行。
    segments 元素格式：
      - ("icon", "ai") 或 ("icon", "shield", 18) -> 渲染 PNG 图标
      - ("text", "文本内容", (R, G, B))          -> 渲染指定颜色的文本
      - (" gap ",)                               -> 插入小间距
    """
    if not dpg.does_item_exist(container_tag):
        return
    dpg.delete_item(container_tag, children_only=True)
    for seg in segments:
        if not seg:
            continue
        kind = seg[0]
        if kind == "icon" and len(seg) >= 2:
            ic_name = str(seg[1])
            sz = int(seg[2]) if len(seg) >= 3 else 18
            add_icon(ic_name, size=sz, parent=container_tag)
        elif kind == "text" and len(seg) >= 2:
            txt = str(seg[1])
            col = seg[2] if len(seg) >= 3 and seg[2] else (230, 230, 235)
            dpg.add_text(txt, color=col, parent=container_tag)
