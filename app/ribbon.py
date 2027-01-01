"""Ленточное меню (Ribbon) для VisionPaint с поддержкой тем."""

from __future__ import annotations

import re
import tkinter as tk
from collections.abc import Callable

import customtkinter as ctk

BG_COLOR = "#111111"
TAB_BG = "#222222"
TAB_HOVER = "#2E2E2E"
TAB_ACTIVE = "#0047AA"
TAB_TEXT = "#EEEEEE"
GROUP_TITLE_COLOR = "#BBBBBB"
BTN_BG = "#222222"
BTN_HOVER = "#2E2E2E"
BTN_TEXT = "#EEEEEE"
BTN_BORDER = "#0A3A80"
DROPDOWN_BG = "#222222"
DROPDOWN_HOVER = "#2E2E2E"
DROPDOWN_TEXT = "#EEEEEE"
DROPDOWN_BORDER = "#0A3A80"
DROPDOWN_BTN = "#0A3A80"
DROPDOWN_BTN_HOVER = "#0047AA"
BTN_HEIGHT = 32
FOCUS_BORDER = 2
FOCUS_COLOR = "#FFFFFF"
FOCUS_FALLBACK_COLOR = "#3E5A8A"


def validate_positive_number(value: str) -> bool:
    try:
        return float(value.strip().replace(",", ".")) > 0
    except (ValueError, AttributeError):
        return False


def validate_hex_color(value: str) -> bool:
    return bool(
        re.match(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$", value.strip())
    )


def _get_entry(widget):
    entry = getattr(widget, "_entry", None)
    if isinstance(entry, tk.Entry):
        return entry
    try:
        for child in widget.winfo_children():
            if isinstance(child, tk.Entry):
                return child
    except Exception:
        pass
    return None


def _focus_target(widget):
    if isinstance(widget, ctk.CTkComboBox):
        entry = _get_entry(widget)
        if entry is not None:
            return entry
    return getattr(widget, "_canvas", None) or widget


class RibbonGroup(ctk.CTkFrame):
    def __init__(
        self,
        master,
        title: str,
        font_family: str | None = None,
        theme: dict | None = None,
        **kwargs,
    ):
        super().__init__(master, fg_color="transparent", height=54, **kwargs)
        self.font_family = font_family
        self.theme = theme or {}
        t = self.theme
        self.title_label = ctk.CTkLabel(
            self,
            text=title,
            font=ctk.CTkFont(family=font_family, size=9, weight="bold"),
            text_color=t.get("secondary_text", GROUP_TITLE_COLOR),
            height=14,
        )
        self.title_label.pack(side="bottom", padx=4, pady=(0, 2))
        self.buttons: list[ctk.CTkButton] = []
        self.widgets: list = []

    def _apply_theme_to_widgets(self, t: dict) -> None:
        self.theme = t
        self.title_label.configure(
            text_color=t.get("secondary_text", GROUP_TITLE_COLOR)
        )
        for w in self.widgets:
            if isinstance(w, ctk.CTkButton):
                w.configure(
                    fg_color=t.get("control_bg", BTN_BG),
                    hover_color=t.get("control_hover", BTN_HOVER),
                    text_color=t.get("primary_text", BTN_TEXT),
                    border_color=t.get("border", BTN_BORDER),
                )
            elif isinstance(w, ctk.CTkOptionMenu):
                w.configure(
                    fg_color=t.get("control_bg", DROPDOWN_BG),
                    button_color=t.get("accent", DROPDOWN_BTN),
                    button_hover_color=t.get("accent", DROPDOWN_BTN_HOVER),
                    text_color=t.get("primary_text", DROPDOWN_TEXT),
                    dropdown_fg_color=t.get("dropdown_bg", DROPDOWN_BG),
                    dropdown_hover_color=t.get("dropdown_hover", DROPDOWN_HOVER),
                    dropdown_text_color=t.get("primary_text", DROPDOWN_TEXT),
                )
            elif isinstance(w, ctk.CTkComboBox):
                w.configure(
                    fg_color=t.get("control_bg", DROPDOWN_BG),
                    button_color=t.get("accent", DROPDOWN_BTN),
                    button_hover_color=t.get("accent", DROPDOWN_BTN_HOVER),
                    text_color=t.get("primary_text", DROPDOWN_TEXT),
                    border_color=t.get("border", DROPDOWN_BORDER),
                    dropdown_fg_color=t.get("dropdown_bg", DROPDOWN_BG),
                    dropdown_hover_color=t.get("dropdown_hover", DROPDOWN_HOVER),
                    dropdown_text_color=t.get("primary_text", DROPDOWN_TEXT),
                )

    def add_button(
        self, text: str, command, width: int = 80, height: int = BTN_HEIGHT, **kwargs
    ) -> ctk.CTkButton:
        t = self.theme
        btn = ctk.CTkButton(
            self,
            text=text,
            width=width,
            height=height,
            corner_radius=6,
            font=ctk.CTkFont(family=self.font_family, size=11),
            fg_color=t.get("control_bg", BTN_BG),
            hover_color=t.get("control_hover", BTN_HOVER),
            text_color=t.get("primary_text", BTN_TEXT),
            border_width=1,
            border_color=t.get("border", BTN_BORDER),
            **kwargs,
        )
        btn.configure(command=command)
        btn.pack(side="left", padx=4, pady=(4, 0), anchor="n")
        self.buttons.append(btn)
        self.widgets.append(btn)
        return btn

    def add_dropdown(
        self,
        values: list[str],
        command: Callable[[str], None],
        width: int = 140,
        height: int = BTN_HEIGHT,
        editable: bool = False,
        validate: Callable[[str], bool] | None = None,
        apply_on_enter: bool = False,
    ):
        var = ctk.StringVar(value=values[0] if values else "")
        t = self.theme
        fg = t.get("control_bg", DROPDOWN_BG)
        border = t.get("border", DROPDOWN_BORDER)
        btn_bg = t.get("accent", DROPDOWN_BTN)
        btn_hover = t.get("accent", DROPDOWN_BTN_HOVER)
        text = t.get("primary_text", DROPDOWN_TEXT)
        dd_bg = t.get("dropdown_bg", DROPDOWN_BG)
        dd_hover = t.get("dropdown_hover", DROPDOWN_HOVER)
        if editable:
            try:
                widget = ctk.CTkComboBox(
                    self,
                    values=values,
                    variable=var,
                    width=width,
                    height=height,
                    font=ctk.CTkFont(family=self.font_family, size=11),
                    corner_radius=6,
                    border_width=1,
                    border_color=border,
                    fg_color=fg,
                    button_color=btn_bg,
                    button_hover_color=btn_hover,
                    text_color=text,
                    dropdown_fg_color=dd_bg,
                    dropdown_hover_color=dd_hover,
                    dropdown_text_color=text,
                    state="normal",
                )
            except TypeError:
                widget = ctk.CTkComboBox(
                    self,
                    values=values,
                    variable=var,
                    width=width,
                    height=height,
                    font=ctk.CTkFont(family=self.font_family, size=11),
                    corner_radius=6,
                    border_width=1,
                    border_color=border,
                    fg_color=fg,
                    button_color=btn_bg,
                    button_hover_color=btn_hover,
                    text_color=text,
                    dropdown_fg_color=dd_bg,
                    dropdown_hover_color=dd_hover,
                    dropdown_text_color=text,
                )
        else:
            widget = ctk.CTkOptionMenu(
                self,
                values=values,
                variable=var,
                width=width,
                height=height,
                font=ctk.CTkFont(family=self.font_family, size=11),
                corner_radius=6,
                fg_color=fg,
                button_color=btn_bg,
                button_hover_color=btn_hover,
                text_color=text,
                dropdown_fg_color=dd_bg,
                dropdown_hover_color=dd_hover,
                dropdown_text_color=text,
            )
        widget.pack(side="left", padx=4, pady=(4, 0), anchor="n")
        widget.widget = widget
        widget._ribbon_var = var
        widget._ribbon_validate = validate
        widget._ribbon_command = command

        def _apply(val: str):
            if validate is not None:
                try:
                    if not validate(val):
                        return
                except Exception:
                    return
            try:
                command(val)
            except Exception:
                import traceback

                traceback.print_exc()

        if editable:
            entry = _get_entry(widget)
            if entry is not None:
                if not apply_on_enter:
                    entry.bind(
                        "<KeyRelease>", lambda _, en=entry: _apply(en.get()), add="+"
                    )
                entry.bind(
                    "<Return>",
                    lambda _, en=entry: (_apply(en.get()), "break")[1],
                    add="+",
                )
                entry.bind(
                    "<KP_Enter>",
                    lambda _, en=entry: (_apply(en.get()), "break")[1],
                    add="+",
                )

            def _on_trace(*_):
                if apply_on_enter:
                    if var.get() in values:
                        _apply(var.get())
                    return
                _apply(var.get())

            var.trace_add("write", _on_trace)
        else:
            var.trace_add("write", lambda *_: _apply(var.get()))
        self.widgets.append(widget)
        return widget


class RibbonTab(ctk.CTkFrame):
    def __init__(
        self,
        master,
        title: str,
        font_family: str | None = None,
        theme: dict | None = None,
        **kwargs,
    ):
        super().__init__(master, fg_color="transparent", **kwargs)
        self.title = title
        self.font_family = font_family
        self.theme = theme or {}
        self.groups: list[RibbonGroup] = []

    def add_group(self, title: str) -> RibbonGroup:
        grp = RibbonGroup(self, title, font_family=self.font_family, theme=self.theme)
        grp.pack(side="left", padx=(6, 0), pady=2, fill="y")
        self.groups.append(grp)
        return grp


class RibbonUI(ctk.CTkFrame):
    def __init__(
        self,
        master,
        font_family: str | None = None,
        theme: dict | None = None,
        **kwargs,
    ):
        super().__init__(
            master, fg_color=BG_COLOR, height=100, corner_radius=0, **kwargs
        )
        self.font_family = font_family
        self.theme = dict(theme) if theme else {}
        self.pack_propagate(False)
        self.tabs: dict[str, RibbonTab] = {}
        self._tab_order: list[str] = []
        self._focusables: list = []
        self._focusables_dirty: bool = True
        self.tab_bar = ctk.CTkFrame(
            self, fg_color=self.theme.get("app_bg", BG_COLOR), height=32
        )
        self.tab_bar.pack(fill="x", padx=8, pady=(4, 0))
        self.tab_bar.pack_propagate(False)
        self.content = ctk.CTkFrame(self, fg_color="transparent", height=60)
        self.content.pack(fill="both", expand=True, padx=8, pady=(0, 4))
        self.active: RibbonTab | None = None

    def add_tab(self, name: str) -> RibbonTab:
        existing = self.tabs.get(name)
        if existing is not None:
            return existing
        tab = RibbonTab(
            self.content, name, font_family=self.font_family, theme=self.theme
        )
        tab.place(relx=0, rely=0, relwidth=1, relheight=1)
        tab.lower()
        self.tabs[name] = tab
        self._tab_order.append(name)
        t = self.theme
        btn = ctk.CTkButton(
            self.tab_bar,
            text=name,
            width=96,
            height=28,
            fg_color=t.get("panel_bg", TAB_BG),
            hover_color=t.get("control_hover", TAB_HOVER),
            text_color=t.get("primary_text", TAB_TEXT),
            corner_radius=6,
            border_width=0,
            font=ctk.CTkFont(family=self.font_family, size=11),
            command=lambda n=name: self.select(n),
        )
        btn.pack(side="left", padx=(0, 6))
        tab.button = btn
        self._bind_tab_button(btn, name)
        if self.active is None:
            self.select(name)
        return tab

    def select(self, name: str):
        new = self.tabs.get(name)
        if new is None or new is self.active:
            return
        t = self.theme
        if self.active is not None:
            self.active.button.configure(
                fg_color=t.get("panel_bg", TAB_BG),
                text_color=t.get("primary_text", TAB_TEXT),
            )
            self._set_takefocus(self.active.button, False)
        self.active = new
        new.button.configure(
            fg_color=t.get("accent", TAB_ACTIVE),
            text_color=t.get("primary_text", TAB_TEXT),
        )
        self._set_takefocus(new.button, True)
        new.lift()
        self._focusables_dirty = True

    def get_tab(self, name: str) -> RibbonTab | None:
        return self.tabs.get(name)

    def apply_theme(self, theme: dict) -> None:
        self.theme = dict(theme) if theme else {}
        t = self.theme
        self.configure(fg_color=t.get("app_bg", BG_COLOR))
        self.tab_bar.configure(fg_color=t.get("app_bg", BG_COLOR))
        self.content.configure(fg_color="transparent")
        for tab in self.tabs.values():
            tab.configure(fg_color="transparent")
            tab.theme = t
            for grp in tab.groups:
                grp._apply_theme_to_widgets(t)
            if hasattr(tab, "button"):
                active = tab is self.active
                tab.button.configure(
                    fg_color=t.get("accent", TAB_ACTIVE)
                    if active
                    else t.get("panel_bg", TAB_BG),
                    hover_color=t.get("control_hover", TAB_HOVER),
                    text_color=t.get("primary_text", TAB_TEXT),
                )

    def _ensure_focusables(self):
        if not self._focusables_dirty:
            return
        self._focusables = []
        if self.active is not None:
            for grp in self.active.groups:
                for w in grp.widgets:
                    if not getattr(w, "_ribbon_bound", False):
                        self._bind_content_widget(w)
                        w._ribbon_bound = True
                    self._focusables.append(w)
        self._focusables_dirty = False

    def _set_takefocus(self, widget, value: bool):
        if hasattr(widget, "_canvas") or hasattr(widget, "_entry"):
            try:
                widget.tk.call(widget._w, "configure", "-takefocus", 0)
            except Exception:
                pass
        if isinstance(widget, ctk.CTkComboBox):
            entry = _get_entry(widget)
            if entry is not None:
                try:
                    entry.tk.call(
                        entry._w, "configure", "-takefocus", 1 if value else 0
                    )
                except Exception:
                    pass
            return
        target = _focus_target(widget)
        try:
            target.tk.call(target._w, "configure", "-takefocus", 1 if value else 0)
        except Exception:
            try:
                target.configure(takefocus=1 if value else 0)
            except Exception:
                pass

    def _set_focus_visual(self, w, on: bool):
        if isinstance(w, (ctk.CTkButton, ctk.CTkComboBox)):
            try:
                w.configure(
                    border_width=FOCUS_BORDER if on else 0, border_color=FOCUS_COLOR
                )
            except Exception:
                pass
            return
        if isinstance(w, ctk.CTkOptionMenu):
            try:
                w.configure(
                    border_width=FOCUS_BORDER if on else 0, border_color=FOCUS_COLOR
                )
                return
            except Exception:
                pass
            try:
                if on:
                    if not hasattr(w, "_ribbon_saved_fg"):
                        w._ribbon_saved_fg = w.cget("fg_color")
                    w.configure(fg_color=FOCUS_FALLBACK_COLOR)
                else:
                    if hasattr(w, "_ribbon_saved_fg"):
                        w.configure(fg_color=w._ribbon_saved_fg)
            except Exception:
                pass

    def _bind_tab_button(self, btn, name: str):
        self._set_takefocus(btn, False)
        btn.bind("<Left>", lambda _, n=name: self._tab_step(n, -1))
        btn.bind("<Right>", lambda _, n=name: self._tab_step(n, +1))
        btn.bind("<Up>", lambda _: "break")
        btn.bind("<Down>", lambda _: self._focus_first_content())
        btn.bind("<Tab>", lambda _, b=btn: self._cycle(b, +1))
        btn.bind("<Shift-Tab>", lambda _, b=btn: self._cycle(b, -1))
        btn.bind("<Return>", lambda _, n=name: self._activate_tab(n))
        btn.bind("<KP_Enter>", lambda _, n=name: self._activate_tab(n))
        btn.bind("<space>", lambda _, n=name: self._activate_tab(n))
        btn.bind("<Escape>", lambda _: self._clear_focus())
        btn.bind("<FocusIn>", lambda _, b=btn: self._set_focus_visual(b, True))
        btn.bind("<FocusOut>", lambda _, b=btn: self._set_focus_visual(b, False))

    def _bind_content_widget(self, w):
        self._set_takefocus(w, False)
        is_combo = isinstance(w, ctk.CTkComboBox)
        if is_combo:
            targets = [w]
            entry = _get_entry(w)
            if entry is not None:
                targets.append(entry)
            for tgt in targets:
                tgt.bind("<Tab>", lambda _, w=w: self._cycle(w, +1))
                tgt.bind("<Shift-Tab>", lambda _, w=w: self._cycle(w, -1))
                tgt.bind("<Escape>", lambda _: self._clear_focus())
                tgt.bind("<FocusIn>", lambda _, w=w: self._set_focus_visual(w, True))
                tgt.bind("<FocusOut>", lambda _, w=w: self._set_focus_visual(w, False))
        else:
            w.bind("<Left>", lambda _, w=w: self._content_step(w, -1))
            w.bind("<Right>", lambda _, w=w: self._content_step(w, +1))
            w.bind("<Up>", lambda _: self._focus_active_tab_button())
            w.bind("<Down>", lambda _: "break")
            w.bind("<Tab>", lambda _, w=w: self._cycle(w, +1))
            w.bind("<Shift-Tab>", lambda _, w=w: self._cycle(w, -1))
            w.bind("<Return>", lambda _, w=w: self._invoke(w))
            w.bind("<KP_Enter>", lambda _, w=w: self._invoke(w))
            w.bind("<space>", lambda _, w=w: self._invoke(w))
            w.bind("<Escape>", lambda _: self._clear_focus())
            w.bind("<FocusIn>", lambda _, w=w: self._set_focus_visual(w, True))
            w.bind("<FocusOut>", lambda _, w=w: self._set_focus_visual(w, False))

    def _focus(self, w):
        try:
            target = _focus_target(w)
            target.focus_set()
            if isinstance(w, ctk.CTkComboBox):
                try:
                    target.focus_force()
                except Exception:
                    pass
        except Exception:
            pass

    def _clear_focus(self):
        try:
            self.winfo_toplevel().focus_set()
        except Exception:
            pass
        return "break"

    def _cycle_list(self):
        items = []
        if self.active is not None:
            items.append(self.active.button)
        items.extend(self._focusables)
        return items

    def _cycle(self, w, direction: int):
        self._ensure_focusables()
        items = self._cycle_list()
        if not items:
            return "break"
        try:
            i = items.index(w)
        except ValueError:
            i = -1 if direction > 0 else 0
        i = (i + direction) % len(items)
        self._focus(items[i])
        return "break"

    def _content_step(self, w, direction: int):
        self._ensure_focusables()
        if not self._focusables:
            return "break"
        try:
            i = self._focusables.index(w)
        except ValueError:
            return "break"
        i = (i + direction) % len(self._focusables)
        self._focus(self._focusables[i])
        return "break"

    def _tab_step(self, name: str, direction: int):
        if not self._tab_order:
            return "break"
        try:
            i = self._tab_order.index(name)
        except ValueError:
            return "break"
        i = (i + direction) % len(self._tab_order)
        target = self._tab_order[i]
        self.select(target)
        self._focus(self.tabs[target].button)
        return "break"

    def _focus_first_content(self):
        self._ensure_focusables()
        if self._focusables:
            self._focus(self._focusables[0])
        return "break"

    def _focus_active_tab_button(self):
        if self.active is not None:
            self._focus(self.active.button)
        return "break"

    def _activate_tab(self, name: str):
        self.select(name)
        self._focus(self.tabs[name].button)
        return "break"

    def _invoke(self, w):
        if isinstance(w, ctk.CTkButton):
            cmd = getattr(w, "_command", None)
            if callable(cmd):
                try:
                    cmd()
                except Exception:
                    import traceback

                    traceback.print_exc()
        elif isinstance(w, ctk.CTkOptionMenu):
            for attr in ("_clicked", "_open_dropdown_menu", "_toggle_dropdown"):
                fn = getattr(w, attr, None)
                if callable(fn):
                    try:
                        fn()
                        break
                    except Exception:
                        continue
        return "break"
