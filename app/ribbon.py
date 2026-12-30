"""Ленточное меню (Ribbon) для VisionPaint.

Содержит вкладки, группы, кнопки и выпадающие списки с поддержкой
клавиатурной навигации. Шрифт прокидывается через ``font_family``,
чтобы не зависеть от глобального состояния ``ThemeManager``.
"""

from __future__ import annotations

import re
import tkinter as tk
from collections.abc import Callable

import customtkinter as ctk

# ---------- палитра (согласована с window) ----------
BG_COLOR = "#000000"          # фон ленты
TAB_BG = "#0B0E12"            # неактивная вкладка / панель
TAB_HOVER = "#151B22"         # наведение на вкладку / кнопку
TAB_ACTIVE = "#0047AB"        # активная вкладка — кобальт
TAB_TEXT = "#FFFFFF"          # текст вкладок
GROUP_TITLE_COLOR = "#A8B0BA" # подписи групп

BTN_BG = "#0B0E12"            # фон кнопок
BTN_HOVER = "#151B22"         # наведение кнопок
BTN_TEXT = "#FFFFFF"          # текст кнопок
BTN_BORDER = "#0A3A80"        # рамка кнопок (приглушённый кобальт)

DROPDOWN_BG = "#0B0E12"       # фон выпадающего списка
DROPDOWN_HOVER = "#151B22"    # наведение выпадающего списка
DROPDOWN_TEXT = "#FFFFFF"     # текст выпадающего списка
DROPDOWN_BORDER = "#0A3A80"   # рамка выпадающего списка
DROPDOWN_BTN = "#0A3A80"      # кнопка-стрелка выпадающего списка
DROPDOWN_BTN_HOVER = "#0047AB"# кнопка-стрелка при наведении

BTN_HEIGHT = 32
FOCUS_BORDER = 2
FOCUS_COLOR = "#FFFFFF"
FOCUS_FALLBACK_COLOR = "#3E5A8A"


# ---------- валидаторы ----------


def validate_positive_number(value: str) -> bool:
    """True, если value — положительное число (int/float, запятая допустима)."""
    try:
        return float(value.strip().replace(",", ".")) > 0
    except (ValueError, AttributeError):
        return False


def validate_hex_color(value: str) -> bool:
    """True, если value — hex-цвет #RGB / #RRGGBB / #RRGGBBAA."""
    return bool(
        re.match(
            r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$",
            value.strip(),
        )
    )


# ---------- внутренние helpers ----------


def _get_entry(widget):
    """Возвращает внутренний tk.Entry у CTkComboBox (или None)."""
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
    """Реальный tk-виджет, забирающий фокус."""
    if isinstance(widget, ctk.CTkComboBox):
        entry = _get_entry(widget)
        if entry is not None:
            return entry
    return getattr(widget, "_canvas", None) or widget


# ---------- RibbonGroup ----------


class RibbonGroup(ctk.CTkFrame):
    """Группа виджетов внутри вкладки ленты."""

    def __init__(self, master, title: str, font_family: str | None = None, **kwargs):
        """Инициализирует группу с подписью и контейнером виджетов.

        Args:
            master: Родительский виджет.
            title: Подпись группы.
            font_family: Имя семейства шрифта для всех виджетов группы.
            **kwargs: Дополнительные аргументы для ``CTkFrame``.
        """
        super().__init__(master, fg_color="transparent", height=54, **kwargs)
        self.font_family = font_family
        self.title_label = ctk.CTkLabel(
            self,
            text=title,
            font=ctk.CTkFont(family=font_family, size=9, weight="bold"),
            text_color=GROUP_TITLE_COLOR,
            height=14,
        )
        self.title_label.pack(side="bottom", padx=4, pady=(0, 2))
        self.buttons: list[ctk.CTkButton] = []
        self.widgets: list = []  # все фокусируемые виджеты в порядке добавления

    def add_button(
        self, text: str, command, width: int = 80, height: int = BTN_HEIGHT, **kwargs
    ) -> ctk.CTkButton:
        """Добавляет кнопку в группу.

        Args:
            text: Надпись на кнопке.
            command: Колбэк, вызываемый по нажатию.
            width: Ширина кнопки.
            height: Высота кнопки.
            **kwargs: Дополнительные аргументы для ``CTkButton``.

        Returns:
            Созданная кнопка.
        """
        btn = ctk.CTkButton(
            self,
            text=text,
            width=width,
            height=height,
            corner_radius=6,
            font=ctk.CTkFont(family=self.font_family, size=11),
            fg_color=BTN_BG,
            hover_color=BTN_HOVER,
            text_color=BTN_TEXT,
            border_width=1,
            border_color=BTN_BORDER,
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
        """Добавляет выпадающий список в группу.

        ``editable=True`` создаёт ``CTkComboBox`` (ручной ввод),
        ``editable=False`` — ``CTkOptionMenu`` (только выбор из списка).

        Args:
            values: Значения списка.
            command: Колбэк, вызываемый при изменении значения.
            width: Ширина виджета.
            height: Высота виджета.
            editable: Разрешить ручной ввод.
            validate: Необязательный валидатор; если возвращает ``False``,
                ``command`` не вызывается.
            apply_on_enter: При ручном вводе применять значение только по
                Enter (выбор из списка применяется сразу).

        Returns:
            Созданный виджет (``CTkComboBox`` или ``CTkOptionMenu``).
        """
        var = ctk.StringVar(value=values[0] if values else "")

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
                    border_color=DROPDOWN_BORDER,
                    fg_color=DROPDOWN_BG,
                    button_color=DROPDOWN_BTN,
                    button_hover_color=DROPDOWN_BTN_HOVER,
                    text_color=DROPDOWN_TEXT,
                    dropdown_fg_color=DROPDOWN_BG,
                    dropdown_hover_color=DROPDOWN_HOVER,
                    dropdown_text_color=DROPDOWN_TEXT,
                    state="normal",
                )
            except TypeError:
                # старые версии CTk без state=...
                widget = ctk.CTkComboBox(
                    self,
                    values=values,
                    variable=var,
                    width=width,
                    height=height,
                    font=ctk.CTkFont(family=self.font_family, size=11),
                    corner_radius=6,
                    border_width=1,
                    border_color=DROPDOWN_BORDER,
                    fg_color=DROPDOWN_BG,
                    button_color=DROPDOWN_BTN,
                    button_hover_color=DROPDOWN_BTN_HOVER,
                    text_color=DROPDOWN_TEXT,
                    dropdown_fg_color=DROPDOWN_BG,
                    dropdown_hover_color=DROPDOWN_HOVER,
                    dropdown_text_color=DROPDOWN_TEXT,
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
                fg_color=DROPDOWN_BG,
                button_color=DROPDOWN_BTN,
                button_hover_color=DROPDOWN_BTN_HOVER,
                text_color=DROPDOWN_TEXT,
                dropdown_fg_color=DROPDOWN_BG,
                dropdown_hover_color=DROPDOWN_HOVER,
                dropdown_text_color=DROPDOWN_TEXT,
            )

        widget.pack(side="left", padx=4, pady=(4, 0), anchor="n")
        widget.widget = widget  # compat: g.add_dropdown(...).widget.set(...)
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
                # не глотаем молча — печатаем в stderr
                import traceback

                traceback.print_exc()

        if editable:
            entry = _get_entry(widget)
            if entry is not None:
                # 1) Живой ввод: читаем напрямую из entry на KeyRelease.
                if not apply_on_enter:
                    entry.bind(
                        "<KeyRelease>",
                        lambda e, en=entry: _apply(en.get()),
                        add="+",
                    )
                # 2) Enter — принудительное применение (полезно при apply_on_enter=True).
                entry.bind(
                    "<Return>",
                    lambda e, en=entry: (_apply(en.get()), "break")[1],
                    add="+",
                )
                entry.bind(
                    "<KP_Enter>",
                    lambda e, en=entry: (_apply(en.get()), "break")[1],
                    add="+",
                )

            # 3) Выбор из выпадающего списка — через trace.
            def _on_trace(*_):
                if apply_on_enter:
                    # ручной ввод применяется только по Enter,
                    # но выбор из списка (set значения) — сразу
                    if var.get() in values:
                        _apply(var.get())
                    return
                _apply(var.get())

            var.trace_add("write", _on_trace)
        else:
            # OptionMenu: значение меняется только через список → trace достаточно.
            var.trace_add("write", lambda *_: _apply(var.get()))

        self.widgets.append(widget)
        return widget


# ---------- RibbonTab ----------


class RibbonTab(ctk.CTkFrame):
    """Вкладка ленты, содержащая группы виджетов."""

    def __init__(self, master, title: str, font_family: str | None = None, **kwargs):
        """Инициализирует вкладку.

        Args:
            master: Родительский виджет.
            title: Название вкладки.
            font_family: Имя семейства шрифта для вложенных групп.
            **kwargs: Дополнительные аргументы для ``CTkFrame``.
        """
        super().__init__(master, fg_color="transparent", **kwargs)
        self.title = title
        self.font_family = font_family
        self.groups: list[RibbonGroup] = []

    def add_group(self, title: str) -> RibbonGroup:
        """Создаёт и добавляет группу во вкладку.

        Args:
            title: Подпись группы.

        Returns:
            Созданная группа.
        """
        grp = RibbonGroup(self, title, font_family=self.font_family)
        grp.pack(side="left", padx=(6, 0), pady=2, fill="y")
        self.groups.append(grp)
        return grp


# ---------- RibbonUI ----------


class RibbonUI(ctk.CTkFrame):
    """Ленточное меню с вкладками, группами и клавиатурной навигацией."""

    def __init__(self, master, font_family: str | None = None, **kwargs):
        """Инициализирует ленту.

        Args:
            master: Родительский виджет.
            font_family: Имя семейства шрифта для всех элементов ленты.
            **kwargs: Дополнительные аргументы для ``CTkFrame``.
        """
        super().__init__(
            master,
            fg_color=BG_COLOR,
            height=100,
            corner_radius=0,
            **kwargs,
        )
        self.font_family = font_family
        self.pack_propagate(False)

        self.tabs: dict[str, RibbonTab] = {}
        self._tab_order: list[str] = []
        self._focusables: list = []
        self._focusables_dirty: bool = True

        self.tab_bar = ctk.CTkFrame(self, fg_color=BG_COLOR, height=32)
        self.tab_bar.pack(fill="x", padx=8, pady=(4, 0))
        self.tab_bar.pack_propagate(False)

        self.content = ctk.CTkFrame(self, fg_color="transparent", height=60)
        self.content.pack(fill="both", expand=True, padx=8, pady=(0, 4))

        self.active: RibbonTab | None = None

    # ---------- публичный API ----------

    def add_tab(self, name: str) -> RibbonTab:
        """Добавляет вкладку с указанным названием.

        Если вкладка с таким именем уже существует, возвращает её.

        Args:
            name: Название вкладки.

        Returns:
            Созданная или существующая вкладка.
        """
        existing = self.tabs.get(name)
        if existing is not None:
            return existing

        tab = RibbonTab(self.content, name, font_family=self.font_family)
        tab.place(relx=0, rely=0, relwidth=1, relheight=1)
        tab.lower()
        self.tabs[name] = tab
        self._tab_order.append(name)

        btn = ctk.CTkButton(
            self.tab_bar,
            text=name,
            width=96,
            height=28,
            fg_color=TAB_BG,
            hover_color=TAB_HOVER,
            text_color=TAB_TEXT,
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
        """Делает вкладку активной.

        Args:
            name: Название вкладки.
        """
        new = self.tabs.get(name)
        if new is None or new is self.active:
            return
        if self.active is not None:
            self.active.button.configure(fg_color=TAB_BG, text_color=TAB_TEXT)
            self._set_takefocus(self.active.button, False)
        self.active = new
        new.button.configure(fg_color=TAB_ACTIVE, text_color="white")
        self._set_takefocus(new.button, True)
        new.lift()
        self._focusables_dirty = True

    def get_tab(self, name: str) -> RibbonTab | None:
        """Возвращает вкладку по названию или ``None``."""
        return self.tabs.get(name)

    # ---------- фокус ----------

    def _ensure_focusables(self):
        """Пересобирает список фокусируемых виджетов активной вкладки."""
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
        """Устанавливает ``-takefocus`` для виджета и его внутренних частей."""
        # Обёртка-фрейм никогда не фокусируется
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
        """Включает/выключает визуальную подсветку фокуса на виджете."""
        # Кнопки и ComboBox поддерживают border_width
        if isinstance(w, (ctk.CTkButton, ctk.CTkComboBox)):
            try:
                w.configure(
                    border_width=FOCUS_BORDER if on else 0, border_color=FOCUS_COLOR
                )
            except Exception:
                pass
            return

        # CTkOptionMenu — border_width не поддерживает, фолбэк на fg_color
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
        """Привязывает клавиатурные обработчики к кнопке вкладки."""
        self._set_takefocus(btn, False)
        btn.bind("<Left>", lambda e, n=name: self._tab_step(n, -1))
        btn.bind("<Right>", lambda e, n=name: self._tab_step(n, +1))
        btn.bind("<Up>", lambda e: "break")
        btn.bind("<Down>", lambda e: self._focus_first_content())
        btn.bind("<Tab>", lambda e, b=btn: self._cycle(b, +1))
        btn.bind("<Shift-Tab>", lambda e, b=btn: self._cycle(b, -1))
        btn.bind("<Return>", lambda e, n=name: self._activate_tab(n))
        btn.bind("<KP_Enter>", lambda e, n=name: self._activate_tab(n))
        btn.bind("<space>", lambda e, n=name: self._activate_tab(n))
        btn.bind("<Escape>", lambda e: self._clear_focus())
        btn.bind("<FocusIn>", lambda e, b=btn: self._set_focus_visual(b, True))
        btn.bind("<FocusOut>", lambda e, b=btn: self._set_focus_visual(b, False))

    def _bind_content_widget(self, w):
        """Привязывает клавиатурные обработчики к виджету содержимого."""
        self._set_takefocus(w, False)
        is_combo = isinstance(w, ctk.CTkComboBox)

        if is_combo:
            # НЕ вешаем стрелки/Enter/space — они нужны для ручного ввода.
            targets = [w]
            entry = _get_entry(w)
            if entry is not None:
                targets.append(entry)

            for t in targets:
                t.bind("<Tab>", lambda e, w=w: self._cycle(w, +1))
                t.bind("<Shift-Tab>", lambda e, w=w: self._cycle(w, -1))
                t.bind("<Escape>", lambda e: self._clear_focus())
                t.bind("<FocusIn>", lambda e, w=w: self._set_focus_visual(w, True))
                t.bind("<FocusOut>", lambda e, w=w: self._set_focus_visual(w, False))
        else:
            # Кнопки и CTkOptionMenu — полная навигация
            w.bind("<Left>", lambda e, w=w: self._content_step(w, -1))
            w.bind("<Right>", lambda e, w=w: self._content_step(w, +1))
            w.bind("<Up>", lambda e: self._focus_active_tab_button())
            w.bind("<Down>", lambda e: "break")
            w.bind("<Tab>", lambda e, w=w: self._cycle(w, +1))
            w.bind("<Shift-Tab>", lambda e, w=w: self._cycle(w, -1))
            w.bind("<Return>", lambda e, w=w: self._invoke(w))
            w.bind("<KP_Enter>", lambda e, w=w: self._invoke(w))
            w.bind("<space>", lambda e, w=w: self._invoke(w))
            w.bind("<Escape>", lambda e: self._clear_focus())
            w.bind("<FocusIn>", lambda e, w=w: self._set_focus_visual(w, True))
            w.bind("<FocusOut>", lambda e, w=w: self._set_focus_visual(w, False))

    def _focus(self, w):
        """Переводит фокус на виджет (для ComboBox — на внутренний entry)."""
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
        """Снимает фокус с текущего виджета ленты."""
        try:
            self.winfo_toplevel().focus_set()
        except Exception:
            pass
        return "break"

    # ---------- навигация ----------

    def _cycle_list(self):
        """Возвращает список виджетов для циклического обхода по Tab."""
        items = []
        if self.active is not None:
            items.append(self.active.button)
        items.extend(self._focusables)
        return items

    def _cycle(self, w, direction: int):
        """Переводит фокус на следующий/предыдущий виджет по Tab."""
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
        """Переводит фокус между виджетами содержимого по стрелкам."""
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
        """Переключает активную вкладку по стрелкам влево/вправо."""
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
        """Переводит фокус на первый виджет активной вкладки."""
        self._ensure_focusables()
        if self._focusables:
            self._focus(self._focusables[0])
        return "break"

    def _focus_active_tab_button(self):
        """Переводит фокус на кнопку активной вкладки."""
        if self.active is not None:
            self._focus(self.active.button)
        return "break"

    def _activate_tab(self, name: str):
        """Активирует вкладку и переводит фокус на её кнопку."""
        self.select(name)
        self._focus(self.tabs[name].button)
        return "break"

    def _invoke(self, w):
        """Вызывает действие виджета (кнопка / открытие списка OptionMenu)."""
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