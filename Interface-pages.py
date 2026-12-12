import math
import random
import time
import tkinter as tk
from datetime import datetime

import customtkinter as ctk

BG = "#0E1014"
TOPBAR_BG = "#0E1014"
PANEL_BG = "#151922"
PANEL_BORDER = "#232A38"
PLACEHOLDER_BG = "#12151C"
TEXT = "#E6EAF2"
TEXT_MUTED = "#8790A3"
ACCENT = "#4F8DF7"
HOVER = "#1E2430"
BUTTON_ACTIVE_BG = "#1C2333"

WINDOW_W = 1920
WINDOW_H = 1080
FULLSCREEN = False

TOPBAR_H = 72
MENU_W = 300
BUTTON_SIZE = 44
BUTTON_MARGIN = 16
ANIM_MS = 300
ABOUT_FADE_MS = 700
FRAME_MS = 10
FONT = "Segoe UI"

MENU_ITEMS = ("Главная", "Режим рисования 1", "Режим рисования 2", "Настройки", "О программе") # Кнопки меню, режимы приложения

BODY_TEXT = "#B4BFD2"
GREETING_TEXT = "#8B95A8"


def greeting_for_hour(hour):
    if 5 <= hour < 9:
        return f"Уже проснулись? \u2615"
    if 9 <= hour < 12:
        return "С добрым утром \u2600\uFE0F"
    if 12 <= hour < 18:
        return f"Добрый день \U0001F324\uFE0F"
    if 18 <= hour < 22:
        return "Еще работаете? \U0001F4A1"
    return f"Доброй ночи \U0001F319"


ABOUT_TEXT = """VisionPaint: интерактивная система бесконтактного рисования жестами на базе компьютерного зрения для развития когнитивных навыков.

Развитие мелкой моторики, пространственного воображения и творческих навыков у школьников традиционно опирается на физические материалы или классические манипуляторы (мышь, планшет). При этом большинство существующих демонстрационных систем жестового управления либо остаются поверхностными технологическими устройствами без педагогического наполнения, либо требуют дорогостоящего оборудования виртуальной реальности (VR/AR шлемы, датчики-перчатки). Создание доступного бесконтактного графического комплекса на базе стандартной веб-камеры решает проблему вовлечения детей в мир IT и цифрового творчества: технология превращает обучение рисованию в увлекательный интерактивный процесс с объективной автоматической оценкой соответствия эталону и тренировкой координации движений в пространстве.

Наставник: Фаридун Файзиев

Разработчики приложения:
Григорьев Александр, Симаков Роман, Чупахин Александр - интерфейс приложения
Александров Александр - трекинг
Григорьев Никита - сглаживание
Захаров Кирилл - фильтрация"""


def mix_color(start, end, t):
    first = start.lstrip("#")
    second = end.lstrip("#")
    channels = [
        round(int(first[i:i + 2], 16) + (int(second[i:i + 2], 16) - int(first[i:i + 2], 16)) * t)
        for i in (0, 2, 4)
    ]
    return "#{:02X}{:02X}{:02X}".format(*channels)


def ease_out_cubic(t):
    return 1.0 - (1.0 - t) ** 3


class MenuButton(tk.Canvas):
    def __init__(self, master, command, size=BUTTON_SIZE):
        super().__init__(
            master,
            width=size,
            height=size,
            bg=TOPBAR_BG,
            highlightthickness=0,
            borderwidth=0,
            cursor="hand2",
        )
        self._command = command
        self._hovered = False
        self._active = False

        self._bg_item = self._rounded_rect(1, 1, size - 1, size - 1, 10, fill=TOPBAR_BG)

        center = size / 2
        half = size * 0.23
        gap = size * 0.15
        self._lines = [
            self.create_line(
                center - half,
                center + offset,
                center + half,
                center + offset,
                width=2,
                fill=TEXT,
                capstyle="round",
            )
            for offset in (-gap, 0.0, gap)
        ]

        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)

    def _rounded_rect(self, x1, y1, x2, y2, radius, steps=8, **kwargs):
        centers = (
            (x2 - radius, y1 + radius, -90),
            (x2 - radius, y2 - radius, 0),
            (x1 + radius, y2 - radius, 90),
            (x1 + radius, y1 + radius, 180),
        )
        points = []
        for cx, cy, start in centers:
            for index in range(steps + 1):
                angle = math.radians(start + 90 * index / steps)
                points.append(cx + radius * math.cos(angle))
                points.append(cy + radius * math.sin(angle))
        return self.create_polygon(points, smooth=False, outline="", **kwargs)

    def _on_enter(self, _event=None):
        self._hovered = True
        self._refresh()

    def _on_leave(self, _event=None):
        self._hovered = False
        self._refresh()

    def _on_click(self, _event=None):
        self._command()

    def set_active(self, active):
        self._active = active
        self._refresh()

    def _refresh(self):
        if self._active:
            bg = BUTTON_ACTIVE_BG
            line = ACCENT
        elif self._hovered:
            bg = HOVER
            line = "#FFFFFF"
        else:
            bg = TOPBAR_BG
            line = TEXT

        self.itemconfigure(self._bg_item, fill=bg, outline=bg)
        for item in self._lines:
            self.itemconfigure(item, fill=line)


class SubmitButton(tk.Canvas):
    def __init__(self, master, command, scale=1.0):
        size = round(36 * scale)
        super().__init__(
            master,
            width=size,
            height=size,
            bg=PANEL_BG,
            highlightthickness=0,
            borderwidth=0,
            cursor="hand2",
        )
        self._command = command
        self._circle = self.create_oval(1, 1, size - 1, size - 1, fill=ACCENT, outline="")

        center = size / 2
        tip = center - 8 * scale
        head = 6 * scale
        width = 3
        self.create_line(center, tip, center, center + 8 * scale, width=width, fill="#FFFFFF", capstyle="round")
        self.create_line(center, tip, center - head, center - 2 * scale, width=width, fill="#FFFFFF", capstyle="round")
        self.create_line(center, tip, center + head, center - 2 * scale, width=width, fill="#FFFFFF", capstyle="round")

        self.bind("<Enter>", lambda _event: self.itemconfigure(self._circle, fill="#3E7BE0"))
        self.bind("<Leave>", lambda _event: self.itemconfigure(self._circle, fill=ACCENT))
        self.bind("<Button-1>", self._on_click)

    def _on_click(self, _event=None):
        self._command()

    def invoke(self):
        self._command()


class FallingSquaresCanvas(ctk.CTkCanvas):
    def __init__(self, master, **kwargs):
        super().__init__(master, bg=PLACEHOLDER_BG, highlightthickness=0, bd=0, **kwargs)
        self._squares = []
        self._area = (0, 0)
        self._job = None
        self.bind("<Configure>", self._on_configure)

    def _on_configure(self, event):
        if (event.width, event.height) == self._area:
            return
        self._area = (event.width, event.height)
        self._rebuild()

    def _rebuild(self):
        self.delete("all")
        self._squares = []
        width, height = self._area
        if width < 10 or height < 10:
            return
        count = max(24, min(120, round(width * height / 16000)))
        for _ in range(count):
            self._spawn(random.uniform(-height, height))
        if self._job is None:
            self._job = self.after(FRAME_MS, self._tick)

    def _spawn(self, y=None):
        width, height = self._area
        size = random.randint(8, 38)
        x = random.randint(0, max(width - size, 1))
        if y is None:
            y = -size
        color = mix_color(PLACEHOLDER_BG, ACCENT, random.uniform(0.12, 1.0))
        item = self.create_rectangle(x, y, x + size, y + size, fill=color, outline="")
        self._squares.append([item, size, random.uniform(0.1, 0.375)])

    def _tick(self):
        height = self._area[1]
        for item, size, speed in self._squares:
            coords = self.coords(item)
            if not coords:
                continue
            if coords[1] > height:
                width = self._area[0]
                x = random.randint(0, max(width - size, 1))
                self.coords(item, x, -size, x + size, 0)
                self.itemconfigure(item, fill=mix_color(PLACEHOLDER_BG, ACCENT, random.uniform(0.12, 1.0)))
            else:
                self.coords(item, coords[0], coords[1] + speed, coords[2], coords[3] + speed)
        self._job = self.after(FRAME_MS, self._tick)

    def stop(self):
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None


class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BG)
        self.title("app-v0.1.0")
        self.resizable(False, False)
        if FULLSCREEN:
            self.attributes("-fullscreen", True)
        else:
            self.geometry(f"{WINDOW_W}x{WINDOW_H}+0+0")

        self._anim_job = None
        self._progress = 0.0
        self._menu_open = False
        self._panel_height = WINDOW_H - TOPBAR_H
        self._open_y = TOPBAR_H
        self._hidden_y = -self._panel_height
        self.current_page = "Главная"
        self.printed_text = ""
        self.greeting_text = greeting_for_hour(datetime.now().hour)
        self.pages = {}
        self.menu_buttons = {}
        self.about_labels = []
        self.about_colors = []
        self._about_anim_job = None
        self._page_handlers = {
            "Главная": self.open_home,
            "Режим рисования 1": self.open_mode_1,
            "Режим рисования 2": self.open_mode_2,
            "Настройки": self.open_settings,
            "О программе": self.open_about,
        }

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.shell = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        self.shell.grid(row=0, column=0, sticky="nsew")
        self.shell.grid_rowconfigure(1, weight=1)
        self.shell.grid_columnconfigure(0, weight=1)

        self._build_content()
        self._build_pages()
        self._build_menu()

        self.topbar.lift()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind("<Configure>", self._sync_menu_geometry)
        self.update_idletasks()
        self._sync_menu_geometry()
        self._show_page("Главная")

    def _build_content(self):
        self.topbar = ctk.CTkFrame(self.shell, height=TOPBAR_H, fg_color=TOPBAR_BG, corner_radius=0)
        self.topbar.grid(row=0, column=0, sticky="ew")
        self.topbar.grid_propagate(False)

        self.menu_button = MenuButton(self.topbar, command=self.toggle_menu)
        self.menu_button.place(x=BUTTON_MARGIN, rely=0.5, anchor="w")

        self.content_area = ctk.CTkFrame(self.shell, fg_color=BG, corner_radius=0)
        self.content_area.grid(row=1, column=0, sticky="nsew")
        self.content_area.grid_rowconfigure(0, weight=1)
        self.content_area.grid_columnconfigure(0, weight=1)

    def _build_pages(self):
        for name in MENU_ITEMS:
            page = ctk.CTkFrame(self.content_area, fg_color=BG, corner_radius=0)
            page.grid(row=0, column=0, sticky="nsew")
            self.pages[name] = page

        self._build_home_page(self.pages["Главная"])
        self._build_about_page(self.pages["О программе"])

    def _build_home_page(self, page):
        self.home_title = ctk.CTkLabel(
            self.topbar,
            text="Vision Paint - платформа для рисования",
            font=(FONT, 26, "bold"),
            text_color="#9AA3B4",
            fg_color="transparent",
        )
        self.home_title.place(x=104, rely=0.5, anchor="w")

        self.home_content = ctk.CTkFrame(
            page,
            fg_color=PLACEHOLDER_BG,
            corner_radius=18,
            border_width=1,
            border_color=PANEL_BORDER,
        )
        self.home_content.place(relx=0.5, rely=0.5, anchor="center", relwidth=0.86, relheight=0.66, y=-70)

        self.squares = FallingSquaresCanvas(self.home_content)
        self.squares.place(x=20, y=20, relwidth=1, width=-40, relheight=1, height=-40)

        self.greeting_label = ctk.CTkLabel(
            page,
            text=self.greeting_text,
            font=(FONT, 16),
            text_color=GREETING_TEXT,
            fg_color="transparent",
        )
        self.greeting_label.place(relx=0.5, rely=0.92, y=-26, anchor="n")

        self._text_var = tk.StringVar()
        self._text_var.trace_add("write", self._on_text_changed)
        self.text_input = ctk.CTkEntry(
            page,
            textvariable=self._text_var,
            height=44,
            corner_radius=22,
            fg_color=PANEL_BG,
            border_width=1,
            border_color=PANEL_BORDER,
            text_color=TEXT,
            font=(FONT, 14),
        )
        self.text_input.place(relx=0.5, rely=0.78, anchor="n", relwidth=0.5)

        self.input_placeholder = ctk.CTkLabel(
            self.text_input,
            text="Поиск заданий",
            font=(FONT, 14),
            text_color=TEXT_MUTED,
            fg_color="transparent",
        )
        self.input_placeholder.place(x=22, rely=0.5, anchor="w")
        self.input_placeholder.bind("<Button-1>", self._focus_input)
        self.text_input.bind("<FocusIn>", self._hide_placeholder)
        self.text_input.bind("<FocusOut>", self._show_placeholder)

        self.submit_button = SubmitButton(
            self.text_input,
            command=self._submit_text,
            scale=ctk.ScalingTracker.get_widget_scaling(self),
        )
        self.submit_button.place(relx=1.0, rely=0.5, anchor="e", x=-8)
        self.text_input.bind("<Return>", self._submit_text)

    def _submit_text(self, _event=None):
        text = self.text_input.get()
        self.text_input.delete(0, "end")
        self.printed_text = text
        self._show_placeholder()
        return "break"

    def _on_text_changed(self, *_):
        self.printed_text = self._text_var.get()
        if self.printed_text:
            self._hide_placeholder()
        else:
            self._show_placeholder()

    def _hide_placeholder(self, _event=None):
        self.input_placeholder.place_forget()

    def _focus_input(self, _event=None):
        self.text_input.focus_set()
        self._hide_placeholder()

    def _show_placeholder(self, _event=None):
        if not self.text_input.get():
            self.input_placeholder.place(x=22, rely=0.5, anchor="w")

    def _build_about_page(self, page):
        scale = ctk.ScalingTracker.get_widget_scaling(self)
        self.about_panel = ctk.CTkFrame(page, fg_color="transparent")
        self.about_panel.place(relx=0.5, rely=0.5, anchor="center", relwidth=0.68)
        self.about_panel.bind("<Configure>", self._fit_about_width)

        blocks = [block.strip() for block in ABOUT_TEXT.strip().split("\n\n") if block.strip()]
        for index, block in enumerate(blocks):
            if index == 0:
                font, color, gap = (FONT, -round(24 * scale), "bold"), TEXT, 22
            else:
                font, color, gap = (FONT, -round(15 * scale)), BODY_TEXT, 18
            label = tk.Label(
                self.about_panel,
                text=block,
                font=font,
                fg=BG,
                bg=BG,
                justify="left",
                anchor="nw",
                bd=0,
                highlightthickness=0,
            )
            label.pack(fill="x", pady=(0, round(gap * scale)))
            self.about_labels.append(label)
            self.about_colors.append(color)

        self._fit_about_width()

    def _fit_about_width(self, _event=None):
        width = self.about_panel.winfo_width()
        if width <= 1:
            return
        for label in self.about_labels:
            label.configure(wraplength=width - 4)

    def _play_about_intro(self):
        if self._about_anim_job is not None:
            self.after_cancel(self._about_anim_job)
            self._about_anim_job = None
        if not self.about_labels:
            return

        duration = ABOUT_FADE_MS / 1000.0
        started = time.perf_counter()

        def step():
            t = min(1.0, (time.perf_counter() - started) / duration)
            eased = ease_out_cubic(t)
            for label, color in zip(self.about_labels, self.about_colors):
                label.configure(fg=mix_color(BG, color, eased))
            if t < 1.0:
                self._about_anim_job = self.after(FRAME_MS, step)
            else:
                self._about_anim_job = None
                for label, color in zip(self.about_labels, self.about_colors):
                    label.configure(fg=color)

        step()

    def _build_menu(self):
        self.menu = ctk.CTkFrame(
            self.shell,
            fg_color=PANEL_BG,
            corner_radius=0,
            border_width=1,
            border_color=PANEL_BORDER,
        )
        self.menu.place(x=0, y=0)

        ctk.CTkLabel(
            self.menu,
            text="МЕНЮ",
            font=(FONT, 11, "bold"),
            text_color=TEXT_MUTED,
            anchor="w",
        ).pack(fill="x", padx=26, pady=(26, 10))

        for name in MENU_ITEMS:
            button = ctk.CTkButton(
                self.menu,
                text=name,
                anchor="w",
                height=44,
                corner_radius=10,
                fg_color="transparent",
                hover_color=HOVER,
                text_color=TEXT,
                font=(FONT, 14),
                border_spacing=14,
                command=self._page_handlers[name],
            )
            button.pack(fill="x", padx=14, pady=2)
            self.menu_buttons[name] = button

        ctk.CTkLabel(
            self.menu,
            text="v0.1.0", # Версия приложения
            font=(FONT, 11),
            text_color=TEXT_MUTED,
        ).place(x=26, rely=1.0, y=-22, anchor="sw")

    def _sync_menu_geometry(self, _event=None):
        scale = ctk.ScalingTracker.get_widget_scaling(self)
        top = self.topbar.winfo_height() or round(TOPBAR_H * scale)
        height = max(self.winfo_height() - top, 1)
        if (top, height) == (self._open_y, self._panel_height):
            return
        self._open_y = top
        self._panel_height = height
        self._hidden_y = -height
        self.menu.place_configure(x=0, width=round(MENU_W * scale), height=height)
        self._apply_progress(self._progress)

    def _apply_progress(self, progress):
        self._progress = progress
        offset = self._hidden_y + (self._open_y - self._hidden_y) * progress
        self.menu.place_configure(y=round(offset))

    def _show_page(self, name):
        self.current_page = name
        self.pages[name].tkraise()
        for item, button in self.menu_buttons.items():
            button.configure(text_color=ACCENT if item == name else TEXT)
        if name == "Главная":
            self.home_title.place(x=104, rely=0.5, anchor="w")
        else:
            self.home_title.place_forget()
        if name == "О программе":
            self._play_about_intro()
        if self._menu_open:
            self.toggle_menu()

    def open_home(self):
        self._show_page("Главная")

    def open_mode_1(self):
        self._show_page("Режим рисования 1")

    def open_mode_2(self):
        self._show_page("Режим рисования 2")

    def open_settings(self):
        self._show_page("Настройки")

    def open_about(self):
        self._show_page("О программе")

    def toggle_menu(self):
        self._menu_open = not self._menu_open
        self.menu_button.set_active(self._menu_open)
        self._animate(1.0 if self._menu_open else 0.0)

    def _animate(self, target):
        if self._anim_job is not None:
            self.after_cancel(self._anim_job)
            self._anim_job = None

        start = self._progress
        if start == target:
            self._apply_progress(target)
            return

        duration = ANIM_MS / 1000.0
        started = time.perf_counter()

        def step():
            elapsed = time.perf_counter() - started
            t = min(1.0, elapsed / duration)
            self._apply_progress(start + (target - start) * ease_out_cubic(t))
            if t < 1.0:
                self._anim_job = self.after(FRAME_MS, step)
            else:
                self._anim_job = None
                self._apply_progress(target)

        step()

    def _on_close(self):
        if self._anim_job is not None:
            self.after_cancel(self._anim_job)
            self._anim_job = None
        if self._about_anim_job is not None:
            self.after_cancel(self._about_anim_job)
            self._about_anim_job = None
        self.squares.stop()
        self.destroy()


def main():
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
