from __future__ import annotations

import json
import math
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Callable

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from app.CTkScrollableDropdown import CTkScrollableDropdown
from app.cameras import CameraDevice, discover_cameras
from app.templates import TEMPLATES
from tracker import HandFrame, HandTracker
from tracker.gestures import Gesture
from vg import MaskTemplate, VectorMask


ROOT = Path(__file__).resolve().parents[1]
SESSION_DIR = ROOT / "data" / "sessions"
SETTINGS_PATH = SESSION_DIR / "settings.json"
SCORES_PATH = SESSION_DIR / "scores.json"
PALETTE = ("#6C8CE8", "#F06449", "#E6A817", "#48B984", "#A77BE8", "#E8EDF5")
APP_BACKGROUND = "#0D1118"
PANEL_BACKGROUND = "#151B25"
BOARD_BACKGROUND = "#0E151E"
BOARD_RGB = (14, 21, 30)
PRIMARY_TEXT = "#F1F4F9"
SECONDARY_TEXT = "#A4B0C1"
SUBTLE_TEXT = "#78869A"
CONTROL_BACKGROUND = "#222C3A"
CONTROL_HOVER = "#303D50"
BORDER_COLOR = "#273242"
DROPDOWN_BACKGROUND = "#1B2330"
DROPDOWN_HOVER = "#2A374A"


@dataclass(slots=True)
class Stroke:
    points: list[tuple[float, float]]
    color: str
    width: int
    erase: bool = False


class StartupWindow(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.selected_mode: str | None = None
        self.title("VisionPaint")
        self.geometry("920x560")
        self.resizable(False, False)
        self.configure(fg_color=APP_BACKGROUND)
        self.update_idletasks()
        x = (self.winfo_screenwidth() - 920) // 2
        y = (self.winfo_screenheight() - 560) // 2
        self.geometry(f"920x560+{x}+{y}")
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=54, pady=(42, 24))
        ctk.CTkLabel(header, text="✳", font=ctk.CTkFont(size=30, weight="bold"), text_color="#8AA8FF").pack()
        ctk.CTkLabel(header, text="VisionPaint", font=ctk.CTkFont(size=30, weight="bold"), text_color=PRIMARY_TEXT).pack(pady=(5, 5))
        ctk.CTkLabel(header, text="Выберите, как хотите рисовать сегодня", font=ctk.CTkFont(size=14), text_color=SECONDARY_TEXT).pack()

        cards = ctk.CTkFrame(self, fg_color="transparent")
        cards.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=54, pady=(0, 48))
        cards.grid_columnconfigure(0, weight=1)
        cards.grid_columnconfigure(1, weight=1)
        cards.grid_rowconfigure(0, weight=1)

        self._create_mode_card(
            cards,
            0,
            "✎",
            "Свободный рисунок",
            "Рисуйте без ограничений: создавайте свои идеи, экспериментируйте с цветами и управляйте кистью движением руки.",
            "Начать рисовать",
            "#26385A",
            "#8AA8FF",
            "Свободный рисунок",
        )
        self._create_mode_card(
            cards,
            1,
            "◇",
            "Игровой режим",
            "Выполняйте задания с фигурами и узорами, проверяйте точность рисунка и улучшайте свои результаты.",
            "Играть",
            "#253F3A",
            "#72D3A5",
            "Игровой режим",
        )

    def _create_mode_card(
        self,
        parent: ctk.CTkFrame,
        column: int,
        icon: str,
        title: str,
        description: str,
        action: str,
        background: str,
        accent: str,
        mode: str,
    ) -> None:
        card = ctk.CTkFrame(parent, fg_color=PANEL_BACKGROUND, corner_radius=22, border_width=1, border_color=BORDER_COLOR)
        card.grid(row=0, column=column, sticky="nsew", padx=(0, 12) if column == 0 else (12, 0))
        ctk.CTkLabel(card, text=icon, width=76, height=76, corner_radius=20, fg_color=background, text_color=accent, font=ctk.CTkFont(size=38, weight="bold")).pack(anchor="w", padx=26, pady=(28, 22))
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=21, weight="bold"), text_color=PRIMARY_TEXT).pack(anchor="w", padx=26)
        ctk.CTkLabel(card, text=description, font=ctk.CTkFont(size=13), text_color=SECONDARY_TEXT, justify="left", wraplength=330).pack(anchor="w", padx=26, pady=(12, 22), fill="x", expand=True)
        ctk.CTkButton(card, text=action + "   →", height=44, corner_radius=12, fg_color=accent, hover_color=accent, text_color="#101722", font=ctk.CTkFont(size=13, weight="bold"), command=lambda: self._choose_mode(mode)).pack(fill="x", padx=26, pady=(0, 26))

    def _choose_mode(self, mode: str) -> None:
        self.selected_mode = mode
        self.withdraw()
        self.active_window = VisionPaintWindow(self, mode)
        self.active_window.focus_force()


class VisionPaintWindow(ctk.CTkToplevel):
    def __init__(self, master: StartupWindow, initial_mode: str) -> None:
        super().__init__(master)
        self.master_window = master
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.title("VisionPaint")
        self.geometry("1440x920")
        self.minsize(1180, 760)
        self.configure(fg_color=APP_BACKGROUND)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.settings = self._load_settings()
        self.settings["mode"] = initial_mode
        self.camera_devices: dict[str, CameraDevice] = {}
        self.selected_camera: CameraDevice | None = None
        self.camera_dropdown: CTkScrollableDropdown | None = None
        self.strokes: list[Stroke] = []
        self.active_stroke: Stroke | None = None
        self.mouse_drawing = False
        self.mouse_stroke: Stroke | None = None
        self.current_color = self.settings.get("color", PALETTE[0])
        if self.current_color == "#20242E":
            self.current_color = PALETTE[-1]
        if self.current_color not in PALETTE:
            self.current_color = PALETTE[0]
        self.color_buttons: dict[str, ctk.CTkButton] = {}
        self.color_popup: ctk.CTkFrame | None = None
        self.current_width = int(self.settings.get("width", 10))
        self.current_eraser_width = max(50, min(200, int(self.settings.get("eraser_width", 80))))
        self.camera: HandTracker | None = None
        self.active_camera_identity: str | None = None
        self.camera_canvas_photo: ImageTk.PhotoImage | None = None
        self.camera_aspect_ratio: float | None = None
        self.camera_canvas_item: int | None = None
        self.hand_cursor_items: tuple[int, int] | None = None
        self.strokes_layer: Image.Image | None = None
        self.stroke_tile_size = 128
        self.stroke_tiles: dict[tuple[int, int], tuple[ImageTk.PhotoImage, int]] = {}
        self.gesture_miss_count = 0
        self.previous_gesture = Gesture.NONE
        self.last_pointer: tuple[float, float] | None = None
        self.hand_cursor: tuple[float, float, bool] | None = None
        self.template_index = 0
        self.game_mode = False
        self.current_score: tuple[float, float, float] | None = None
        self.best_score = self._load_best_score()
        self.total_evaluations = self._load_evaluation_count()
        self.hand_name = ""
        self._build_ui()
        self._draw_board()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(33, self._tick)
        self.after(350, self._toggle_camera)
        self.after(800, self._maximize_window)

    def _maximize_window(self) -> None:
        self.update_idletasks()
        try:
            self.state("zoomed")
        except tk.TclError:
            width = self.winfo_screenwidth()
            height = self.winfo_screenheight()
            self.geometry(f"{width}x{height}+0+0")

    def _load_settings(self) -> dict:
        try:
            return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_settings(self) -> None:
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        self.settings.update({"color": self.current_color, "width": self.current_width, "eraser_width": self.current_eraser_width, "mode": self.mode_var.get()})
        SETTINGS_PATH.write_text(json.dumps(self.settings, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_scores(self) -> list[dict]:
        try:
            value = json.loads(SCORES_PATH.read_text(encoding="utf-8"))
            return value if isinstance(value, list) else []
        except (OSError, ValueError):
            return []

    def _load_best_score(self) -> float:
        return max((float(row.get("score", 0)) for row in self._load_scores()), default=0.0)

    def _load_evaluation_count(self) -> int:
        return len(self._load_scores())

    def _build_ui(self) -> None:
        self._build_ribbon()
        body = ctk.CTkFrame(self, fg_color="transparent")
        self.body = body
        body.grid(row=1, column=0, sticky="nsew", padx=22, pady=20)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, minsize=270 if self.game_mode else 0)
        self.workspace = ctk.CTkFrame(body, fg_color="transparent")
        self.workspace.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        self.workspace.bind("<Configure>", lambda _event: self.after_idle(self._layout_workspace))
        self.bind("<Configure>", lambda event: self.after_idle(self._layout_workspace) if event.widget is self else None)
        self.camera_panel = ctk.CTkFrame(self.workspace, fg_color=PANEL_BACKGROUND, corner_radius=18, border_width=3, border_color=BORDER_COLOR)
        self.preview_canvas = tk.Canvas(self.camera_panel, background=BOARD_BACKGROUND, highlightthickness=0, bd=0)
        self.preview_canvas.pack(fill="both", expand=True, padx=12, pady=12)
        self.board_panel = ctk.CTkFrame(self.workspace, fg_color=PANEL_BACKGROUND, corner_radius=18, border_width=3, border_color=BORDER_COLOR)
        self.board_panel.grid_propagate(False)
        self.board_panel.grid_rowconfigure(1, weight=1)
        self.board_panel.grid_columnconfigure(0, weight=1)
        self.board_header = ctk.CTkFrame(self.board_panel, fg_color="transparent")
        self.board_header.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 12))
        self.board_header.grid_columnconfigure(0, weight=1)
        self.board_title = ctk.CTkLabel(self.board_header, text="Свободный рисунок", font=ctk.CTkFont(size=19, weight="bold"), text_color=PRIMARY_TEXT)
        self.board_title.grid(row=0, column=0, sticky="w")
        self.template_label = ctk.CTkLabel(self.board_header, text="Мышь или указательный палец", font=ctk.CTkFont(size=12), text_color=SECONDARY_TEXT)
        self.template_label.grid(row=0, column=1, sticky="e")
        self.canvas = tk.Canvas(self.board_panel, background=BOARD_BACKGROUND, highlightthickness=0, cursor="crosshair", bd=0)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=22, pady=(4, 22))
        self.canvas.bind("<Configure>", lambda _event: self._draw_board())
        self.canvas.bind("<Button-1>", self._mouse_start)
        self.canvas.bind("<B1-Motion>", self._mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._mouse_stop)
        self.right = ctk.CTkFrame(body, width=320, fg_color=PANEL_BACKGROUND, corner_radius=18, border_width=1, border_color=BORDER_COLOR)
        if self.game_mode:
            self.right.grid(row=0, column=1, sticky="nsew")
        self.right.grid_propagate(False)
        self._build_controls()
        self._build_camera_panel()
        self._refresh_cameras()
        self._build_game_panel()
        self._layout_workspace()
        self.bind("<Control-z>", lambda _event: self._undo())
        self.bind("<Control-s>", lambda _event: self._save_image())
        self.bind("<Delete>", lambda _event: self._clear_board())

    def _build_ribbon(self) -> None:
        self.ribbon = ctk.CTkFrame(self, fg_color=PANEL_BACKGROUND, corner_radius=0, height=100, border_width=1, border_color=BORDER_COLOR)
        self.ribbon.grid(row=0, column=0, sticky="ew")
        self.grid_rowconfigure(0, minsize=100, weight=0)
        self.ribbon.grid_propagate(False)
        self.ribbon.configure(height=100)
        self.ribbon.grid_columnconfigure(0, weight=1)

        self.ribbon_tab_bar = ctk.CTkFrame(self.ribbon, fg_color="transparent", height=23)
        self.ribbon_tab_bar.pack(fill="x", padx=10, pady=(2, 0))
        self.ribbon_tab_bar.pack_propagate(False)
        self.ribbon_content = ctk.CTkFrame(self.ribbon, fg_color="transparent", height=40)
        self.ribbon_content.pack(fill="x", padx=8, pady=(0, 2))
        self.ribbon_content.pack_propagate(False)
        self.ribbon_tabs: dict[str, ctk.CTkFrame] = {}
        self.ribbon_tab_buttons: dict[str, ctk.CTkButton] = {}
        self.active_ribbon_tab: str | None = None

        for name in ("Файл", "Рисование", "Камера"):
            panel = ctk.CTkFrame(self.ribbon_content, fg_color="transparent")
            panel.place(relx=0, rely=0, relwidth=1, relheight=1)
            panel.lower()
            button = ctk.CTkButton(
                self.ribbon_tab_bar,
                text=name,
                width=104,
                height=21,
                corner_radius=6,
                fg_color=CONTROL_BACKGROUND,
                hover_color=CONTROL_HOVER,
                text_color=PRIMARY_TEXT,
                font=ctk.CTkFont(size=12),
                command=lambda value=name: self._select_ribbon_tab(value),
            )
            button.pack(side="left", padx=(0, 6))
            self.ribbon_tabs[name] = panel
            self.ribbon_tab_buttons[name] = button

        file_tab = self.ribbon_tabs["Файл"]
        group = self._ribbon_group(file_tab, "Файл")
        ctk.CTkButton(group, text="← Назад", width=90, height=24, fg_color=CONTROL_BACKGROUND, hover_color=CONTROL_HOVER, command=self._back_to_menu).pack(side="left", padx=4, pady=1)
        ctk.CTkButton(group, text="Отменить", width=90, height=24, fg_color=CONTROL_BACKGROUND, hover_color=CONTROL_HOVER, command=self._undo).pack(side="left", padx=4, pady=1)
        ctk.CTkButton(group, text="Очистить", width=90, height=24, fg_color="#4A2929", hover_color="#633333", text_color="#FF8E83", command=self._clear_board).pack(side="left", padx=4, pady=1)
        ctk.CTkButton(group, text="Сохранить", width=100, height=24, fg_color=CONTROL_BACKGROUND, hover_color=CONTROL_HOVER, command=self._save_image).pack(side="left", padx=4, pady=1)

        draw_tab = self.ribbon_tabs["Рисование"]
        group = self._ribbon_group(draw_tab, "Цвет")
        self.color_preview = ctk.CTkButton(group, text="", width=34, height=28, fg_color=self.current_color, hover_color=self.current_color, border_width=2, border_color="#F1F4F9", command=self._open_color_picker)
        self.color_preview.pack(side="left", padx=6, pady=1)

        group = self._ribbon_group(draw_tab, "Кисть")
        self.width_var = ctk.StringVar(value=self._width_label(self.current_width))
        self.width_menu = ctk.CTkOptionMenu(group, values=["Тонкая · 4 px", "Обычная · 10 px", "Средняя · 16 px", "Жирная · 22 px", "Очень жирная · 28 px"], variable=self.width_var, width=160, height=24, command=self._select_width)
        self.width_menu.pack(side="left", padx=6, pady=1)

        group = self._ribbon_group(draw_tab, "Ластик")
        self.eraser_var = ctk.StringVar(value=self._eraser_label(self.current_eraser_width))
        self.eraser_menu = ctk.CTkOptionMenu(group, values=["Тонкий · 50 px", "Обычный · 80 px", "Средний · 120 px", "Широкий · 160 px", "Очень широкий · 200 px"], variable=self.eraser_var, width=175, height=24, command=self._select_eraser_width)
        self.eraser_menu.pack(side="left", padx=6, pady=1)

        camera_tab = self.ribbon_tabs["Камера"]
        self.hand_var = ctk.StringVar(value=self.settings.get("hand", "Любая"))
        group = self._ribbon_group(camera_tab, "Рука")
        self.hand_option = ctk.CTkOptionMenu(group, values=["Любая", "Правая", "Левая"], variable=self.hand_var, width=130, height=24, command=self._change_hand)
        self.hand_option.pack(side="left", padx=6, pady=1)
        self._attach_dropdown(self.hand_option, ["Любая", "Правая", "Левая"], 144, command=self._change_hand)

        group = self._ribbon_group(camera_tab, "Камера")
        self.camera_var = ctk.StringVar(value="Поиск камер…")
        self.camera_option = ctk.CTkOptionMenu(group, values=["Поиск камер…"], variable=self.camera_var, width=210, height=24, command=self._change_camera)
        self.camera_option.pack(side="left", padx=(6, 3), pady=1)
        self.camera_dropdown = self._attach_dropdown(self.camera_option, ["Поиск камер…"], 180, width=290, command=self._change_camera)
        ctk.CTkButton(group, text="↻", width=32, height=24, fg_color=CONTROL_BACKGROUND, hover_color=CONTROL_HOVER, command=self._refresh_cameras).pack(side="left", padx=(2, 6), pady=1)

        self.status_label = ctk.CTkLabel(group, text="", text_color=SECONDARY_TEXT, font=ctk.CTkFont(size=11))
        self.status_label.pack(side="left", padx=8, pady=1)

        self._select_ribbon_tab("Файл")

    def _ribbon_group(self, parent: ctk.CTkFrame, title: str) -> ctk.CTkFrame:
        group = ctk.CTkFrame(parent, fg_color="transparent")
        group.pack(side="left", fill="y", padx=6, pady=0)
        controls = ctk.CTkFrame(group, fg_color="transparent")
        controls.pack(side="top", fill="both", expand=True)
        ctk.CTkLabel(group, text=title, font=ctk.CTkFont(size=9), text_color=SECONDARY_TEXT).pack(side="bottom", pady=0)
        return controls

    def _select_ribbon_tab(self, name: str) -> None:
        panel = self.ribbon_tabs.get(name)
        if panel is None:
            return
        if self.active_ribbon_tab is not None:
            self.ribbon_tab_buttons[self.active_ribbon_tab].configure(fg_color=CONTROL_BACKGROUND, text_color=PRIMARY_TEXT)
        self.active_ribbon_tab = name
        self.ribbon_tab_buttons[name].configure(fg_color="#315A9B", text_color="#FFFFFF")
        panel.lift()

    def _width_label(self,value:int)->str:
        return {4:"Тонкая · 4 px",10:"Обычная · 10 px",16:"Средняя · 16 px",22:"Жирная · 22 px",28:"Очень жирная · 28 px"}.get(value,"Обычная · 10 px")

    def _eraser_label(self,value:int)->str:
        return {50:"Тонкий · 50 px",80:"Обычный · 80 px",120:"Средний · 120 px",160:"Широкий · 160 px",200:"Очень широкий · 200 px"}.get(value,"Обычный · 80 px")

    def _select_width(self,value:str)->None:
        self._set_width(float(value.split("·")[-1].strip().split()[0]))

    def _select_eraser_width(self,value:str)->None:
        self._set_eraser_width(float(value.split("·")[-1].strip().split()[0]))

    def _open_color_picker(self)->None:
        if self.color_popup is not None:
            self.color_popup.destroy()
            self.color_popup = None
            return
        self.color_popup = ctk.CTkFrame(self, width=174, height=126, fg_color=PANEL_BACKGROUND, corner_radius=0, border_width=1, border_color=BORDER_COLOR)
        self.color_popup.place(x=self.color_preview.winfo_rootx()-self.winfo_rootx(), y=self.color_preview.winfo_rooty()-self.winfo_rooty()+self.color_preview.winfo_height()+8)
        self.color_popup.lift()
        for index, color in enumerate(PALETTE):
            ctk.CTkButton(self.color_popup, text="", width=42, height=42, corner_radius=0, fg_color=color, hover_color=color, border_width=2, border_color="#F1F4F9" if color == self.current_color else BORDER_COLOR, command=lambda value=color: self._set_color(value)).grid(row=index // 3, column=index % 3, padx=7, pady=7)

    def _back_to_menu(self)->None:
        self._save_settings()
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        self.destroy()
        self.master_window.deiconify()

    def _build_controls(self) -> None:
        self.mode_var=ctk.StringVar(value=self.settings.get("mode","Свободный рисунок"))
        self.game_mode=self.mode_var.get()=="Игровой режим"
        self.body.grid_columnconfigure(0, weight=0 if self.game_mode else 1, minsize=0)
        self.body.grid_columnconfigure(1, weight=1 if self.game_mode else 0, minsize=320 if self.game_mode else 0)
        if self.game_mode:
            self.right.grid(row=0, column=1, sticky="nsew")
        else:
            self.right.grid_remove()

    def _build_camera_selector(self, parent: ctk.CTkFrame) -> None:
        camera_box = ctk.CTkFrame(parent, fg_color="transparent")
        camera_box.grid(row=0, column=10, rowspan=2, sticky="e", padx=(8, 18), pady=(7, 3))
        camera_row = ctk.CTkFrame(camera_box, fg_color="transparent")
        camera_row.pack(anchor="center")
        self.camera_var = ctk.StringVar(value="Поиск камер…")
        self.camera_option = ctk.CTkOptionMenu(camera_row, values=["Поиск камер…"], variable=self.camera_var, width=190, height=32, command=self._change_camera)
        self.camera_option.pack(side="left", padx=(0, 5))
        self.camera_dropdown = self._attach_dropdown(self.camera_option, ["Поиск камер…"], 180, width=290, command=self._change_camera)
        ctk.CTkButton(camera_row, text="↻", width=30, height=32, fg_color=CONTROL_BACKGROUND, hover_color=CONTROL_HOVER, text_color=PRIMARY_TEXT, command=self._refresh_cameras).pack(side="left")
        ctk.CTkLabel(camera_box, text="Камера", font=ctk.CTkFont(size=11), text_color=SECONDARY_TEXT).pack(anchor="center", pady=(2, 0))

    def _build_camera_panel(self) -> None:
        return

    def _layout_workspace(self) -> None:
        if not hasattr(self, "workspace") or not self.workspace.winfo_exists():
            return
        self.body.grid_configure(padx=0, pady=0)
        self.workspace.grid_configure(padx=0)
        width = max(1, self.body.winfo_width())
        height = max(1, self.workspace.winfo_height())
        ratio = self.camera_aspect_ratio or (4 / 3)
        video_height = max(1, height - 30)
        frame_width = max(31, round(video_height * ratio) + 30)
        if self.game_mode:
            frame_width = min(frame_width, max(31, width - 320))
            self.body.grid_columnconfigure(0, weight=0, minsize=frame_width)
            self.body.grid_columnconfigure(1, weight=1, minsize=320)
            self.board_panel.grid_rowconfigure(0, weight=1)
            self.board_panel.grid_rowconfigure(1, weight=0)
            self.board_header.grid_remove()
            self.canvas.grid_configure(row=0, column=0, sticky="nsew", padx=12, pady=12)
            self.board_panel.configure(width=frame_width, height=height)
            self.board_panel.place(x=0, y=0, relwidth=1, relheight=1)
            self.camera_panel.place_forget()
        else:
            self.body.grid_columnconfigure(0, weight=1, minsize=0)
            self.body.grid_columnconfigure(1, weight=0, minsize=0)
            self.board_panel.grid_rowconfigure(0, weight=1)
            self.board_panel.grid_rowconfigure(1, weight=0)
            self.board_header.grid_remove()
            self.canvas.grid_configure(row=0, column=0, sticky="nsew", padx=12, pady=12)
            self.board_panel.configure(width=frame_width, height=height)
            self.board_panel.place(relx=0.5, rely=0, relheight=1, anchor="n")
            self.camera_panel.place_forget()
        self._draw_board()

    def _attach_dropdown(self, widget: ctk.CTkOptionMenu, values: list[str], height: int, width: int | None = None, command: Callable[[str], None] | None = None) -> CTkScrollableDropdown:
        def select(value: str) -> None:
            widget.set(value)
            if command is not None:
                command(value)

        return CTkScrollableDropdown(
            attach=widget,
            values=values,
            height=height,
            width=width,
            fg_color=DROPDOWN_BACKGROUND,
            button_color="transparent",
            hover_color=DROPDOWN_HOVER,
            text_color=PRIMARY_TEXT,
            font=ctk.CTkFont(size=12),
            button_height=34,
            frame_corner_radius=12,
            frame_border_width=1,
            frame_border_color=BORDER_COLOR,
            scrollbar=True,
            justify="left",
            command=select,
        )

    def _camera_label(self, device: CameraDevice, duplicate: bool) -> str:
        if not duplicate:
            return device.name
        suffix = device.location_id.rsplit("#", 1)[-1] if device.location_id else ""
        if not suffix and device.device_path:
            suffix = device.device_path[-12:]
        if not suffix:
            suffix = f"устройство {device.index + 1}"
        return f"{device.name} · {suffix}"

    def _refresh_cameras(self) -> None:
        try:
            devices = discover_cameras()
        except Exception as error:
            self.camera_devices = {}
            self.camera_option.configure(values=["Камеры не найдены"], state="disabled")
            self.camera_dropdown.configure(values=["Камеры не найдены"])
            self.camera_var.set("Камеры не найдены")
            return
        names: dict[str, int] = {}
        for device in devices:
            names[device.name] = names.get(device.name, 0) + 1
        self.camera_devices = {
            self._camera_label(device, names[device.name] > 1): device
            for device in devices
        }
        labels = list(self.camera_devices)
        if not labels:
            labels = ["Камеры не найдены"]
            self.selected_camera = None
            self.camera_option.configure(values=labels, state="disabled")
            self.camera_dropdown.configure(values=labels)
            self.camera_var.set(labels[0])
            return
        selected_key = self.settings.get("camera_key")
        self.selected_camera = next((device for device in devices if device.identity == selected_key), devices[0])
        selected_label = next(label for label, device in self.camera_devices.items() if device.identity == self.selected_camera.identity)
        self.camera_option.configure(values=labels, state="normal")
        self.camera_dropdown.configure(values=labels)
        self.camera_var.set(selected_label)
        self.settings["camera_key"] = self.selected_camera.identity
        self._save_settings()
        if self.camera is not None and self.active_camera_identity != self.selected_camera.identity:
            self._restart_camera()

    def _restart_camera(self) -> None:
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        self._clear_camera_frame()
        self._toggle_camera()

    def _clear_camera_frame(self) -> None:
        self.camera_canvas_photo = None
        self.camera_aspect_ratio = None
        self.camera_canvas_item = None
        self.preview_canvas.delete("camera-feed")
        self.strokes_layer = None
        self.stroke_tiles.clear()
        if hasattr(self, "canvas"):
            self.canvas.delete("camera-feed")
            self.canvas.delete("stroke-layer")
            self._draw_board()

    def _build_game_panel(self) -> None:
        self.training_panel=ctk.CTkFrame(self.right,fg_color="transparent")
        self.training_panel.pack(fill="both",expand=True)
        parent=self.training_panel
        separator = ctk.CTkFrame(parent, height=1, fg_color=BORDER_COLOR)
        separator.pack(fill="x", padx=18, pady=(15, 15))
        ctk.CTkLabel(parent, text="ТРЕНИРОВКА", font=ctk.CTkFont(size=10, weight="bold"), text_color=SUBTLE_TEXT).pack(anchor="w", padx=20, pady=(0, 9))
        self.difficulty_var = ctk.StringVar(value="Все уровни")
        self.difficulty_menu = ctk.CTkOptionMenu(parent, values=["Все уровни", "Простые", "Составные", "Контурные"], variable=self.difficulty_var, command=self._change_difficulty, height=36, corner_radius=9, font=ctk.CTkFont(size=12))
        self.difficulty_menu.pack(fill="x", padx=18, pady=(0, 9))
        self._attach_dropdown(self.difficulty_menu, ["Все уровни", "Простые", "Составные", "Контурные"], 180, command=self._change_difficulty)
        self.challenge_name = ctk.CTkLabel(parent, text="Включите игровой режим", font=ctk.CTkFont(size=19, weight="bold"), text_color=PRIMARY_TEXT, wraplength=225)
        self.challenge_name.pack(anchor="w", padx=20, pady=(4, 3))
        self.challenge_hint = ctk.CTkLabel(parent, text="Выберите фигуру и попробуйте её нарисовать", font=ctk.CTkFont(size=11), text_color=SECONDARY_TEXT, wraplength=225, justify="left")
        self.challenge_hint.pack(anchor="w", padx=20, pady=(0, 11))
        self.template_preview = tk.Canvas(parent, width=226, height=170, background="#101722", highlightthickness=0)
        self.template_preview.pack(fill="both", expand=True, padx=18, pady=(0, 12))
        self.template_preview.bind("<Configure>", lambda _event: self._draw_template_preview(self.current_template))
        self.score_value = ctk.CTkLabel(parent, text="Оценка появится после проверки", font=ctk.CTkFont(size=12), text_color=SECONDARY_TEXT, wraplength=220, justify="left")
        self.score_value.pack(anchor="w", padx=18, pady=(1, 4))
        self.best_value = ctk.CTkLabel(parent, text=f"Лучший результат  {self.best_score:.0f}%", font=ctk.CTkFont(size=11, weight="bold"), text_color="#98B7F5")
        self.best_value.pack(anchor="w", padx=18, pady=(0, 7))
        self.progress_value = ctk.CTkLabel(parent, text=f"Попыток сохранено  {self.total_evaluations}", font=ctk.CTkFont(size=10), text_color=SUBTLE_TEXT)
        self.progress_value.pack(anchor="w", padx=18, pady=(0, 9))
        self.evaluate_button = ctk.CTkButton(parent, text="Проверить рисунок", height=40, corner_radius=10, font=ctk.CTkFont(size=12, weight="bold"), command=self._evaluate, state="normal" if self.game_mode else "disabled")
        self.evaluate_button.pack(fill="x", padx=18, pady=(0, 7))
        self.next_button = ctk.CTkButton(parent, text="Следующее задание  →", height=36, corner_radius=10, fg_color=CONTROL_BACKGROUND, hover_color=CONTROL_HOVER, text_color=PRIMARY_TEXT, command=self._next_template, state="normal" if self.game_mode else "disabled")
        self.next_button.pack(fill="x", padx=18)
        self._refresh_challenge()
        if not self.game_mode:
            self.training_panel.pack_forget()
        if self.game_mode:
            self.score_value.configure(text="Нарисуйте фигуру и нажмите «Проверить рисунок»")

    def _eligible_templates(self) -> list[MaskTemplate]:
        selected = self.difficulty_var.get()
        level = {"Простые": 1, "Составные": 2, "Контурные": 3}.get(selected)
        return [item for item in TEMPLATES if level is None or item.difficulty == level]

    def _refresh_challenge(self) -> None:
        items = self._eligible_templates()
        self.template_index %= max(1, len(items))
        current = items[self.template_index]
        self.current_template = current
        self.challenge_name.configure(text=current.name)
        difficulty = ("Простой контур", "Составная фигура", "Контурный рисунок")[current.difficulty - 1]
        self.challenge_hint.configure(text=f"{difficulty}  ·  Нарисуйте фигуру на холсте")
        self._draw_template_preview(current)
        self.board_title.configure(text="Нарисуй как на картинке" if self.game_mode else "Свободный рисунок")
        self.template_label.configure(text=f"Задание {self.template_index + 1} из {len(items)}" if self.game_mode else "Мышь или указательный палец")

    def _set_mode(self, value: str) -> None:
        self.game_mode = value == "Игровой режим"
        self.canvas.delete("camera-feed")
        self.preview_canvas.delete("camera-feed")
        self.camera_canvas_item = None
        if self.game_mode:
            self.body.grid_columnconfigure(0, weight=0, minsize=0)
            self.body.grid_columnconfigure(1, weight=1, minsize=320)
            self.right.grid(row=0, column=1, sticky="nsew")
            self.training_panel.pack(fill="both", expand=True)
        else:
            self.training_panel.pack_forget()
            self.right.grid_remove()
            self.body.grid_columnconfigure(0, weight=1, minsize=0)
            self.body.grid_columnconfigure(1, weight=0, minsize=0)
        self._layout_workspace()
        self.current_score = None
        self._refresh_challenge()
        if self.game_mode:
            self.evaluate_button.configure(state="normal")
            self.next_button.configure(state="normal")
            self.score_value.configure(text="Нарисуйте фигуру и нажмите «Проверить рисунок»", text_color=SECONDARY_TEXT)
        else:
            self.evaluate_button.configure(state="disabled")
            self.next_button.configure(state="disabled")
            self.score_value.configure(text="Оценка появится после проверки", text_color=SECONDARY_TEXT)
        self._save_settings()

    def _draw_template_preview(self, item: MaskTemplate) -> None:
        if not hasattr(self, "template_preview"):
            return
        canvas = self.template_preview
        canvas.delete("all")
        canvas.create_text(10, 9, text="ЭТАЛОН", anchor="nw", fill=SUBTLE_TEXT, font=("Segoe UI", 8, "bold"))
        width = max(1, canvas.winfo_width())
        height = max(1, canvas.winfo_height())
        scale = min(max(1, width - 34), max(1, height - 31))
        offset_x = (width - scale) / 2
        offset_y = 23 + (height - 31 - scale) / 2
        for index, shape in enumerate(item.paths):
            points = []
            for x, y in shape:
                points.extend((offset_x + x * scale, offset_y + y * scale))
            if len(points) >= 4:
                canvas.create_line(*points, fill="#9CB9ED", width=2, smooth=False, tags=("reference",))
                if index in item.closed and shape[0] != shape[-1]:
                    canvas.create_line(points[-2], points[-1], points[0], points[1], fill="#9CB9ED", width=2, tags=("reference",))
            elif len(points) == 2:
                canvas.create_oval(points[0] - 2, points[1] - 2, points[0] + 2, points[1] + 2, fill="#9CB9ED", outline="")

    def _change_difficulty(self, _value: str) -> None:
        self.template_index = 0
        self._clear_board()
        self._refresh_challenge()
        self.score_value.configure(text="Нарисуйте новую фигуру и нажмите «Проверить рисунок»", text_color=SECONDARY_TEXT)

    def _next_template(self) -> None:
        self.template_index = (self.template_index + 1) % len(self._eligible_templates())
        self._clear_board()
        self._refresh_challenge()
        self.score_value.configure(text="Нарисуйте фигуру и нажмите «Проверить рисунок»", text_color=SECONDARY_TEXT)

    def _set_color(self, color: str) -> None:
        if color not in PALETTE:
            return
        self.current_color = color
        if self.color_popup is not None:
            self.color_popup.destroy()
            self.color_popup = None
        self.active_stroke = None
        self.last_pointer = None
        self.mouse_drawing = False
        self.mouse_stroke = None
        for value, button in self.color_buttons.items():
            button.configure(border_color="#F1F4F9" if value == color else BORDER_COLOR)
        if hasattr(self, "color_preview"):
            self.color_preview.configure(fg_color=color, hover_color=color)
        self._save_settings()

    def _cycle_color(self) -> None:
        index = PALETTE.index(self.current_color) if self.current_color in PALETTE else -1
        self._set_color(PALETTE[(index + 1) % len(PALETTE)])

    def _set_width(self, value: float) -> None:
        self.current_width = int(value)
        if hasattr(self, "width_var"):
            self.width_var.set(self._width_label(self.current_width))
        self._save_settings()

    def _set_eraser_width(self, value: float) -> None:
        self.current_eraser_width = max(50, min(200, int(round(value))))
        if hasattr(self, "eraser_var"):
            self.eraser_var.set(self._eraser_label(self.current_eraser_width))
        self._save_settings()

    def _set_camera_status(self, text: str, color: str = SECONDARY_TEXT) -> None:
        self.status_label.configure(text=text, text_color=color)

    def _toggle_camera(self) -> None:
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
            self.active_camera_identity = None
            self._clear_camera_frame()
            self._set_camera_status("Камера выключена")
            self.active_stroke = None
            self.last_pointer = None
            self.hand_cursor = None
            self.canvas.delete("hand-cursor")
            return
        if self.selected_camera is None:
            self._refresh_cameras()
        if self.selected_camera is None:
            self._set_camera_status("Камера не найдена", "#FF9587")
            return
        try:
            self.camera = HandTracker(self.selected_camera.index, preferred_hand=self.hand_var.get())
            self.active_camera_identity = self.selected_camera.identity
            self.camera.start()
        except (ValueError, RuntimeError) as error:
            self.camera = None
            self.active_camera_identity = None
            messagebox.showerror("VisionPaint", str(error), parent=self)
            return
        self._set_camera_status("Подключаем камеру…", "#E6AD57")

    def _change_camera(self, value: str) -> None:
        self.selected_camera = self.camera_devices.get(value)
        if self.selected_camera is None:
            return
        self.settings["camera_key"] = self.selected_camera.identity
        self._save_settings()
        self._restart_camera()

    def _change_hand(self, value: str) -> None:
        self.settings["hand"] = value
        self._save_settings()
        if self.camera is not None:
            self.camera.set_preferred_hand(value)
            self.active_stroke = None
            self.last_pointer = None
            self.previous_gesture = Gesture.NONE

    def _tick(self) -> None:
        try:
            if self.camera is not None:
                if self.camera.error:
                    error = self.camera.error
                    self._set_camera_status("Камера недоступна", "#FF9587")
                    self.camera.stop()
                    self.camera = None
                    self.active_camera_identity = None
                    self._clear_camera_frame()
                else:
                    packet = self.camera.read_latest()
                    samples = self.camera.read_samples()
                    if packet is not None:
                        self._update_preview(packet)
                    for pointer, gesture in samples:
                        self._process_hand(pointer, gesture)
                    if samples:
                        self._draw_hand_cursor()
        finally:
            self.after(33, self._tick)

    def _update_preview(self, packet: HandFrame) -> None:
        active = packet.gesture in (Gesture.DRAW, Gesture.MOVE, Gesture.ERASE)
        border = "#39C978" if active else "#E45B5B"
        self.board_panel.configure(border_color=border)
        source_image = Image.fromarray(packet.image)
        source_width, source_height = source_image.size
        new_ratio = source_width / max(1, source_height)
        if self.camera_aspect_ratio is None or abs(self.camera_aspect_ratio - new_ratio) > 0.001:
            self.camera_aspect_ratio = new_ratio
            self._layout_workspace()
        target = self.canvas
        canvas_width = max(1, target.winfo_width())
        canvas_height = max(1, target.winfo_height())
        scale = min(canvas_width / source_width, canvas_height / source_height)
        image_width = max(1, round(source_width * scale))
        image_height = max(1, round(source_height * scale))
        pad_x = (canvas_width - image_width) // 2
        pad_y = (canvas_height - image_height) // 2
        camera_image = source_image.resize((image_width, image_height), Image.Resampling.BILINEAR)
        if self.camera_canvas_photo is None or self.camera_canvas_photo.width() != image_width or self.camera_canvas_photo.height() != image_height:
            self.camera_canvas_photo = ImageTk.PhotoImage(camera_image)
        else:
            self.camera_canvas_photo.paste(camera_image)
        if self.camera_canvas_item is None:
            self.camera_canvas_item = target.create_image(pad_x, pad_y, image=self.camera_canvas_photo, anchor="nw", tags=("camera-feed",))
            target.tag_lower(self.camera_canvas_item)
        else:
            target.itemconfigure(self.camera_canvas_item, image=self.camera_canvas_photo)
            target.coords(self.camera_canvas_item, pad_x, pad_y)
        self._set_camera_status("", "#72D3A5")

    def _canvas_size(self) -> tuple[int, int, int, int]:
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        if self.camera_aspect_ratio is None:
            return width, height, 0, 0
        canvas_ratio = width / height
        if self.game_mode:
            return width, height, 0, 0
        if canvas_ratio > self.camera_aspect_ratio:
            frame_width = max(1, round(height * self.camera_aspect_ratio))
            pad_x = (width - frame_width) // 2
            pad_y = 0
        else:
            frame_height = max(1, round(width / self.camera_aspect_ratio))
            pad_x = 0
            pad_y = (height - frame_height) // 2
        return width, height, pad_x, pad_y

    def _from_camera(self, point: tuple[float, float]) -> tuple[float, float]:
        width, height, pad_x, pad_y = self._canvas_size()
        x = max(0.0, min(1.0, point[0]))
        y = max(0.0, min(1.0, point[1]))
        return (pad_x + x * (width - 2 * pad_x), pad_y + y * (height - 2 * pad_y))

    def _normalise(self, x: float, y: float) -> tuple[float, float]:
        width, height, pad_x, pad_y = self._canvas_size()
        return (max(0.0, min(1.0, (x - pad_x) / max(1, width - 2 * pad_x))), max(0.0, min(1.0, (y - pad_y) / max(1, height - 2 * pad_y))))

    def _process_hand(self, pointer: tuple[float, float] | None, gesture: Gesture) -> None:
        if gesture == Gesture.NONE:
            self.gesture_miss_count += 1
            if self.active_stroke is not None and self.gesture_miss_count <= 4:
                gesture = Gesture.ERASE if self.active_stroke.erase else Gesture.DRAW
            elif self.gesture_miss_count > 4:
                self.active_stroke = None
                self.last_pointer = None
        else:
            self.gesture_miss_count = 0
        if pointer is None:
            self.hand_cursor = None
            if self.gesture_miss_count > 4 or gesture in (Gesture.MOVE, Gesture.NONE):
                self.active_stroke = None
                self.last_pointer = None
        elif gesture == Gesture.NONE:
            self.hand_cursor = None
            self.active_stroke = None
            self.last_pointer = None
        elif gesture == Gesture.MOVE:
            x, y = self._from_camera(pointer)
            self.hand_cursor = (x, y, False)
            self.active_stroke = None
            self.last_pointer = None
        elif gesture in (Gesture.DRAW, Gesture.ERASE):
            x, y = self._from_camera(pointer)
            erase = gesture == Gesture.ERASE
            self.hand_cursor = (x, y, erase)
            stroke_width = self.current_eraser_width if erase else self.current_width
            if self.active_stroke is None or self.active_stroke.erase != erase:
                self.active_stroke = Stroke([], self.current_color, stroke_width, erase)
                self.strokes.append(self.active_stroke)
                self.last_pointer = None
            self.active_stroke.width = stroke_width
            self._append_point(self.active_stroke, x, y)
        if pointer is None or (gesture == Gesture.NONE and self.gesture_miss_count > 4):
            self.hand_cursor = None
        self.previous_gesture = gesture

    def _append_point(self, stroke: Stroke, x: float, y: float) -> None:
        point = self._normalise(x, y)
        if stroke.points:
            last = stroke.points[-1]
            _, _, pad_x, pad_y = self._canvas_size()
            scale = min(max(1, self.canvas.winfo_width() - 2 * pad_x), max(1, self.canvas.winfo_height() - 2 * pad_y))
            if math.dist(last, point) * scale < 0.8:
                return
        stroke.points.append(point)
        if self.strokes_layer is None:
            self._draw_board()
            return
        x, y = self._denormalise(point)
        radius = stroke.width / 2
        fill = (0, 0, 0, 0) if stroke.erase else tuple(int(stroke.color[index:index + 2], 16) for index in (1, 3, 5)) + (255,)
        draw = ImageDraw.Draw(self.strokes_layer)
        if len(stroke.points) == 1:
            x0 = x
            y0 = y
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)
        else:
            x0, y0 = self._denormalise(stroke.points[-2])
            draw.line((x0, y0, x, y), fill=fill, width=stroke.width, joint="curve")
            for px, py in ((x0, y0), (x, y)):
                draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=fill)
        padding = max(2, int(radius + 2))
        left = max(0, int(min(x0, x) - padding))
        top = max(0, int(min(y0, y) - padding))
        right = min(self.strokes_layer.width, int(max(x0, x) + padding + 1))
        bottom = min(self.strokes_layer.height, int(max(y0, y) + padding + 1))
        tile_size = self.stroke_tile_size
        for tile_y in range(top // tile_size, (bottom - 1) // tile_size + 1):
            for tile_x in range(left // tile_size, (right - 1) // tile_size + 1):
                tile_left = tile_x * tile_size
                tile_top = tile_y * tile_size
                tile_right = min(tile_left + tile_size, self.strokes_layer.width)
                tile_bottom = min(tile_top + tile_size, self.strokes_layer.height)
                tile = self.strokes_layer.crop((tile_left, tile_top, tile_right, tile_bottom))
                key = (tile_x, tile_y)
                existing = self.stroke_tiles.get(key)
                if existing is None:
                    photo = ImageTk.PhotoImage(tile)
                    item = self.canvas.create_image(tile_left, tile_top, image=photo, anchor="nw", tags=("stroke-layer",))
                    self.stroke_tiles[key] = (photo, item)
                else:
                    existing[0].paste(tile)

    def _denormalise(self, point: tuple[float, float]) -> tuple[float, float]:
        width, height, pad_x, pad_y = self._canvas_size()
        return (pad_x + point[0] * (width - 2 * pad_x), pad_y + point[1] * (height - 2 * pad_y))

    def _draw_board(self) -> None:
        if not hasattr(self, "canvas"):
            return
        self.canvas.delete("all")
        self.camera_canvas_item = None
        self.hand_cursor_items = None
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        if self.camera_canvas_photo is not None:
            pad_x = max(0, (width - self.camera_canvas_photo.width()) // 2)
            pad_y = max(0, (height - self.camera_canvas_photo.height()) // 2)
            self.camera_canvas_item = self.canvas.create_image(pad_x, pad_y, image=self.camera_canvas_photo, anchor="nw", tags=("camera-feed",))
            self.canvas.tag_lower(self.camera_canvas_item)
        layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        self.strokes_layer = layer
        draw = ImageDraw.Draw(layer)
        for stroke in self.strokes:
            if not stroke.points:
                continue
            points = [self._denormalise(point) for point in stroke.points]
            fill = (0, 0, 0, 0) if stroke.erase else tuple(int(stroke.color[index:index + 2], 16) for index in (1, 3, 5)) + (255,)
            radius = stroke.width / 2
            if len(points) == 1:
                x, y = points[0]
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)
            else:
                draw.line(points, fill=fill, width=stroke.width, joint="curve")
                for x, y in (points[0], points[-1]):
                    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)
        tile_size = self.stroke_tile_size
        self.stroke_tiles.clear()
        for tile_top in range(0, height, tile_size):
            for tile_left in range(0, width, tile_size):
                tile_right = min(tile_left + tile_size, width)
                tile_bottom = min(tile_top + tile_size, height)
                tile = layer.crop((tile_left, tile_top, tile_right, tile_bottom))
                if tile.getchannel("A").getbbox() is None:
                    continue
                photo = ImageTk.PhotoImage(tile)
                item = self.canvas.create_image(tile_left, tile_top, image=photo, anchor="nw", tags=("stroke-layer",))
                self.stroke_tiles[(tile_left // tile_size, tile_top // tile_size)] = (photo, item)
        self._draw_hand_cursor()

    def _draw_hand_cursor(self) -> None:
        if not hasattr(self, "canvas"):
            return
        if self.hand_cursor is None:
            if self.hand_cursor_items is not None:
                for item in self.hand_cursor_items:
                    self.canvas.delete(item)
                self.hand_cursor_items = None
            return
        x, y, erase = self.hand_cursor
        radius = max(7, (self.current_eraser_width if erase else self.current_width) / 2)
        bounds = (x - radius, y - radius, x + radius, y + radius)
        if self.hand_cursor_items is None:
            outer = self.canvas.create_oval(*bounds, tags=("hand-cursor",))
            inner = self.canvas.create_oval(*bounds, tags=("hand-cursor",))
            self.hand_cursor_items = (outer, inner)
        else:
            outer, inner = self.hand_cursor_items
            self.canvas.coords(outer, *bounds)
            self.canvas.coords(inner, *bounds)
        outer, inner = self.hand_cursor_items
        if erase:
            self.canvas.itemconfigure(outer, fill="", outline="#0A0F16", width=5)
            self.canvas.itemconfigure(inner, fill="", outline="#F2C879", width=2, dash=(4, 3))
        else:
            self.canvas.itemconfigure(outer, fill=self.current_color, outline="#0A0F16", width=4)
            self.canvas.itemconfigure(inner, fill="", outline="#F1F4F9", width=2, dash=())

    def _mouse_start(self, event: tk.Event) -> None:
        self.mouse_drawing = True
        self.mouse_stroke = Stroke([], self.current_color, self.current_width)
        self.strokes.append(self.mouse_stroke)
        self._append_point(self.mouse_stroke, event.x, event.y)

    def _mouse_move(self, event: tk.Event) -> None:
        if self.mouse_drawing and self.mouse_stroke is not None:
            self._append_point(self.mouse_stroke, event.x, event.y)

    def _mouse_stop(self, _event: tk.Event) -> None:
        self.mouse_drawing = False
        self.mouse_stroke = None

    def _render_strokes_mask(self, width: int = 512, height: int = 512) -> VectorMask:
        image = np.zeros((height, width), dtype=np.uint8)
        _, _, pad_x, pad_y = self._canvas_size()
        usable_width = max(1, self.canvas.winfo_width() - 2 * pad_x)
        usable_height = max(1, self.canvas.winfo_height() - 2 * pad_y)
        vertical_scale = usable_height / usable_width
        for stroke in self.strokes:
            if not stroke.points:
                continue
            coordinates = np.array(
                [
                    [
                        round(x * (width - 1)),
                        round((0.5 + (y - 0.5) * vertical_scale) * (height - 1)),
                    ]
                    for x, y in stroke.points
                ],
                dtype=np.int32,
            )
            pen_width = max(5, round(stroke.width * width / usable_width))
            color = 0 if stroke.erase else 255
            if len(coordinates) == 1:
                cv2.circle(image, tuple(coordinates[0]), pen_width // 2, color, -1, cv2.LINE_AA)
            else:
                cv2.polylines(image, [coordinates], False, color, pen_width, cv2.LINE_AA)
                for point in (coordinates[0], coordinates[-1]):
                    cv2.circle(image, tuple(point), pen_width // 2, color, -1, cv2.LINE_AA)
        return VectorMask(image > 0)

    def _evaluate(self) -> None:
        if not self.strokes or not any(stroke.points and not stroke.erase for stroke in self.strokes):
            self.score_value.configure(text="Сначала нарисуйте что-нибудь на холсте", text_color="#FF9587")
            return
        drawing = self._render_strokes_mask().normalized()
        target = self.current_template.rasterize().normalized()
        tolerant_iou, tolerant_dice = drawing.tolerant_scores(target, tolerance=9)
        score = (tolerant_iou + tolerant_dice) / 2
        strict_iou = drawing.iou(target)
        strict_dice = drawing.dice(target)
        self.current_score = (score, strict_iou, strict_dice)
        self.score_value.configure(text=f"Совпадение  {score * 100:.0f}%\nIoU  {strict_iou * 100:.0f}%    Dice  {strict_dice * 100:.0f}%", text_color="#72D3A5" if score >= 0.55 else "#98B7F5")
        self.total_evaluations += 1
        self.best_score = max(self.best_score, score * 100)
        self.best_value.configure(text=f"Лучший результат  {self.best_score:.0f}%")
        self.progress_value.configure(text=f"Попыток сохранено  {self.total_evaluations}")
        scores = self._load_scores()
        scores.append({"date": datetime.now().astimezone().isoformat(timespec="seconds"), "template": self.current_template.identifier, "score": round(score * 100, 1), "iou": round(strict_iou * 100, 1), "dice": round(strict_dice * 100, 1)})
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        SCORES_PATH.write_text(json.dumps(scores[-500:], ensure_ascii=False, indent=2), encoding="utf-8")

    def _undo(self) -> None:
        if self.strokes:
            self.strokes.pop()
            self.active_stroke = None
            self._draw_board()

    def _clear_board(self) -> None:
        self.strokes.clear()
        self.active_stroke = None
        self.last_pointer = None
        self.current_score = None
        self._draw_board()
        if hasattr(self, "score_value"):
            self.score_value.configure(text="Холст очищен", text_color=SECONDARY_TEXT)

    def _save_image(self) -> None:
        path = filedialog.asksaveasfilename(parent=self, title="Сохранить рисунок", defaultextension=".png", filetypes=[("Изображение PNG", "*.png")], initialfile="visionpaint.png")
        if not path:
            return
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        image = np.full((height, width, 3), BOARD_RGB, dtype=np.uint8)
        for stroke in self.strokes:
            if not stroke.points:
                continue
            points = np.array([[round(x * (width - 1)), round(y * (height - 1))] for x, y in stroke.points], dtype=np.int32)
            color = tuple(int(stroke.color[index:index + 2], 16) for index in (1, 3, 5)) if not stroke.erase else BOARD_RGB
            if len(points) == 1:
                cv2.circle(image, tuple(points[0]), stroke.width // 2, color, -1, cv2.LINE_AA)
            else:
                cv2.polylines(image, [points], False, color, stroke.width, cv2.LINE_AA)
                cv2.circle(image, tuple(points[0]), stroke.width // 2, color, -1, cv2.LINE_AA)
                cv2.circle(image, tuple(points[-1]), stroke.width // 2, color, -1, cv2.LINE_AA)
        try:
            Image.fromarray(image).save(path)
        except OSError as error:
            messagebox.showerror("VisionPaint", str(error), parent=self)

    def _close(self) -> None:
        self._save_settings()
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        self.master_window.destroy()


def run() -> None:
    StartupWindow().mainloop()
