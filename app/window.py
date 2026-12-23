from __future__ import annotations

import json
import math
import re
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from app.cameras import CameraDevice, discover_cameras
from app.ribbon import RibbonUI
from app.templates import TEMPLATES
from tracker import HandFrame, HandTracker
from tracker.gestures import Gesture
from vg import MaskTemplate, VectorMask

ROOT = Path(__file__).resolve().parents[1]
SESSION_DIR = ROOT / "data" / "sessions"
SETTINGS_PATH = SESSION_DIR / "settings.json"
SCORES_PATH = SESSION_DIR / "scores.json"

PALETTE = ("#6C8CE8", "#F06449", "#E6A817", "#48B984", "#A77BE8", "#E8EDF5")
PALETTE_NAMES = {
    "Синий": "#6C8CE8",
    "Красный": "#F06449",
    "Жёлтый": "#E6A817",
    "Зелёный": "#48B984",
    "Фиолетовый": "#A77BE8",
    "Белый": "#E8EDF5",
}
WIDTH_VALUES = ("4 px", "6 px", "10 px", "14 px", "20 px")
WIDTH_MAX = 200

WEB_PREVIEW_W = 200
WEB_PREVIEW_H = 150
WEB_PREVIEW_SIZE = (WEB_PREVIEW_W - 4, WEB_PREVIEW_H - 4)

APP_BACKGROUND = "#0D1118"
PANEL_BACKGROUND = "#151B25"
BOARD_BACKGROUND = "#0E151E"
BOARD_RGB = (14, 21, 30)
PRIMARY_TEXT = "#F1F4F9"
SECONDARY_TEXT = "#A4B0C1"
SUBTLE_TEXT = "#78869A"
BORDER_COLOR = "#273242"


@dataclass(slots=True)
class Stroke:
    points: list[tuple[float, float]]
    color: str
    width: int
    erase: bool = False


class VisionPaintWindow(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.title("VisionPaint")
        self.geometry("1440x920")
        self.minsize(1180, 760)
        self.configure(fg_color=APP_BACKGROUND)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # ---------- состояние ----------
        self.settings = self._load_settings()
        self.camera_devices: dict[str, CameraDevice] = {}
        self.selected_camera: CameraDevice | None = None
        self.strokes: list[Stroke] = []
        self.active_stroke: Stroke | None = None
        self.mouse_drawing = False
        self.current_color = self.settings.get("color", PALETTE[0])
        if self.current_color == "#20242E":
            self.current_color = PALETTE[-1]
        self.current_width = int(self.settings.get("width", 10))
        self.camera: HandTracker | None = None
        self.active_camera_identity: str | None = None
        self.previous_gesture = Gesture.NONE
        self.last_pointer: tuple[float, float] | None = None
        self.hand_cursor: tuple[float, float, bool] | None = None
        self.template_index = 0
        self.difficulty_filter = 0
        self.game_mode = False
        self.current_score: tuple[float, float, float] | None = None
        self.best_score = self._load_best_score()
        self.total_evaluations = self._load_evaluation_count()
        self.current_template: MaskTemplate | None = None
        self.hand_var = ctk.StringVar(value=self.settings.get("hand", "Любая"))

        # webcam preview state
        self.webcam_visible = bool(self.settings.get("webcam_visible", True))
        self._webcam_image_ref = None
        self._webcam_showing_placeholder = False

        # ---------- Ribbon ----------
        self.ribbon = RibbonUI(self)
        self.ribbon.grid(row=0, column=0, sticky="ew")
        self._build_ribbon()

        # ---------- Рабочая область ----------
        self._build_board()
        self._build_status_bar()

        # ---------- Первичные данные ----------
        self._refresh_cameras()
        self._refresh_challenge()
        self._draw_board()
        self._apply_webcam_visibility()

        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(33, self._tick)

    # ================================================================
    #  Настройки / сохранение
    # ================================================================
    def _load_settings(self) -> dict:
        try:
            return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_settings(self) -> None:
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        self.settings.update(
            {
                "color": self.current_color,
                "width": self.current_width,
                "webcam_visible": self.webcam_visible,
            }
        )
        SETTINGS_PATH.write_text(
            json.dumps(self.settings, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _load_scores(self) -> list[dict]:
        try:
            value = json.loads(SCORES_PATH.read_text(encoding="utf-8"))
            return value if isinstance(value, list) else []
        except (OSError, ValueError):
            return []

    def _load_best_score(self) -> float:
        return max(
            (float(row.get("score", 0)) for row in self._load_scores()), default=0.0
        )

    def _load_evaluation_count(self) -> int:
        return len(self._load_scores())

    # ================================================================
    #  Валидаторы
    # ================================================================
    @staticmethod
    def _validate_color_value(value: str) -> bool:
        v = value.strip()
        if not v:
            return False
        if v in PALETTE_NAMES:
            return True
        if not v.startswith("#"):
            v = "#" + v
        return bool(re.match(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$", v))

    @staticmethod
    def _validate_width_value(value: str) -> bool:
        v = value.strip().lower().replace("px", "").strip().replace(",", ".")
        try:
            n = float(v)
        except ValueError:
            return False
        return 0 < n <= WIDTH_MAX

    def _validate_camera_value(self, value: str) -> bool:
        v = value.strip()
        if v in self.camera_devices:
            return True
        return v.isdigit()

    # ================================================================
    #  Построение Ribbon
    # ================================================================
    def _build_ribbon(self) -> None:
        tab_file = self.ribbon.add_tab("Файл")
        g = tab_file.add_group("Файл")
        g.add_button("Сохранить", self._save_image)
        g.add_button("Отмена", self._undo)
        g.add_button("Очистить", self._clear_board)

        tab_draw = self.ribbon.add_tab("Рисование")

        g = tab_draw.add_group("Цвет")
        self._palette_map = PALETTE_NAMES
        current_name = next(
            (n for n, c in PALETTE_NAMES.items() if c == self.current_color),
            self.current_color.upper(),
        )
        self.color_dd = g.add_dropdown(
            list(PALETTE_NAMES),
            self._on_color_dropdown,
            width=140,
            editable=True,
            validate=self._validate_color_value,
        )
        self.color_dd.widget.set(current_name)

        g = tab_draw.add_group("Толщина")
        self.width_dd = g.add_dropdown(
            list(WIDTH_VALUES),
            self._on_width_dropdown,
            width=100,
            editable=True,
            validate=self._validate_width_value,
        )
        current_width_label = f"{self.current_width} px"
        if current_width_label not in WIDTH_VALUES:
            current_width_label = min(
                WIDTH_VALUES, key=lambda v: abs(int(v.split()[0]) - self.current_width)
            )
        self.width_dd.widget.set(current_width_label)

        g = tab_draw.add_group("Действия")
        g.add_button("Отмена", self._undo)
        g.add_button("Очистить", self._clear_board)
        g.add_button("Цвет +", self._cycle_color)

        tab_cam = self.ribbon.add_tab("Камера")
        g = tab_cam.add_group("Управление")
        self.btn_camera = g.add_button("Включить", self._toggle_camera)
        g.add_button("Обновить", self._refresh_cameras)

        g = tab_cam.add_group("Устройство")
        self.camera_dd = g.add_dropdown(
            ["Поиск…"],
            self._change_camera,
            width=200,
            editable=True,
            validate=self._validate_camera_value,
        )
        self.hand_dd = g.add_dropdown(
            ["Любая", "Правая", "Левая"], self._change_hand, width=100
        )
        self.hand_dd.widget.set(self.hand_var.get())

        g = tab_cam.add_group("Вид")
        self.btn_webcam = g.add_button(
            "Скрыть превью" if self.webcam_visible else "Показать превью",
            self._toggle_webcam_preview,
        )

        tab_game = self.ribbon.add_tab("Игра")
        g = tab_game.add_group("Режим")
        self.mode_dd = g.add_dropdown(
            ["Свободный рисунок", "Игровой режим"], self._set_mode, width=170
        )

        g = tab_game.add_group("Тренировка")
        self.difficulty_dd = g.add_dropdown(
            ["Все уровни", "Простые", "Составные", "Контурные"],
            self._change_difficulty,
            width=140,
        )
        self.btn_evaluate = g.add_button("Проверить", self._evaluate)
        self.btn_next = g.add_button("Следующее", self._next_template)
        self.btn_evaluate.configure(state="disabled")
        self.btn_next.configure(state="disabled")

    # ================================================================
    #  Построение холста, референса, превью вебки
    # ================================================================
    def _build_board(self) -> None:
        self.board_panel = ctk.CTkFrame(
            self,
            fg_color=PANEL_BACKGROUND,
            corner_radius=18,
            border_width=1,
            border_color=BORDER_COLOR,
        )
        self.board_panel.grid(row=1, column=0, sticky="nsew", padx=22, pady=(0, 22))
        self.board_panel.grid_rowconfigure(1, weight=1)
        self.board_panel.grid_columnconfigure(0, weight=1)

        header = ctk.CTkFrame(self.board_panel, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 12))
        header.grid_columnconfigure(0, weight=1)

        self.board_title = ctk.CTkLabel(
            header,
            text="Свободный рисунок",
            font=ctk.CTkFont(size=19, weight="bold"),
            text_color=PRIMARY_TEXT,
        )
        self.board_title.grid(row=0, column=0, sticky="w")

        self.challenge_name = ctk.CTkLabel(
            header,
            text="",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=PRIMARY_TEXT,
        )
        self.challenge_name.grid(row=0, column=1, sticky="e", padx=(0, 14))

        self.template_label = ctk.CTkLabel(
            header,
            text="Мышь или указательный палец",
            font=ctk.CTkFont(size=12),
            text_color=SECONDARY_TEXT,
        )
        self.template_label.grid(row=0, column=2, sticky="e")

        # контейнер: canvas | reference
        self._content = ctk.CTkFrame(self.board_panel, fg_color="transparent")
        self._content.grid(row=1, column=0, sticky="nsew", padx=22, pady=(4, 22))
        self._content.grid_columnconfigure(0, weight=1)
        self._content.grid_columnconfigure(1, weight=0, minsize=280)
        self._content.grid_rowconfigure(0, weight=1)

        # обёртка канваса (чтобы place() превью работал стабильно)
        self._canvas_holder = ctk.CTkFrame(self._content, fg_color="transparent")
        self._canvas_holder.grid(row=0, column=0, sticky="nsew")
        self._canvas_holder.grid_columnconfigure(0, weight=1)
        self._canvas_holder.grid_rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            self._canvas_holder,
            background=BOARD_BACKGROUND,
            highlightthickness=0,
            cursor="crosshair",
            bd=0,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _e: self._draw_board())
        self.canvas.bind("<Button-1>", self._mouse_start)
        self.canvas.bind("<B1-Motion>", self._mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._mouse_stop)

        # ---------- превью вебки ----------
        self.webcam_frame = ctk.CTkFrame(
            self._canvas_holder,
            fg_color="#05080D",
            corner_radius=10,
            border_width=1,
            border_color=BORDER_COLOR,
            width=WEB_PREVIEW_W,
            height=WEB_PREVIEW_H,
        )
        self.webcam_frame.pack_propagate(False)  # не сжиматься под содержимое

        self.webcam_label = ctk.CTkLabel(
            self.webcam_frame,
            text="Камера выключена",
            text_color=SECONDARY_TEXT,
            font=ctk.CTkFont(size=11),
            fg_color="transparent",
        )
        # центрируем вручную; label сам подстроится под размер картинки
        self.webcam_label.place(relx=0.5, rely=0.5, anchor="center")

        # ---------- референс ----------
        self.reference_panel = ctk.CTkFrame(
            self._content,
            fg_color=PANEL_BACKGROUND,
            corner_radius=12,
            border_width=1,
            border_color=BORDER_COLOR,
            width=280,
        )
        self.reference_panel.grid_columnconfigure(0, weight=1)
        self.reference_panel.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            self.reference_panel,
            text="ЭТАЛОН",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=SUBTLE_TEXT,
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 6))

        self.template_preview = tk.Canvas(
            self.reference_panel,
            background=BOARD_BACKGROUND,
            highlightthickness=0,
            bd=0,
        )
        self.template_preview.grid(
            row=1, column=0, sticky="nsew", padx=10, pady=(0, 12)
        )
        self.template_preview.bind(
            "<Configure>",
            lambda _e: self._draw_template_preview(self.current_template),
        )
        self.reference_panel.grid_remove()  # показываем только в игровом режиме

        self.bind("<Control-z>", lambda _e: self._undo())
        self.bind("<Control-s>", lambda _e: self._save_image())
        self.bind("<Delete>", lambda _e: self._clear_board())

    def _build_status_bar(self) -> None:
        self.status_bar = ctk.CTkFrame(self, fg_color=PANEL_BACKGROUND, height=32)
        self.status_bar.grid(row=2, column=0, sticky="ew")

        self.status_label = ctk.CTkLabel(
            self.status_bar,
            text="Готово",
            text_color=SECONDARY_TEXT,
            font=ctk.CTkFont(size=13),
        )
        self.status_label.pack(side="left", padx=(24, 12), pady=6)

        self.progress_label = ctk.CTkLabel(
            self.status_bar,
            text="Попыток: 0",
            text_color=SECONDARY_TEXT,
            font=ctk.CTkFont(size=13),
        )
        self.progress_label.pack(side="right", padx=(12, 24), pady=6)

        self.gesture_label = ctk.CTkLabel(
            self.status_bar,
            text="",
            text_color=SECONDARY_TEXT,
            font=ctk.CTkFont(size=13),
        )
        self.gesture_label.pack(side="right", padx=(0, 12), pady=6)

    # ================================================================
    #  Обработчики Ribbon
    # ================================================================
    def _on_color_dropdown(self, label: str) -> None:
        v = label.strip()
        if not v:
            return
        if v in self._palette_map:
            self._set_color(self._palette_map[v])
            return
        if not v.startswith("#"):
            v = "#" + v
        if re.match(r"^#[0-9a-fA-F]{3}$", v):
            v = "#" + v[1] * 2 + v[2] * 2 + v[3] * 2
        if re.match(r"^#([0-9a-fA-F]{6}|[0-9a-fA-F]{8})$", v):
            self._set_color(v.upper())

    def _on_width_dropdown(self, label: str) -> None:
        v = label.strip().lower().replace("px", "").strip().replace(",", ".")
        try:
            value = float(v)
        except ValueError:
            return
        if value <= 0 or value > WIDTH_MAX:
            return
        self._set_width(value)

    # ================================================================
    #  Камера
    # ================================================================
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
            self.selected_camera = None
            self.camera_dd.widget.configure(values=["Камеры не найдены"])
            self.camera_dd.widget.set("Камеры не найдены")
            self._set_camera_status("Не удалось получить список камер", "#FF9587")
            self.gesture_label.configure(text=str(error), text_color="#FF9587")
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
            self.camera_dd.widget.configure(values=labels)
            self.camera_dd.widget.set(labels[0])
            return

        selected_key = self.settings.get("camera_key")
        self.selected_camera = next(
            (d for d in devices if d.identity == selected_key),
            devices[0],
        )
        selected_label = next(
            l
            for l, d in self.camera_devices.items()
            if d.identity == self.selected_camera.identity
        )
        self.camera_dd.widget.configure(values=labels)
        self.camera_dd.widget.set(selected_label)
        self.settings["camera_key"] = self.selected_camera.identity
        self._save_settings()
        if (
            self.camera is not None
            and self.active_camera_identity != self.selected_camera.identity
        ):
            self._restart_camera()

    def _restart_camera(self) -> None:
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        self.btn_camera.configure(text="Включить")
        self._toggle_camera()

    def _toggle_camera(self) -> None:
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
            self.active_camera_identity = None
            self.btn_camera.configure(text="Включить")
            self._set_camera_status("Камера выключена")
            self.gesture_label.configure(text="", text_color=SECONDARY_TEXT)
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
            self.camera = HandTracker(
                self.selected_camera.index,
                preferred_hand=self.hand_var.get(),
            )
            self.active_camera_identity = self.selected_camera.identity
            self.camera.start()
        except (ValueError, RuntimeError) as error:
            self.camera = None
            self.active_camera_identity = None
            messagebox.showerror("VisionPaint", str(error), parent=self)
            return

        self.btn_camera.configure(text="Выключить")
        self._set_camera_status("Подключаем камеру…", "#E6AD57")

    def _change_camera(self, value: str) -> None:
        v = value.strip()
        device = self.camera_devices.get(v)
        if device is None and v.isdigit():
            idx = int(v)
            device = next(
                (d for d in self.camera_devices.values() if d.index == idx),
                None,
            )
        if device is None:
            return
        if (
            self.selected_camera is not None
            and device.identity == self.selected_camera.identity
        ):
            return
        self.selected_camera = device
        self.settings["camera_key"] = device.identity
        self._save_settings()
        if self.camera is not None:
            self._restart_camera()

    def _change_hand(self, value: str) -> None:
        self.hand_var.set(value)
        self.settings["hand"] = value
        self._save_settings()
        if self.camera is not None:
            self.camera.set_preferred_hand(value)
            self.active_stroke = None
            self.last_pointer = None
            self.previous_gesture = Gesture.NONE
            self.gesture_label.configure(
                text="Рука не отслеживается", text_color=SECONDARY_TEXT
            )

    # ================================================================
    #  Превью вебки
    # ================================================================
    def _toggle_webcam_preview(self) -> None:
        self.webcam_visible = not self.webcam_visible
        self._apply_webcam_visibility()
        if hasattr(self, "btn_webcam"):
            self.btn_webcam.configure(
                text="Скрыть превью" if self.webcam_visible else "Показать превью"
            )
        self._save_settings()

    def _apply_webcam_visibility(self) -> None:
        if not hasattr(self, "webcam_frame"):
            return
        if self.webcam_visible:
            # размеры заданы в конструкторе — place() без width/height
            self.webcam_frame.place(
                relx=1.0,
                rely=0.0,
                x=-12,
                y=12,
                anchor="ne",
            )
            self.webcam_frame.lift()
        else:
            self.webcam_frame.place_forget()

    def _get_camera_preview_frame(self):
        """Пытается получить последний сырой кадр из HandTracker."""
        if self.camera is None:
            return None
        for attr in (
            "last_frame",
            "raw_frame",
            "current_frame",
            "latest_frame",
            "_last_frame",
        ):
            frame = getattr(self.camera, attr, None)
            if frame is not None and hasattr(frame, "shape") and len(frame.shape) == 3:
                return frame
        for method in ("get_frame", "read_frame", "get_raw_frame", "snapshot"):
            fn = getattr(self.camera, method, None)
            if callable(fn):
                try:
                    result = fn()
                    if (
                        result is not None
                        and hasattr(result, "shape")
                        and len(result.shape) == 3
                    ):
                        return result
                except Exception:
                    pass
        return None

    def _update_webcam_preview(self) -> None:
        if not self.webcam_visible or not hasattr(self, "webcam_label"):
            return
        frame = self._get_camera_preview_frame()
        if frame is None:
            if not self._webcam_showing_placeholder:
                self.webcam_label.configure(image=None, text="Камера выключена")
                self._webcam_image_ref = None
                self._webcam_showing_placeholder = True
            return
        self._webcam_showing_placeholder = False
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb).resize(WEB_PREVIEW_SIZE, Image.BILINEAR)
            ctk_image = ctk.CTkImage(
                light_image=image,
                dark_image=image,
                size=WEB_PREVIEW_SIZE,
            )
            self.webcam_label.configure(image=ctk_image, text="")
            self._webcam_image_ref = ctk_image
        except Exception:
            pass

    # ================================================================
    #  Шаблоны / игра / референс
    # ================================================================
    def _eligible_templates(self) -> list[MaskTemplate]:
        items = list(TEMPLATES)
        if self.difficulty_filter in (1, 2, 3):
            filtered = [t for t in items if t.difficulty == self.difficulty_filter]
            if filtered:
                return filtered
        return items

    def _refresh_challenge(self) -> None:
        items = self._eligible_templates()
        if not items:
            return
        self.template_index %= len(items)
        current = items[self.template_index]
        self.current_template = current
        difficulty = ("Простой контур", "Составная фигура", "Контурный рисунок")[
            current.difficulty - 1
        ]
        if self.game_mode:
            self.challenge_name.configure(text=current.name)
            self.template_label.configure(
                text=f"{difficulty}  ·  Задание {self.template_index + 1} из {len(items)}"
            )
            self.board_title.configure(text="Тренировка")
        else:
            self.challenge_name.configure(text="")
            self.template_label.configure(text="Мышь или указательный палец")
            self.board_title.configure(text="Свободный рисунок")
        self._update_reference_visibility()
        self._draw_template_preview(current)

    def _update_reference_visibility(self) -> None:
        if not hasattr(self, "reference_panel"):
            return
        if self.game_mode and self.current_template is not None:
            self.reference_panel.grid(row=0, column=1, sticky="ns", padx=(12, 0))
            self.reference_panel.lift()
        else:
            self.reference_panel.grid_remove()

    def _set_mode(self, value: str) -> None:
        self.game_mode = value == "Игровой режим"
        self.current_score = None
        self._refresh_challenge()
        state = "normal" if self.game_mode else "disabled"
        self.btn_evaluate.configure(state=state)
        self.btn_next.configure(state=state)
        self._save_settings()

    def _change_difficulty(self, value: str) -> None:
        mapping = {
            "Все уровни": 0,
            "Простые": 1,
            "Составные": 2,
            "Контурные": 3,
        }
        self.difficulty_filter = mapping.get(value, 0)
        self.template_index = 0
        self.current_score = None
        self._refresh_challenge()

    def _next_template(self) -> None:
        items = self._eligible_templates()
        if not items:
            return
        self.template_index = (self.template_index + 1) % len(items)
        self.current_score = None
        self._refresh_challenge()

    def _draw_template_preview(self, item: MaskTemplate | None) -> None:
        if item is None or not hasattr(self, "template_preview"):
            return
        canvas = self.template_preview
        canvas.delete("all")
        width = canvas.winfo_width()
        height = canvas.winfo_height()
        if width < 30 or height < 30:
            return

        pad = 16
        avail_w = width - 2 * pad
        avail_h = height - 2 * pad
        if avail_w <= 0 or avail_h <= 0:
            return

        aspect = getattr(item, "aspect", 4 / 3)
        if avail_w / avail_h > aspect:
            draw_h = avail_h
            draw_w = draw_h * aspect
        else:
            draw_w = avail_w
            draw_h = draw_w / aspect
        offset_x = (width - draw_w) / 2
        offset_y = (height - draw_h) / 2

        if hasattr(item, "iter_polylines"):
            polylines = list(item.iter_polylines())
        else:
            paths = getattr(item, "paths", ())
            closed = getattr(item, "closed", ())
            polylines = [
                (p, closed[i] if i < len(closed) else False, 12)
                for i, p in enumerate(paths)
            ]

        for pts, is_closed, _th in polylines:
            if not pts:
                continue
            px = [(offset_x + x * draw_w, offset_y + y * draw_h) for x, y in pts]
            if len(px) == 1:
                x, y = px[0]
                canvas.create_oval(
                    x - 2,
                    y - 2,
                    x + 2,
                    y + 2,
                    fill="#9CB9ED",
                    outline="",
                    tags=("reference",),
                )
                continue
            flat = []
            for x, y in px:
                flat.extend((x, y))
            if is_closed:
                flat.extend(px[0])
            canvas.create_line(
                *flat,
                fill="#9CB9ED",
                width=2,
                smooth=False,
                joinstyle="round",
                capstyle="round",
                tags=("reference",),
            )

    # ================================================================
    #  Цвет / толщина
    # ================================================================
    def _set_color(self, color: str) -> None:
        self.current_color = color
        self._save_settings()

    def _cycle_color(self) -> None:
        index = (
            PALETTE.index(self.current_color) if self.current_color in PALETTE else -1
        )
        new_color = PALETTE[(index + 1) % len(PALETTE)]
        self._set_color(new_color)
        name = next((n for n, c in PALETTE_NAMES.items() if c == new_color), None)
        if name and hasattr(self, "color_dd"):
            self.color_dd.widget.set(name)
        self.gesture_label.configure(
            text=f"Выбран цвет {index % len(PALETTE) + 1} / {len(PALETTE)}",
            text_color=new_color,
        )

    def _set_width(self, value: float) -> None:
        self.current_width = int(value)
        self._save_settings()

    def _set_camera_status(self, text: str, color: str = SECONDARY_TEXT) -> None:
        self.status_label.configure(text=text, text_color=color)

    # ================================================================
    #  Основной цикл
    # ================================================================
    def _tick(self) -> None:
        try:
            if self.camera is not None:
                if self.camera.error:
                    error = self.camera.error
                    self._set_camera_status("Камера недоступна", "#FF9587")
                    self.gesture_label.configure(text=error, text_color="#FF9587")
                    self.camera.stop()
                    self.camera = None
                    self.active_camera_identity = None
                    self.btn_camera.configure(text="Включить")
                else:
                    packet = self.camera.read_latest()
                    if packet is not None:
                        self._process_hand(packet)
            self._update_webcam_preview()
        finally:
            self.after(33, self._tick)

    def _canvas_size(self) -> tuple[int, int, int, int]:
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        pad_x = max(14, int(width * 0.035))
        pad_y = max(14, int(height * 0.035))
        return width, height, pad_x, pad_y

    def _from_camera(self, point: tuple[float, float]) -> tuple[float, float]:
        width, height, pad_x, pad_y = self._canvas_size()
        return (
            pad_x + max(0.0, min(1.0, point[0])) * (width - 2 * pad_x),
            pad_y + max(0.0, min(1.0, point[1])) * (height - 2 * pad_y),
        )

    def _normalise(self, x: float, y: float) -> tuple[float, float]:
        width, height, pad_x, pad_y = self._canvas_size()
        return (
            max(0.0, min(1.0, (x - pad_x) / max(1, width - 2 * pad_x))),
            max(0.0, min(1.0, (y - pad_y) / max(1, height - 2 * pad_y))),
        )

    def _process_hand(self, packet: HandFrame) -> None:
        gesture = packet.gesture
        if gesture == Gesture.PALETTE and self.previous_gesture != Gesture.PALETTE:
            self._cycle_color()
        if gesture == Gesture.CLEAR and self.previous_gesture != Gesture.CLEAR:
            self._clear_board()
        if packet.pointer is None:
            self.hand_cursor = None
            self.active_stroke = None
            self.last_pointer = None
        elif gesture in (Gesture.DRAW, Gesture.ERASE):
            x, y = self._from_camera(packet.pointer)
            erase = gesture == Gesture.ERASE
            self.hand_cursor = (x, y, erase)
            if self.active_stroke is None or self.active_stroke.erase != erase:
                self.active_stroke = Stroke(
                    [],
                    self.current_color,
                    max(10, self.current_width + 10) if erase else self.current_width,
                    erase,
                )
                self.strokes.append(self.active_stroke)
                self.last_pointer = None
            self._append_point(self.active_stroke, x, y)
            self._draw_hand_cursor()
        else:
            self.hand_cursor = None
            self.active_stroke = None
            self.last_pointer = None
        if gesture not in (Gesture.DRAW, Gesture.ERASE) or packet.pointer is None:
            self.canvas.delete("hand-cursor")
        self.previous_gesture = gesture

    def _append_point(self, stroke: Stroke, x: float, y: float) -> None:
        point = self._normalise(x, y)
        if stroke.points:
            last = stroke.points[-1]
            _, _, pad_x, pad_y = self._canvas_size()
            scale = min(
                max(1, self.canvas.winfo_width() - 2 * pad_x),
                max(1, self.canvas.winfo_height() - 2 * pad_y),
            )
            if math.dist(last, point) * scale < 2.0:
                return
            x0, y0 = self._denormalise(last)
            self._draw_segment(stroke, x0, y0, x, y)
        else:
            self._draw_dot(stroke, x, y)
        stroke.points.append(point)

    def _denormalise(self, point: tuple[float, float]) -> tuple[float, float]:
        width, height, pad_x, pad_y = self._canvas_size()
        return (
            pad_x + point[0] * (width - 2 * pad_x),
            pad_y + point[1] * (height - 2 * pad_y),
        )

    def _draw_dot(self, stroke: Stroke, x: float, y: float) -> None:
        half = stroke.width / 2
        color = BOARD_BACKGROUND if stroke.erase else stroke.color
        self.canvas.create_oval(
            x - half,
            y - half,
            x + half,
            y + half,
            fill=color,
            outline=color,
            tags=("stroke",),
        )

    def _draw_segment(
        self, stroke: Stroke, x0: float, y0: float, x1: float, y1: float
    ) -> None:
        color = BOARD_BACKGROUND if stroke.erase else stroke.color
        self.canvas.create_line(
            x0,
            y0,
            x1,
            y1,
            fill=color,
            width=stroke.width,
            capstyle=tk.ROUND,
            joinstyle=tk.ROUND,
            smooth=True,
            splinesteps=18,
            tags=("stroke",),
        )

    def _draw_board(self) -> None:
        if not hasattr(self, "canvas"):
            return
        self.canvas.delete("all")
        for stroke in self.strokes:
            if not stroke.points:
                continue
            points = [self._denormalise(p) for p in stroke.points]
            if len(points) == 1:
                self._draw_dot(stroke, *points[0])
            else:
                color = BOARD_BACKGROUND if stroke.erase else stroke.color
                self.canvas.create_line(
                    *[coord for point in points for coord in point],
                    fill=color,
                    width=stroke.width,
                    capstyle=tk.ROUND,
                    joinstyle=tk.ROUND,
                    smooth=True,
                    splinesteps=18,
                    tags=("stroke",),
                )
        self._draw_hand_cursor()

    def _draw_hand_cursor(self) -> None:
        if not hasattr(self, "canvas"):
            return
        self.canvas.delete("hand-cursor")
        if self.hand_cursor is None:
            return
        x, y, erase = self.hand_cursor
        radius = max(
            7, (max(10, self.current_width + 10) if erase else self.current_width) / 2
        )
        if erase:
            self.canvas.create_oval(
                x - radius,
                y - radius,
                x + radius,
                y + radius,
                outline="#0A0F16",
                width=5,
                tags=("hand-cursor",),
            )
            self.canvas.create_oval(
                x - radius,
                y - radius,
                x + radius,
                y + radius,
                outline="#F2C879",
                width=2,
                dash=(4, 3),
                tags=("hand-cursor",),
            )
        else:
            self.canvas.create_oval(
                x - radius,
                y - radius,
                x + radius,
                y + radius,
                fill=self.current_color,
                outline="#0A0F16",
                width=4,
                tags=("hand-cursor",),
            )
            self.canvas.create_oval(
                x - radius,
                y - radius,
                x + radius,
                y + radius,
                outline="#F1F4F9",
                width=2,
                tags=("hand-cursor",),
            )

    # ================================================================
    #  Мышь
    # ================================================================
    def _mouse_start(self, event: tk.Event) -> None:
        self.mouse_drawing = True
        self.active_stroke = Stroke([], self.current_color, self.current_width)
        self.strokes.append(self.active_stroke)
        self._append_point(self.active_stroke, event.x, event.y)

    def _mouse_move(self, event: tk.Event) -> None:
        if self.mouse_drawing and self.active_stroke:
            self._append_point(self.active_stroke, event.x, event.y)

    def _mouse_stop(self, _event: tk.Event) -> None:
        self.mouse_drawing = False
        self.active_stroke = None

    # ================================================================
    #  Оценка
    # ================================================================
    def _render_strokes_mask(self, width: int = 512, height: int = 384) -> VectorMask:
        image = np.zeros((height, width), dtype=np.uint8)
        for stroke in self.strokes:
            if not stroke.points:
                continue
            coordinates = np.array(
                [
                    [round(x * (width - 1)), round(y * (height - 1))]
                    for x, y in stroke.points
                ],
                dtype=np.int32,
            )
            pen_width = max(
                5, round(stroke.width * width / max(1, self.canvas.winfo_width()))
            )
            color = 0 if stroke.erase else 255
            if len(coordinates) == 1:
                cv2.circle(
                    image, tuple(coordinates[0]), pen_width // 2, color, -1, cv2.LINE_AA
                )
            else:
                cv2.polylines(
                    image, [coordinates], False, color, pen_width, cv2.LINE_AA
                )
                for point in (coordinates[0], coordinates[-1]):
                    cv2.circle(
                        image, tuple(point), pen_width // 2, color, -1, cv2.LINE_AA
                    )
        return VectorMask(image > 0)

    def _evaluate(self) -> None:
        if not self.game_mode:
            self.status_label.configure(
                text="Включите игровой режим для проверки", text_color="#E6AD57"
            )
            return
        if not self.strokes or not any(s.points and not s.erase for s in self.strokes):
            self.status_label.configure(
                text="Сначала нарисуйте что-нибудь на холсте", text_color="#FF9587"
            )
            return
        if self.current_template is None:
            return

        drawing = self._render_strokes_mask()
        target = self.current_template.rasterize()
        tolerant_iou, tolerant_dice = drawing.tolerant_scores(target, tolerance=14)
        score = (tolerant_iou + tolerant_dice) / 2
        strict_iou = drawing.iou(target)
        strict_dice = drawing.dice(target)
        self.current_score = (score, strict_iou, strict_dice)

        self.status_label.configure(
            text=f"Совпадение {score * 100:.0f}%  IoU {strict_iou * 100:.0f}%  "
            f"Dice {strict_dice * 100:.0f}%",
            text_color="#72D3A5" if score >= 0.55 else "#98B7F5",
        )
        self.total_evaluations += 1
        self.best_score = max(self.best_score, score * 100)
        self.progress_label.configure(
            text=f"Попыток: {self.total_evaluations} · Лучший: {self.best_score:.0f}%"
        )

        scores = self._load_scores()
        scores.append(
            {
                "date": datetime.now().astimezone().isoformat(timespec="seconds"),
                "template": self.current_template.identifier,
                "score": round(score * 100, 1),
                "iou": round(strict_iou * 100, 1),
                "dice": round(strict_dice * 100, 1),
            }
        )
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        SCORES_PATH.write_text(
            json.dumps(scores[-500:], ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ================================================================
    #  Действия с холстом
    # ================================================================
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
        self.status_label.configure(text="Холст очищен")

    def _save_image(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Сохранить рисунок",
            defaultextension=".png",
            filetypes=[("Изображение PNG", "*.png")],
            initialfile="visionpaint.png",
        )
        if not path:
            return
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        image = np.full((height, width, 3), BOARD_RGB, dtype=np.uint8)
        for stroke in self.strokes:
            if not stroke.points:
                continue
            points = np.array(
                [
                    [round(x * (width - 1)), round(y * (height - 1))]
                    for x, y in stroke.points
                ],
                dtype=np.int32,
            )
            color = (
                tuple(int(stroke.color[i : i + 2], 16) for i in (1, 3, 5))
                if not stroke.erase
                else BOARD_RGB
            )
            if len(points) == 1:
                cv2.circle(
                    image, tuple(points[0]), stroke.width // 2, color, -1, cv2.LINE_AA
                )
            else:
                cv2.polylines(image, [points], False, color, stroke.width, cv2.LINE_AA)
                cv2.circle(
                    image, tuple(points[0]), stroke.width // 2, color, -1, cv2.LINE_AA
                )
                cv2.circle(
                    image, tuple(points[-1]), stroke.width // 2, color, -1, cv2.LINE_AA
                )
        try:
            Image.fromarray(image).save(path)
        except OSError as error:
            messagebox.showerror("VisionPaint", str(error), parent=self)

    def _close(self) -> None:
        self._save_settings()
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        self.destroy()


def run() -> None:
    VisionPaintWindow().mainloop()
