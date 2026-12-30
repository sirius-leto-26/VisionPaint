"""VisionPaint — приложение для рисования с управлением жестами рук. Интерфейс.

Стартовое окно выбора режима и основное окно с холстом,
интеграцией камеры, распознаванием жестов и игровым режимом
с оценкой точности рисунка.
"""

from __future__ import annotations

import json
import math
import re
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
from app.ribbon import RibbonUI
from app.templates import TEMPLATES
from tracker import HandFrame, HandTracker
from tracker.gestures import Gesture
from vg import MaskTemplate, VectorMask

from fontTools.ttLib import TTFont


ROOT = Path(__file__).resolve().parents[1]
SESSION_DIR = ROOT / "data" / "sessions"
SETTINGS_PATH = SESSION_DIR / "settings.json"
SCORES_PATH = SESSION_DIR / "scores.json"
FONT_PATH = ROOT / "assets" / "fonts" / "NotoSerif-Black.ttf"

# Палитра доступных цветов и их человекочитаемые названия
PALETTE = ("#0047AB", "#F06449", "#E6A817", "#48B984", "#A77BE8", "#FFFFFF")
PALETTE_NAMES = {
    "Синий": "#0047AB",
    "Красный": "#F06449",
    "Жёлтый": "#E6A817",
    "Зелёный": "#48B984",
    "Фиолетовый": "#A77BE8",
    "Белый": "#FFFFFF",
}

# Цветовая схема интерфейса
APP_BACKGROUND   = "#000000"
PANEL_BACKGROUND = "#0B0E12"
BOARD_BACKGROUND = "#050709"
BOARD_RGB        = (5, 7, 9)
PRIMARY_TEXT     = "#FFFFFF"
SECONDARY_TEXT   = "#A8B0BA"
SUBTLE_TEXT      = "#6B737D"
BORDER_COLOR     = "#0A3A80"
ACCENT_COLOR     = "#0047AB"

CONTROL_BACKGROUND  = "#0F141B"
CONTROL_HOVER       = "#18202B"
DROPDOWN_BACKGROUND = "#0B0E12"
DROPDOWN_HOVER      = "#151B22"

# Пресеты толщины кисти и максимально допустимое значение
WIDTH_VALUES = ("4 px", "6 px", "10 px", "14 px", "20 px")
WIDTH_MAX = 200

# Размеры мини-превью веб-камеры
WEB_PREVIEW_W = 200
WEB_PREVIEW_H = 150
WEB_PREVIEW_SIZE = (WEB_PREVIEW_W - 4, WEB_PREVIEW_H - 4)

# Режимы отображения камеры
CAMERA_VIEW_MINI = "Мини-вебка"
CAMERA_VIEW_FULL = "Полный экран"

CUSTOM_FONT_FAMILY: str | None = None

FONT_FAMILY_HINTS = ("Noto", "Serif", "Display")
FONT_WEIGHT_HINTS = ("Black", "Condensed")
FONT_FALLBACK_WEIGHT = "Black"
FONT_AVAILABLE_FILTER = "Noto"

# Геометрические константы раскладки
CANVAS_PAD = 12
PANEL_BORDER = 3
FRAME_CHROME = 2 * (CANVAS_PAD + PANEL_BORDER)  # 30
RIGHT_PANEL_WIDTH = 320
RIGHT_PANEL_PAD = 16


def _read_family_from_ttf(path: Path) -> str:
    """Читает имя семейства шрифта напрямую из таблицы ``name`` ttf-файла.

    Использует запись с ``nameID == 1`` (Font Family name). Это
    детерминированный способ узнать, под каким именем Tk зарегистрирует
    шрифт после ``load_font``, не зависящий от состояния Tk и кэшей
    CustomTkinter.

    Args:
        path: Путь к ttf-файлу.

    Returns:
        Имя семейства шрифта.

    Raises:
        RuntimeError: Если в файле нет записи ``nameID == 1``.
    """
    with TTFont(str(path)) as font:
        family = font["name"].getDebugName(1)
    if not family:
        raise RuntimeError(f"В {path.name} нет записи Font Family name (nameID=1)")
    return family


def _init_font() -> str:
    """Инициализирует шрифт приложения один раз за процесс.

    Читает имя семейства из ttf, регистрирует файл в Tk через
    ``ctk.FontManager.load_font`` и прописывает семейство в тему
    ``CTkFont``, чтобы все ``CTkFont`` без явного ``family``
    использовали именно наш шрифт.

    Returns:
        Имя семейства для использования в ``CTkFont(family=...)``.
    """
    global CUSTOM_FONT_FAMILY
    if CUSTOM_FONT_FAMILY is not None:
        return CUSTOM_FONT_FAMILY

    if not FONT_PATH.exists():
        raise FileNotFoundError(f"Шрифт не найден: {FONT_PATH}")

    family = _read_family_from_ttf(FONT_PATH)
    ctk.FontManager.load_font(str(FONT_PATH))
    ctk.ThemeManager.theme["CTkFont"]["family"] = family
    CUSTOM_FONT_FAMILY = family
    print(f"[VisionPaint] Loaded font family: {family!r}")
    return family


def _chamfer_score(drawing: VectorMask, target: VectorMask, max_dist: float = 40.0) -> float:
    """Вычисляет Chamfer-метрику сходства двух бинарных масок.

    Использует двунаправленное расстояние между контурами: для каждой
    точки одной маски находится ближайшая точка другой через distance
    transform. Итоговая оценка нормируется в диапазоне ``[0, 1]``:
    1 — маски совпадают, 0 — расстояние не меньше ``max_dist``.

    Args:
        drawing: Маска нарисованного пользователем изображения.
        target: Эталонная маска шаблона.
        max_dist: Максимальное учитываемое расстояние в пикселях.

    Returns:
        Оценка сходства от 0.0 до 1.0.
    """
    b = target.data.astype(np.uint8)
    a = drawing.data.astype(np.uint8)
    if a.shape != b.shape:
        a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_NEAREST)
    if not a.any() and not b.any():
        return 1.0
    if not a.any() or not b.any():
        return 0.0
    dt_b = cv2.distanceTransform(1 - b, cv2.DIST_L2, 5)
    dt_a = cv2.distanceTransform(1 - a, cv2.DIST_L2, 5)
    d_ab = float(dt_b[a > 0].mean())
    d_ba = float(dt_a[b > 0].mean())
    dist = (d_ab + d_ba) / 2.0
    return max(0.0, 1.0 - dist / max_dist)


def _align_to_template(drawing: VectorMask, target: VectorMask) -> VectorMask:
    """Масштабирует и сдвигает рисунок под ограничивающую рамку эталона.

    Находит bounding box нарисованной маски, вырезает её, масштабирует
    до размеров bounding box эталона и помещает в ту же позицию. Это
    компенсирует небольшие различия в масштабе и положении рисунка,
    чтобы оценка зависела в первую очередь от формы, а не от размера.

    Args:
        drawing: Маска нарисованного пользователем изображения.
        target: Эталонная маска шаблона.

    Returns:
        Новая маска, выровненная по эталону.
    """
    b = target.data.astype(np.uint8) * 255
    a = drawing.data.astype(np.uint8) * 255
    if a.shape != b.shape:
        a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(a > 0)
    ty, tx = np.where(b > 0)
    if len(xs) == 0 or len(tx) == 0:
        return VectorMask(a > 0)
    ax0, ax1, ay0, ay1 = xs.min(), xs.max(), ys.min(), ys.max()
    tx0, tx1, ty0, ty1 = tx.min(), tx.max(), ty.min(), ty.max()
    crop = a[ay0:ay1 + 1, ax0:ax1 + 1]
    tw, th = tx1 - tx0 + 1, ty1 - ty0 + 1
    if tw <= 0 or th <= 0:
        return VectorMask(a > 0)
    scaled = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros_like(b)
    canvas[ty0:ty1 + 1, tx0:tx1 + 1] = scaled
    return VectorMask(canvas > 0)


@dataclass(slots=True)
class Stroke:
    """Один непрерывный штрих на холсте.

    Attributes:
        points: Список нормализованных координат ``(x, y)`` в диапазоне ``[0, 1]``.
        color: Цвет штриха в формате hex (например, ``"#0047AB"``).
        width: Толщина штриха в пикселях.
        erase: ``True``, если штрих является ластиком.
    """

    points: list[tuple[float, float]]
    color: str
    width: int
    erase: bool = False


class StartupWindow(ctk.CTk):
    """Стартовое окно выбора режима работы приложения.

    Предлагает пользователю выбрать между свободным рисованием и
    игровым режимом. После выбора скрывается и открывает основное
    окно :class:`VisionPaintWindow`.
    """

    def __init__(self) -> None:
        """Инициализирует стартовое окно, загружает шрифт и строит UI."""
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        _init_font()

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
        ctk.CTkLabel(header, text="✳", font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=30, weight="normal"), text_color=ACCENT_COLOR).pack()
        ctk.CTkLabel(header, text="VisionPaint", font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=30, weight="normal"), text_color=PRIMARY_TEXT).pack(pady=(5, 5))
        ctk.CTkLabel(header, text="Выберите, как хотите рисовать сегодня", font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=14), text_color=SECONDARY_TEXT).pack()

        cards = ctk.CTkFrame(self, fg_color="transparent")
        cards.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=54, pady=(0, 48))
        cards.grid_columnconfigure(0, weight=1)
        cards.grid_columnconfigure(1, weight=1)
        cards.grid_rowconfigure(0, weight=1)

        self._create_mode_card(
            cards, 0, "✎", "Свободный рисунок",
            "Рисуйте без ограничений: создавайте свои идеи, экспериментируйте с цветами и управляйте кистью движением руки.",
            "Начать рисовать", CONTROL_BACKGROUND, ACCENT_COLOR, "Свободный рисунок",
        )
        self._create_mode_card(
            cards, 1, "◇", "Игровой режим",
            "Выполняйте задания с фигурами и узорами, проверяйте точность рисунка и улучшайте свои результаты.",
            "Играть", CONTROL_BACKGROUND, "#48B984", "Игровой режим",
        )

    def _create_mode_card(self, parent, column, icon, title, description,
                          action, background, accent, mode) -> None:
        """Создаёт карточку выбора режима в стартовом окне.

        Args:
            parent: Родительский контейнер для карточки.
            column: Индекс колонки в сетке (0 или 1).
            icon: Текстовый символ-иконка.
            title: Заголовок карточки.
            description: Описание режима.
            action: Текст кнопки действия.
            background: Цвет фона иконки.
            accent: Акцентный цвет кнопки и иконки.
            mode: Строка-идентификатор режима, передаваемая в :meth:`_choose_mode`.
        """
        card = ctk.CTkFrame(parent, fg_color=PANEL_BACKGROUND, corner_radius=22,
                            border_width=1, border_color=BORDER_COLOR)
        card.grid(row=0, column=column, sticky="nsew",
                  padx=(0, 12) if column == 0 else (12, 0))
        ctk.CTkLabel(card, text=icon, width=76, height=76, corner_radius=20,
                     fg_color=background, text_color=accent,
                     font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=38, weight="normal")).pack(anchor="w", padx=26, pady=(28, 22))
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=21, weight="normal"),
                     text_color=PRIMARY_TEXT).pack(anchor="w", padx=26)
        ctk.CTkLabel(card, text=description, font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=13),
                     text_color=SECONDARY_TEXT, justify="left",
                     wraplength=330).pack(anchor="w", padx=26, pady=(12, 22), fill="x", expand=True)
        ctk.CTkButton(card, text=action + "   →", height=44, corner_radius=12,
                      fg_color=accent, hover_color=accent, text_color=PRIMARY_TEXT,
                      font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=13, weight="normal"),
                      command=lambda: self._choose_mode(mode)).pack(fill="x", padx=26, pady=(0, 26))

    def _choose_mode(self, mode: str) -> None:
        """Скрывает стартовое окно и открывает основное окно в выбранном режиме.

        Args:
            mode: Идентификатор режима (``"Свободный рисунок"`` или ``"Игровой режим"``).
        """
        self.selected_mode = mode
        self.withdraw()
        self.active_window = VisionPaintWindow(self, mode)
        self.active_window.focus_force()


class VisionPaintWindow(ctk.CTkToplevel):
    """Основное окно приложения с холстом, камерой и игровым режимом.

    Управляет рисованием (мышь и жесты рук), отображением видео с
    камеры, сохранением/загрузкой настроек и результатов, а также
    оценкой точности рисунка в игровом режиме.
    """

    def __init__(self, master: StartupWindow, initial_mode: str) -> None:
        """Инициализирует основное окно, загружает настройки и строит UI.

        Args:
            master: Стартовое окно, к которому привязано это окно.
            initial_mode: Начальный режим работы (``"Свободный рисунок"``
                или ``"Игровой режим"``).
        """
        super().__init__(master)
        self.master_window = master
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        _init_font()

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
        self.current_width = max(4, min(WIDTH_MAX, int(self.settings.get("width", 10))))
        self.current_eraser_width = max(50, min(200, int(self.settings.get("eraser_width", 80))))
        self.hand_var = ctk.StringVar(value=self.settings.get("hand", "Любая"))

        self.camera: HandTracker | None = None
        self.active_camera_identity: str | None = None
        self.camera_canvas_photo: ImageTk.PhotoImage | None = None
        self.camera_aspect_ratio: float | None = None
        saved_ratio = self.settings.get("camera_ratio")
        if saved_ratio:
            try:
                self.camera_aspect_ratio = float(saved_ratio)
            except (TypeError, ValueError):
                self.camera_aspect_ratio = None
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
        self.game_mode = initial_mode == "Игровой режим"
        self.current_score: tuple[float, float, float] | None = None
        self.best_by_template: dict[str, float] = self._load_best_by_template()
        self.best_score = max(self.best_by_template.values(), default=0.0)
        self.total_evaluations = self._load_evaluation_count()
        self.hand_name = ""
        self._last_packet: HandFrame | None = None
        self.camera_view_mode = self.settings.get("camera_view", CAMERA_VIEW_FULL)
        if self.camera_view_mode not in (CAMERA_VIEW_MINI, CAMERA_VIEW_FULL):
            self.camera_view_mode = CAMERA_VIEW_FULL
        self.webcam_frame: ctk.CTkFrame | None = None
        self.webcam_label: ctk.CTkLabel | None = None
        self._webcam_image_ref = None
        self._webcam_showing_placeholder = False
        self.ribbon_collapsed = False

        self._build_ui()
        self._draw_board()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(33, self._tick)
        self.after(350, self._toggle_camera)
        self.after(800, self._maximize_window)
        self.after_idle(self._layout_workspace)

    def _maximize_window(self) -> None:
        """Разворачивает окно на весь экран (с кроссплатформенным fallback)."""
        self.update_idletasks()
        try:
            self.state("zoomed")
        except tk.TclError:
            width = self.winfo_screenwidth()
            height = self.winfo_screenheight()
            self.geometry(f"{width}x{height}+0+0")

    # ================================================================
    #  Настройки
    # ================================================================
    def _load_settings(self) -> dict:
        """Загружает сохранённые настройки из ``SETTINGS_PATH``.

        Returns:
            Словарь настроек; пустой словарь при ошибке чтения.
        """
        try:
            return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_settings(self) -> None:
        """Сохраняет текущие настройки (цвет, толщина, режим, камера) в файл."""
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        self.settings.update({
            "color": self.current_color,
            "width": max(4, min(WIDTH_MAX, self.current_width)),
            "eraser_width": self.current_eraser_width,
            "mode": "Игровой режим" if self.game_mode else "Свободный рисунок",
            "camera_view": self.camera_view_mode,
        })
        if self.camera_aspect_ratio is not None:
            self.settings["camera_ratio"] = self.camera_aspect_ratio
        SETTINGS_PATH.write_text(
            json.dumps(self.settings, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _load_scores(self) -> list[dict]:
        """Загружает список сохранённых результатов оценок.

        Returns:
            Список записей с результатами; пустой список при ошибке.
        """
        try:
            value = json.loads(SCORES_PATH.read_text(encoding="utf-8"))
            return value if isinstance(value, list) else []
        except (OSError, ValueError):
            return []

    def _load_best_by_template(self) -> dict[str, float]:
        """Собирает лучший результат по каждому шаблону из истории оценок.

        Returns:
            Словарь ``{идентификатор_шаблона: лучший_процент}``.
        """
        best: dict[str, float] = {}
        for row in self._load_scores():
            tpl = str(row.get("template", ""))
            try:
                score = float(row.get("score", 0))
            except (TypeError, ValueError):
                continue
            if tpl and score > best.get(tpl, 0.0):
                best[tpl] = score
        return best

    def _load_best_score(self) -> float:
        """Возвращает лучший результат среди всех шаблонов.

        Returns:
            Максимальный процент или 0.0, если результатов нет.
        """
        return max(self.best_by_template.values(), default=0.0)

    def _load_evaluation_count(self) -> int:
        """Возвращает общее количество сохранённых попыток оценки.

        Returns:
            Число записей в файле результатов.
        """
        return len(self._load_scores())

    @staticmethod
    def _validate_color_value(value: str) -> bool:
        """Проверяет, является ли строка допустимым цветом.

        Принимает название из :data:`PALETTE_NAMES` или hex-значение
        формата ``#RGB``, ``#RRGGBB``, ``#RRGGBBAA`` (решётка опциональна).

        Args:
            value: Проверяемая строка.

        Returns:
            ``True``, если значение допустимо.
        """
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
        """Проверяет, является ли строка допустимой толщиной кисти.

        Допускает числа с суффиксом ``px`` и десятичной запятой.

        Args:
            value: Проверяемая строка.

        Returns:
            ``True``, если значение — число в диапазоне ``(0, WIDTH_MAX]``.
        """
        v = value.strip().lower().replace("px", "").strip().replace(",", ".")
        try:
            n = float(v)
        except ValueError:
            return False
        return 0 < n <= WIDTH_MAX

    def _validate_camera_value(self, value: str) -> bool:
        """Проверяет, является ли строка допустимым идентификатором камеры.

        Принимает название из :attr:`camera_devices` или числовой индекс.

        Args:
            value: Проверяемая строка.

        Returns:
            ``True``, если значение допустимо.
        """
        v = value.strip()
        if v in self.camera_devices:
            return True
        return v.isdigit()

    def _build_ui(self) -> None:
        """Создаёт все виджеты основного окна: ribbon, тело, панели, холст."""
        self.ribbon = RibbonUI(self, font_family=CUSTOM_FONT_FAMILY)
        self.ribbon.grid(row=0, column=0, sticky="ew")
        self._build_ribbon()

        body = ctk.CTkFrame(self, fg_color="transparent")
        self.body = body
        body.grid(row=1, column=0, sticky="nsew", padx=22, pady=20)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, minsize=0)

        self.workspace = ctk.CTkFrame(body, fg_color="transparent")
        self.workspace.grid(row=0, column=0, sticky="nsew")
        self.workspace.bind("<Configure>", lambda _event: self.after_idle(self._layout_workspace))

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
        self.board_title = ctk.CTkLabel(self.board_header, text="Свободный рисунок", font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=19, weight="normal"), text_color=PRIMARY_TEXT)
        self.board_title.grid(row=0, column=0, sticky="w")
        self.template_label = ctk.CTkLabel(self.board_header, text="Мышь или указательный палец", font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=12), text_color=SECONDARY_TEXT)
        self.template_label.grid(row=0, column=1, sticky="e")

        self.canvas = tk.Canvas(self.board_panel, background=BOARD_BACKGROUND, highlightthickness=0, cursor="crosshair", bd=0)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=22, pady=(4, 22))
        self.canvas.bind("<Configure>", lambda _event: self._draw_board())
        self.canvas.bind("<Button-1>", self._mouse_start)
        self.canvas.bind("<B1-Motion>", self._mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._mouse_stop)

        self.right = ctk.CTkFrame(body, width=RIGHT_PANEL_WIDTH, fg_color=PANEL_BACKGROUND, corner_radius=18, border_width=1, border_color=BORDER_COLOR)
        self.right.grid_propagate(False)

        self._build_controls()
        self._build_camera_panel()
        self._refresh_cameras()
        self._build_game_panel()
        self._build_game_toggle_button()
        self._layout_workspace()

        # Горячие клавиши
        self.bind("<Control-z>", lambda _event: self._undo())
        self.bind("<Control-s>", lambda _event: self._save_image())
        self.bind("<Delete>", lambda _event: self._clear_board())

    def _build_ribbon(self) -> None:
        """Создаёт вкладки и группы ленточного меню (Файл, Рисование, Камера)."""
        tab_file = self.ribbon.add_tab("Файл")
        g = tab_file.add_group("Файл")
        g.add_button("← Назад", self._back_to_menu)
        g.add_button("Сохранить", self._save_image)
        g.add_button("Отмена", self._undo)
        g.add_button("Очистить", self._clear_board)

        tab_draw = self.ribbon.add_tab("Рисование")
        g = tab_draw.add_group("Цвет")
        self._palette_map = PALETTE_NAMES
        current_name = next((n for n, c in PALETTE_NAMES.items() if c == self.current_color), self.current_color.upper())
        self.color_dd = g.add_dropdown(list(PALETTE_NAMES), self._on_color_dropdown, width=140, editable=True, validate=self._validate_color_value)
        self.color_dd.widget.set(current_name)

        g = tab_draw.add_group("Толщина")
        self.width_dd = g.add_dropdown(list(WIDTH_VALUES), self._on_width_dropdown, width=100, editable=True, validate=self._validate_width_value)
        current_width_label = f"{self.current_width} px"
        if current_width_label not in WIDTH_VALUES:
            current_width_label = min(WIDTH_VALUES, key=lambda v: abs(int(v.split()[0]) - self.current_width))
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
        self.camera_dd = g.add_dropdown(["Поиск…"], self._change_camera, width=200, editable=True, validate=self._validate_camera_value)
        self.hand_dd = g.add_dropdown(["Любая", "Правая", "Левая"], self._change_hand, width=100)
        self.hand_dd.widget.set(self.hand_var.get())

        g = tab_cam.add_group("Вид")
        self.view_dd = g.add_dropdown([CAMERA_VIEW_MINI, CAMERA_VIEW_FULL], self._set_camera_view, width=150)
        self.view_dd.widget.set(self.camera_view_mode)

        self._add_ribbon_collapse_button()

    def _add_ribbon_collapse_button(self) -> None:
        """Размещает в правом верхнем углу ribbon кнопку сворачивания."""
        self.ribbon_collapse_btn = ctk.CTkButton(
            self.ribbon,
            text="▾",
            width=28,
            height=22,
            corner_radius=6,
            fg_color=CONTROL_BACKGROUND,
            hover_color=CONTROL_HOVER,
            text_color=PRIMARY_TEXT,
            font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=14, weight="normal"),
            command=self._toggle_ribbon_collapse,
        )
        self.ribbon_collapse_btn.place(relx=1.0, x=-8, y=4, anchor="ne")

    def _toggle_ribbon_collapse(self) -> None:
        """Сворачивает или разворачивает содержимое ленточного меню."""
        self.ribbon_collapsed = not self.ribbon_collapsed
        try:
            if self.ribbon_collapsed:
                self.ribbon.content.pack_forget()
                self.ribbon.configure(height=36)
                self.ribbon_collapse_btn.configure(text="▸")
            else:
                self.ribbon.content.pack(fill="both", expand=True, padx=8, pady=(0, 4))
                self.ribbon.configure(height=100)
                self.ribbon_collapse_btn.configure(text="▾")
        except Exception:
            pass

    def _build_game_toggle_button(self) -> None:
        """Создаёт вертикальную кнопку-переключатель игрового режима у правого края."""
        self.game_toggle_frame = ctk.CTkFrame(self.body, fg_color="transparent")

        self.game_toggle_btn = ctk.CTkButton(
            self.game_toggle_frame,
            text="ИГРОВОЙ РЕЖИМ",
            width=180,
            height=36,
            corner_radius=10,
            fg_color=CONTROL_BACKGROUND,
            hover_color=CONTROL_HOVER,
            text_color=PRIMARY_TEXT,
            font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=12, weight="bold"),
            command=self._toggle_game_menu,
        )
        self.game_toggle_btn.place(relx=0.5, rely=0.5, anchor="center", relwidth=1, relheight=1)
        self.game_toggle_btn.configure(width=36, height=180)

        self._update_game_toggle_style()
        self._position_game_toggle()

    def _position_game_toggle(self) -> None:
        """Размещает кнопку-переключатель игрового режима у правого края body."""
        self.game_toggle_frame.place(relx=1.0, rely=0.5, anchor="e", x=-8)
        self.game_toggle_frame.configure(width=44, height=200)

    def _update_game_toggle_style(self) -> None:
        """Обновляет цвета кнопки-переключателя в зависимости от режима."""
        if self.game_mode:
            self.game_toggle_btn.configure(
                fg_color=ACCENT_COLOR,
                hover_color="#0052C4",
                text_color=PRIMARY_TEXT,
            )
        else:
            self.game_toggle_btn.configure(
                fg_color=CONTROL_BACKGROUND,
                hover_color=CONTROL_HOVER,
                text_color=SECONDARY_TEXT,
            )

    # ================================================================
    #  Обработчики Ribbon
    # ================================================================
    def _on_color_dropdown(self, label: str) -> None:
        """Обрабатывает выбор цвета из выпадающего списка.

        Поддерживает названия из палитры, hex-значения и сокращённую
        запись ``#RGB`` (разворачивается в ``#RRGGBB``).

        Args:
            label: Введённое или выбранное значение.
        """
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
        """Обрабатывает выбор толщины кисти из выпадающего списка.

        Args:
            label: Строка вида ``"10 px"`` или число.
        """
        v = label.strip().lower().replace("px", "").strip().replace(",", ".")
        try:
            value = float(v)
        except ValueError:
            return
        if value <= 0 or value > WIDTH_MAX:
            return
        self._set_width(value)

    def _set_camera_view(self, value: str) -> None:
        """Переключает режим отображения камеры (мини-превью / полный экран).

        Args:
            value: Одно из значений :data:`CAMERA_VIEW_MINI` или :data:`CAMERA_VIEW_FULL`.
        """
        if value not in (CAMERA_VIEW_MINI, CAMERA_VIEW_FULL):
            return
        self.camera_view_mode = value
        self._save_settings()
        self._clear_camera_frame()
        self.after_idle(self._layout_workspace)

    def _toggle_game_menu(self) -> None:
        """Включает или выключает игровой режим, обновляя правую панель и состояние."""
        self.game_mode = not self.game_mode

        if self.game_mode:
            self.training_panel.pack(fill="both", expand=True)
            self.evaluate_button.configure(state="normal")
            self.next_button.configure(state="normal")
            self.score_value.configure(text="Нарисуйте фигуру и нажмите «Проверить рисунок»", text_color=SECONDARY_TEXT)
        else:
            self.training_panel.pack_forget()
            self.evaluate_button.configure(state="disabled")
            self.next_button.configure(state="disabled")
            self.score_value.configure(text="Оценка появится после проверки", text_color=SECONDARY_TEXT)

        self.current_score = None
        self._refresh_challenge()
        self._update_game_toggle_style()
        self._save_settings()
        self.after_idle(self._layout_workspace)

    def _back_to_menu(self) -> None:
        """Сохраняет настройки, останавливает камеру и возвращает стартовое окно."""
        self._save_settings()
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        self.destroy()
        self.master_window.deiconify()

    # ================================================================
    #  Камера
    # ================================================================
    def _camera_label(self, device: CameraDevice, duplicate: bool) -> str:
        """Формирует человекочитаемую подпись устройства для выпадающего списка.

        Args:
            device: Устройство камеры.
            duplicate: ``True``, если имя устройства не уникально среди найденных.

        Returns:
            Имя устройства; при дубликате — с добавлением суффикса.
        """
        if not duplicate:
            return device.name
        suffix = device.location_id.rsplit("#", 1)[-1] if device.location_id else ""
        if not suffix and device.device_path:
            suffix = device.device_path[-12:]
        if not suffix:
            suffix = f"устройство {device.index + 1}"
        return f"{device.name} · {suffix}"

    def _refresh_cameras(self) -> None:
        """Обнаруживает доступные камеры и обновляет выпадающий список устройств.

        Если найдены камеры — восстанавливает ранее выбранную по
        ``camera_key``, иначе выбирает первую. При смене активной
        камеры перезапускает поток.
        """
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
        self.camera_devices = {self._camera_label(device, names[device.name] > 1): device for device in devices}
        labels = list(self.camera_devices)
        if not labels:
            labels = ["Камеры не найдены"]
            self.selected_camera = None
            self.camera_dd.widget.configure(values=labels)
            self.camera_dd.widget.set(labels[0])
            return
        selected_key = self.settings.get("camera_key")
        self.selected_camera = next((device for device in devices if device.identity == selected_key), devices[0])
        selected_label = next(label for label, device in self.camera_devices.items() if device.identity == self.selected_camera.identity)
        self.camera_dd.widget.configure(values=labels)
        self.camera_dd.widget.set(selected_label)
        self.settings["camera_key"] = self.selected_camera.identity
        self._save_settings()
        if self.camera is not None and self.active_camera_identity != self.selected_camera.identity:
            self._restart_camera()

    def _restart_camera(self) -> None:
        """Останавливает текущую камеру и запускает поток для выбранного устройства."""
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        self._clear_camera_frame()
        if hasattr(self, "btn_camera"):
            self.btn_camera.configure(text="Включить")
        self._toggle_camera()

    def _clear_camera_frame(self) -> None:
        """Очищает изображение камеры на холсте и мини-превью."""
        self.camera_canvas_photo = None
        self.camera_canvas_item = None
        self.strokes_layer = None
        self.stroke_tiles.clear()
        if hasattr(self, "canvas"):
            self.canvas.delete("camera-feed")
            self.canvas.delete("stroke-layer")
            self._draw_board()
        if self.webcam_frame is not None:
            self.webcam_frame.place_forget()

    def _toggle_camera(self) -> None:
        """Включает или выключает камеру и соответствующий поток распознавания."""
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
        if hasattr(self, "btn_camera"):
            self.btn_camera.configure(text="Выключить")
        self._set_camera_status("Подключаем камеру…", "#E6AD57")

    def _change_camera(self, value: str) -> None:
        """Переключает активную камеру по названию или числовому индексу.

        Args:
            value: Название устройства из :attr:`camera_devices` или его индекс.
        """
        v = value.strip()
        device = self.camera_devices.get(v)
        if device is None and v.isdigit():
            idx = int(v)
            device = next((d for d in self.camera_devices.values() if d.index == idx), None)
        if device is None:
            return
        if self.selected_camera is not None and device.identity == self.selected_camera.identity:
            return
        self.selected_camera = device
        self.settings["camera_key"] = device.identity
        self._save_settings()
        self._restart_camera()

    def _change_hand(self, value: str) -> None:
        """Меняет предпочитаемую руку для распознавания жестов.

        Args:
            value: ``"Любая"``, ``"Правая"`` или ``"Левая"``.
        """
        self.hand_var.set(value)
        self.settings["hand"] = value
        self._save_settings()
        if self.camera is not None:
            self.camera.set_preferred_hand(value)
            self.active_stroke = None
            self.last_pointer = None
            self.previous_gesture = Gesture.NONE

    # ================================================================
    #  Игровое меню
    # ================================================================
    def _build_controls(self) -> None:
        """Показывает правую панель управления только в игровом режиме."""
        if self.game_mode:
            self.right.grid(row=0, column=1, sticky="nsew", padx=(RIGHT_PANEL_PAD, 0))
        else:
            self.right.grid_remove()

    def _build_camera_panel(self) -> None:
        """Заглушка для панели камеры (не используется в текущей раскладке)."""
        return

    def _build_game_panel(self) -> None:
        """Строит правую панель игрового режима: выбор сложности, превью эталона, оценка."""
        self.training_panel = ctk.CTkFrame(self.right, fg_color="transparent")
        self.training_panel.pack(fill="both", expand=True)
        parent = self.training_panel
        separator = ctk.CTkFrame(parent, height=1, fg_color=BORDER_COLOR)
        separator.pack(fill="x", padx=18, pady=(15, 15))
        ctk.CTkLabel(parent, text="ТРЕНИРОВКА", font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=10, weight="normal"), text_color=SUBTLE_TEXT).pack(anchor="w", padx=20, pady=(0, 9))
        self.difficulty_var = ctk.StringVar(value="Все уровни")
        self.difficulty_menu = ctk.CTkOptionMenu(
            parent, values=["Все уровни", "Простые", "Составные", "Контурные"],
            variable=self.difficulty_var, command=self._change_difficulty,
            height=36, corner_radius=9, font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=12),
            fg_color=CONTROL_BACKGROUND, button_color=ACCENT_COLOR,
            button_hover_color=ACCENT_COLOR, text_color=PRIMARY_TEXT,
            dropdown_fg_color=DROPDOWN_BACKGROUND, dropdown_hover_color=DROPDOWN_HOVER,
            dropdown_text_color=PRIMARY_TEXT,
        )
        self.difficulty_menu.pack(fill="x", padx=18, pady=(0, 9))
        self._attach_dropdown(self.difficulty_menu, ["Все уровни", "Простые", "Составные", "Контурные"], 180, command=self._change_difficulty)
        self.challenge_name = ctk.CTkLabel(parent, text="Включите игровой режим", font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=19, weight="normal"), text_color=PRIMARY_TEXT, wraplength=225)
        self.challenge_name.pack(anchor="w", padx=20, pady=(4, 3))
        self.challenge_hint = ctk.CTkLabel(parent, text="Выберите фигуру и попробуйте её нарисовать", font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=11), text_color=SECONDARY_TEXT, wraplength=225, justify="left")
        self.challenge_hint.pack(anchor="w", padx=20, pady=(0, 11))
        self.template_preview = tk.Canvas(parent, width=226, height=170, background=BOARD_BACKGROUND, highlightthickness=0)
        self.template_preview.pack(fill="both", expand=True, padx=18, pady=(0, 12))
        self.template_preview.bind("<Configure>", lambda _event: self._draw_template_preview(self.current_template))
        self.score_value = ctk.CTkLabel(parent, text="Оценка появится после проверки", font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=12), text_color=SECONDARY_TEXT, wraplength=220, justify="left")
        self.score_value.pack(anchor="w", padx=18, pady=(1, 4))
        self.best_value = ctk.CTkLabel(parent, text="Лучший результат  —", font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=11, weight="normal"), text_color=ACCENT_COLOR)
        self.best_value.pack(anchor="w", padx=18, pady=(0, 7))
        self.progress_value = ctk.CTkLabel(parent, text=f"Попыток сохранено  {self.total_evaluations}", font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=10), text_color=SUBTLE_TEXT)
        self.progress_value.pack(anchor="w", padx=18, pady=(0, 9))
        self.evaluate_button = ctk.CTkButton(
            parent, text="Проверить рисунок", height=40, corner_radius=10,
            font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=12, weight="normal"), command=self._evaluate,
            state="normal" if self.game_mode else "disabled",
            fg_color=ACCENT_COLOR, hover_color="#0052C4", text_color=PRIMARY_TEXT,
        )
        self.evaluate_button.pack(fill="x", padx=18, pady=(0, 7))
        self.next_button = ctk.CTkButton(
            parent, text="Следующее задание  →", height=36, corner_radius=10,
            fg_color=CONTROL_BACKGROUND, hover_color=CONTROL_HOVER,
            text_color=PRIMARY_TEXT, command=self._next_template,
            font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=12, weight="normal"),
            state="normal" if self.game_mode else "disabled",
        )
        self.next_button.pack(fill="x", padx=18)
        self._refresh_challenge()
        if not self.game_mode:
            self.training_panel.pack_forget()
        if self.game_mode:
            self.score_value.configure(text="Нарисуйте фигуру и нажмите «Проверить рисунок»")

    def _eligible_templates(self) -> list[MaskTemplate]:
        """Возвращает список шаблонов, подходящих под выбранную сложность.

        Returns:
            Список :class:`MaskTemplate`; все шаблоны при уровне «Все уровни».
        """
        selected = self.difficulty_var.get()
        level = {"Простые": 1, "Составные": 2, "Контурные": 3}.get(selected)
        return [item for item in TEMPLATES if level is None or item.difficulty == level]

    def _refresh_challenge(self) -> None:
        """Обновляет текущее задание: название, подсказку, превью и лучший результат."""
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
        best = self.best_by_template.get(current.identifier, 0.0)
        if hasattr(self, "best_value"):
            self.best_value.configure(text=f"Лучший результат  {best:.0f}%" if best > 0 else "Лучший результат  —")

    def _change_difficulty(self, _value: str) -> None:
        """Обрабатывает смену уровня сложности: сбрасывает холст и выбирает первый шаблон.

        Args:
            _value: Новое значение сложности (не используется напрямую).
        """
        self.template_index = 0
        self._clear_board()
        self._refresh_challenge()
        self.score_value.configure(text="Нарисуйте новую фигуру и нажмите «Проверить рисунок»", text_color=SECONDARY_TEXT)

    def _next_template(self) -> None:
        """Переходит к следующему шаблону в пределах выбранной сложности."""
        self.template_index = (self.template_index + 1) % len(self._eligible_templates())
        self._clear_board()
        self._refresh_challenge()
        self.score_value.configure(text="Нарисуйте фигуру и нажмите «Проверить рисунок»", text_color=SECONDARY_TEXT)

    def _draw_template_preview(self, item: MaskTemplate | None) -> None:
        """Отрисовывает эталонный шаблон в мини-превью правой панели.

        Args:
            item: Шаблон для отрисовки или ``None``.
        """
        if item is None or not hasattr(self, "template_preview"):
            return
        canvas = self.template_preview
        canvas.delete("all")
        canvas.create_text(10, 9, text="ЭТАЛОН", anchor="nw", fill=SUBTLE_TEXT, font=(CUSTOM_FONT_FAMILY, 8, "bold"))
        width = max(1, canvas.winfo_width())
        height = max(1, canvas.winfo_height())
        scale = min(max(1, width - 34), max(1, height - 31))
        offset_x = (width - scale) / 2
        offset_y = 23 + (height - 31 - scale) / 2
        if hasattr(item, "iter_polylines"):
            polylines = list(item.iter_polylines())
        else:
            paths = getattr(item, "paths", ())
            closed = getattr(item, "closed", ())
            polylines = [(p, closed[i] if i < len(closed) else False, 12) for i, p in enumerate(paths)]
        for pts, is_closed, _th in polylines:
            if not pts:
                continue
            points = []
            for x, y in pts:
                points.extend((offset_x + x * scale, offset_y + y * scale))
            if len(points) >= 4:
                canvas.create_line(*points, fill=ACCENT_COLOR, width=2, smooth=False, tags=("reference",))
                if is_closed and pts[0] != pts[-1]:
                    canvas.create_line(points[-2], points[-1], points[0], points[1], fill=ACCENT_COLOR, width=2, tags=("reference",))
            elif len(points) == 2:
                canvas.create_oval(points[0] - 2, points[1] - 2, points[0] + 2, points[1] + 2, fill=ACCENT_COLOR, outline="")

    # ================================================================
    #  Раскладка
    # ================================================================
    def _layout_workspace(self) -> None:
        """Пересчитывает раскладку рабочей области под размер окна и пропорции камеры.

        Подбирает размер ``board_panel`` так, чтобы внутренний холст
        сохранял пропорции видеопотока камеры. В игровом режиме
        резервирует место под правую панель. Использует ``relwidth`` /
        ``relheight`` вместо ``place(width=..., height=...)``, поскольку
        ``CTkFrame`` не поддерживает прямые пиксельные размеры в ``place``.
        """
        if not hasattr(self, "workspace") or not self.workspace.winfo_exists():
            return

        body_w = max(1, self.body.winfo_width())
        workspace_h = max(1, self.workspace.winfo_height())
        ratio = self.camera_aspect_ratio or (4 / 3)

        # Доступная ширина под панель (в игровом режиме резервируем правую панель+отступ)
        if self.game_mode:
            avail_w = max(31, body_w - RIGHT_PANEL_WIDTH - RIGHT_PANEL_PAD)
        else:
            avail_w = body_w

        # Высота панели = высота workspace; ширина подбирается так, чтобы
        # холст внутри имел ровно пропорции камеры.
        canvas_h = max(1, workspace_h - FRAME_CHROME)
        canvas_w = round(canvas_h * ratio)
        frame_w = canvas_w + FRAME_CHROME
        panel_h = workspace_h

        # Если панель не влезает по ширине — уменьшаем оба размера пропорционально
        if frame_w > avail_w:
            scale = avail_w / frame_w
            frame_w = avail_w
            panel_h = max(FRAME_CHROME + 1, round(panel_h * scale))

        # Раскладка колонок
        if self.game_mode:
            self.body.grid_columnconfigure(0, weight=0, minsize=frame_w)
            self.body.grid_columnconfigure(1, weight=1, minsize=RIGHT_PANEL_WIDTH + RIGHT_PANEL_PAD)
            self.right.grid(row=0, column=1, sticky="nsew", padx=(RIGHT_PANEL_PAD, 0))
        else:
            self.body.grid_columnconfigure(0, weight=1, minsize=0)
            self.body.grid_columnconfigure(1, weight=0, minsize=0)
            self.right.grid_remove()

        # Применяем изменения колонок и читаем актуальный размер workspace
        self.update_idletasks()

        workspace_w = max(1, self.workspace.winfo_width())
        workspace_h_now = max(1, self.workspace.winfo_height())
        rel_w = min(1.0, frame_w / workspace_w)
        rel_h = min(1.0, panel_h / workspace_h_now)

        if self.game_mode:
            self.board_panel.place(x=0, y=0, relwidth=rel_w, relheight=rel_h)
        else:
            self.board_panel.place(relx=0.5, rely=0, anchor="n", relwidth=rel_w, relheight=rel_h)

        self.board_panel.grid_rowconfigure(0, weight=1)
        self.board_panel.grid_rowconfigure(1, weight=0)
        self.board_header.grid_remove()
        self.canvas.grid_configure(row=0, column=0, sticky="nsew", padx=CANVAS_PAD, pady=CANVAS_PAD)
        self.camera_panel.place_forget()
        self._draw_board()

    # ================================================================
    #  Цвет / толщина / статус
    # ================================================================
    def _set_color(self, color: str) -> None:
        """Устанавливает текущий цвет кисти и сбрасывает активный штрих.

        Args:
            color: Hex-цвет из :data:`PALETTE`.
        """
        if color not in PALETTE:
            return
        self.current_color = color
        self.active_stroke = None
        self.last_pointer = None
        self.mouse_drawing = False
        self.mouse_stroke = None
        for value, button in self.color_buttons.items():
            button.configure(border_color=PRIMARY_TEXT if value == color else BORDER_COLOR)
        self._save_settings()

    def _cycle_color(self) -> None:
        """Переключает цвет на следующий в палитре по кругу."""
        index = PALETTE.index(self.current_color) if self.current_color in PALETTE else -1
        self._set_color(PALETTE[(index + 1) % len(PALETTE)])
        self._set_camera_status(f"Выбран цвет {index % len(PALETTE) + 1} / {len(PALETTE)}", self.current_color)

    def _set_width(self, value: float) -> None:
        """Устанавливает толщину кисти с ограничением в диапазоне ``[4, WIDTH_MAX]``.

        Args:
            value: Желаемая толщина в пикселях.
        """
        self.current_width = max(4, min(WIDTH_MAX, int(round(value))))
        self._save_settings()

    def _set_eraser_width(self, value: float) -> None:
        """Устанавливает толщину ластика с ограничением в диапазоне ``[50, 200]``.

        Args:
            value: Желаемая толщина ластика в пикселях.
        """
        self.current_eraser_width = max(50, min(200, int(round(value))))
        self._save_settings()

    def _set_camera_status(self, text: str, color: str = SECONDARY_TEXT) -> None:
        """Обновляет текст и цвет статусной надписи (если виджет существует).

        Args:
            text: Текст статуса.
            color: Цвет текста.
        """
        if hasattr(self, "status_label"):
            self.status_label.configure(text=text, text_color=color)

    # ================================================================
    #  Основной цикл
    # ================================================================
    def _tick(self) -> None:
        """Периодический тик (≈30 FPS): читает кадры камеры и обрабатывает жесты."""
        try:
            if self.camera is not None:
                if self.camera.error:
                    error = self.camera.error
                    self._set_camera_status("Камера недоступна", "#FF9587")
                    self.camera.stop()
                    self.camera = None
                    self.active_camera_identity = None
                    self._clear_camera_frame()
                    if hasattr(self, "btn_camera"):
                        self.btn_camera.configure(text="Включить")
                else:
                    packet = self.camera.read_latest()
                    samples = self.camera.read_samples()
                    if packet is not None:
                        self._last_packet = packet
                        self._update_preview(packet)
                    for pointer, gesture in samples:
                        self._process_hand(pointer, gesture)
                    if samples:
                        self._draw_hand_cursor()
            self._update_webcam_preview()
        finally:
            self.after(33, self._tick)

    def _update_preview(self, packet: HandFrame) -> None:
        """Обновляет отображение видеопотока камеры на холсте.

        В полноэкранном режиме рисует кадр поверх холста, в режиме
        мини-превью — обновляет маленькое окно в правом верхнем углу.

        Args:
            packet: Кадр с камеры и распознанный жест.
        """
        active = packet.gesture in (Gesture.DRAW, Gesture.MOVE, Gesture.ERASE)
        border = "#39C978" if active else "#E45B5B"
        self.board_panel.configure(border_color=border)
        source_image = Image.fromarray(packet.image)
        source_width, source_height = source_image.size
        new_ratio = source_width / max(1, source_height)
        if self.camera_aspect_ratio is None or abs(self.camera_aspect_ratio - new_ratio) > 0.01:
            self.camera_aspect_ratio = new_ratio
            self.settings["camera_ratio"] = new_ratio
            self._save_settings()
            self._layout_workspace()
        target = self.canvas
        canvas_width = max(1, target.winfo_width())
        canvas_height = max(1, target.winfo_height())
        if self.camera_view_mode == CAMERA_VIEW_FULL:
            camera_image = source_image.resize((canvas_width, canvas_height), Image.Resampling.BILINEAR)
            if self.camera_canvas_photo is None or self.camera_canvas_photo.width() != canvas_width or self.camera_canvas_photo.height() != canvas_height:
                self.camera_canvas_photo = ImageTk.PhotoImage(camera_image)
            else:
                self.camera_canvas_photo.paste(camera_image)
            if self.camera_canvas_item is None:
                self.camera_canvas_item = target.create_image(0, 0, image=self.camera_canvas_photo, anchor="nw", tags=("camera-feed",))
                target.tag_lower(self.camera_canvas_item)
            else:
                target.itemconfigure(self.camera_canvas_item, image=self.camera_canvas_photo)
                target.coords(self.camera_canvas_item, 0, 0)
        else:
            self.canvas.delete("camera-feed")
            self.camera_canvas_item = None
            self.camera_canvas_photo = None
            if self.webcam_frame is None:
                self.webcam_frame = ctk.CTkFrame(self.board_panel, fg_color="#05080D", corner_radius=10, border_width=1, border_color=BORDER_COLOR, width=WEB_PREVIEW_W, height=WEB_PREVIEW_H)
                self.webcam_frame.pack_propagate(False)
                self.webcam_label = ctk.CTkLabel(self.webcam_frame, text="Камера выключена", text_color=SECONDARY_TEXT, font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=11), fg_color="transparent")
                self.webcam_label.place(relx=0.5, rely=0.5, anchor="center")
            self.webcam_frame.place(relx=1.0, rely=0.0, x=-12, y=12, anchor="ne")
            self.webcam_frame.lift()
            if self.webcam_label is not None:
                image = source_image.resize(WEB_PREVIEW_SIZE, Image.BILINEAR)
                ctk_image = ctk.CTkImage(light_image=image, dark_image=image, size=WEB_PREVIEW_SIZE)
                self.webcam_label.configure(image=ctk_image, text="")
                self._webcam_image_ref = ctk_image
        self._set_camera_status("", "#72D3A5")

    def _update_webcam_preview(self) -> None:
        """Обновляет мини-превью веб-камеры, если включён соответствующий режим."""
        if self.camera_view_mode != CAMERA_VIEW_MINI:
            if self.webcam_frame is not None:
                self.webcam_frame.place_forget()
            return
        frame = getattr(self._last_packet, "image", None) if self._last_packet is not None else None
        if frame is None or self.webcam_label is None:
            return
        try:
            image = Image.fromarray(frame).resize(WEB_PREVIEW_SIZE, Image.BILINEAR)
            ctk_image = ctk.CTkImage(light_image=image, dark_image=image, size=WEB_PREVIEW_SIZE)
            self.webcam_label.configure(image=ctk_image, text="")
            self._webcam_image_ref = ctk_image
        except Exception:
            pass

    # ================================================================
    #  Координаты / жесты / рисование
    # ================================================================
    def _canvas_size(self) -> tuple[int, int, int, int]:
        """Возвращает размеры холста и отступы под пропорции камеры.

        В игровом режиме или при неизвестном соотношении сторон отступы
        равны нулю.

        Returns:
            Кортеж ``(width, height, pad_x, pad_y)``.
        """
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        if self.camera_aspect_ratio is None or self.game_mode:
            return width, height, 0, 0
        canvas_ratio = width / height
        if canvas_ratio > self.camera_aspect_ratio:
            frame_width = max(1, round(height * self.camera_aspect_ratio))
            return width, height, (width - frame_width) // 2, 0
        frame_height = max(1, round(width / self.camera_aspect_ratio))
        return width, height, 0, (height - frame_height) // 2

    def _from_camera(self, point: tuple[float, float]) -> tuple[float, float]:
        """Переводит нормализованные координаты камеры в пиксели холста.

        Args:
            point: Координаты ``(x, y)`` в диапазоне ``[0, 1]``.

        Returns:
            Координаты в пикселях холста.
        """
        width, height, pad_x, pad_y = self._canvas_size()
        x = max(0.0, min(1.0, point[0]))
        y = max(0.0, min(1.0, point[1]))
        return (pad_x + x * (width - 2 * pad_x), pad_y + y * (height - 2 * pad_y))

    def _normalise(self, x: float, y: float) -> tuple[float, float]:
        """Переводит пиксельные координаты холста в нормализованные ``[0, 1]``.

        Args:
            x: Координата X в пикселях.
            y: Координата Y в пикселях.

        Returns:
            Нормализованные координаты ``(x, y)``.
        """
        width, height, pad_x, pad_y = self._canvas_size()
        return (max(0.0, min(1.0, (x - pad_x) / max(1, width - 2 * pad_x))), max(0.0, min(1.0, (y - pad_y) / max(1, height - 2 * pad_y))))

    def _process_hand(self, pointer: tuple[float, float] | None, gesture: Gesture) -> None:
        """Обрабатывает один сэмпл жеста руки: двигает курсор, рисует или стирает.

        Устойчив к кратковременным пропаданиям жеста (``Gesture.NONE``):
        до 4 подряд пропусков продолжает текущий штрих, после — сбрасывает.

        Args:
            pointer: Нормализованные координаты указателя или ``None``.
            gesture: Распознанный жест.
        """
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
        """Добавляет точку к штриху и обновляет затронутые тайлы слоя рисования.

        Точки ближе 0.8 пикселя к предыдущей игнорируются, чтобы не
        плодить избыточные вершины. Обновляются только тайлы, попавшие
        в bounding box нового сегмента.

        Args:
            stroke: Штрих, к которому добавляется точка.
            x: Координата X в пикселях холста.
            y: Координата Y в пикселях холста.
        """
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
        """Переводит нормализованные координаты ``[0, 1]`` в пиксели холста.

        Args:
            point: Нормализованные координаты.

        Returns:
            Координаты в пикселях.
        """
        width, height, pad_x, pad_y = self._canvas_size()
        return (pad_x + point[0] * (width - 2 * pad_x), pad_y + point[1] * (height - 2 * pad_y))

    def _draw_board(self) -> None:
        """Полностью перерисовывает холст: фон камеры, все штрихи и курсор руки."""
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
        """Рисует или обновляет курсор-круг под указателем руки (кисть/ластик)."""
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
        """Обработчик нажатия ЛКМ: начинает новый штрих мышью.

        Args:
            event: Событие Tkinter с координатами курсора.
        """
        self.mouse_drawing = True
        self.mouse_stroke = Stroke([], self.current_color, self.current_width)
        self.strokes.append(self.mouse_stroke)
        self._append_point(self.mouse_stroke, event.x, event.y)

    def _mouse_move(self, event: tk.Event) -> None:
        """Обработчик движения мыши с зажатой ЛКМ: добавляет точку к штриху.

        Args:
            event: Событие Tkinter.
        """
        if self.mouse_drawing and self.mouse_stroke is not None:
            self._append_point(self.mouse_stroke, event.x, event.y)

    def _mouse_stop(self, _event: tk.Event) -> None:
        """Обработчик отпускания ЛКМ: завершает текущий штрих мышью.

        Args:
            _event: Событие Tkinter (не используется).
        """
        self.mouse_drawing = False
        self.mouse_stroke = None

    # ================================================================
    #  Оценка
    # ================================================================
    def _render_strokes_mask(self, width: int = 512, height: int = 384) -> VectorMask:
        """Растеризует все непустые штрихи в бинарную маску для оценки.

        Координаты штрихов пересчитываются в систему ``width × height``
        с учётом вертикального масштаба холста, чтобы форма не искажалась.

        Args:
            width: Ширина выходной маски.
            height: Высота выходной маски.

        Returns:
            Бинарная :class:`VectorMask` с отрисованными штрихами.
        """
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
            pen_width = max(8, min(60, round(stroke.width * width / usable_width * 1.5)))
            color = 0 if stroke.erase else 255
            if len(coordinates) == 1:
                cv2.circle(image, tuple(coordinates[0]), pen_width // 2, color, -1, cv2.LINE_AA)
            else:
                cv2.polylines(image, [coordinates], False, color, pen_width, cv2.LINE_AA)
                for point in (coordinates[0], coordinates[-1]):
                    cv2.circle(image, tuple(point), pen_width // 2, color, -1, cv2.LINE_AA)
        return VectorMask(image > 0)

    def _evaluate(self) -> None:
        """Оценивает текущий рисунок в игровом режиме и сохраняет результат.

        Комбинирует Chamfer-метрику (60%) и tolerant Dice (40%).
        Выравнивает рисунок по эталону, обновляет UI (текущая оценка,
        лучший результат, счётчик попыток) и дописывает запись в
        ``scores.json`` (хранится последние 500 записей).
        """
        if not self.game_mode:
            self._set_camera_status("Включите игровой режим для проверки", "#E6AD57")
            return
        if not self.strokes or not any(stroke.points and not stroke.erase for stroke in self.strokes):
            self.score_value.configure(text="Сначала нарисуйте что-нибудь на холсте", text_color="#FF9587")
            return
        if self.current_template is None:
            return

        drawing_raw = self._render_strokes_mask()
        target = self.current_template.rasterize()
        if drawing_raw.data.shape != target.data.shape:
            resized = cv2.resize(drawing_raw.data.astype(np.uint8), (target.data.shape[1], target.data.shape[0]), interpolation=cv2.INTER_NEAREST)
            drawing_raw = VectorMask(resized > 0)

        drawing = _align_to_template(drawing_raw, target)
        chamfer = _chamfer_score(drawing, target, max_dist=40.0)
        tolerant_iou, tolerant_dice = drawing.tolerant_scores(target, tolerance=24)
        score = 0.6 * chamfer + 0.4 * tolerant_dice
        strict_iou = drawing.iou(target)
        strict_dice = drawing.dice(target)
        self.current_score = (score, strict_iou, strict_dice)

        self.score_value.configure(
            text=f"Текущий результат  {score * 100:.0f}%\nIoU  {strict_iou * 100:.0f}%    Dice  {strict_dice * 100:.0f}%",
            text_color="#72D3A5" if score >= 0.65 else "#98B7F5",
        )
        tpl_id = self.current_template.identifier
        pct = round(score * 100, 1)
        prev_best = self.best_by_template.get(tpl_id, 0.0)
        if pct > prev_best:
            self.best_by_template[tpl_id] = pct
            prev_best = pct
        self.best_value.configure(text=f"Лучший результат  {prev_best:.0f}%")
        self.total_evaluations += 1
        self.best_score = max(self.best_by_template.values(), default=0.0)
        self.progress_value.configure(text=f"Попыток сохранено  {self.total_evaluations}")

        scores = self._load_scores()
        scores.append({
            "date": datetime.now().astimezone().isoformat(timespec="seconds"),
            "template": tpl_id,
            "score": round(score * 100, 1),
            "iou": round(strict_iou * 100, 1),
            "dice": round(strict_dice * 100, 1),
        })
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        SCORES_PATH.write_text(json.dumps(scores[-500:], ensure_ascii=False, indent=2), encoding="utf-8")

    # ================================================================
    #  Действия
    # ================================================================
    def _undo(self) -> None:
        """Удаляет последний штрих и перерисовывает холст."""
        if self.strokes:
            self.strokes.pop()
            self.active_stroke = None
            self._draw_board()

    def _clear_board(self) -> None:
        """Очищает все штрихи и сбрасывает текущую оценку."""
        self.strokes.clear()
        self.active_stroke = None
        self.last_pointer = None
        self.current_score = None
        self._draw_board()
        if hasattr(self, "score_value"):
            self.score_value.configure(text="Холст очищен", text_color=SECONDARY_TEXT)

    def _save_image(self) -> None:
        """Сохраняет текущий рисунок в PNG-файл через диалог выбора пути."""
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
        """Обработчик закрытия окна: сохраняет настройки, останавливает камеру, выходит."""
        self._save_settings()
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        self.master_window.destroy()

    def _attach_dropdown(self, widget: ctk.CTkOptionMenu, values: list[str], height: int, width: int | None = None, command: Callable[[str], None] | None = None) -> CTkScrollableDropdown:
        """Прикрепляет к :class:`CTkOptionMenu` прокручиваемый выпадающий список.

        Args:
            widget: Виджет, к которому крепится список.
            values: Значения списка.
            height: Высота выпадающего списка.
            width: Ширина списка (``None`` — по ширине виджета).
            command: Необязательный колбэк, вызываемый при выборе значения.

        Returns:
            Созданный :class:`CTkScrollableDropdown`.
        """
        def select(value: str) -> None:
            widget.set(value)
            if command is not None:
                command(value)
        return CTkScrollableDropdown(
            attach=widget, values=values, height=height, width=width,
            fg_color=DROPDOWN_BACKGROUND, button_color="transparent",
            hover_color=DROPDOWN_HOVER, text_color=PRIMARY_TEXT,
            font=ctk.CTkFont(family=CUSTOM_FONT_FAMILY, size=12), button_height=34, frame_corner_radius=12,
            frame_border_width=1, frame_border_color=BORDER_COLOR, scrollbar=True,
            justify="left", command=select,
        )


def run() -> None:
    """Запускает приложение: создаёт и показывает стартовое окно."""
    StartupWindow().mainloop()