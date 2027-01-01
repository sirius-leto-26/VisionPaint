from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from tracker.gestures import Gesture, GestureDetector


@dataclass(frozen=True, slots=True)
class HandFrame:
    image: np.ndarray
    pointer: tuple[float, float] | None
    gesture: Gesture
    fps: float


class HandTracker:
    def __init__(
        self,
        camera_index: int = 0,
        width: int = 480,
        height: int = 360,
        preferred_hand: str = "Любая",
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.preferred_hand = preferred_hand
        self.hand_lock = threading.Lock()
        self.frames: queue.Queue[HandFrame] = queue.Queue(maxsize=1)
        self.sample_lock = threading.Lock()
        self.samples: deque[tuple[tuple[float, float] | None, Gesture]] = deque()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.error: str | None = None

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.error = None
        self.thread = threading.Thread(
            target=self._run, name="visionpaint-camera", daemon=True
        )
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.thread = None
        while True:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                break
        with self.sample_lock:
            self.samples.clear()

    def set_preferred_hand(self, preferred_hand: str) -> None:
        with self.hand_lock:
            self.preferred_hand = preferred_hand

    def read_latest(self) -> HandFrame | None:
        newest = None
        while True:
            try:
                newest = self.frames.get_nowait()
            except queue.Empty:
                return newest

    def read_samples(self) -> list[tuple[tuple[float, float] | None, Gesture]]:
        with self.sample_lock:
            samples = list(self.samples)
            self.samples.clear()
        return samples

    def _publish(self, frame: HandFrame) -> None:
        with self.sample_lock:
            self.samples.append((frame.pointer, frame.gesture))
        try:
            self.frames.put_nowait(frame)
        except queue.Full:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self.frames.put_nowait(frame)
            except queue.Full:
                pass

    def _run(self) -> None:
        capture = None
        hands = None
        try:
            capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            if not capture.isOpened():
                self.error = (
                    "Не удалось открыть камеру. "
                    "Проверьте подключение и доступ к камере."
                )
                return
            detector = GestureDetector()
            mp_hands = mp.solutions.hands
            hands = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                model_complexity=0,
                min_detection_confidence=0.62,
                min_tracking_confidence=0.58,
            )
            previous = time.perf_counter()
            smoothed: tuple[float, float] | None = None
            landmark_history: deque[np.ndarray] = deque(maxlen=3)
            pointer_history: deque[tuple[float, float]] = deque(maxlen=3)
            hand_connections = tuple(mp_hands.HAND_CONNECTIONS)
            while not self.stop_event.is_set():
                ok, image = capture.read()
                if not ok:
                    time.sleep(0.02)
                    continue
                image = cv2.flip(image, 1)
                image = cv2.resize(
                    image, (self.width, self.height), interpolation=cv2.INTER_AREA
                )
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)
                pointer = None
                gesture = Gesture.NONE
                landmarks = None
                landmark_points = None
                with self.hand_lock:
                    preferred_hand = self.preferred_hand
                if result.multi_hand_landmarks:
                    labels = result.multi_handedness or []
                    selected = 0
                    if preferred_hand != "Любая":
                        desired = "Right" if preferred_hand == "Правая" else "Left"
                        selected = next(
                            (
                                index
                                for index, item in enumerate(labels)
                                if item.classification[0].label == desired
                            ),
                            -1,
                        )
                    if selected >= 0:
                        landmarks = result.multi_hand_landmarks[selected]
                if landmarks is not None:
                    raw_coords = np.asarray(
                        [(point.x, point.y, point.z) for point in landmarks.landmark],
                        dtype=np.float32,
                    )
                    landmark_history.append(raw_coords)
                    coords = np.median(
                        np.stack(tuple(landmark_history)), axis=0
                    ).tolist()
                    pointer_history.append((coords[9][0], coords[9][1]))
                    pointer = (
                        float(np.median([point[0] for point in pointer_history])),
                        float(np.median([point[1] for point in pointer_history])),
                    )
                    if smoothed is None:
                        smoothed = pointer
                    else:
                        movement = math.dist(pointer, smoothed)
                        alpha = min(0.85, max(0.35, 0.35 + movement * 2.8))
                        smoothed = (
                            alpha * pointer[0] + (1 - alpha) * smoothed[0],
                            alpha * pointer[1] + (1 - alpha) * smoothed[1],
                        )
                    pointer = smoothed
                    gesture = detector.classify(coords)
                    landmark_points = tuple(
                        (float(point[0]), float(point[1])) for point in coords
                    )
                else:
                    smoothed = None
                    landmark_history.clear()
                    pointer_history.clear()
                    detector.reset()
                cv2.GaussianBlur(image, (0, 0), 8.0, dst=image)
                cv2.convertScaleAbs(image, alpha=0.92, beta=14, dst=image)
                if landmark_points is not None:
                    points = [
                        (round(x * (self.width - 1)), round(y * (self.height - 1)))
                        for x, y in landmark_points
                    ]
                    for start, end in hand_connections:
                        cv2.line(
                            image,
                            points[start],
                            points[end],
                            (48, 61, 70),
                            3,
                            cv2.LINE_AA,
                        )
                        cv2.line(
                            image,
                            points[start],
                            points[end],
                            (170, 194, 198),
                            1,
                            cv2.LINE_AA,
                        )
                    for index, point in enumerate(points):
                        radius = 3 if index in (4, 8, 9, 12, 16, 20) else 2
                        cv2.circle(
                            image, point, radius + 1, (42, 55, 62), -1, cv2.LINE_AA
                        )
                        cv2.circle(
                            image, point, radius, (112, 177, 174), -1, cv2.LINE_AA
                        )
                current = time.perf_counter()
                elapsed = max(current - previous, 1e-6)
                previous = current
                self._publish(
                    HandFrame(
                        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                        pointer,
                        gesture,
                        1.0 / elapsed,
                    )
                )
        except Exception as error:
            self.error = f"Ошибка трекера: {error}"
        finally:
            if hands is not None:
                hands.close()
            if capture is not None:
                capture.release()
