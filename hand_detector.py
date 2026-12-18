"""Modulo de deteccion de manos usando MediaPipe Tasks (HandLandmarker).

mediapipe >= 1.0 quito la vieja API `mp.solutions.hands`, asi que este
wrapper usa la Tasks API. Necesita el archivo de modelo `hand_landmarker.task`
en la misma carpeta (se descarga solo la primera vez si falta).
"""

import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

_MODEL_FILE = "hand_landmarker.task"
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# Conexiones entre landmarks para dibujar el esqueleto de la mano
_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def _ensure_model(path):
    if not os.path.exists(path):
        print("Descargando modelo hand_landmarker.task ...")
        urllib.request.urlretrieve(_MODEL_URL, path)
        print("Listo.")


class HandDetector:
    TIP_IDS = [4, 8, 12, 16, 20]

    def __init__(self, mode=False, max_hands=1, detection_conf=0.7, track_conf=0.5,
                 model_path=None):
        model_path = model_path or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), _MODEL_FILE
        )
        _ensure_model(model_path)

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_conf,
            min_tracking_confidence=track_conf,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.lm_list = []
        self._result = None
        self._t0 = time.time()

    # ------------------------------------------------------------------ API --
    def find_hands(self, img, draw=True):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((time.time() - self._t0) * 1000)
        self._result = self.landmarker.detect_for_video(mp_image, ts_ms)

        if draw and self._result and self._result.hand_landmarks:
            h, w, _ = img.shape
            for hand in self._result.hand_landmarks:
                pts = [(int(p.x * w), int(p.y * h)) for p in hand]
                for a, b in _CONNECTIONS:
                    cv2.line(img, pts[a], pts[b], (255, 255, 255), 2)
                for p in pts:
                    cv2.circle(img, p, 4, (0, 0, 255), cv2.FILLED)
        return img

    def find_position(self, img, hand_no=0):
        self.lm_list = []
        if self._result and self._result.hand_landmarks:
            if hand_no < len(self._result.hand_landmarks):
                hand = self._result.hand_landmarks[hand_no]
                h, w, _ = img.shape
                for idx, p in enumerate(hand):
                    self.lm_list.append([idx, int(p.x * w), int(p.y * h)])
        return self.lm_list

    def get_hands(self):
        """Lista de manos detectadas con landmarks normalizados.

        Cada elemento: {"landmarks": np.ndarray (21,3) con x,y,z en [0..1]
        aprox (y hacia abajo), "label": "Left"|"Right", "score": float}.
        Pensado para el modo 3D (no depende del tamano de la imagen).
        """
        hands = []
        if not (self._result and self._result.hand_landmarks):
            return hands
        handedness = getattr(self._result, "handedness", None) or []
        for i, hand in enumerate(self._result.hand_landmarks):
            lm = np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
            label, score = "Right", 1.0
            if i < len(handedness) and handedness[i]:
                label = handedness[i][0].category_name
                score = handedness[i][0].score
            hands.append({"landmarks": lm, "label": label, "score": score})
        return hands

    def fingers_up(self):
        """[pulgar, indice, medio, anular, menique] con 0/1."""
        if not self.lm_list:
            return [0, 0, 0, 0, 0]

        fingers = []

        # Pulgar: comparacion en X (asume imagen espejada / mano derecha)
        if self.lm_list[self.TIP_IDS[0]][1] < self.lm_list[self.TIP_IDS[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)

        # Otros dedos: punta mas arriba (Y menor) que la articulacion PIP
        for i in range(1, 5):
            if self.lm_list[self.TIP_IDS[i]][2] < self.lm_list[self.TIP_IDS[i] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers
