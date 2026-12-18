"""Pintor Virtual - dibuja en el aire con los dedos usando la webcam.

Gestos:
  - Solo indice arriba .............. dibujar / arrastrar forma
  - Indice + medio arriba .......... modo seleccion (elegis color o herramienta
                                     en la barra de arriba)
  - Mano abierta (5 dedos) ......... limpiar todo el lienzo

Herramientas en la barra superior:
  Pincel de color (rojo, verde, azul, amarillo), Goma, Linea, Rectangulo, Circulo.

Teclas:
  q -> salir      c -> limpiar      s -> guardar imagen (dibujo_XXXX.png)
"""

import time

import cv2
import numpy as np

from hand_detector import HandDetector

# ------------------------------------------------------------------ config ----
CAM_INDEX = 0
WIDTH, HEIGHT = 1280, 720
BRUSH_THICKNESS = 12
ERASER_THICKNESS = 60
HEADER_H = 90

# Herramientas: (nombre, color BGR, x0, x1)
TOOLS = [
    ("Rojo",       (0, 0, 255)),
    ("Verde",      (0, 255, 0)),
    ("Azul",       (255, 0, 0)),
    ("Amarillo",   (0, 255, 255)),
    ("Goma",       (0, 0, 0)),
    ("Linea",      (200, 200, 200)),
    ("Rect",       (200, 200, 200)),
    ("Circulo",    (200, 200, 200)),
]


def draw_header(img, active_idx):
    """Dibuja la barra de herramientas y resalta la activa."""
    n = len(TOOLS)
    seg = img.shape[1] // n
    for i, (name, color) in enumerate(TOOLS):
        x0 = i * seg
        x1 = x0 + seg
        filled = -1 if i == active_idx else 2
        if name in ("Linea", "Rect", "Circulo", "Goma"):
            cv2.rectangle(img, (x0, 0), (x1, HEADER_H), (60, 60, 60),
                          -1 if i == active_idx else 1)
            cv2.putText(img, name, (x0 + 12, 55), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 255, 255), 2)
        else:
            cv2.rectangle(img, (x0, 0), (x1, HEADER_H), color, filled)
            cv2.putText(img, name, (x0 + 12, 55), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 0) if i == active_idx else (255, 255, 255), 2)
        cv2.rectangle(img, (x0, 0), (x1, HEADER_H), (255, 255, 255), 1)
    return seg


def tool_at(x, seg):
    idx = min(x // seg, len(TOOLS) - 1)
    return int(idx)


def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    detector = HandDetector(max_hands=1, detection_conf=0.8, track_conf=0.6)
    canvas = np.zeros((HEIGHT, WIDTH, 3), np.uint8)

    active_idx = 0                 # herramienta actual (empieza en Rojo)
    draw_color = TOOLS[0][1]
    xp, yp = 0, 0                  # punto previo para el trazo continuo
    shape_start = None            # punto de inicio al dibujar una forma
    shape_preview = None          # frame congelado del canvas mientras arrastra
    saved_count = 0
    ptime = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("No se pudo leer la camara.")
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (WIDTH, HEIGHT))

        frame = detector.find_hands(frame, draw=False)
        lm = detector.find_position(frame)
        seg = draw_header(frame, active_idx)

        is_shape_tool = TOOLS[active_idx][0] in ("Linea", "Rect", "Circulo")

        if lm:
            x1, y1 = lm[8][1], lm[8][2]        # punta indice
            fingers = detector.fingers_up()

            # ---- limpiar con mano abierta ----------------------------------
            if sum(fingers) == 5:
                canvas = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
                xp, yp = 0, 0
                shape_start = None

            # ---- modo seleccion: indice + medio --------------------------
            elif fingers[1] and fingers[2]:
                xp, yp = 0, 0
                # si estabamos arrastrando una forma, la confirmamos
                if shape_start is not None and shape_preview is not None:
                    canvas = commit_shape(canvas, shape_start, (x1, y1),
                                          active_idx, draw_color)
                shape_start = None
                shape_preview = None

                cv2.circle(frame, (x1, y1), 15, (255, 255, 255), 2)
                if y1 < HEADER_H:
                    active_idx = tool_at(x1, seg)
                    name, color = TOOLS[active_idx]
                    if name != "Goma" and name not in ("Linea", "Rect", "Circulo"):
                        draw_color = color
                    elif name in ("Linea", "Rect", "Circulo"):
                        # mantiene el ultimo color de pincel elegido
                        pass

            # ---- modo dibujo: solo indice -------------------------------
            elif fingers[1] and not fingers[2]:
                cv2.circle(frame, (x1, y1), BRUSH_THICKNESS // 2 + 3,
                           draw_color, cv2.FILLED)

                if is_shape_tool:
                    if shape_start is None:
                        shape_start = (x1, y1)
                        shape_preview = canvas.copy()
                    frame_canvas = shape_preview.copy()
                    preview_shape(frame_canvas, shape_start, (x1, y1),
                                  active_idx, draw_color)
                    canvas = frame_canvas
                else:
                    if xp == 0 and yp == 0:
                        xp, yp = x1, y1
                    if TOOLS[active_idx][0] == "Goma":
                        cv2.line(canvas, (xp, yp), (x1, y1), (0, 0, 0),
                                 ERASER_THICKNESS)
                    else:
                        cv2.line(canvas, (xp, yp), (x1, y1), draw_color,
                                 BRUSH_THICKNESS)
                    xp, yp = x1, y1
            else:
                xp, yp = 0, 0
        else:
            xp, yp = 0, 0

        # ---- combinar canvas + camara --------------------------------------
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, inv = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY_INV)
        inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
        frame = cv2.bitwise_and(frame, inv)
        frame = cv2.bitwise_or(frame, canvas)

        # ---- FPS ---------------------------------------------------------
        ctime = time.time()
        fps = 1 / (ctime - ptime) if ptime else 0
        ptime = ctime
        cv2.putText(frame, f"FPS: {int(fps)}", (10, HEIGHT - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Herramienta: {TOOLS[active_idx][0]}",
                    (150, HEIGHT - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2)

        cv2.imshow("Pintor Virtual", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            canvas = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        elif key == ord("s"):
            fname = f"dibujo_{saved_count:04d}.png"
            cv2.imwrite(fname, canvas)
            print(f"Guardado: {fname}")
            saved_count += 1

    cap.release()
    cv2.destroyAllWindows()


def preview_shape(img, p0, p1, idx, color):
    name = TOOLS[idx][0]
    if name == "Linea":
        cv2.line(img, p0, p1, color, BRUSH_THICKNESS)
    elif name == "Rect":
        cv2.rectangle(img, p0, p1, color, BRUSH_THICKNESS)
    elif name == "Circulo":
        r = int(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        cv2.circle(img, p0, r, color, BRUSH_THICKNESS)


def commit_shape(canvas, p0, p1, idx, color):
    out = canvas.copy()
    preview_shape(out, p0, p1, idx, color)
    return out


if __name__ == "__main__":
    main()
