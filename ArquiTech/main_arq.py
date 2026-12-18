"""ArquiTech - diseno arquitectonico por gestos.

Etapa 1: estructura (paredes + piso). Etapa 2: colocar muebles reales del
catalogo de Kenney (CC0) dentro de la estructura, y agarrarlos/moverlos
(1 mano) o escalarlos/rotarlos (2 manos) despues de colocados.

Modo "plano/CAD": sin gravedad ni fisica, todo queda fijo donde se solto.
Todo se controla con gestos (pellizco pulgar+indice, cursor sin pellizcar):

  - Pellizcar y arrastrar sobre el piso, con "Pared"/"Piso" o un mueble del
    panel "Muebles" activo .......................... dibuja/coloca el
    elemento (preview fantasma mientras se arrastra -- define su tamano --,
    se confirma al soltar y se snapea a una grilla de 0.5 m).
  - Pellizcar un mueble ya colocado ..................... agarrarlo y
    moverlo (tiene prioridad sobre empezar una colocacion nueva).
  - Pellizcar el mismo mueble con las 2 manos ........... escalar
    (separar/juntar las manos) y rotar (girar la linea entre las manos).
  - Pellizcar la cabecera de un panel .................. mover ese panel.
  - Dejar el cursor (sin pellizcar) sobre un boton del panel unos instantes
    .................................................... elige esa accion
    (Pared, Piso, Deshacer, Limpiar, Salir; o categoria -> mueble -> Volver
    en el panel de Muebles).

Tecla `Q`: salida de emergencia mientras se prueba (no hace falta para uso
normal, todo lo demas es por gestos).
"""

import os
import sys

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import cv2
import numpy as np
import pyray as pr

from hand_detector import HandDetector
from interaction import Hand, HandSlot, assign_slots

from build_tools import DrawState, handle_drawing
from panel_ui import Panel
from structure import GRID_SIZE, Structure
from furniture_catalog import CATEGORY_LABELS, FURNITURE_CATEGORIES, all_kinds, filename_for
from furniture_move import TwoHandFurniture, handle_furniture_manipulation

W, H = 1280, 720
DET_W, DET_H = 640, 360

BUILD_HALF = 10.0          # extiende la grilla visual +-10 m en X/Z
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "assets", "furniture", "models")


class AppState:
    def __init__(self):
        self.current_tool = "wall"
        self.current_furniture_kind = None
        self.running = True

    def active_kind(self):
        if self.current_tool == "furniture" and self.current_furniture_kind:
            return "furniture:" + self.current_furniture_kind
        if self.current_tool in ("wall", "floor"):
            return "tool:" + self.current_tool
        return None


def load_furniture_models():
    """Precarga los modelos .glb del catalogo curado (2.3 MB en total, se
    hace una sola vez al arrancar). Debe llamarse despues de pr.init_window()."""
    models = {}
    for kind, _label in all_kinds():
        path = os.path.join(MODELS_DIR, filename_for(kind))
        model = pr.load_model(path)
        bbox = pr.get_model_bounding_box(model)
        models[kind] = {
            "model": model,
            "size": (max(bbox.max.x - bbox.min.x, 1e-4),
                      max(bbox.max.z - bbox.min.z, 1e-4)),
            "center_xy": ((bbox.min.x + bbox.max.x) * 0.5,
                          (bbox.min.z + bbox.max.z) * 0.5),
        }
    return models


def show_categories(panel):
    panel.set_buttons([(label, "cat:" + key) for key, label in CATEGORY_LABELS.items()])


def show_category(panel, cat_key):
    items = FURNITURE_CATEGORIES[cat_key]
    defs = [(label, "furniture:" + kind) for label, kind in items]
    defs.append(("Volver", "back"))
    panel.set_buttons(defs)


def apply_tool_action(kind, structure, app_state, furniture_panel=None):
    if kind.startswith("cat:") and furniture_panel is not None:
        show_category(furniture_panel, kind.split(":", 1)[1])
    elif kind == "back" and furniture_panel is not None:
        show_categories(furniture_panel)
    elif kind.startswith("furniture:"):
        app_state.current_tool = "furniture"
        app_state.current_furniture_kind = kind.split(":", 1)[1]
    elif kind.startswith("tool:"):
        app_state.current_tool = kind.split(":", 1)[1]
        app_state.current_furniture_kind = None
    elif kind == "undo":
        structure.undo()
    elif kind == "clear":
        structure.clear()
    elif kind == "quit":
        app_state.running = False


def draw_wall(wall, alpha=255):
    c = wall.center
    col = pr.Color(int(wall.color[0]), int(wall.color[1]), int(wall.color[2]), alpha)
    wire = pr.Color(255, 255, 255, min(90, alpha))
    pr.rl_push_matrix()
    pr.rl_translatef(float(c[0]), wall.height / 2.0, float(c[1]))
    pr.rl_rotatef(float(wall.angle_deg), 0.0, 1.0, 0.0)
    zero = pr.Vector3(0.0, 0.0, 0.0)
    pr.draw_cube(zero, wall.length, wall.height, wall.thickness, col)
    pr.draw_cube_wires(zero, wall.length, wall.height, wall.thickness, wire)
    pr.rl_pop_matrix()


def draw_floor_slab(slab, alpha=255):
    c = slab.center
    w, d = slab.size_xz
    col = pr.Color(int(slab.color[0]), int(slab.color[1]), int(slab.color[2]), alpha)
    pr.draw_plane(pr.Vector3(float(c[0]), float(c[1]), float(c[2])),
                   pr.Vector2(float(w), float(d)), col)


def draw_furniture(item, models_info, alpha=255):
    info = models_info.get(item.kind)
    if info is None:
        return
    model = info["model"]
    size_x, size_z = info["size"]
    w, d = item.size_xz
    scale = min(w / size_x, d / size_z)
    off_x, off_z = info["center_xy"]
    c = item.center
    tint = pr.Color(255, 255, 255, alpha)

    pr.rl_push_matrix()
    pr.rl_translatef(float(c[0]), 0.0, float(c[2]))
    pr.rl_rotatef(float(item.yaw), 0.0, 1.0, 0.0)
    pr.rl_scalef(scale, scale, scale)
    pr.draw_model(model, pr.Vector3(-off_x, 0.0, -off_z), 1.0, tint)
    pr.rl_pop_matrix()


def draw_hand_cursor(px, py, pinching):
    col = pr.Color(255, 120, 60, 255) if pinching else pr.Color(90, 230, 140, 255)
    pr.draw_circle_lines(int(px), int(py), 22 if pinching else 16, col)
    pr.draw_circle(int(px), int(py), 4, col)


def draw_help(app_state):
    tool_label = app_state.current_tool.upper()
    if app_state.current_tool == "furniture" and app_state.current_furniture_kind:
        tool_label = f"MUEBLE ({app_state.current_furniture_kind})"
    lines = [
        f"Herramienta: {tool_label}",
        "Pellizcar y arrastrar sobre el piso = dibujar/colocar (snapea a 0.5 m)",
        "Pellizcar un mueble ya colocado = agarrar y mover",
        "Pellizcar el mismo mueble con las 2 manos = escalar y rotar",
        "Pellizcar la cabecera de un panel = moverlo",
        "Cursor quieto sobre un boton = elegirlo",
        "Q = salida de emergencia",
    ]
    box_h = len(lines) * 22 + 16
    pr.draw_rectangle(W - 470, H - box_h - 10, 460, box_h, pr.Color(10, 12, 24, 170))
    for i, ln in enumerate(lines):
        pr.draw_text(ln, W - 458, H - box_h + i * 22, 18, pr.Color(220, 224, 235, 255))


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

    detector = HandDetector(max_hands=2, detection_conf=0.6, track_conf=0.5)

    pr.set_trace_log_level(pr.TraceLogLevel.LOG_WARNING)
    pr.init_window(W, H, "ArquiTech - diseno por gestos")
    pr.set_target_fps(60)

    blank = np.zeros((H, W, 4), dtype=np.uint8)
    img = pr.Image()
    img.data = pr.ffi.cast("void *", blank.ctypes.data)
    img.width, img.height, img.mipmaps = W, H, 1
    img.format = pr.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8
    bg_tex = pr.load_texture_from_image(img)

    camera = pr.Camera3D(pr.Vector3(0.0, 16.0, 14.0), pr.Vector3(0.0, 0.0, 0.0),
                          pr.Vector3(0.0, 1.0, 0.0), 45.0,
                          pr.CameraProjection.CAMERA_PERSPECTIVE)

    models_info = load_furniture_models()

    structure = Structure()
    app_state = AppState()
    draw_state = DrawState()
    two_furniture = TwoHandFurniture()

    tool_panel = Panel("Herramientas", x=20, y=20, width=220, button_defs=[
        ("Pared", "tool:wall"),
        ("Piso", "tool:floor"),
        ("Deshacer", "undo"),
        ("Limpiar", "clear"),
        ("Salir", "quit"),
    ])
    furniture_panel = Panel("Muebles", x=260, y=20, width=220, button_defs=[])
    show_categories(furniture_panel)
    panels = [tool_panel, furniture_panel]

    slots = {"A": HandSlot("A"), "B": HandSlot("B")}
    prev_uv = {"A": None, "B": None}

    src_rec = pr.Rectangle(0, 0, float(W), float(H))
    dst_rec = pr.Rectangle(0, 0, float(W), float(H))
    origin = pr.Vector2(0, 0)

    selftest = int(os.environ.get("ARQ_SELFTEST", "0"))
    frames = 0
    grid_slices = int(2 * BUILD_HALF / GRID_SIZE)

    while not pr.window_should_close() and app_state.running:
        frames += 1
        if selftest and frames > selftest:
            break

        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (W, H))

        small = cv2.resize(frame, (DET_W, DET_H))
        detector.find_hands(small, draw=False)
        raw = detector.get_hands()
        hands = [Hand(h["landmarks"], h["label"]) for h in raw]

        matched = assign_slots(hands, slots, prev_uv)

        for name, slot in slots.items():
            hand = matched[name]
            slot.active = hand is not None
            if hand is None:
                slot.pinching = False
                panel = getattr(slot, "_ui_panel", None)
                if panel is not None:
                    panel.end_drag(name)
                slot._ui_panel = None
                prev_uv[name] = None
                continue
            prev_uv[name] = hand.uv.copy()
            slot.update_pinch(hand.pinch)
            slot._hand_uv = hand.uv

            px, py = hand.uv[0] * W, hand.uv[1] * H

            if slot.just_pinched:
                panel_hit = next((p for p in panels if p.contains(px, py)), None)
                slot._ui_panel = panel_hit
                if panel_hit is not None:
                    panel_hit.try_begin_drag(name, px, py)

            if slot.pinching and getattr(slot, "_ui_panel", None) is not None:
                slot._ui_panel.update_drag(name, px, py, W, H)

        # agarrar/mover un mueble existente (1 mano) o escalar/rotar (2 manos);
        # tiene prioridad sobre empezar una colocacion nueva
        handle_furniture_manipulation(slots, camera, W, H, structure, two_furniture)

        # dibujo (paredes/piso/muebles nuevos) para las manos libres
        handle_drawing(slots, camera, W, H, app_state.current_tool, draw_state,
                        structure, current_furniture_kind=app_state.current_furniture_kind)

        # hover-dwell de botones + liberar drag al soltar
        for name, slot in slots.items():
            if not slot.active:
                continue
            uv = getattr(slot, "_hand_uv", None)
            if uv is None:
                continue
            px, py = uv[0] * W, uv[1] * H
            for panel in panels:
                triggered = panel.update_hover(name, px, py, slot.pinching)
                if triggered:
                    apply_tool_action(triggered, structure, app_state, furniture_panel)

            if slot.just_released and getattr(slot, "_ui_panel", None) is not None:
                slot._ui_panel.end_drag(name)
                slot._ui_panel = None

        if pr.is_key_pressed(pr.KeyboardKey.KEY_Q):
            break

        rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
        rgba = np.ascontiguousarray(rgba)
        pr.update_texture(bg_tex, pr.ffi.cast("void *", rgba.ctypes.data))

        pr.begin_drawing()
        pr.clear_background(pr.BLACK)
        pr.draw_texture_pro(bg_tex, src_rec, dst_rec, origin, 0.0,
                             pr.Color(255, 255, 255, 255))
        pr.draw_rectangle(0, 0, W, H, pr.Color(10, 12, 24, 70))

        pr.begin_mode_3d(camera)
        pr.draw_grid(grid_slices, GRID_SIZE)
        for wall in structure.walls:
            draw_wall(wall)
        for slab in structure.floor_slabs:
            draw_floor_slab(slab)
        for item in structure.furniture:
            draw_furniture(item, models_info)
        preview = draw_state.preview_obj()
        if preview is not None:
            if draw_state.tool == "wall":
                draw_wall(preview, alpha=110)
            elif draw_state.tool == "floor":
                draw_floor_slab(preview, alpha=110)
            elif draw_state.tool == "furniture":
                draw_furniture(preview, models_info, alpha=140)
        pr.end_mode_3d()

        active_kind = app_state.active_kind()
        for panel in panels:
            panel.draw(active_kind)

        for name, slot in slots.items():
            if slot.active and getattr(slot, "_hand_uv", None) is not None:
                uv = slot._hand_uv
                draw_hand_cursor(uv[0] * W, uv[1] * H, slot.pinching)

        pr.draw_fps(W - 100, H - 28)
        draw_help(app_state)
        pr.end_drawing()

    cap.release()
    pr.unload_texture(bg_tex)
    for info in models_info.values():
        pr.unload_model(info["model"])
    pr.close_window()


if __name__ == "__main__":
    main()
