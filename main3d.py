"""AR Sculptor - controla objetos 3D en pantalla con las manos (webcam).

Gestos:
  - Pinch (pulgar + indice juntos) cerca de un objeto ... AGARRAR
      mover la mano  -> mover en X / Y
      acercar/alejar la mano de la camara -> mover en Z (profundidad)
      soltar el pinch -> lanzar el objeto (mantiene la velocidad)
  - Pinch con LAS DOS MANOS sobre un objeto .............. ESCALAR + ROTAR
      separar/juntar las manos -> escala
      girar la linea entre las manos -> rotacion (yaw)
      subir/bajar una mano respecto a la otra -> inclinacion (pitch)
  - Mano abierta (sin pinch) tocando un objeto ........... EMPUJAR (con fisica)
  - Cursor (sin pinch) sobre un boton de arriba ......... CREAR esa forma
  - Soltar un objeto cerca de otro ........................ ENCASTRE
      se acomoda tocando la superficie del otro y alinea su giro a 45 grados

Teclas:  1-5 crear forma | X borrar objeto agarrado | R limpiar todo |
         G gravedad on/off | H ayuda | TAB ocultar HUD | C ocultar camara | Q salir

Modo Preciso (mouse + teclado, convive con las manos):
  Click izquierdo sobre un objeto ......... seleccionarlo (click en el
      vacio deselecciona). Aparece el gizmo (flechas/aros) sobre el.
  Arrastrar una flecha/aro/handle del gizmo  mover / rotar / escalar
      ese objeto con precision (soltar confirma, click derecho cancela).
  Con un objeto seleccionado:
      G = mover (modal)   R = rotar (modal)   S = escalar (modal)
      Durante el modal: X/Y/Z bloquea el eje (solo al mover), se puede
      tipear un numero + Enter para un valor exacto, Esc cancela.
      Mantener SHIFT = modo fino (mas preciso, menos sensible al mouse).
      Mantener CTRL = snapping (redondea a grilla / 5 grados / 0.1 escala).
  (Sin nada seleccionado, G/R vuelven a ser gravedad/limpiar como siempre.)

TAB oculta botones/cursores/texto de estado (deja solo la escena 3D + manos).
C oculta la imagen de la webcam de fondo (las manos se siguen detectando
  igual, solo cambia lo que se ve).
"""

import math
import os

import cv2
import numpy as np
import pyray as pr

from hand_detector import HandDetector
from interaction import Hand, HandSlot, assign_slots
from scene3d import Scene, KINDS, ROOM_X, ROOM_Z
from gizmo3d import Gizmo

W, H = 1280, 720
DET_W, DET_H = 960, 540          # resolucion para la deteccion (mas precision, algo mas lento)

BUTTONS = [("Cubo", "cube"), ("Esfera", "sphere"), ("Cono", "cone"),
           ("Cilindro", "cylinder"), ("Piramide", "pyramid")]
BTN_W, BTN_H, BTN_Y, BTN_GAP = 150, 64, 18, 12
HOVER_NEEDED = 14

# teclas de numero -> caracter, para tipear valores exactos durante un modal
NUM_KEY_MAP = {
    pr.KeyboardKey.KEY_ZERO: "0", pr.KeyboardKey.KEY_ONE: "1",
    pr.KeyboardKey.KEY_TWO: "2", pr.KeyboardKey.KEY_THREE: "3",
    pr.KeyboardKey.KEY_FOUR: "4", pr.KeyboardKey.KEY_FIVE: "5",
    pr.KeyboardKey.KEY_SIX: "6", pr.KeyboardKey.KEY_SEVEN: "7",
    pr.KeyboardKey.KEY_EIGHT: "8", pr.KeyboardKey.KEY_NINE: "9",
    pr.KeyboardKey.KEY_PERIOD: ".", pr.KeyboardKey.KEY_MINUS: "-",
}


def lerp(a, b, t):
    return a + (b - a) * t


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def uv_span_to_world(uv, span):
    """Mapea (posicion en pantalla, tamano aparente de la mano) -> punto 3D."""
    x = lerp(-ROOM_X + 0.5, ROOM_X - 0.5, clamp(uv[0], 0, 1))
    y = lerp(12.5, 0.6, clamp(uv[1], 0, 1))
    t = clamp((span - 0.10) / (0.32 - 0.10), 0, 1)
    z = lerp(-ROOM_Z + 0.5, ROOM_Z - 0.5, t)
    return np.array([x, y, z], dtype=float)


def v3(a):
    return pr.Vector3(float(a[0]), float(a[1]), float(a[2]))


# --------------------------------------------------------------- dibujo 3D ----
def draw_obj(o, highlight=False):
    s = float(o.r)
    col = pr.Color(int(o.color[0]), int(o.color[1]), int(o.color[2]), 255)
    wire = pr.Color(255, 255, 255, 70)

    pr.rl_push_matrix()
    pr.rl_translatef(float(o.pos[0]), float(o.pos[1]), float(o.pos[2]))
    pr.rl_rotatef(float(o.yaw), 0.0, 1.0, 0.0)
    pr.rl_rotatef(float(o.pitch), 1.0, 0.0, 0.0)
    zero = pr.Vector3(0.0, 0.0, 0.0)
    base = pr.Vector3(0.0, -s, 0.0)

    if o.kind == "cube":
        pr.draw_cube(zero, 2 * s, 2 * s, 2 * s, col)
        pr.draw_cube_wires(zero, 2 * s, 2 * s, 2 * s, wire)
    elif o.kind == "sphere":
        pr.draw_sphere(zero, s, col)
        pr.draw_sphere_wires(zero, s * 1.001, 10, 12, wire)
    elif o.kind == "cylinder":
        pr.draw_cylinder(base, s, s, 2 * s, 26, col)
        pr.draw_cylinder_wires(base, s, s, 2 * s, 26, wire)
    elif o.kind == "cone":
        pr.draw_cylinder(base, 0.02, s * 1.15, 2 * s, 26, col)
        pr.draw_cylinder_wires(base, 0.02, s * 1.15, 2 * s, 26, wire)
    elif o.kind == "pyramid":
        pr.draw_cylinder(base, 0.02, s * 1.35, 2 * s, 4, col)
        pr.draw_cylinder_wires(base, 0.02, s * 1.35, 2 * s, 4, wire)

    if highlight:
        g = s * 1.15
        pr.draw_cube_wires(zero, 2 * g, 2 * g, 2 * g, pr.Color(255, 230, 90, 220))
    pr.rl_pop_matrix()

    # sombra / marca en el piso
    pr.draw_circle_3d(pr.Vector3(float(o.pos[0]), 0.02, float(o.pos[2])),
                      s, pr.Vector3(1.0, 0.0, 0.0), 90.0,
                      pr.Color(0, 0, 0, 90))


def draw_floor():
    pr.draw_grid(24, 1.0)
    edge = pr.Color(120, 120, 140, 255)
    c = [pr.Vector3(-ROOM_X, 0.01, -ROOM_Z), pr.Vector3(ROOM_X, 0.01, -ROOM_Z),
         pr.Vector3(ROOM_X, 0.01, ROOM_Z), pr.Vector3(-ROOM_X, 0.01, ROOM_Z)]
    for i in range(4):
        pr.draw_line_3d(c[i], c[(i + 1) % 4], edge)


def draw_hand_pointer(slot):
    p = slot.world
    col = pr.Color(255, 120, 60, 255) if slot.pinching else pr.Color(90, 230, 140, 255)
    pr.draw_sphere(v3(p), 0.28, col)
    pr.draw_line_3d(pr.Vector3(float(p[0]), 0.02, float(p[2])), v3(p),
                    pr.Color(col.r, col.g, col.b, 90))


# ----------------------------------------------------------------- 2 manos ----
class TwoHand:
    def __init__(self):
        self.active = False
        self.obj = None
        self.ref_dist = 1.0
        self.ref_angle = 0.0
        self.ref_pitch_angle = 0.0
        self.ref_scale = 1.0
        self.ref_yaw = 0.0
        self.ref_pitch = 0.0

    def enter(self, obj, a_world, b_world):
        d = b_world - a_world
        horiz = max(math.hypot(d[0], d[2]), 1e-3)
        self.active = True
        self.obj = obj
        self.ref_dist = max(np.linalg.norm(d), 1e-3)
        self.ref_angle = math.atan2(d[2], d[0])
        self.ref_pitch_angle = math.atan2(d[1], horiz)
        self.ref_scale = obj.scale
        self.ref_yaw = obj.yaw
        self.ref_pitch = obj.pitch
        obj.held = True

    def update(self, a_world, b_world):
        o = self.obj
        d = b_world - a_world
        horiz = max(math.hypot(d[0], d[2]), 1e-3)
        cur = max(np.linalg.norm(d), 1e-3)
        ang = math.atan2(d[2], d[0])
        pitch_ang = math.atan2(d[1], horiz)
        o.scale = clamp(self.ref_scale * (cur / self.ref_dist), 0.35, 4.0)
        o.yaw = self.ref_yaw + math.degrees(self.ref_angle - ang)
        o.pitch = clamp(self.ref_pitch + math.degrees(pitch_ang - self.ref_pitch_angle),
                        -80.0, 80.0)
        o.pos = (a_world + b_world) * 0.5
        o.vel[:] = 0.0

    def exit(self, scene, drop_vel=np.zeros(3)):
        if self.obj is not None:
            self.obj.held = False
            if not scene.try_snap(self.obj):
                self.obj.vel = drop_vel
        self.active = False
        self.obj = None


# -------------------------------------------------------------------- main ----
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

    detector = HandDetector(max_hands=2, detection_conf=0.6, track_conf=0.5)

    pr.set_trace_log_level(pr.TraceLogLevel.LOG_WARNING)
    pr.init_window(W, H, "AR Sculptor - manos + 3D")
    pr.set_target_fps(60)

    # textura de fondo (webcam)
    blank = np.zeros((H, W, 4), dtype=np.uint8)
    img = pr.Image()
    img.data = pr.ffi.cast("void *", blank.ctypes.data)
    img.width, img.height, img.mipmaps = W, H, 1
    img.format = pr.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8
    bg_tex = pr.load_texture_from_image(img)

    camera = pr.Camera3D(pr.Vector3(0.0, 10.0, 18.0), pr.Vector3(0.0, 3.5, 0.0),
                         pr.Vector3(0.0, 1.0, 0.0), 45.0,
                         pr.CameraProjection.CAMERA_PERSPECTIVE)

    scene = Scene()
    for k in ("cube", "sphere", "cylinder"):
        scene.spawn(k, pos=[np.random.uniform(-4, 4), 2, np.random.uniform(-2, 2)])

    slots = {"A": HandSlot("A"), "B": HandSlot("B")}
    prev_uv = {"A": None, "B": None}
    two = TwoHand()
    gizmo = Gizmo()
    gravity_on = True
    show_help = True
    show_hud = True          # TAB: botones, cursores 2D, fps, texto de estado
    cam_visible = False      # C: mostrar la imagen de la webcam de fondo

    src_rec = pr.Rectangle(0, 0, float(W), float(H))
    dst_rec = pr.Rectangle(0, 0, float(W), float(H))
    origin = pr.Vector2(0, 0)

    selftest = int(os.environ.get("AR_SELFTEST", "0"))
    frames = 0

    while not pr.window_should_close():
        frames += 1
        if selftest and frames > selftest:
            break
        dt = pr.get_frame_time()
        if dt <= 0:
            dt = 1 / 60

        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (W, H))

        # --- deteccion (en baja resolucion) ---
        small = cv2.resize(frame, (DET_W, DET_H))
        detector.find_hands(small, draw=False)
        raw = detector.get_hands()
        hands = [Hand(h["landmarks"], h["label"]) for h in raw]

        matched = assign_slots(hands, slots, prev_uv)

        # --- actualizar slots ---
        for name, slot in slots.items():
            hand = matched[name]
            slot.active = hand is not None
            if hand is None:
                slot.pinching = False
                slot.prev_world = None
                slot.hover_kind, slot.hover_frames = None, 0
                prev_uv[name] = None
                if slot.held is not None:
                    slot.held.held = False
                    slot.held = None
                continue
            prev_uv[name] = hand.uv.copy()
            world = uv_span_to_world(hand.uv, hand.span)
            slot.update_world(world, dt)
            slot.update_pinch(hand.pinch)
            slot._hand_uv = hand.uv

        a, b = slots["A"], slots["B"]

        # --- gesto de 2 manos (escalar + rotar) ---
        both = a.active and b.active and a.pinching and b.pinching
        if both and not two.active:
            target = a.held or b.held
            if target is None:
                mid = (a.world + b.world) * 0.5
                target = scene.nearest_to_point(mid, 4.5)
            if target is not None:
                for s in (a, b):
                    if s.held not in (None, target):
                        s.held.held = False
                    s.held = target
                two.enter(target, a.world, b.world)
        elif two.active and both:
            two.update(a.world, b.world)
        elif two.active and not both:
            two.exit(scene, (a.vel + b.vel) * 0.5)
            for s in (a, b):
                s.held = None

        # --- gestos de 1 mano ---
        for slot in (a, b):
            if not slot.active:
                continue
            if two.active and slot.held is two.obj:
                continue

            if slot.just_pinched and slot.held is None:
                obj = pick_object(slot, scene, camera)
                if obj is not None and not obj.held and not (
                        gizmo.dragging and obj is scene.selected):
                    slot.held = obj
                    obj.held = True
                    off = obj.pos - slot.world
                    slot.grab_offset = off if np.linalg.norm(off) < 3 else np.zeros(3)

            if slot.just_released and slot.held is not None:
                obj = slot.held
                obj.held = False
                if not scene.try_snap(obj):
                    obj.vel = slot.vel * 1.3
                slot.held = None

            if slot.held is not None and slot.pinching:
                slot.held.pos = slot.world + slot.grab_offset
                slot.held.vel = slot.vel
                slot.held.awake = True
            elif slot.held is None and not slot.pinching:
                push_objects(slot, scene)

        # --- botones de crear forma (ocultos y desactivados en modo TAB) ---
        if show_hud:
            handle_buttons(slots, scene)

        # --- mouse: seleccion y gizmo (Modo Preciso) ---
        gizmo.obj = scene.selected
        mouse_pos = pr.get_mouse_position()
        mouse_px = np.array([mouse_pos.x, mouse_pos.y])

        if gizmo.op is not None and gizmo.op["via"] == "mouse":
            gizmo.update_drag(mouse_px, camera)
            if pr.is_mouse_button_released(pr.MouseButton.MOUSE_BUTTON_LEFT):
                gizmo.end_drag(confirm=True)
            elif pr.is_mouse_button_pressed(pr.MouseButton.MOUSE_BUTTON_RIGHT):
                gizmo.end_drag(confirm=False)
        elif gizmo.op is not None and gizmo.op["via"] == "key":
            gizmo.update_drag(mouse_px, camera)
        else:
            gizmo.update_hover(mouse_px, camera)
            if pr.is_mouse_button_pressed(pr.MouseButton.MOUSE_BUTTON_LEFT):
                if gizmo.hover is not None:
                    gizmo.begin_drag(gizmo.hover, mouse_px, camera, via="mouse")
                else:
                    mouse_ray = pr.get_screen_to_world_ray(mouse_pos, camera)
                    scene.selected = raycast_objects(mouse_ray, scene)
                    gizmo.obj = scene.selected

        # --- teclado modal del gizmo (numeros / eje / confirmar / cancelar) ---
        modal_active = gizmo.modal
        if modal_active:
            for k, ch in NUM_KEY_MAP.items():
                if pr.is_key_pressed(k):
                    gizmo.feed_numeric(ch)
            if pr.is_key_pressed(pr.KeyboardKey.KEY_BACKSPACE):
                gizmo.backspace()
            if pr.is_key_pressed(pr.KeyboardKey.KEY_X):
                gizmo.lock_axis("x", mouse_px, camera)
            if pr.is_key_pressed(pr.KeyboardKey.KEY_Y):
                gizmo.lock_axis("y", mouse_px, camera)
            if pr.is_key_pressed(pr.KeyboardKey.KEY_Z):
                gizmo.lock_axis("z", mouse_px, camera)
            if pr.is_key_pressed(pr.KeyboardKey.KEY_ENTER):
                gizmo.apply_numeric()
                gizmo.end_drag(confirm=True)
            elif pr.is_key_pressed(pr.KeyboardKey.KEY_ESCAPE):
                gizmo.end_drag(confirm=False)

        # --- teclado ---
        if not modal_active:
            _numkeys = ["KEY_ONE", "KEY_TWO", "KEY_THREE", "KEY_FOUR", "KEY_FIVE"]
            for i, (_, kind) in enumerate(BUTTONS):
                if pr.is_key_pressed(getattr(pr.KeyboardKey, _numkeys[i])):
                    scene.spawn(kind, pos=[np.random.uniform(-3, 3), 9,
                                           np.random.uniform(-2, 2)])
            if pr.is_key_pressed(pr.KeyboardKey.KEY_G):
                if scene.selected is not None:
                    gizmo.start_modal("move", mouse_px, camera)
                else:
                    gravity_on = not gravity_on
            if pr.is_key_pressed(pr.KeyboardKey.KEY_R):
                if scene.selected is not None:
                    gizmo.start_modal("rotate", mouse_px, camera)
                else:
                    scene.clear()
            if pr.is_key_pressed(pr.KeyboardKey.KEY_S) and scene.selected is not None:
                gizmo.start_modal("scale", mouse_px, camera)
            if pr.is_key_pressed(pr.KeyboardKey.KEY_X):
                delete_held(slots, scene, two)
                gizmo.obj = scene.selected
            if pr.is_key_pressed(pr.KeyboardKey.KEY_H):
                show_help = not show_help
        if pr.is_key_pressed(pr.KeyboardKey.KEY_TAB):
            show_hud = not show_hud
        if pr.is_key_pressed(pr.KeyboardKey.KEY_C):
            cam_visible = not cam_visible
        if pr.is_key_pressed(pr.KeyboardKey.KEY_Q):
            break

        # --- fisica ---
        scene.step(dt, gravity_on)

        # --- subir frame de la webcam a la GPU (solo si se va a mostrar) ---
        if cam_visible:
            rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
            rgba = np.ascontiguousarray(rgba)
            pr.update_texture(bg_tex, pr.ffi.cast("void *", rgba.ctypes.data))

        # ================= RENDER =================
        pr.begin_drawing()
        if cam_visible:
            pr.clear_background(pr.BLACK)
            pr.draw_texture_pro(bg_tex, src_rec, dst_rec, origin, 0.0,
                                pr.Color(255, 255, 255, 255))
            pr.draw_rectangle(0, 0, W, H, pr.Color(10, 12, 24, 70))
        else:
            pr.clear_background(pr.Color(14, 16, 26, 255))

        pr.begin_mode_3d(camera)
        draw_floor()
        held_ids = {id(s.held) for s in slots.values() if s.held is not None}
        if two.obj is not None:
            held_ids.add(id(two.obj))
        if scene.selected is not None:
            held_ids.add(id(scene.selected))
        for o in scene.objs:
            draw_obj(o, highlight=id(o) in held_ids)
        for slot in slots.values():
            if slot.active:
                draw_hand_pointer(slot)
        gizmo.draw(camera)
        pr.end_mode_3d()

        draw_ui(slots, scene, gravity_on, show_help, two, gizmo, show_hud)
        pr.end_drawing()

    cap.release()
    pr.unload_texture(bg_tex)
    pr.close_window()


def delete_held(slots, scene, two):
    """Borra el objeto agarrado por cualquiera de las manos (tecla X) o
    seleccionado con el mouse (Modo Preciso)."""
    held = {s.held for s in slots.values() if s.held is not None}
    if two.obj is not None:
        held.add(two.obj)
    if scene.selected is not None:
        held.add(scene.selected)
    if not held:
        return
    for obj in held:
        if obj in scene.objs:
            scene.objs.remove(obj)
    for s in slots.values():
        if s.held in held:
            s.held = None
    if two.obj in held:
        two.active = False
        two.obj = None
    if scene.selected in held:
        scene.selected = None


def raycast_objects(ray, scene):
    """Objeto mas cercano que toca `ray` (usado por manos y por el mouse)."""
    hit, hit_d = None, 1e18
    for o in scene.objs:
        c = pr.get_ray_collision_sphere(ray, v3(o.pos), o.bounding_radius())
        if c.hit and c.distance < hit_d:
            hit, hit_d = o, c.distance
    return hit


def pick_object(slot, scene, camera):
    uv = getattr(slot, "_hand_uv", None)
    hit = None
    if uv is not None:
        ray = pr.get_screen_to_world_ray(
            pr.Vector2(float(uv[0] * W), float(uv[1] * H)), camera)
        hit = raycast_objects(ray, scene)
    if hit is None:
        hit = scene.nearest_to_point(slot.world, 3.2)
    return hit


def push_objects(slot, scene):
    ftip = slot.world
    for o in scene.objs:
        if o.held:
            continue
        d = o.pos - ftip
        dist = float(np.linalg.norm(d))
        reach = o.r + 0.65
        if 1e-3 < dist < reach:
            n = d / dist
            o.pos += n * (reach - dist)
            into = float(np.dot(slot.vel, n))
            if into > 0:
                o.vel += n * into * 0.9 + slot.vel * 0.15
            o.awake = True


def button_rects():
    rects = []
    total = len(BUTTONS) * BTN_W + (len(BUTTONS) - 1) * BTN_GAP
    x0 = (W - total) // 2
    for i, (label, kind) in enumerate(BUTTONS):
        x = x0 + i * (BTN_W + BTN_GAP)
        rects.append((pr.Rectangle(x, BTN_Y, BTN_W, BTN_H), label, kind))
    return rects


def handle_buttons(slots, scene):
    rects = button_rects()
    for slot in slots.values():
        uv = getattr(slot, "_hand_uv", None)
        if not slot.active or uv is None or slot.pinching:
            slot.hover_kind, slot.hover_frames = None, 0
            continue
        px, py = uv[0] * W, uv[1] * H
        found = None
        for rec, label, kind in rects:
            if rec.x <= px <= rec.x + rec.width and rec.y <= py <= rec.y + rec.height:
                found = kind
                break
        if found and found == slot.hover_kind:
            slot.hover_frames += 1
            if slot.hover_frames == HOVER_NEEDED:
                scene.spawn(found, pos=[np.random.uniform(-3, 3), 9,
                                        np.random.uniform(-2, 2)])
                slot.hover_frames = 0
        else:
            slot.hover_kind, slot.hover_frames = found, 0


def draw_ui(slots, scene, gravity_on, show_help, two, gizmo, show_hud):
    # el feedback en vivo del gizmo (MOVER/ROTAR/ESCALAR) no es "instrucciones":
    # se deja ver aunque TAB haya ocultado el resto del HUD.
    status = gizmo.status_text()
    if status:
        tw = pr.measure_text(status, 26)
        pr.draw_rectangle(W // 2 - tw // 2 - 14, H - 70, tw + 28, 36,
                          pr.Color(10, 12, 24, 200))
        pr.draw_text(status, W // 2 - tw // 2, H - 62, 26, pr.Color(255, 230, 90, 255))

    if not show_hud:
        return

    # botones
    for rec, label, kind in button_rects():
        hovered = any(getattr(s, "hover_kind", None) == kind and s.active
                      for s in slots.values())
        prog = max((s.hover_frames for s in slots.values()
                    if getattr(s, "hover_kind", None) == kind), default=0)
        bg = pr.Color(60, 90, 200, 200) if hovered else pr.Color(20, 24, 40, 180)
        pr.draw_rectangle_rec(rec, bg)
        pr.draw_rectangle_lines_ex(rec, 2, pr.Color(200, 210, 240, 220))
        if prog:
            w = int(rec.width * prog / HOVER_NEEDED)
            pr.draw_rectangle(int(rec.x), int(rec.y + rec.height - 5), w, 5,
                              pr.Color(255, 230, 90, 255))
        tw = pr.measure_text(label, 20)
        pr.draw_text(label, int(rec.x + (rec.width - tw) / 2),
                     int(rec.y + rec.height / 2 - 10), 20, pr.WHITE)

    # cursores de las manos
    for name, slot in slots.items():
        uv = getattr(slot, "_hand_uv", None)
        if not slot.active or uv is None:
            continue
        px, py = int(uv[0] * W), int(uv[1] * H)
        col = pr.Color(255, 120, 60, 255) if slot.pinching else pr.Color(90, 230, 140, 255)
        pr.draw_circle_lines(px, py, 22 if slot.pinching else 16, col)
        pr.draw_circle(px, py, 4, col)

    pr.draw_fps(W - 100, H - 28)
    grav = "ON" if gravity_on else "OFF"
    sel = "  [seleccionado: click para deseleccionar]" if scene.selected is not None else ""
    pr.draw_text(f"objetos: {len(scene.objs)}   gravedad: {grav}   "
                 f"{'[2 MANOS: escala/rota]' if two.active else ''}{sel}",
                 16, H - 28, 20, pr.Color(230, 230, 240, 255))

    if show_help:
        lines = [
            "PINCH (pulgar+indice) cerca de un objeto = agarrar y mover",
            "  mano cerca/lejos de la camara = profundidad (Z)",
            "PINCH con las 2 MANOS = escalar (separar), rotar (girar) e inclinar (altura)",
            "Mano abierta tocando un objeto = empujar (fisica)",
            "Cursor sobre un boton de arriba = crear esa forma",
            "Soltar cerca de otro objeto = encastre (se acomoda y alinea)",
            "Teclas: 1-5 formas | X borrar agarrado | R limpiar | G gravedad | H ayuda | Q salir",
            "MODO PRECISO: click = seleccionar / arrastrar handle del gizmo",
            "  con seleccion: G mover | R rotar | S escalar  "
            "(X/Y/Z bloquea eje, numero+Enter = valor exacto, Esc cancela,"
            " SHIFT = fino, CTRL = snap)",
            "TAB oculta este panel/botones | C oculta la camara",
        ]
        pr.draw_rectangle(10, BTN_Y + BTN_H + 14, 780, len(lines) * 24 + 16,
                          pr.Color(10, 12, 24, 170))
        for i, ln in enumerate(lines):
            pr.draw_text(ln, 22, BTN_Y + BTN_H + 24 + i * 24, 18,
                         pr.Color(220, 224, 235, 255))


if __name__ == "__main__":
    main()
