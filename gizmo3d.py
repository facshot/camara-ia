"""Gizmo estilo Blender para mover/rotar/escalar con mouse + teclado.

No existe una libreria Python lista para esto (raylib-gizmo / raygizmo son
C sin bindings de pyray), asi que se porta la idea con herramientas simples:

- Hit-test de los handles en ESPACIO DE PANTALLA (proyectando cada punto con
  `get_world_to_screen` y midiendo distancia en pixeles al mouse), en vez de
  rayo-vs-linea en 3D: mas simple, mas robusto, y es como funcionan muchos
  gizmos immediate-mode.
- Arrastre de un eje de movimiento: interseccion rayo-plano (el plano
  contiene el eje y mira lo mas de frente posible a la camara), se proyecta
  el punto de interseccion sobre el eje -> offset estable pegado al cursor.
- Arrastre de rotacion: angulo en pantalla alrededor del centro del objeto.
- Arrastre de escala: distancia en pantalla al centro del objeto (en log,
  para que sea acumulable igual que los demas).
- Modal de teclado (G/R/S): igual logica pero sin necesitar clickear un
  handle -- mueve en el plano de vista, rota yaw+pitch con el mouse, escala
  con la distancia al centro -- y permite tipear un numero exacto.

Precision (mantener SHIFT / CTRL apretado durante cualquier arrastre, con
mouse o con el modal de teclado):
  - SHIFT = modo fino: el movimiento del mouse se aplica multiplicado por
    FINE_FACTOR en vez de 1:1. Se acumula por INCREMENTOS frame a frame
    (no se recalcula desde el mouse original), asi no hay saltos al
    apretar/soltar SHIFT a mitad de un arrastre.
  - CTRL = snapping: redondea el valor final a un paso fijo (grilla al
    mover, 5 grados al rotar, 0.1 al escalar).
  - Tipear un numero + Enter siempre da un valor exacto, con o sin estas
    teclas.

`Obj3D` (scene3d.py) solo tiene yaw/pitch (sin roll) y escala uniforme, asi
que el gizmo no finge grados de libertad que el objeto no tiene: 3 flechas
para mover, 2 aros para rotar (yaw, pitch), 1 handle para escalar.
"""

import math

import numpy as np
import pyray as pr

AXES = {
    "x": np.array([1.0, 0.0, 0.0]),
    "y": np.array([0.0, 1.0, 0.0]),
    "z": np.array([0.0, 0.0, 1.0]),
}
AXIS_COLOR = {
    "x": pr.Color(232, 70, 70, 255),
    "y": pr.Color(80, 220, 100, 255),
    "z": pr.Color(80, 140, 240, 255),
}
HOVER_COLOR = pr.Color(255, 230, 90, 255)
NEUTRAL_COLOR = pr.Color(220, 220, 230, 255)
HIT_PX = 16.0            # tolerancia de click en pixeles
ROT_SENS = 0.35          # grados por pixel, modal de rotar libre
SCALE_MIN, SCALE_MAX = 0.35, 4.0

FINE_FACTOR = 0.15       # SHIFT: cuanto se atenua el movimiento del mouse
SNAP_MOVE = 0.25         # CTRL: paso de grilla al mover (unidades de mundo)
SNAP_ROT = 5.0           # CTRL: paso al rotar (grados)
SNAP_SCALE = 0.1         # CTRL: paso al escalar


def _v3(a):
    return pr.Vector3(float(a[0]), float(a[1]), float(a[2]))


def _to_np(v3):
    return np.array([v3.x, v3.y, v3.z])


def _screen(p, camera):
    s = pr.get_world_to_screen(_v3(p), camera)
    return np.array([s.x, s.y])


def _snap(value, step):
    return round(value / step) * step


def _dist_point_segment_2d(p, a, b):
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-9:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + ab * t)))


class Gizmo:
    """Gizmo sobre `scene.selected`. `main3d` sincroniza `gizmo.obj` cada
    frame con `scene.selected` antes de llamar a cualquier otro metodo."""

    def __init__(self):
        self.obj = None
        self.mode = "move"        # "move" | "rotate" | "scale": que handles se dibujan
        self.hover = None
        self.op = None            # operacion en curso (dict) o None

    # ------------------------------------------------------------ geometria --
    def _arrow_len(self):
        return max(1.4, self.obj.r * 1.6)

    def _arrow_points(self, axis):
        o = self.obj
        start = o.pos + AXES[axis] * (o.r * 1.25)
        end = start + AXES[axis] * self._arrow_len()
        return start, end

    def _scale_handle_point(self):
        o = self.obj
        d = np.array([1.0, 1.0, 1.0]) / math.sqrt(3)
        return o.pos + d * (o.r * 1.6 + 0.6)

    def _ring_points(self, axis, n=28):
        """axis: 'yaw' (anillo horizontal, gira sobre Y) o 'pitch' (vertical, X)."""
        o = self.obj
        radius = o.r * 1.9
        pts = []
        for i in range(n + 1):
            a = 2 * math.pi * i / n
            if axis == "yaw":
                p = o.pos + np.array([math.cos(a), 0.0, math.sin(a)]) * radius
            else:
                p = o.pos + np.array([0.0, math.sin(a), math.cos(a)]) * radius
            pts.append(p)
        return pts

    # ------------------------------------------------------------------ pick --
    def pick_handle(self, mouse_px, camera):
        if self.obj is None:
            return None
        candidates = {"move": ("x", "y", "z"), "rotate": ("yaw", "pitch"),
                      "scale": ("scale",)}[self.mode]
        best, best_d = None, HIT_PX
        for h in candidates:
            if h in ("x", "y", "z"):
                a, b = self._arrow_points(h)
                d = _dist_point_segment_2d(mouse_px, _screen(a, camera), _screen(b, camera))
            elif h == "scale":
                d = float(np.linalg.norm(mouse_px - _screen(self._scale_handle_point(), camera)))
            else:
                pts = [_screen(p, camera) for p in self._ring_points(h)]
                d = min(_dist_point_segment_2d(mouse_px, pts[i], pts[i + 1])
                        for i in range(len(pts) - 1))
            if d < best_d:
                best, best_d = h, d
        return best

    def update_hover(self, mouse_px, camera):
        self.hover = None if self.op else self.pick_handle(mouse_px, camera)

    # ------------------------------------------------------- modificadores ---
    @staticmethod
    def _fine_held():
        return (pr.is_key_down(pr.KeyboardKey.KEY_LEFT_SHIFT) or
                pr.is_key_down(pr.KeyboardKey.KEY_RIGHT_SHIFT))

    @staticmethod
    def _snap_held():
        return (pr.is_key_down(pr.KeyboardKey.KEY_LEFT_CONTROL) or
                pr.is_key_down(pr.KeyboardKey.KEY_RIGHT_CONTROL))

    def _factor(self):
        return FINE_FACTOR if self._fine_held() else 1.0

    # ------------------------------------------------------------- iniciar ---
    def _snapshot(self, mouse_px):
        o = self.obj
        return {
            "numeric": "", "start_pos": o.pos.copy(), "start_yaw": o.yaw,
            "start_pitch": o.pitch, "start_scale": o.scale,
            "mouse0": mouse_px.copy(),
        }

    def begin_drag(self, handle, mouse_px, camera, via="mouse"):
        """Arrastre de un handle puntual: eje de mover, aro de rotar o handle
        de escalar (via click de mouse o al bloquear un eje desde el modal)."""
        o = self.obj
        self.op = {"handle": handle, "via": via, **self._snapshot(mouse_px)}
        if handle in ("x", "y", "z"):
            axis = AXES[handle]
            view_dir = _to_np(camera.position) - o.pos
            n = np.cross(axis, np.cross(view_dir, axis))
            norm = np.linalg.norm(n)
            self.op["plane_normal"] = n / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0])
            s0 = self._axis_offset(handle, mouse_px, camera)
            self.op["s0"] = s0
            self.op["last_s"] = s0
            self.op["accum"] = 0.0
        elif handle in ("yaw", "pitch"):
            c = _screen(o.pos, camera)
            self.op["center2d"] = c
            self.op["last_angle"] = math.atan2(mouse_px[1] - c[1], mouse_px[0] - c[0])
            self.op["accum_deg"] = 0.0
        elif handle == "scale":
            c = _screen(o.pos, camera)
            self.op["center2d"] = c
            self.op["d0"] = max(float(np.linalg.norm(mouse_px - c)), 40.0)
            self.op["last_log"] = 0.0
            self.op["accum_log"] = 0.0

    def start_modal(self, mode, mouse_px, camera):
        """G/R/S: arranca un drag sin click previo sobre ningun handle."""
        self.mode = mode
        o = self.obj
        if mode == "move":
            view_dir = _to_np(camera.position) - o.pos
            self.op = {"handle": "free", "via": "key", **self._snapshot(mouse_px)}
            self.op["plane_normal"] = view_dir / max(np.linalg.norm(view_dir), 1e-6)
            self.op["last_hit"] = self.op["start_pos"].copy()
            self.op["accum3"] = np.zeros(3)
        elif mode == "rotate":
            self.op = {"handle": "rotate_free", "via": "key", **self._snapshot(mouse_px)}
            self.op["last_mouse"] = mouse_px.copy()
            self.op["accum_dx"] = 0.0
            self.op["accum_dy"] = 0.0
        elif mode == "scale":
            self.begin_drag("scale", mouse_px, camera, via="key")

    def lock_axis(self, axis, mouse_px, camera):
        """Durante el modal de mover libre, X/Y/Z bloquea a un solo eje sin
        saltos (arranca desde la posicion/mouse actuales, offset cero)."""
        if self.op is None or self.op["via"] != "key" or self.mode != "move":
            return
        self.begin_drag(axis, mouse_px, camera, via="key")

    # -------------------------------------------------------------- update --
    def _axis_offset(self, axis_key, mouse_px, camera):
        ray = pr.get_screen_to_world_ray(pr.Vector2(float(mouse_px[0]), float(mouse_px[1])), camera)
        ro, rd = _to_np(ray.position), _to_np(ray.direction)
        n = self.op["plane_normal"]
        denom = float(np.dot(n, rd))
        if abs(denom) < 1e-6:
            return self.op.get("s0", 0.0)
        p0 = self.op["start_pos"]
        t = float(np.dot(n, p0 - ro) / denom)
        hit = ro + rd * t
        return float(np.dot(hit - p0, AXES[axis_key]))

    def _plane_hit(self, mouse_px, camera, normal, point_on_plane):
        ray = pr.get_screen_to_world_ray(pr.Vector2(float(mouse_px[0]), float(mouse_px[1])), camera)
        ro, rd = _to_np(ray.position), _to_np(ray.direction)
        denom = float(np.dot(normal, rd))
        if abs(denom) < 1e-6:
            return None
        t = float(np.dot(normal, point_on_plane - ro) / denom)
        return ro + rd * t

    def update_drag(self, mouse_px, camera):
        if self.op is None:
            return
        o, h, op = self.obj, self.op["handle"], self.op
        fine = self._factor()
        snap = self._snap_held()

        if h in ("x", "y", "z"):
            s = self._axis_offset(h, mouse_px, camera)
            op["accum"] += (s - op["last_s"]) * fine
            op["last_s"] = s
            value = _snap(op["accum"], SNAP_MOVE) if snap else op["accum"]
            o.pos = op["start_pos"] + AXES[h] * value

        elif h == "free":
            hit = self._plane_hit(mouse_px, camera, op["plane_normal"], op["start_pos"])
            if hit is not None:
                op["accum3"] = op["accum3"] + (hit - op["last_hit"]) * fine
                op["last_hit"] = hit
            value3 = (np.round(op["accum3"] / SNAP_MOVE) * SNAP_MOVE) if snap else op["accum3"]
            o.pos = op["start_pos"] + value3

        elif h in ("yaw", "pitch"):
            c = op["center2d"]
            a1 = math.atan2(mouse_px[1] - c[1], mouse_px[0] - c[0])
            diff = math.atan2(math.sin(a1 - op["last_angle"]), math.cos(a1 - op["last_angle"]))
            op["accum_deg"] += math.degrees(diff) * fine
            op["last_angle"] = a1
            value = _snap(op["accum_deg"], SNAP_ROT) if snap else op["accum_deg"]
            if h == "yaw":
                o.yaw = op["start_yaw"] + value
            else:
                o.pitch = float(np.clip(op["start_pitch"] + value, -80.0, 80.0))

        elif h == "rotate_free":
            d = mouse_px - op["last_mouse"]
            op["last_mouse"] = mouse_px.copy()
            op["accum_dx"] += float(d[0]) * fine
            op["accum_dy"] += float(d[1]) * fine
            yaw_val = op["accum_dx"] * ROT_SENS
            pitch_val = -op["accum_dy"] * ROT_SENS
            if snap:
                yaw_val, pitch_val = _snap(yaw_val, SNAP_ROT), _snap(pitch_val, SNAP_ROT)
            o.yaw = op["start_yaw"] + yaw_val
            o.pitch = float(np.clip(op["start_pitch"] + pitch_val, -80.0, 80.0))

        elif h == "scale":
            c = op["center2d"]
            d1 = max(float(np.linalg.norm(mouse_px - c)), 1e-3)
            raw_log = math.log(d1 / op["d0"])
            op["accum_log"] += (raw_log - op["last_log"]) * fine
            op["last_log"] = raw_log
            ratio = math.exp(op["accum_log"])
            val = op["start_scale"] * ratio
            if snap:
                val = _snap(val, SNAP_SCALE)
            o.scale = float(np.clip(val, SCALE_MIN, SCALE_MAX))

        o.vel[:] = 0.0
        o.held = True

    # ------------------------------------------------------- entrada numerica --
    def feed_numeric(self, ch):
        if self.op is not None:
            self.op["numeric"] += ch

    def backspace(self):
        if self.op is not None:
            self.op["numeric"] = self.op["numeric"][:-1]

    def apply_numeric(self):
        """Al confirmar: si se tipeo un numero, pisa el valor del arrastre."""
        if self.op is None or not self.op["numeric"]:
            return
        try:
            val = float(self.op["numeric"])
        except ValueError:
            return
        o, h = self.obj, self.op["handle"]
        if h in ("x", "y", "z"):
            o.pos = self.op["start_pos"] + AXES[h] * val
        elif h in ("yaw", "rotate_free"):
            o.yaw = val
        elif h == "scale":
            o.scale = float(np.clip(val, SCALE_MIN, SCALE_MAX))

    # ------------------------------------------------------------------ fin --
    def end_drag(self, confirm):
        if self.op is None:
            return
        if not confirm:
            o = self.obj
            o.pos = self.op["start_pos"]
            o.yaw = self.op["start_yaw"]
            o.pitch = self.op["start_pitch"]
            o.scale = self.op["start_scale"]
        if self.obj is not None:
            self.obj.held = False
        self.op = None

    @property
    def dragging(self):
        return self.op is not None

    @property
    def modal(self):
        return self.op is not None and self.op["via"] == "key"

    # --------------------------------------------------------------- dibujo --
    def draw(self, camera):
        if self.obj is None:
            return
        active = self.op["handle"] if self.op else self.hover
        if self.mode == "move":
            for ax in ("x", "y", "z"):
                a, b = self._arrow_points(ax)
                col = HOVER_COLOR if active in (ax, "free") else AXIS_COLOR[ax]
                pr.draw_line_3d(_v3(a), _v3(b), col)
                pr.draw_sphere(_v3(b), self.obj.r * 0.12, col)
        elif self.mode == "rotate":
            for ax, base_col in (("yaw", AXIS_COLOR["y"]), ("pitch", AXIS_COLOR["x"])):
                pts = self._ring_points(ax)
                col = HOVER_COLOR if active in (ax, "rotate_free") else base_col
                for i in range(len(pts) - 1):
                    pr.draw_line_3d(_v3(pts[i]), _v3(pts[i + 1]), col)
        elif self.mode == "scale":
            p = self._scale_handle_point()
            col = HOVER_COLOR if active == "scale" else NEUTRAL_COLOR
            pr.draw_line_3d(_v3(self.obj.pos), _v3(p), col)
            pr.draw_cube(_v3(p), 0.22, 0.22, 0.22, col)

    def status_text(self):
        """Texto corto para el HUD mientras hay un modal activo (o None).
        Muestra el valor en vivo (varios decimales) y [FINO]/[SNAP] si
        SHIFT/CTRL estan apretados."""
        if not self.modal:
            return None
        o, h, op = self.obj, self.op["handle"], self.op
        tags = []
        if self._fine_held():
            tags.append("FINO")
        if self._snap_held():
            tags.append("SNAP")
        tag = f" [{'/'.join(tags)}]" if tags else ""

        if op["numeric"]:
            label = {"free": "MOVER", "x": "MOVER X", "y": "MOVER Y", "z": "MOVER Z",
                     "rotate_free": "ROTAR", "scale": "ESCALAR"}.get(h, h.upper())
            return f"{label}  {op['numeric']}{tag}"

        if h in ("x", "y", "z"):
            return f"MOVER {h.upper()}  {op['accum']:+.3f}{tag}"
        if h == "free":
            d = o.pos - op["start_pos"]
            return f"MOVER  ({d[0]:+.2f}, {d[1]:+.2f}, {d[2]:+.2f}){tag}"
        if h == "rotate_free":
            return f"ROTAR  yaw {o.yaw:+.1f}°  pitch {o.pitch:+.1f}°{tag}"
        if h in ("yaw", "pitch"):
            val = o.yaw if h == "yaw" else o.pitch
            return f"ROTAR {h.upper()}  {val:+.1f}°{tag}"
        if h == "scale":
            return f"ESCALAR  {o.scale:.3f}x{tag}"
        return f"{h.upper()}{tag}"
