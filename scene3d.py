"""Escena 3D + fisica simple (gravedad, piso, paredes y colisiones AABB)."""

import numpy as np

KINDS = ["cube", "sphere", "cone", "cylinder", "pyramid"]

PALETTE = [
    (232, 88, 84), (86, 196, 128), (92, 152, 246),
    (244, 202, 74), (198, 112, 232), (120, 224, 220),
]

# Limites de la "sala" (x, z) y piso en y = 0
ROOM_X = 9.0
ROOM_Z = 6.0

GRAVITY = 22.0
RESTITUTION = 0.28        # rebote
FRICTION = 0.86          # freno al tocar el piso
AIR_DRAG = 0.995
SLEEP_SPEED = 0.25       # por debajo de esto el objeto se "duerme"


class Obj3D:
    _next_id = 0

    def __init__(self, kind, pos, size, color):
        self.id = Obj3D._next_id
        Obj3D._next_id += 1
        self.kind = kind
        self.pos = np.array(pos, dtype=float)      # centro del objeto
        self.size = float(size)                    # semi-lado / radio nominal
        self.color = color
        self.vel = np.zeros(3)
        self.yaw = 0.0                             # grados, giro sobre Y
        self.pitch = 0.0                           # grados, inclinacion sobre X
        self.scale = 1.0
        self.held = False
        self.awake = True

    @property
    def r(self):
        return self.size * self.scale

    def half(self):
        r = self.r
        return np.array([r, r, r])

    def bounding_radius(self):
        return self.r * 1.75


class Scene:
    def __init__(self):
        self.objs = []
        self.selected = None    # Obj3D elegido para edicion precisa (gizmo)

    def spawn(self, kind, pos=None, color=None, size=1.0):
        idx = len(self.objs) % len(PALETTE)
        color = color or PALETTE[idx]
        if pos is None:
            pos = [np.random.uniform(-4, 4), 7.0, np.random.uniform(-2, 2)]
        o = Obj3D(kind, pos, size, color)
        self.objs.append(o)
        return o

    def clear(self):
        self.objs.clear()
        self.selected = None

    def remove_out_of_bounds(self):
        self.objs = [o for o in self.objs if o.pos[1] > -20]

    # ------------------------------------------------------------ fisica ----
    def step(self, dt, gravity_on=True):
        dt = min(dt, 1 / 30)  # estabilidad si baja el fps
        for o in self.objs:
            if o.held:
                o.awake = True
                continue
            if gravity_on:
                o.vel[1] -= GRAVITY * dt
            o.vel *= AIR_DRAG
            o.pos += o.vel * dt
            self._walls(o)

        # colisiones entre objetos (varias iteraciones = mas estable al apilar)
        for _ in range(4):
            for i in range(len(self.objs)):
                for j in range(i + 1, len(self.objs)):
                    self._resolve(self.objs[i], self.objs[j])

        for o in self.objs:
            if not o.held and np.linalg.norm(o.vel) < SLEEP_SPEED and \
                    o.pos[1] <= o.r + 0.02:
                o.vel[:] = 0.0
                o.pos[1] = o.r
                o.awake = False

    def _walls(self, o):
        r = o.r
        # piso
        if o.pos[1] < r:
            o.pos[1] = r
            if o.vel[1] < 0:
                o.vel[1] *= -RESTITUTION
                o.vel[0] *= FRICTION
                o.vel[2] *= FRICTION
        # techo
        if o.pos[1] > 14 - r:
            o.pos[1] = 14 - r
            o.vel[1] = min(o.vel[1], 0)
        # paredes x / z
        for ax, lim in ((0, ROOM_X), (2, ROOM_Z)):
            if o.pos[ax] < -lim + r:
                o.pos[ax] = -lim + r
                o.vel[ax] *= -RESTITUTION
            elif o.pos[ax] > lim - r:
                o.pos[ax] = lim - r
                o.vel[ax] *= -RESTITUTION

    def _resolve(self, a, b):
        if a.kind == "sphere" and b.kind == "sphere":
            self._resolve_spheres(a, b)
            return
        d = b.pos - a.pos
        overlap = (a.half() + b.half()) - np.abs(d)
        if np.any(overlap <= 0.0):
            return
        axis = int(np.argmin(overlap))
        sign = 1.0 if d[axis] >= 0 else -1.0
        corr = overlap[axis] * sign

        if a.held and b.held:
            return
        if a.held:
            b.pos[axis] += corr
            b.vel[axis] = a.vel[axis] + sign * abs(b.vel[axis]) * RESTITUTION
        elif b.held:
            a.pos[axis] -= corr
            a.vel[axis] = b.vel[axis] - sign * abs(a.vel[axis]) * RESTITUTION
        else:
            a.pos[axis] -= corr * 0.5
            b.pos[axis] += corr * 0.5
            va, vb = a.vel[axis], b.vel[axis]
            avg = (va + vb) * 0.5
            a.vel[axis] = avg - (avg - va) * RESTITUTION
            b.vel[axis] = avg - (avg - vb) * RESTITUTION
        a.awake = b.awake = True

    def _resolve_spheres(self, a, b):
        """Colision real por distancia de centros (no AABB) para dos esferas."""
        d = b.pos - a.pos
        dist = float(np.linalg.norm(d))
        min_dist = a.r + b.r
        if dist >= min_dist:
            return
        n = d / dist if dist > 1e-6 else np.array([1.0, 0.0, 0.0])
        overlap = min_dist - dist

        if a.held and b.held:
            return
        if a.held:
            b.pos += n * overlap
            rel = float(np.dot(b.vel - a.vel, n))
            if rel < 0:
                b.vel -= n * rel * (1 + RESTITUTION)
        elif b.held:
            a.pos -= n * overlap
            rel = float(np.dot(a.vel - b.vel, n))
            if rel < 0:
                a.vel -= n * rel * (1 + RESTITUTION)
        else:
            a.pos -= n * overlap * 0.5
            b.pos += n * overlap * 0.5
            va, vb = float(np.dot(a.vel, n)), float(np.dot(b.vel, n))
            avg = (va + vb) * 0.5
            a.vel += n * ((avg - (avg - va) * RESTITUTION) - va)
            b.vel += n * ((avg - (avg - vb) * RESTITUTION) - vb)
        a.awake = b.awake = True

    # ----------------------------------------------------------- picking ----
    def nearest_to_point(self, p, max_dist):
        best, best_d = None, max_dist
        for o in self.objs:
            dd = float(np.linalg.norm(o.pos - p))
            if dd < best_d:
                best, best_d = o, dd
        return best

    # ------------------------------------------------------------- encastre ----
    def try_snap(self, obj, extra=0.6, yaw_step=45.0):
        """Al soltar un objeto cerca de otro, lo acomoda tocando su superficie
        y alinea el yaw al multiplo mas cercano de yaw_step (encastre prolijo)."""
        best, best_d = None, None
        for o in self.objs:
            if o is obj:
                continue
            dist = float(np.linalg.norm(obj.pos - o.pos))
            if dist < obj.r + o.r + extra and (best is None or dist < best_d):
                best, best_d = o, dist

        if best is None:
            return False

        d = obj.pos - best.pos
        dist = float(np.linalg.norm(d))
        n = d / dist if dist > 1e-6 else np.array([0.0, 1.0, 0.0])
        obj.pos = best.pos + n * (obj.r + best.r)
        obj.yaw = round(obj.yaw / yaw_step) * yaw_step
        obj.vel[:] = 0.0
        obj.awake = True
        return True
