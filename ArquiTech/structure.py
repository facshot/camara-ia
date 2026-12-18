"""Datos de la estructura arquitectonica: paredes y piso.

Clases de datos puras (sin logica de render ni de gestos) para que a futuro
sea trivial serializarlas a JSON. El modo es "plano/CAD": no hay gravedad ni
colision fisica, lo que se coloca queda fijo donde se solto.
"""

import itertools
import math

import numpy as np

GRID_SIZE = 0.5

WALL_HEIGHT_DEFAULT = 2.5
WALL_THICK_DEFAULT = 0.15
WALL_COLOR = (214, 201, 178)
FLOOR_COLOR = (150, 150, 162)


def snap(v, size=GRID_SIZE):
    return round(v / size) * size


def snap_xz(x, z, size=GRID_SIZE):
    return snap(x, size), snap(z, size)


class Wall:
    _ids = itertools.count()

    def __init__(self, start_xz, end_xz, height=WALL_HEIGHT_DEFAULT,
                 thickness=WALL_THICK_DEFAULT, color=WALL_COLOR):
        self.id = next(Wall._ids)
        self.start = np.array(start_xz, dtype=float)   # (x, z)
        self.end = np.array(end_xz, dtype=float)
        self.height = float(height)
        self.thickness = float(thickness)
        self.color = color

    @property
    def length(self):
        return float(np.linalg.norm(self.end - self.start))

    @property
    def center(self):
        return (self.start + self.end) * 0.5

    @property
    def angle_deg(self):
        d = self.end - self.start
        return math.degrees(math.atan2(d[1], d[0]))

    def is_degenerate(self, min_len=GRID_SIZE):
        return self.length < min_len


class FloorSlab:
    """Pano rectangular de piso, definido por 2 esquinas opuestas en XZ."""

    _ids = itertools.count()

    def __init__(self, corner_a, corner_b, color=FLOOR_COLOR, y=0.0):
        self.id = next(FloorSlab._ids)
        self.min_x, self.max_x, self.min_z, self.max_z = _rect_from_corners(
            corner_a, corner_b)
        self.color = color
        self.y = float(y)

    @property
    def center(self):
        return np.array([(self.min_x + self.max_x) * 0.5, self.y,
                          (self.min_z + self.max_z) * 0.5])

    @property
    def size_xz(self):
        return self.max_x - self.min_x, self.max_z - self.min_z

    def is_degenerate(self, min_area=GRID_SIZE ** 2):
        w, d = self.size_xz
        return w * d < min_area


def _rect_from_corners(corner_a, corner_b):
    ax, az = corner_a
    bx, bz = corner_b
    return min(ax, bx), max(ax, bx), min(az, bz), max(az, bz)


class FurnitureItem:
    """Un mueble colocado por arrastre (define su huella en XZ), igual
    mecanismo que FloorSlab pero con `kind` (que modelo .glb usar) y `yaw`."""

    _ids = itertools.count()

    def __init__(self, kind, corner_a, corner_b, yaw=0.0):
        self.id = next(FurnitureItem._ids)
        self.kind = kind
        self.min_x, self.max_x, self.min_z, self.max_z = _rect_from_corners(
            corner_a, corner_b)
        self.yaw = float(yaw)

    @property
    def center(self):
        return np.array([(self.min_x + self.max_x) * 0.5, 0.0,
                          (self.min_z + self.max_z) * 0.5])

    @property
    def size_xz(self):
        return self.max_x - self.min_x, self.max_z - self.min_z

    @property
    def center_xz(self):
        return (self.min_x + self.max_x) * 0.5, (self.min_z + self.max_z) * 0.5

    def is_degenerate(self, min_area=0.04):
        w, d = self.size_xz
        return w * d < min_area

    def set_center(self, cx, cz):
        """Reubica el mueble manteniendo su tamano actual (usado al moverlo
        agarrado con una mano)."""
        w, d = self.size_xz
        self.min_x, self.max_x = cx - w * 0.5, cx + w * 0.5
        self.min_z, self.max_z = cz - d * 0.5, cz + d * 0.5

    def set_center_and_size(self, cx, cz, w, d):
        """Reubica y redimensiona (usado al escalar con las 2 manos)."""
        self.min_x, self.max_x = cx - w * 0.5, cx + w * 0.5
        self.min_z, self.max_z = cz - d * 0.5, cz + d * 0.5

    def contains_xz(self, x, z, tolerance=0.0):
        return (self.min_x - tolerance <= x <= self.max_x + tolerance and
                self.min_z - tolerance <= z <= self.max_z + tolerance)


class Structure:
    """Contenedor de la escena arquitectonica.

    `furniture` queda vacia en la etapa 1, preparada para la etapa 2 (meter
    objetos genericos dentro de la estructura) sin tener que tocar undo/clear.
    """

    def __init__(self):
        self.walls = []
        self.floor_slabs = []
        self.furniture = []
        self._undo_stack = []

    def add_wall(self, wall):
        self.walls.append(wall)
        self._undo_stack.append(("wall", wall))

    def add_floor(self, slab):
        self.floor_slabs.append(slab)
        self._undo_stack.append(("floor", slab))

    def add_furniture(self, item):
        self.furniture.append(item)
        self._undo_stack.append(("furniture", item))

    def undo(self):
        if not self._undo_stack:
            return
        kind, item = self._undo_stack.pop()
        {"wall": self.walls, "floor": self.floor_slabs,
         "furniture": self.furniture}[kind].remove(item)

    def clear(self):
        self.walls.clear()
        self.floor_slabs.clear()
        self.furniture.clear()
        self._undo_stack.clear()
