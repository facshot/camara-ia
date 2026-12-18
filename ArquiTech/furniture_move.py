"""Agarrar/mover un mueble ya colocado (1 mano) y escalar/rotar (2 manos).

Adapta el picking y el gesto de 2 manos de main3d.py (pick_object / TwoHand)
al modelo de ArquiTech: los muebles viven en el plano del piso (y=0), asi
que en vez de picking por rayo-esfera en 3D se usa el mismo rayo-plano ya
usado para colocarlos (build_tools.uv_to_ground), y en vez de un `scale`
multiplicador sobre una primitiva se escala la huella (min/max XZ) del
FurnitureItem directamente.
"""

import math

import numpy as np

from build_tools import uv_to_ground
from structure import snap_xz

PICK_TOLERANCE = 0.12
MIN_FOOTPRINT = 0.2
MAX_FOOTPRINT_SCALE = 4.0


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def pick_furniture(ground_xz, structure, tolerance=PICK_TOLERANCE):
    """Ultimo mueble colocado cuya huella contiene ground_xz (con margen)."""
    if ground_xz is None:
        return None
    x, z = float(ground_xz[0]), float(ground_xz[2])
    for item in reversed(structure.furniture):
        if item.contains_xz(x, z, tolerance):
            return item
    return None


class TwoHandFurniture:
    """Pellizco con las 2 manos sobre el mismo mueble = escalar + rotar,
    mismo calculo que TwoHand en main3d.py (ratio de distancia = escala,
    delta de angulo = yaw) pero en el plano XZ y aplicado a la huella."""

    def __init__(self):
        self.active = False
        self.item = None
        self.ref_dist = 1.0
        self.ref_angle = 0.0
        self.ref_w = 1.0
        self.ref_d = 1.0
        self.ref_yaw = 0.0

    def enter(self, item, a_xz, b_xz):
        d = b_xz - a_xz
        self.active = True
        self.item = item
        self.ref_dist = max(float(np.linalg.norm(d)), 1e-3)
        self.ref_angle = math.atan2(d[1], d[0])
        self.ref_w, self.ref_d = item.size_xz
        self.ref_yaw = item.yaw

    def update(self, a_xz, b_xz):
        item = self.item
        d = b_xz - a_xz
        cur = max(float(np.linalg.norm(d)), 1e-3)
        ang = math.atan2(d[1], d[0])

        factor = clamp(cur / self.ref_dist, 0.2, 6.0)
        new_w = clamp(self.ref_w * factor, MIN_FOOTPRINT, self.ref_w * MAX_FOOTPRINT_SCALE)
        new_d = clamp(self.ref_d * factor, MIN_FOOTPRINT, self.ref_d * MAX_FOOTPRINT_SCALE)
        item.yaw = self.ref_yaw + math.degrees(self.ref_angle - ang)

        mid = (a_xz + b_xz) * 0.5
        item.set_center_and_size(float(mid[0]), float(mid[1]), new_w, new_d)

    def exit(self):
        self.active = False
        self.item = None


def handle_furniture_manipulation(slots, camera, w, h, structure, two_furniture):
    """Un frame de logica de agarrar/mover/escalar-rotar muebles.

    Debe llamarse DESPUES de resolver la prioridad de paneles (slot._ui_panel
    ya seteado) y ANTES de build_tools.handle_drawing, para que una mano que
    agarra un mueble existente no dispare ademas una colocacion nueva.
    """
    ground_by_slot = {}
    for slot in slots.values():
        if not slot.active or getattr(slot, "_ui_panel", None) is not None:
            slot._held_furniture = None
            continue

        uv = getattr(slot, "_hand_uv", None)
        ground = uv_to_ground(uv, camera, w, h) if uv is not None else None
        ground_by_slot[slot.name] = ground

        if slot.just_pinched:
            item = pick_furniture(ground, structure)
            slot._held_furniture = item
            slot._grab_offset = None
            if item is not None and ground is not None:
                cx, cz = item.center_xz
                slot._grab_offset = (cx - float(ground[0]), cz - float(ground[2]))

        if slot.just_released:
            slot._held_furniture = None

    a, b = slots.get("A"), slots.get("B")
    both_same = (a is not None and b is not None and a.active and b.active and
                 a.pinching and b.pinching and
                 getattr(a, "_held_furniture", None) is not None and
                 a._held_furniture is getattr(b, "_held_furniture", None))

    if both_same and not two_furniture.active:
        ga, gb = ground_by_slot.get("A"), ground_by_slot.get("B")
        if ga is not None and gb is not None:
            two_furniture.enter(a._held_furniture,
                                 np.array([ga[0], ga[2]]), np.array([gb[0], gb[2]]))
    elif two_furniture.active and both_same:
        ga, gb = ground_by_slot.get("A"), ground_by_slot.get("B")
        if ga is not None and gb is not None:
            two_furniture.update(np.array([ga[0], ga[2]]), np.array([gb[0], gb[2]]))
    elif two_furniture.active and not both_same:
        two_furniture.exit()

    # movimiento con 1 mano (si esa mano no esta en el gesto de 2 manos)
    for slot in slots.values():
        item = getattr(slot, "_held_furniture", None)
        if item is None or not slot.pinching:
            continue
        if two_furniture.active and two_furniture.item is item:
            continue
        ground = ground_by_slot.get(slot.name)
        offset = getattr(slot, "_grab_offset", None)
        if ground is None or offset is None:
            continue
        cx, cz = snap_xz(float(ground[0]) + offset[0], float(ground[2]) + offset[1])
        item.set_center(cx, cz)
