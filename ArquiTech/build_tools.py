"""Proyeccion mano -> piso y arrastre pellizcar/mover/soltar para construir.

Mismo patron que preview-y-commit de virtual_painter.py (shape_start /
shape_preview / commit_shape), pero en 3D: en vez de un canvas 2D, la
proyeccion es un rayo de camara intersectado con el plano y=0.
"""

import numpy as np
import pyray as pr

from structure import FloorSlab, FurnitureItem, Wall, snap_xz


def ray_plane_xz(ray, plane_y=0.0):
    """Interseca un rayo con el plano horizontal y=plane_y.

    None si el rayo es paralelo al plano o la interseccion queda detras
    de la camara.
    """
    dy = ray.direction.y
    if abs(dy) < 1e-6:
        return None
    t = (plane_y - ray.position.y) / dy
    if t <= 0:
        return None
    x = ray.position.x + ray.direction.x * t
    z = ray.position.z + ray.direction.z * t
    return np.array([x, plane_y, z], dtype=float)


def uv_to_ground(uv, camera, w, h, plane_y=0.0):
    ray = pr.get_screen_to_world_ray(
        pr.Vector2(float(uv[0] * w), float(uv[1] * h)), camera)
    return ray_plane_xz(ray, plane_y)


class DrawState:
    """Arrastre en curso para colocar UN elemento (pared o piso).

    Solo una mano (owner_slot) controla el arrastre activo a la vez, para
    que la otra mano no lo interrumpa.
    """

    def __init__(self):
        self.active = False
        self.tool = None
        self.meta = None            # kind de mueble cuando tool == "furniture"
        self.owner_slot = None
        self.start_xz = None
        self.end_xz = None

    def begin(self, tool, start_xz, slot_name, meta=None):
        self.active = True
        self.tool = tool
        self.meta = meta
        self.owner_slot = slot_name
        self.start_xz = start_xz
        self.end_xz = start_xz

    def update_end(self, end_xz):
        self.end_xz = end_xz

    def cancel(self):
        self.__init__()

    def preview_obj(self):
        """Objeto temporal (Wall, FloorSlab o FurnitureItem) solo para
        dibujar el preview, nunca se agrega a la Structure real."""
        if not self.active:
            return None
        if self.tool == "wall":
            return Wall(self.start_xz, self.end_xz)
        if self.tool == "floor":
            return FloorSlab(self.start_xz, self.end_xz)
        if self.tool == "furniture" and self.meta:
            return FurnitureItem(self.meta, self.start_xz, self.end_xz)
        return None

    def commit(self, structure):
        """Confirma el elemento en la Structure real si no es degenerado."""
        if not self.active:
            return
        if self.tool == "wall":
            wall = Wall(self.start_xz, self.end_xz)
            if not wall.is_degenerate():
                structure.add_wall(wall)
        elif self.tool == "floor":
            slab = FloorSlab(self.start_xz, self.end_xz)
            if not slab.is_degenerate():
                structure.add_floor(slab)
        elif self.tool == "furniture" and self.meta:
            item = FurnitureItem(self.meta, self.start_xz, self.end_xz)
            if not item.is_degenerate():
                structure.add_furniture(item)
        self.cancel()


def handle_drawing(slots, camera, w, h, current_tool, draw_state, structure,
                    current_furniture_kind=None):
    """Ciclo por frame de pellizcar-arrastrar-soltar para cada mano activa
    que no este ocupada con un panel de UI (slot._ui_panel debe ser None,
    seteado por panel_ui antes de llamar a esta funcion)."""
    for slot in slots.values():
        if (not slot.active or getattr(slot, "_ui_panel", None) is not None or
                getattr(slot, "_held_furniture", None) is not None):
            continue

        uv = getattr(slot, "_hand_uv", None)
        if uv is None:
            continue
        ground = uv_to_ground(uv, camera, w, h)

        drawable = current_tool in ("wall", "floor") or (
            current_tool == "furniture" and current_furniture_kind)
        if slot.just_pinched and not draw_state.active and drawable:
            if ground is not None:
                xz = snap_xz(float(ground[0]), float(ground[2]))
                draw_state.begin(current_tool, xz, slot.name, meta=current_furniture_kind)

        elif slot.pinching and draw_state.active and draw_state.owner_slot == slot.name:
            if ground is not None:
                xz = snap_xz(float(ground[0]), float(ground[2]))
                draw_state.update_end(xz)

        elif slot.just_released and draw_state.active and draw_state.owner_slot == slot.name:
            draw_state.commit(structure)

    # si la mano duena del arrastre desaparecio del cuadro, se cancela sin commitear
    if draw_state.active:
        owner = slots.get(draw_state.owner_slot)
        if owner is None or not owner.active:
            draw_state.cancel()
