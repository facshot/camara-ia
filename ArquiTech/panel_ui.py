"""Panel de herramientas flotante: se agarra de la cabecera con un pellizco
para moverlo, y sus botones se eligen por hover-dwell (mismo mecanismo que
HOVER_NEEDED/handle_buttons en main3d.py: quedarse encima sin pinchar)."""

import pyray as pr

HOVER_NEEDED = 14
HEADER_H = 32
GAP_TOP = 10
BTN_H, BTN_GAP = 40, 8
BTN_MARGIN = 8


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _point_in_rect(px, py, rect):
    return rect.x <= px <= rect.x + rect.width and rect.y <= py <= rect.y + rect.height


class PanelButton:
    def __init__(self, label, kind, rect_local):
        self.label = label
        self.kind = kind
        self.rect_local = rect_local


class Panel:
    def __init__(self, name, x, y, width, button_defs):
        self.name = name
        self.x, self.y, self.width = float(x), float(y), float(width)
        self.buttons = []
        self.hover_kind = {}
        self.hover_frames = {}
        self.set_buttons(button_defs)

        self.dragging = False
        self.drag_owner = None
        self.drag_offset = (0.0, 0.0)

    def header_rect(self):
        return pr.Rectangle(self.x, self.y, self.width, HEADER_H)

    def contains(self, px, py):
        return (self.x <= px <= self.x + self.width and
                self.y <= py <= self.y + self.height)

    def header_contains(self, px, py):
        return _point_in_rect(px, py, self.header_rect())

    def set_buttons(self, button_defs):
        """Reemplaza los botones (para navegar categoria -> items -> volver,
        sin perder posicion/estado de arrastre del panel)."""
        self.buttons = []
        for i, (label, kind) in enumerate(button_defs):
            ry = HEADER_H + GAP_TOP + i * (BTN_H + BTN_GAP)
            rect = pr.Rectangle(BTN_MARGIN, ry, self.width - 2 * BTN_MARGIN, BTN_H)
            self.buttons.append(PanelButton(label, kind, rect))
        self.height = HEADER_H + GAP_TOP + len(button_defs) * (BTN_H + BTN_GAP)
        self.hover_kind.clear()
        self.hover_frames.clear()

    def try_begin_drag(self, slot_name, px, py):
        if not self.dragging and self.header_contains(px, py):
            self.dragging = True
            self.drag_owner = slot_name
            self.drag_offset = (px - self.x, py - self.y)

    def update_drag(self, slot_name, px, py, screen_w, screen_h):
        if self.dragging and self.drag_owner == slot_name:
            self.x = clamp(px - self.drag_offset[0], 0, screen_w - self.width)
            self.y = clamp(py - self.drag_offset[1], 0, screen_h - self.height)

    def end_drag(self, slot_name):
        if self.dragging and self.drag_owner == slot_name:
            self.dragging = False
            self.drag_owner = None

    def button_screen_rect(self, btn):
        r = btn.rect_local
        return pr.Rectangle(self.x + r.x, self.y + r.y, r.width, r.height)

    def update_hover(self, slot_name, px, py, pinching):
        """Devuelve el kind del boton disparado en este frame, o None.

        Solo cuenta dwell cuando la mano no esta pinchando: pinch (arrastre
        de panel / dibujo) y "cursor suelto sobre boton" son mutuamente
        excluyentes, no compiten entre si.
        """
        if pinching or self.dragging:
            self.hover_kind[slot_name] = None
            self.hover_frames[slot_name] = 0
            return None

        found = None
        for btn in self.buttons:
            if _point_in_rect(px, py, self.button_screen_rect(btn)):
                found = btn.kind
                break

        if found and found == self.hover_kind.get(slot_name):
            self.hover_frames[slot_name] = self.hover_frames.get(slot_name, 0) + 1
            if self.hover_frames[slot_name] >= HOVER_NEEDED:
                self.hover_frames[slot_name] = 0
                return found
        else:
            self.hover_kind[slot_name] = found
            self.hover_frames[slot_name] = 0
        return None

    def hover_progress(self, kind):
        return max((f for name, f in self.hover_frames.items()
                    if self.hover_kind.get(name) == kind), default=0)

    def draw(self, active_kind=None):
        """active_kind: el 'kind' exacto del boton actualmente elegido (p.ej.
        'tool:wall' o 'furniture:chair'), para resaltarlo. None = nada activo."""
        pr.draw_rectangle_rec(self.header_rect(), pr.Color(40, 44, 64, 230))
        pr.draw_text(self.name, int(self.x + 10), int(self.y + 7), 18, pr.WHITE)
        pr.draw_rectangle_lines_ex(self.header_rect(), 2, pr.Color(200, 210, 240, 220))

        for btn in self.buttons:
            rect = self.button_screen_rect(btn)
            is_active = active_kind is not None and btn.kind == active_kind
            hovered = any(k == btn.kind for k in self.hover_kind.values())
            if is_active:
                bg = pr.Color(90, 170, 90, 220)
            elif hovered:
                bg = pr.Color(60, 90, 200, 200)
            else:
                bg = pr.Color(20, 24, 40, 200)
            pr.draw_rectangle_rec(rect, bg)
            pr.draw_rectangle_lines_ex(rect, 2, pr.Color(200, 210, 240, 220))

            prog = self.hover_progress(btn.kind)
            if prog:
                bar_w = int(rect.width * prog / HOVER_NEEDED)
                pr.draw_rectangle(int(rect.x), int(rect.y + rect.height - 5),
                                   bar_w, 5, pr.Color(255, 230, 90, 255))

            tw = pr.measure_text(btn.label, 20)
            pr.draw_text(btn.label, int(rect.x + (rect.width - tw) / 2),
                         int(rect.y + rect.height / 2 - 10), 20, pr.WHITE)
