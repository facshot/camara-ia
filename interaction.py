"""Interpreta los landmarks de MediaPipe como gestos de alto nivel.

- Hand: datos utiles de una mano en un frame (pinch, span, punto de pellizco).
- HandSlot: estado persistente entre frames (pinch con histeresis, velocidad,
  objeto agarrado, hover sobre botones).
- assign_slots(): asocia las manos detectadas a 2 slots estables ('A' / 'B').
- OneEuroFilter: reduce el temblor de la mano en `HandSlot.world` sin agregar
  lag notorio (mano quieta = mas suave, mano rapida = mas responsive).
"""

import math

import numpy as np

# Umbrales de pinch como fraccion del "span" de la mano (muneca -> nudillo medio)
PINCH_ON = 0.55      # se cierra el pinch por debajo de esto
PINCH_OFF = 0.90     # se abre el pinch por encima de esto (histeresis)


def _d(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


class OneEuroFilter:
    """Filtro paso-bajo de corte adaptativo (Casiez et al. 2012): a mas
    velocidad de la senal, menos suavizado (para no sentir lag al mover
    rapido), a menos velocidad, mas suavizado (para no temblar quieto)."""

    def __init__(self, min_cutoff=1.0, beta=0.5, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x, dt):
        if self.x_prev is None or dt <= 1e-6:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            return x
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(dx_hat))
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev = x_hat, dx_hat
        return x_hat


class Hand:
    """Lectura de una mano en el frame actual. Coordenadas normalizadas [0..1]."""

    PALM_IDS = [0, 5, 9, 13, 17]

    def __init__(self, lm, label="Right"):
        self.lm = lm                       # (21, 3)
        self.label = label
        self.wrist = lm[0]
        self.thumb_tip = lm[4]
        self.index_tip = lm[8]
        self.middle_mcp = lm[9]

        self.span = max(_d(self.wrist[:2], self.middle_mcp[:2]), 1e-4)
        self.pinch = _d(self.thumb_tip[:2], self.index_tip[:2]) / self.span
        self.pinch_uv = (self.thumb_tip[:2] + self.index_tip[:2]) * 0.5
        self.palm_uv = np.mean(lm[self.PALM_IDS], axis=0)[:2]

    @property
    def uv(self):
        """Punto que controla el cursor (entre pulgar e indice)."""
        return self.pinch_uv


class HandSlot:
    """Estado que sobrevive entre frames para una mano."""

    def __init__(self, name):
        self.name = name
        self.active = False
        self.pinching = False
        self.world = np.zeros(3)
        self.prev_world = None
        self.vel = np.zeros(3)
        self.held = None            # Obj3D agarrado por esta mano
        self.grab_offset = np.zeros(3)
        self.hover_kind = None      # boton de forma bajo el cursor
        self.hover_frames = 0
        self.just_pinched = False   # flanco de subida en este frame
        self.just_released = False  # flanco de bajada en este frame
        self._filter = OneEuroFilter(min_cutoff=1.0, beta=0.5)
        self._pinch_ema = None

    def update_pinch(self, raw_pinch):
        # suavizado leve para no perder pinches por un frame de landmark ruidoso
        self._pinch_ema = raw_pinch if self._pinch_ema is None else \
            0.5 * self._pinch_ema + 0.5 * raw_pinch
        p = self._pinch_ema

        self.just_pinched = self.just_released = False
        if not self.pinching and p < PINCH_ON:
            self.pinching = True
            self.just_pinched = True
        elif self.pinching and p > PINCH_OFF:
            self.pinching = False
            self.just_released = True

    def update_world(self, world_pt, dt):
        if dt > 1e-4:
            world_pt = self._filter.filter(world_pt, dt)
        self.world = world_pt
        if self.prev_world is not None and dt > 1e-4:
            v = (world_pt - self.prev_world) / dt
            # suavizado exponencial para que el "throw" no sea ruidoso
            self.vel = 0.5 * self.vel + 0.5 * v
        self.prev_world = world_pt.copy()


def assign_slots(hands, slots, prev_uv):
    """Asocia cada Hand detectada a un slot estable segun cercania al frame previo.

    hands: list[Hand]; slots: dict[str, HandSlot]; prev_uv: dict[str, np.ndarray|None]
    Devuelve dict[str, Hand|None].
    """
    names = list(slots.keys())
    out = {n: None for n in names}
    free = set(names)

    # 1) match por cercania a la posicion previa del slot
    for hand in sorted(hands, key=lambda h: h.uv[0]):
        best, best_d = None, 0.18
        for n in free:
            if prev_uv.get(n) is None:
                continue
            dd = _d(hand.uv, prev_uv[n])
            if dd < best_d:
                best, best_d = n, dd
        if best is not None:
            out[best] = hand
            free.discard(best)

    # 2) los que quedaron sueltos van a slots libres (izq -> 'A')
    leftovers = [h for h in hands if h not in out.values()]
    leftovers.sort(key=lambda h: h.uv[0])
    for hand in leftovers:
        if not free:
            break
        n = sorted(free)[0]
        out[n] = hand
        free.discard(n)

    return out
