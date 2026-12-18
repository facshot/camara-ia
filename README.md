# Camara IA - Manos + Vision por Computadora

Tres apps que usan la webcam y detectan la mano con **MediaPipe** (21 landmarks):

| App | Archivo | Que hace |
|---|---|---|
| **Pintor Virtual** (2D) | `virtual_painter.py` | Dibujar en el aire con el dedo, colores, goma, formas 2D |
| **AR Sculptor** (3D) | `main3d.py` | Agarrar, mover, escalar, rotar y empujar objetos 3D con las manos |
| **ArquiTech** (3D) | `ArquiTech/main_arq.py` | Disenar la estructura de una habitacion (paredes, piso) por gestos, sin teclado ni mouse |

Requiere **mediapipe >= 1.0** (Tasks API `HandLandmarker`). El modelo
`hand_landmarker.task` se descarga solo la primera vez.

## Instalacion

```powershell
python -m pip install -r requirements.txt
```

## Accesos directos (Escritorio)

- **Pintor Virtual** -> `Pintor Virtual.bat`
- **AR Sculptor 3D** -> `AR Sculptor 3D.bat`
- **ArquiTech** -> `ArquiTech.bat`

---

## Pintor Virtual (2D)

```powershell
python virtual_painter.py
```

| Gesto | Accion |
|---|---|
| Solo indice arriba | Dibujar / arrastrar una forma |
| Indice + medio arriba | Modo seleccion (tocas la barra de arriba) |
| Mano abierta (5 dedos) | Limpiar todo |

Barra superior: Rojo, Verde, Azul, Amarillo, Goma, Linea, Rectangulo, Circulo.
Teclas: `q` salir · `c` limpiar · `s` guardar (`dibujo_XXXX.png`).

---

## AR Sculptor (3D)

```powershell
python main3d.py
```

La webcam va de fondo y los objetos 3D se dibujan encima (una sola ventana).

| Gesto | Accion |
|---|---|
| **Pinch** (pulgar + indice juntos) cerca de un objeto | Agarrar |
| Mover la mano mientras pinchas | Mover en X / Y |
| Acercar / alejar la mano de la camara | Mover en Z (profundidad) |
| Soltar el pinch | Lanzar (mantiene la velocidad) |
| **Pinch con las 2 manos** sobre un objeto | Separar/juntar = escalar · girar = rotar (yaw) · subir una mano = inclinar (pitch) |
| Mano abierta tocando un objeto | Empujar (con fisica: gravedad + colisiones) |
| Cursor (sin pinch) sobre un boton de arriba | Crear esa forma |
| Soltar un objeto cerca de otro | Encastre: se acomoda tocando la superficie del otro y alinea el giro a 45° |

Teclas: `1-5` crear forma · `X` borrar objeto agarrado · `R` limpiar · `G` gravedad on/off · `H` ayuda · `Q` salir.

### Como funciona el 3D

- **`main3d.py`** usa [raylib](https://www.raylib.com/) (`pyray`) para el render 3D.
  Cada frame sube la imagen de la webcam a una textura de fondo y dibuja la
  escena 3D arriba.
- El "punto 3D" de cada mano sale de: posicion del pinch en pantalla (X/Y) +
  tamano aparente de la mano (muneca -> nudillo) como proxy de profundidad (Z).
- **`interaction.py`** convierte landmarks en gestos: pinch con histeresis
  (`PINCH_ON` / `PINCH_OFF`), velocidad de la mano, asignacion estable de las
  2 manos a los slots `A` / `B`.
- **`scene3d.py`** es la fisica: gravedad, piso, paredes y colisiones AABB
  entre objetos (varias iteraciones para poder apilar).

---

## ArquiTech (3D) - diseno arquitectonico por gestos

```powershell
python ArquiTech/main_arq.py
```

Etapa 1: levantar la estructura (paredes + piso) de una habitacion. Etapa 2
(parcial): colocar muebles reales del pack **Furniture Kit** de
[Kenney](https://kenney.nl/assets/furniture-kit) (CC0, `ArquiTech/assets/furniture/models/*.glb`)
dentro de esa estructura. Modo "plano/CAD": nada de gravedad ni fisica, lo
que se coloca queda fijo donde se solto. Todo se controla por gestos, sin
teclado ni mouse (salvo `Q` como salida de emergencia mientras se prueba).

| Gesto | Accion |
|---|---|
| Pellizcar y arrastrar sobre el piso, con "Pared"/"Piso" o un mueble activo | Dibuja/coloca el elemento (preview fantasma que define el tamano, se confirma al soltar, se snapea a una grilla de 0.5 m) |
| Pellizcar un mueble ya colocado | Agarrarlo y moverlo (prioridad sobre empezar una colocacion nueva) |
| Pellizcar el mismo mueble con las 2 manos | Escalar (separar/juntar) y rotar (girar la linea entre las manos) |
| Pellizcar la cabecera de un panel | Mover ese panel por la pantalla |
| Dejar el cursor (sin pellizcar) sobre un boton del panel | Elegir esa accion (Pared, Piso, Deshacer, Limpiar, Salir; o en "Muebles": categoria -> mueble -> Volver) |

Tecla `Q`: salida de emergencia. Self-test headless:
`ARQ_SELFTEST=90 python ArquiTech/main_arq.py`.

Catalogo curado en `ArquiTech/furniture_catalog.py` (subconjunto de las 140
piezas del pack): Living/Comedor, Dormitorio, Cocina y Bano, Decoracion.
Agregar mas piezas es sumar una tupla `(label, kind)` a la categoria que
corresponda (el archivo del modelo es siempre `<kind>.glb`).

El picking y el gesto de 2 manos de `main3d.py` (`pick_object`/`TwoHand`)
estan adaptados en `ArquiTech/furniture_move.py` a huellas en el piso
(rayo-plano en vez de rayo-esfera, escala de la huella en vez de un
`scale` sobre una primitiva) -- ver esa seccion de "Archivos" mas abajo.

## Archivos

- `hand_detector.py` - wrapper de MediaPipe (`HandDetector`), 2D y 3D
- `virtual_painter.py` - app 2D
- `interaction.py` - gestos de alto nivel para el 3D
- `scene3d.py` - objetos 3D + fisica
- `main3d.py` - app 3D
- `hand_landmarker.task` - modelo (auto-descarga)
- `ArquiTech/main_arq.py` - app ArquiTech (reusa `hand_detector.py` e `interaction.py`)
- `ArquiTech/structure.py` - datos: `Wall`, `FloorSlab`, `FurnitureItem`, `Structure` (snap a grilla, undo)
- `ArquiTech/build_tools.py` - proyeccion rayo-piso + arrastre pellizcar/soltar
- `ArquiTech/panel_ui.py` - panel de herramientas movible con hover-dwell (soporta sub-menus)
- `ArquiTech/furniture_catalog.py` - catalogo curado de muebles por categoria
- `ArquiTech/furniture_move.py` - agarrar/mover (1 mano) y escalar/rotar (2 manos) un mueble ya colocado
- `ArquiTech/assets/furniture/models/*.glb` - 140 modelos del pack Kenney (CC0)

## Ajustes rapidos

- Pinch muy sensible / poco sensible -> `PINCH_ON` y `PINCH_OFF` en `interaction.py`
- Rango de profundidad -> `uv_span_to_world()` en `main3d.py`
- Gravedad / rebote / friccion -> constantes arriba de `scene3d.py`
- Va lento -> baja `DET_W, DET_H` en `main3d.py` (deteccion) o `W, H` (ventana)
