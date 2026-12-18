"""Catalogo curado de muebles (subconjunto del pack "Furniture Kit" de
Kenney, CC0, en ArquiTech/assets/furniture/models/*.glb).

El pack completo tiene 140 piezas; esta es una seleccion inicial por
categoria. Agregar mas es solo sumar una tupla (label, kind) a la lista de
la categoria que corresponda -- el nombre de archivo del modelo es siempre
"<kind>.glb" en la carpeta de modelos.
"""

CATEGORY_LABELS = {
    "living": "Living/Comedor",
    "dormitorio": "Dormitorio",
    "cocina_bano": "Cocina y Bano",
    "decoracion": "Decoracion",
}

FURNITURE_CATEGORIES = {
    "living": [
        ("Silla", "chair"),
        ("Mesa", "table"),
        ("Sofa", "loungeSofa"),
        ("Mesa de cafe", "tableCoffee"),
        ("Estanteria", "bookcaseClosed"),
        ("TV", "televisionModern"),
    ],
    "dormitorio": [
        ("Cama simple", "bedSingle"),
        ("Cama doble", "bedDouble"),
        ("Mesa de luz", "sideTable"),
        ("Ropero", "cabinetBed"),
    ],
    "cocina_bano": [
        ("Heladera", "kitchenFridge"),
        ("Cocina", "kitchenStove"),
        ("Alacena", "kitchenCabinet"),
        ("Inodoro", "toilet"),
        ("Banera", "bathtub"),
        ("Bacha", "bathroomSink"),
    ],
    "decoracion": [
        ("Planta", "pottedPlant"),
        ("Alfombra", "rugRectangle"),
        ("Lampara", "lampRoundFloor"),
    ],
}


def filename_for(kind):
    return f"{kind}.glb"


def all_kinds():
    """Itera (kind, label) de todas las categorias, para precargar modelos."""
    for items in FURNITURE_CATEGORIES.values():
        for label, kind in items:
            yield kind, label
