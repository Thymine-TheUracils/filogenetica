"""Utilidades propias para trabajar con árboles (código propio).

Un árbol se representa como un diccionario de adyacencia no dirigido:
    adj[nodo][vecino] = longitud de la rama
Las hojas son los nodos de grado 1; los nodos internos tienen nombres
generados (U1, U2, ...). Esta representación no tiene raíz: la raíz solo
aparece al escribir el árbol en Newick o al dibujarlo.

Solo se usan la biblioteca estándar, numpy y matplotlib.
"""
from __future__ import annotations

import math
import re
from itertools import count

import numpy as np


# ---------------------------------------------------------------- estructura
def nuevo_arbol():
    return {}


def anadir_rama(adj, a, b, longitud):
    adj.setdefault(a, {})[b] = float(longitud)
    adj.setdefault(b, {})[a] = float(longitud)


def hojas(adj):
    return sorted(n for n, v in adj.items() if len(v) == 1)


def nodos_internos(adj):
    return [n for n, v in adj.items() if len(v) > 1]


def ramas(adj):
    """Lista de ramas (a, b, longitud) sin duplicados."""
    vistas, salida = set(), []
    for a, vecinos in adj.items():
        for b, l in vecinos.items():
            clave = frozenset((a, b))
            if clave not in vistas:
                vistas.add(clave)
                salida.append((a, b, l))
    return salida


# ------------------------------------------------------------------- Newick
def _newick_subarbol(adj, nodo, padre, dec):
    hijos = [h for h in adj[nodo] if h != padre]
    if not hijos:
        return nodo
    partes = [f"{_newick_subarbol(adj, h, nodo, dec)}:{adj[nodo][h]:.{dec}f}" for h in hijos]
    return "(" + ",".join(partes) + ")"


def a_newick(adj, raiz=None, decimales=9):
    """Escribe el árbol en Newick empezando por el nodo `raiz`.

    Si no se indica, se usa el primer nodo interno de grado >= 3 (árbol no
    enraizado: la trifurcación inicial indica que no hay raíz real).
    """
    if raiz is None:
        candidatos = [n for n in nodos_internos(adj) if len(adj[n]) >= 3]
        raiz = candidatos[-1] if candidatos else nodos_internos(adj)[0]
    return _newick_subarbol(adj, raiz, None, decimales) + ";"


def leer_newick(texto):
    """Analizador Newick mínimo (nombres, longitudes, anidamiento).

    Devuelve (adj, raiz). Los nodos internos sin nombre reciben nombres
    'N1', 'N2', ... Las longitudes ausentes se toman como 0.
    """
    texto = texto.strip()
    if not texto.endswith(";"):
        raise ValueError("El Newick debe terminar en ';'")
    tokens = re.findall(r"\(|\)|,|:|;|'[^']*'|[^(),:;\s]+", texto)
    contador = count(1)
    adj = {}
    raiz = None
    i = 0

    def nuevo_interno():
        return f"N{next(contador)}"

    # Algoritmo: cada '(' abre un nodo interno; cada nombre crea una hoja.
    padres = []
    ultimo = None
    while i < len(tokens):
        t = tokens[i]
        if t == "(":
            n = nuevo_interno()
            adj.setdefault(n, {})
            if padres:
                anadir_rama(adj, padres[-1], n, 0.0)
            padres.append(n)
            ultimo = None
        elif t == ",":
            ultimo = None
        elif t == ")":
            ultimo = padres.pop()
            # posible etiqueta del nodo interno: se ignora (soportes, nombres)
            if i + 1 < len(tokens) and tokens[i + 1] not in "(),:;":
                i += 1
        elif t == ":":
            longitud = float(tokens[i + 1])
            i += 1
            if padres:
                adj[padres[-1]][ultimo] = longitud
                adj[ultimo][padres[-1]] = longitud
        elif t == ";":
            raiz = ultimo
            break
        else:
            nombre = t.strip("'")
            adj.setdefault(nombre, {})
            if padres:
                anadir_rama(adj, padres[-1], nombre, 0.0)
            ultimo = nombre
        i += 1
    if raiz is None:
        raise ValueError("Newick mal formado")
    return adj, raiz


def enraizar_en_rama(adj, hoja, fraccion=0.5, nombre="RAIZ"):
    """Devuelve una copia con una raíz insertada en la rama de `hoja`.

    La raíz se coloca a `fraccion` de la longitud de la rama, medida desde la
    hoja (0.5 = punto medio). Es solo una convención para representar el
    árbol enraizado con un grupo externo: no cambia la topología ni la suma
    de longitudes.
    """
    adj = {n: dict(v) for n, v in adj.items()}
    (vecino, l), = adj[hoja].items()
    del adj[hoja][vecino], adj[vecino][hoja]
    anadir_rama(adj, nombre, hoja, l * fraccion)
    anadir_rama(adj, nombre, vecino, l * (1 - fraccion))
    return adj, nombre


def desenraizar(adj, raiz):
    """Si la raíz tiene grado 2, la elimina fusionando sus dos ramas.

    Un árbol enraizado y su versión no enraizada comparten todas las
    biparticiones; esta operación permite compararlos.
    """
    adj = {n: dict(v) for n, v in adj.items()}
    if len(adj[raiz]) == 2:
        (a, la), (b, lb) = adj[raiz].items()
        del adj[a][raiz], adj[b][raiz], adj[raiz]
        anadir_rama(adj, a, b, la + lb)
    return adj


# ------------------------------------------------------ biparticiones y RF
def _hojas_lado(adj, desde, hacia):
    """Hojas alcanzables desde `hacia` sin volver por `desde`."""
    pila, vistos, salida = [hacia], {desde, hacia}, set()
    while pila:
        n = pila.pop()
        if len(adj[n]) == 1:
            salida.add(n)
        for v in adj[n]:
            if v not in vistos:
                vistos.add(v)
                pila.append(v)
    return frozenset(salida)


def biparticiones(adj, incluir_terminales=True):
    """Diccionario {bipartición: longitud de rama}.

    Cada rama separa las hojas en dos grupos. Para que la clave no dependa
    de la orientación se guarda el lado que NO contiene la primera hoja en
    orden alfabético. Esto identifica cada rama independientemente de cómo
    esté escrito el Newick o de dónde esté la raíz.
    """
    todas = frozenset(hojas(adj))
    ref = min(todas)
    salida = {}
    for a, b, l in ramas(adj):
        lado = _hojas_lado(adj, a, b)
        if ref in lado:
            lado = todas - lado
        es_terminal = len(lado) == 1 or len(lado) == len(todas) - 1
        if es_terminal and not incluir_terminales:
            continue
        salida[lado] = salida.get(lado, 0.0) + l
    return salida


def robinson_foulds(adj1, adj2):
    s1 = set(biparticiones(adj1, incluir_terminales=False))
    s2 = set(biparticiones(adj2, incluir_terminales=False))
    return len(s1 ^ s2), s1, s2


def distancias_patristicas(adj, nombres):
    """Matriz de distancias a lo largo del árbol entre las hojas indicadas."""
    idx = {n: i for i, n in enumerate(nombres)}
    m = np.zeros((len(nombres), len(nombres)))
    for origen in nombres:
        dist = {origen: 0.0}
        pila = [origen]
        while pila:
            n = pila.pop()
            for v, l in adj[n].items():
                if v not in dist:
                    dist[v] = dist[n] + l
                    pila.append(v)
        for destino in nombres:
            m[idx[origen], idx[destino]] = dist[destino]
    return m


def distancias_a_raiz(adj, raiz):
    dist = {raiz: 0.0}
    pila = [raiz]
    while pila:
        n = pila.pop()
        for v, l in adj[n].items():
            if v not in dist:
                dist[v] = dist[n] + l
                pila.append(v)
    return {h: dist[h] for h in hojas(adj)}


def formato_biparticion(lado, todas, etiqueta=lambda x: x):
    a = sorted(etiqueta(x) for x in lado)
    b = sorted(etiqueta(x) for x in set(todas) - set(lado))
    return "{" + ", ".join(a) + "} | {" + ", ".join(b) + "}"


# ------------------------------------------------------------------ dibujo
def dibujar_no_enraizado(adj, ax, etiqueta=lambda x: x, titulo=None):
    """Representación radial de ángulos iguales (equal-angle, Felsenstein).

    Cada hoja recibe un sector angular del mismo tamaño; cada subárbol ocupa
    la suma de los sectores de sus hojas y sus ramas se dibujan en la
    bisectriz de su sector, con longitud proporcional a la de la rama.
    """
    centro = [n for n in nodos_internos(adj) if len(adj[n]) >= 3]
    centro = centro[-1] if centro else nodos_internos(adj)[0]
    total = len(hojas(adj))
    pos = {centro: (0.0, 0.0)}

    def n_hojas(nodo, padre):
        hijos = [h for h in adj[nodo] if h != padre]
        return 1 if not hijos else sum(n_hojas(h, nodo) for h in hijos)

    def colocar(nodo, padre, inicio, ancho):
        x0, y0 = pos[nodo]
        ang = inicio
        for h in [v for v in adj[nodo] if v != padre]:
            w = ancho * n_hojas(h, nodo) / (total if padre is None else n_hojas(nodo, padre))
            medio = ang + w / 2
            l = adj[nodo][h]
            pos[h] = (x0 + l * math.cos(medio), y0 + l * math.sin(medio))
            ax.plot([x0, pos[h][0]], [y0, pos[h][1]], color="black", lw=1.6)
            if len(adj[h]) == 1:
                ha = "left" if math.cos(medio) >= 0 else "right"
                ax.text(pos[h][0], pos[h][1], "  " + etiqueta(h) + "  ", ha=ha, va="center", fontsize=10)
            colocar(h, nodo, ang, w)
            ang += w

    colocar(centro, None, 0.0, 2 * math.pi)
    ax.set_aspect("equal")
    ax.axis("off")
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    margen = 0.45 * max(max(xs) - min(xs), max(ys) - min(ys))
    ax.set_xlim(min(xs) - margen, max(xs) + margen)
    ax.set_ylim(min(ys) - 0.15 * margen, max(ys) + 0.15 * margen)
    if titulo:
        ax.set_title(titulo, fontsize=11)
    return pos


def dibujar_filograma(adj, raiz, ax, etiqueta=lambda x: x, titulo=None, orden=None):
    """Filograma rectangular dibujado desde `raiz` (eje x = distancia)."""
    profundidad = {raiz: 0.0}
    y = {}
    hojas_orden = []

    def recorrer(nodo, padre):
        hijos = [h for h in adj[nodo] if h != padre]
        if orden:
            hijos.sort(key=lambda h: min(orden.index(x) for x in _hojas_lado(adj, nodo, h)))
        for h in hijos:
            profundidad[h] = profundidad[nodo] + adj[nodo][h]
            recorrer(h, nodo)
        if not hijos:
            hojas_orden.append(nodo)
            y[nodo] = len(hojas_orden) - 1
        else:
            y[nodo] = sum(y[h] for h in hijos) / len(hijos)
            ys = [y[h] for h in hijos]
            ax.plot([profundidad[nodo]] * 2, [min(ys), max(ys)], color="black", lw=1.6)
            for h in hijos:
                ax.plot([profundidad[nodo], profundidad[h]], [y[h], y[h]], color="black", lw=1.6)

    recorrer(raiz, None)
    for h in hojas_orden:
        ax.text(profundidad[h], y[h], "  " + etiqueta(h), va="center", fontsize=10)
    ax.set_ylim(len(hojas_orden) - 0.4, -0.6)
    ax.set_xlim(-0.003, max(profundidad.values()) * 1.35)
    ax.set_yticks([])
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.set_xlabel("distancia p (sustituciones observadas por sitio)")
    if titulo:
        ax.set_title(titulo, fontsize=11)
