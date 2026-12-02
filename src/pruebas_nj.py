"""Pruebas de validación de la implementación propia de NJ (código propio).

Uso:  python src/pruebas_nj.py
Escribe el resumen en resultados/pruebas-nj.txt y termina con error si
alguna prueba falla.

Pruebas:
 1. Ejemplo de 4 taxones de los apuntes de la asignatura (resultado a mano).
 2. Ejemplo clásico de 5 taxones (a–e), matriz aditiva comprobable a mano.
 3. 300 árboles aleatorios aditivos (5–12 hojas): NJ debe recuperar la
    topología y las longitudes exactas (propiedad teórica de NJ).
 4. Invariancia ante el orden de los taxones en la matriz.
 5. Lectura/escritura Newick: el árbol escrito y releído es el mismo.
 6. Detección de matrices no válidas y tolerancia numérica.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arboles  # noqa: E402
from nj import neighbor_joining, validar_matriz, TOLERANCIA  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
salida = []


def informe(texto=""):
    print(texto)
    salida.append(texto)


def misma_arbol(adj1, adj2, tol=1e-9):
    b1, b2 = arboles.biparticiones(adj1), arboles.biparticiones(adj2)
    if set(b1) != set(b2):
        return False, float("inf")
    err = max(abs(b1[k] - b2[k]) for k in b1)
    return err <= tol, err


# ------------------------------------------------------------------ prueba 1
informe("PRUEBA 1. Ejemplo de 4 taxones de los apuntes (metodos_upgma_neighbor_joining.md)")
n1 = ["Humano", "Chimpance", "Gorila", "Orangutan"]
D1 = np.array([[0, 2, 6, 10], [2, 0, 6, 10], [6, 6, 0, 10], [10, 10, 10, 0]], float)
adj, reg = neighbor_joining(n1, D1)
p = reg[0]
assert p["r"] == [18, 18, 22, 30], p["r"]
Q = np.array([[np.inf if v is None else v for v in fila] for fila in p["Q"]])
assert Q[0, 1] == -32 and Q[0, 2] == -28 and Q[2, 3] == -32
assert p["par"] == ["Humano", "Chimpance"] and ["Gorila", "Orangutan"] in p["empates"]
assert p["ramas"] == {"Humano": 1.0, "Chimpance": 1.0}
assert p["distancias_nuevas"] == {"Gorila": 5.0, "Orangutan": 9.0}
esperado = arboles.nuevo_arbol()
for a, b, l in [("U", "Humano", 1), ("U", "Chimpance", 1), ("U", "C", 2), ("C", "Gorila", 3), ("C", "Orangutan", 7)]:
    arboles.anadir_rama(esperado, a, b, l)
ok, err = misma_arbol(adj, esperado)
assert ok, err
informe(f"  r = {p['r']}; Q(H,C) = -32, Q(H,G) = -28, Q(G,O) = -32 (empate esperado)")
informe("  Ramas H=1, C=1, interna=2, G=3, O=7: coinciden con los apuntes. OK")
informe(f"  Newick: {arboles.a_newick(adj, decimales=3)}")

# ------------------------------------------------------------------ prueba 2
informe("\nPRUEBA 2. Ejemplo clásico de 5 taxones (Saitou y Nei; matriz aditiva)")
n2 = list("abcde")
D2 = np.array([[0, 5, 9, 9, 8], [5, 0, 10, 10, 9], [9, 10, 0, 8, 7], [9, 10, 8, 0, 3], [8, 9, 7, 3, 0]], float)
adj, reg = neighbor_joining(n2, D2)
assert reg[0]["par"] == ["a", "b"] and reg[0]["Q_min"] == -50
assert reg[0]["ramas"] == {"a": 2.0, "b": 3.0}
esperado = arboles.nuevo_arbol()
for a, b, l in [("u", "a", 2), ("u", "b", 3), ("u", "v", 3), ("v", "c", 4), ("v", "w", 2), ("w", "d", 2), ("w", "e", 1)]:
    arboles.anadir_rama(esperado, a, b, l)
ok, err = misma_arbol(adj, esperado)
assert ok, err
P = arboles.distancias_patristicas(adj, n2)
assert np.allclose(P, D2)
informe("  1ª iteración: Q mínimo = -50 para (a,b); ramas a=2, b=3")
informe("  Ramas: a=2, b=3, interna u-v=3, c=4, interna v-w=2, d=2, e=1; las distancias en el árbol")
informe("  reproducen exactamente la matriz de entrada. OK")
informe(f"  Newick: {arboles.a_newick(adj, decimales=3)}")


# ------------------------------------------------------------------ prueba 3
def arbol_aleatorio(n, rng):
    """Árbol binario no enraizado aleatorio con ramas en (0.01, 1)."""
    adj = arboles.nuevo_arbol()
    hojas_ = [f"t{i}" for i in range(n)]
    arboles.anadir_rama(adj, "c", hojas_[0], rng.uniform(.01, 1))
    arboles.anadir_rama(adj, "c", hojas_[1], rng.uniform(.01, 1))
    arboles.anadir_rama(adj, "c", hojas_[2], rng.uniform(.01, 1))
    for k, h in enumerate(hojas_[3:]):
        a, b, l = rng.choice(arboles.ramas(adj))          # se subdivide una rama
        x = f"i{k}"
        del adj[a][b], adj[b][a]
        f = rng.uniform(.1, .9)
        arboles.anadir_rama(adj, a, x, l * f)
        arboles.anadir_rama(adj, x, b, l * (1 - f))
        arboles.anadir_rama(adj, x, h, rng.uniform(.01, 1))
    return adj, hojas_


informe("\nPRUEBA 3. Árboles aleatorios aditivos (reloj molecular NO respetado)")
rng = random.Random(2026)
peor = 0.0
N = 300
for _ in range(N):
    verdad, hs = arbol_aleatorio(rng.randint(5, 12), rng)
    D = arboles.distancias_patristicas(verdad, hs)
    adj, _ = neighbor_joining(hs, D)
    ok, err = misma_arbol(adj, verdad, tol=1e-8)
    assert ok, (arboles.a_newick(verdad), arboles.a_newick(adj))
    peor = max(peor, err)
informe(f"  {N}/{N} árboles recuperados con topología idéntica (Robinson-Foulds = 0)")
informe(f"  Error máximo en longitudes de rama: {peor:.2e}. OK")

# ------------------------------------------------------------------ prueba 4
informe("\nPRUEBA 4. Invariancia ante el orden de los taxones (matriz COX1)")
from nj import leer_matriz  # noqa: E402

nombres, D = leer_matriz(RAIZ / "proporcionado" / "distancias.csv")
base, _ = neighbor_joining(nombres, D)
import itertools  # noqa: E402

perms = list(itertools.permutations(range(len(nombres))))
peor = 0.0
for perm in perms:
    perm = list(perm)
    adj, _ = neighbor_joining([nombres[i] for i in perm], D[np.ix_(perm, perm)])
    ok, err = misma_arbol(adj, base, tol=1e-12)
    assert ok
    peor = max(peor, err)
informe(f"  Las {len(perms)} ordenaciones posibles dan el mismo árbol (dif. máx. {peor:.1e}). OK")

# ------------------------------------------------------------------ prueba 5
informe("\nPRUEBA 5. Escritura y relectura Newick")
releido, raiz = arboles.leer_newick(arboles.a_newick(base))
ok, err = misma_arbol(arboles.desenraizar(releido, raiz), base, tol=1e-9)
assert ok
informe(f"  Mismas biparticiones y longitudes tras escribir y releer (dif. máx. {err:.1e}). OK")

# ------------------------------------------------------------------ prueba 6
informe("\nPRUEBA 6. Detección de matrices no válidas")
casos = {
    "no cuadrada": np.zeros((3, 4)),
    "asimétrica": np.array([[0, 1, 2], [1.1, 0, 3], [2, 3, 0]]),
    "diagonal no nula": np.array([[0.1, 1, 2], [1, 0, 3], [2, 3, 0]]),
    "distancia negativa": np.array([[0, -1, 2], [-1, 0, 3], [2, 3, 0]]),
    "valor NaN": np.array([[0, np.nan, 2], [np.nan, 0, 3], [2, 3, 0]]),
}
for nombre, M in casos.items():
    try:
        validar_matriz(M)
    except ValueError as e:
        informe(f"  {nombre:<20} -> rechazada: {e}")
    else:
        raise AssertionError(f"No se detectó: {nombre}")
casi = np.array([[0, 1, 2], [1 + 1e-12, 0, 3], [2, 3, 1e-13]])
validar_matriz(casi)
informe(f"  Diferencias de 1e-12 (< tolerancia {TOLERANCIA:g}) -> aceptada y simetrizada. OK")

informe("\nTODAS LAS PRUEBAS SUPERADAS")
(RAIZ / "resultados").mkdir(exist_ok=True)
(RAIZ / "resultados" / "pruebas-nj.txt").write_text("\n".join(salida) + "\n", encoding="utf-8")
