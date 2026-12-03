"""Comparación UPGMA (script proporcionado) frente a NJ (implementación propia).

Uso:  python src/comparar_upgma.py
Requiere haber ejecutado antes src/nj.py. Solo usa numpy y matplotlib.

1. COX1: compara el árbol de proporcionado/arbol-upgma.nwk con
   resultados/arbol-nj.nwk usando las mismas distancias p:
   biparticiones (topología no enraizada), distancia de Robinson-Foulds,
   longitudes de rama, distancias raíz-hoja y ajuste a la matriz.
2. Ejemplo sintético sin reloj molecular en el que ambos métodos difieren.
   Para él se usa una UPGMA mínima escrita aquí (código propio), porque
   procesar_datos.py no expone su UPGMA como función reutilizable.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arboles  # noqa: E402
from nj import leer_matriz, neighbor_joining  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
CORTO = {"Homo_sapiens": "Humano", "Pan_troglodytes": "Chimpancé", "Gorilla_gorilla": "Gorila",
         "Pongo_pygmaeus": "Orangután", "Hylobates_lar": "Gibón"}
et = lambda x: CORTO.get(x, x)  # noqa: E731
out = []


def p(t=""):
    print(t)
    out.append(t)


def ajuste(adj, nombres, D):
    P = arboles.distancias_patristicas(adj, nombres)
    iu = np.triu_indices(len(nombres), 1)
    res = P[iu] - D[iu]
    return float((res ** 2).sum()), float(np.abs(res).max()), P


# ------------------------------------------------------------------- COX1
nombres, D = leer_matriz(RAIZ / "proporcionado" / "distancias.csv")
up, up_raiz = arboles.leer_newick((RAIZ / "proporcionado" / "arbol-upgma.nwk").read_text())
nj, njr = arboles.leer_newick((RAIZ / "resultados" / "arbol-nj.nwk").read_text())
up_u = arboles.desenraizar(up, up_raiz)
nj_u = arboles.desenraizar(nj, njr)
todas = arboles.hojas(nj_u)

p("=== 1. COX1: UPGMA frente a NJ con la misma matriz de distancias p ===")
rf, s_up, s_nj = arboles.robinson_foulds(up_u, nj_u)
p("Biparticiones internas (árbol no enraizado):")
for s in sorted(s_up | s_nj, key=len):
    p(f"  {arboles.formato_biparticion(s, todas, et):<55} UPGMA: {'sí' if s in s_up else 'no'}   NJ: {'sí' if s in s_nj else 'no'}")
p(f"Distancia de Robinson-Foulds = {rf}  ->  {'misma topología no enraizada' if rf == 0 else 'topologías distintas'}")

b_up, b_nj = arboles.biparticiones(up_u), arboles.biparticiones(nj_u)
p("\nLongitudes de rama por bipartición (UPGMA desenraizado: las dos ramas de la raíz se suman):")
p(f"  {'rama':<40}{'UPGMA':>10}{'NJ':>10}{'NJ-UPGMA':>10}")
filas_tabla = []
for s in sorted(set(b_up) | set(b_nj), key=lambda s: (len(s) if len(s) <= len(todas) / 2 else len(todas) - len(s), sorted(s))):
    if len(s) == 1:
        nombre = et(next(iter(s)))
    elif len(todas) - len(s) == 1:
        nombre = et(next(iter(set(todas) - s)))
    else:
        nombre = arboles.formato_biparticion(s, todas, et)
    a, b = b_up.get(s, float("nan")), b_nj.get(s, float("nan"))
    p(f"  {nombre:<40}{a:>10.5f}{b:>10.5f}{b - a:>+10.5f}")
    filas_tabla.append((nombre, a, b))
p(f"  {'Longitud total del árbol':<40}{sum(b_up.values()):>10.5f}{sum(b_nj.values()):>10.5f}")

p("\nDistancias raíz-hoja:")
d_up = arboles.distancias_a_raiz(up, up_raiz)
nj_r, r = arboles.enraizar_en_rama(nj_u, "Hylobates_lar", 0.5)
d_nj = arboles.distancias_a_raiz(nj_r, r)
p("  UPGMA (raíz del algoritmo): " + ", ".join(f"{et(k)}={v:.5f}" for k, v in d_up.items()))
p("  NJ (raíz en el punto medio de la rama del gibón, solo para dibujar): " + ", ".join(f"{et(k)}={v:.5f}" for k, v in d_nj.items()))
hom = [k for k in nombres if k != "Hylobates_lar"]
p("  NJ, distancia de cada hominoideo al nodo donde se une el gibón:")
anc = next(iter(nj_u["Hylobates_lar"]))
d_anc = arboles.distancias_a_raiz(nj_u, anc)
for k in hom:
    p(f"    {et(k):<10} {d_anc[k]:.5f}")

p("\nAjuste a la matriz (distancias en el árbol frente a distancias p):")
for nom, adj in (("UPGMA", up_u), ("NJ", nj_u)):
    ss, mx, P = ajuste(adj, nombres, D)
    p(f"  {nom:<6} suma de cuadrados de residuos = {ss:.3e}; residuo máximo = {mx:.5f}")
_, _, P_up = ajuste(up_u, nombres, D)
_, _, P_nj = ajuste(nj_u, nombres, D)
p("  Pares (d_p | UPGMA | NJ):")
for i in range(len(nombres)):
    for j in range(i + 1, len(nombres)):
        p(f"    {et(nombres[i]):>10}-{et(nombres[j]):<10} {D[i, j]:.5f} | {P_up[i, j]:.5f} | {P_nj[i, j]:.5f}")

# Figura comparativa
fig, ejes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
arboles.dibujar_filograma(up, up_raiz, ejes[0], etiqueta=et, titulo="UPGMA (proporcionado): enraizado, ultramétrico", orden=nombres)
arboles.dibujar_filograma(nj_r, r, ejes[1], etiqueta=et, titulo="NJ (propio): enraizado a posteriori con el gibón", orden=nombres)
fig.tight_layout()
fig.savefig(RAIZ / "resultados" / "comparacion-upgma-nj.png", dpi=200)
fig.savefig(RAIZ / "resultados" / "comparacion-upgma-nj.pdf")
plt.close(fig)


# ------------------------------------------------------- ejemplo sintético
def upgma(nombres, D):
    """UPGMA mínima (código propio, solo para el ejemplo sintético)."""
    grupos = {n: {"miembros": 1, "altura": 0.0} for n in nombres}
    d = {frozenset((a, b)): D[i, j] for i, a in enumerate(nombres) for j, b in enumerate(nombres) if i < j}
    adj, k = arboles.nuevo_arbol(), 0
    while len(grupos) > 1:
        par = min(d, key=lambda c: (d[c], sorted(c)))
        a, b = sorted(par)
        k += 1
        nuevo, h = f"G{k}", d[par] / 2
        for x in (a, b):
            arboles.anadir_rama(adj, nuevo, x, h - grupos[x]["altura"])
        na, nb = grupos[a]["miembros"], grupos[b]["miembros"]
        for z in grupos:
            if z not in (a, b):
                d[frozenset((nuevo, z))] = (na * d[frozenset((a, z))] + nb * d[frozenset((b, z))]) / (na + nb)
        d = {c: v for c, v in d.items() if a not in c and b not in c}
        del grupos[a], grupos[b]
        grupos[nuevo] = {"miembros": na + nb, "altura": h}
    return adj, nuevo


p("\n=== 2. Ejemplo sintético: árbol aditivo sin reloj molecular ===")
verdad = arboles.nuevo_arbol()
for a, b, l in [("x", "A", 1), ("x", "B", 1), ("x", "y", 2), ("y", "C", 1),
                ("y", "z", 1), ("z", "D", 1), ("z", "E", 4)]:
    arboles.anadir_rama(verdad, a, b, l)
ns = list("ABCDE")
Ds = arboles.distancias_patristicas(verdad, ns)
p("Árbol verdadero ((A:1,B:1):2,C:1,(D:1,E:4):1); E acumula cuatro veces más cambios que su hermano D")
p("Matriz derivada:")
for n_, fila in zip(ns, Ds):
    p("  " + n_ + "  " + "  ".join(f"{v:3.0f}" for v in fila))
u, ur = upgma(ns, Ds)
n_adj, _ = neighbor_joining(ns, Ds)
p(f"UPGMA: {arboles.a_newick(u, ur, 2)}")
p(f"NJ:    {arboles.a_newick(n_adj, decimales=2)}")
p(f"RF(UPGMA, verdadero) = {arboles.robinson_foulds(arboles.desenraizar(u, ur), verdad)[0]}; "
  f"RF(NJ, verdadero) = {arboles.robinson_foulds(n_adj, verdad)[0]}")

(RAIZ / "resultados" / "comparacion-upgma-nj.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
