"""Contraste de la implementación propia con Biopython (referencia).

Uso:  python src/comparar_biopython.py      (requiere: pip install biopython)

Ejecuta Bio.Phylo.TreeConstruction.DistanceTreeConstructor().nj sobre:
  * la matriz COX1 (proporcionado/distancias.csv),
  * las dos matrices de prueba de src/pruebas_nj.py,
y compara cada resultado con el de src/nj.py.

La comparación NO se hace sobre el texto Newick: el mismo árbol no
enraizado admite muchas escrituras (orden de los hijos, nodo desde el que se
empieza...). Se compara el conjunto de biparticiones (topología, distancia
de Robinson-Foulds) y la longitud de la rama asociada a cada bipartición.

Salidas: resultados/comparacion-biopython.txt,
         resultados/arbol-nj-biopython.nwk,
         informe/generado/biopython.tex (tabla que incluye el informe).
"""
from __future__ import annotations

import sys
from io import StringIO
from itertools import count
from pathlib import Path

import numpy as np
from Bio import Phylo
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
import Bio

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


def nj_biopython(nombres, D):
    # DistanceMatrix de Biopython espera la matriz triangular inferior con diagonal
    tri = [[float(D[i, j]) for j in range(i + 1)] for i in range(len(nombres))]
    return DistanceTreeConstructor().nj(DistanceMatrix(list(nombres), tri))


def bio_a_adj(arbol):
    """Convierte un árbol de Bio.Phylo a la representación de adyacencia."""
    adj, c = arboles.nuevo_arbol(), count(1)

    def nombre(clado):
        if clado.is_terminal():
            return clado.name
        if not hasattr(clado, "_id"):
            clado._id = f"B{next(c)}"
        return clado._id

    def recorrer(clado):
        for h in clado.clades:
            arboles.anadir_rama(adj, nombre(clado), nombre(h), h.branch_length or 0.0)
            recorrer(h)

    recorrer(arbol.root)
    return arboles.desenraizar(adj, nombre(arbol.root))


def comparar(titulo, nombres, D, guardar=False):
    propio, _ = neighbor_joining(nombres, D)
    bio = nj_biopython(nombres, D)
    ref = bio_a_adj(bio)
    rf, _, _ = arboles.robinson_foulds(propio, ref)
    b1, b2 = arboles.biparticiones(propio), arboles.biparticiones(ref)
    todas = arboles.hojas(propio)
    filas = []
    for s in sorted(set(b1) | set(b2), key=lambda s: (min(len(s), len(todas) - len(s)), sorted(s))):
        if len(s) == 1:
            nom = et(next(iter(s)))
        elif len(todas) - len(s) == 1:
            nom = et(next(iter(set(todas) - s)))
        else:
            nom = arboles.formato_biparticion(s, todas, et)
        filas.append((nom, b1.get(s, float("nan")), b2.get(s, float("nan"))))
    dif = max(abs(a - b) for _, a, b in filas)
    texto_bio = StringIO()
    Phylo.write(bio, texto_bio, "newick", format_branch_length="%1.9f")
    p(f"=== {titulo} ===")
    p(f"Newick propio:    {arboles.a_newick(propio)}")
    p(f"Newick Biopython: {texto_bio.getvalue().strip()}")
    p(f"Robinson-Foulds = {rf}; diferencia máxima en longitudes de rama = {dif:.2e}")
    for nom, a, b in filas:
        p(f"  {nom:<45} propio={a:.9f}  Biopython={b:.9f}")
    p()
    if guardar:
        (RAIZ / "resultados" / "arbol-nj-biopython.nwk").write_text(texto_bio.getvalue(), encoding="utf-8")
    return rf, dif, filas


p(f"Biopython {Bio.__version__}\n")
rf1, dif1, _ = comparar("Prueba: 4 taxones de los apuntes", ["Humano", "Chimpance", "Gorila", "Orangutan"],
                        np.array([[0, 2, 6, 10], [2, 0, 6, 10], [6, 6, 0, 10], [10, 10, 10, 0]], float))
rf2, dif2, _ = comparar("Prueba: 5 taxones a-e", list("abcde"),
                        np.array([[0, 5, 9, 9, 8], [5, 0, 10, 10, 9], [9, 10, 0, 8, 7],
                                  [9, 10, 8, 0, 3], [8, 9, 7, 3, 0]], float))
nombres, D = leer_matriz(RAIZ / "proporcionado" / "distancias.csv")
rf3, dif3, filas = comparar("COX1, cinco primates", nombres, D, guardar=True)
(RAIZ / "resultados" / "comparacion-biopython.txt").write_text("\n".join(out) + "\n", encoding="utf-8")

# Tabla LaTeX para el informe


def sci(x):
    if x == 0:
        return "$0$"
    mant, exp = f"{x:.1e}".split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


resumen = (rf"Distancia de Robinson-Foulds entre ambos árboles: {rf3}; diferencia máxima en longitudes de rama: "
           rf"{sci(dif3)}. En las dos matrices de prueba (4 y 5 taxones) se obtienen también RF $= {rf1}$ y $= {rf2}$, "
           rf"con diferencias máximas de {sci(max(dif1, dif2))}.")
tex = [resumen, r"\begin{table}[htb]\centering\small",
       r"\caption{Longitudes de rama de NJ (COX1): implementación propia frente a "
       rf"\texttt{{DistanceTreeConstructor.nj}} de Biopython {Bio.__version__}. Ramas identificadas por su bipartición.}}",
       r"\label{tab:biopython}",
       r"\begin{tabular}{lrrr}\toprule",
       r"Rama & Propio & Biopython & $|\Delta|$ \\\midrule"]
for nom, a, b in filas:
    nom = nom.replace("{", r"\{").replace("}", r"\}").replace("|", r"$\mid$")
    tex.append(f"{nom} & {a:.6f} & {b:.6f} & {sci(abs(a - b))} \\\\")
tex += [r"\bottomrule\end{tabular}", r"\end{table}"]
(RAIZ / "informe" / "generado").mkdir(parents=True, exist_ok=True)
(RAIZ / "informe" / "generado" / "biopython.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
print("Tabla para el informe: informe/generado/biopython.tex")
