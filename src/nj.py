"""Neighbor-Joining (Saitou y Nei, 1987) — implementación propia.

Uso:
    python src/nj.py proporcionado/distancias.csv --salida resultados

Entrada: la matriz de distancias p generada por procesar_datos.py
(distancias.csv: primera fila y primera columna con los nombres).

Salidas en la carpeta indicada:
    arbol-nj.nwk           árbol no enraizado en Newick
    iteraciones-nj.json    registro completo (matrices D y Q, r, ramas...)
    iteraciones-nj.txt     el mismo registro en texto legible
    iteraciones-nj.csv     resumen de una fila por iteración
    arbol-nj.png           representación radial (no enraizada) y filograma

No se usa ninguna función de biblioteca que implemente NJ: numpy solo se
utiliza para manipular matrices y matplotlib para dibujar.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

try:  # permite ejecutar como script o importar como módulo
    from . import arboles
except ImportError:  # pragma: no cover
    import arboles

TOLERANCIA = 1e-9


# ------------------------------------------------------------ lectura/validación
def leer_matriz(ruta):
    """Lee un CSV cuadrado con cabecera de nombres. Devuelve (nombres, D)."""
    with open(ruta, newline="", encoding="utf-8") as h:
        filas = [f for f in csv.reader(h) if f]
    cabecera = [c.strip() for c in filas[0][1:]]
    nombres_filas = [f[0].strip() for f in filas[1:]]
    if cabecera != nombres_filas:
        raise ValueError("Los nombres de filas y columnas no coinciden o no están en el mismo orden")
    try:
        D = np.array([[float(x) for x in f[1:]] for f in filas[1:]], dtype=float)
    except ValueError as e:
        raise ValueError(f"La matriz contiene valores no numéricos: {e}") from None
    nombres = [n.replace(" ", "_") for n in cabecera]
    return nombres, D


def validar_matriz(D, nombres=None, tol=TOLERANCIA):
    """Comprueba que D es una matriz de distancias válida.

    Lanza ValueError con un mensaje explicativo si:
      * no es bidimensional y cuadrada (o no coincide con los nombres),
      * contiene valores no finitos,
      * no es simétrica (|D_ij - D_ji| > tol),
      * la diagonal no es nula (|D_ii| > tol),
      * hay distancias negativas (D_ij < -tol).
    Devuelve una copia simetrizada (media de D y D^T) con diagonal 0 exacta,
    para eliminar diferencias de redondeo menores que la tolerancia.
    """
    D = np.asarray(D, dtype=float)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError(f"La matriz no es cuadrada: forma {D.shape}")
    n = D.shape[0]
    if nombres is not None and len(nombres) != n:
        raise ValueError(f"Hay {len(nombres)} nombres para una matriz {n}x{n}")
    if nombres is not None and len(set(nombres)) != n:
        raise ValueError("Hay nombres de taxones repetidos")
    if n < 2:
        raise ValueError("Se necesitan al menos dos taxones")
    if not np.all(np.isfinite(D)):
        raise ValueError("La matriz contiene valores no finitos (NaN o infinito)")
    asim = np.abs(D - D.T)
    if asim.max() > tol:
        i, j = np.unravel_index(asim.argmax(), asim.shape)
        raise ValueError(f"La matriz no es simétrica: D[{i},{j}]={D[i, j]} y D[{j},{i}]={D[j, i]}")
    diag = np.abs(np.diag(D))
    if diag.max() > tol:
        i = int(diag.argmax())
        raise ValueError(f"La diagonal no es nula: D[{i},{i}]={D[i, i]}")
    if D.min() < -tol:
        i, j = np.unravel_index(D.argmin(), D.shape)
        raise ValueError(f"Distancia negativa: D[{i},{j}]={D[i, j]}")
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    return np.clip(D, 0.0, None)


# ------------------------------------------------------------------ algoritmo
def matriz_Q(D):
    """Q(i,j) = (n-2)·d(i,j) − r(i) − r(j), con r(i) = Σ_k d(i,k).

    La diagonal no se usa (se deja a +inf para que nunca se seleccione).
    """
    n = D.shape[0]
    r = D.sum(axis=1)
    Q = (n - 2) * D - r[:, None] - r[None, :]
    np.fill_diagonal(Q, np.inf)
    return Q, r


def elegir_par(Q, tol=TOLERANCIA):
    """Par (i, j), i < j, con el menor Q. Desempate determinista: el primero
    en orden de índices. Devuelve también la lista de pares empatados."""
    n = Q.shape[0]
    qmin = min(Q[i, j] for i in range(n) for j in range(i + 1, n))
    empatados = [(i, j) for i in range(n) for j in range(i + 1, n) if Q[i, j] - qmin <= tol * max(1.0, abs(qmin))]
    return empatados[0], empatados


def neighbor_joining(nombres, D, tol=TOLERANCIA):
    """Reconstruye el árbol NJ. Devuelve (adj, registro).

    adj: árbol no enraizado como diccionario de adyacencia (ver arboles.py).
    registro: lista de diccionarios, uno por iteración, con todo lo necesario
    para comprobar el procedimiento a mano.
    """
    D = validar_matriz(D, nombres, tol)
    activos = list(nombres)
    adj = arboles.nuevo_arbol()
    registro = []
    contador = 0

    if len(activos) == 2:
        arboles.anadir_rama(adj, activos[0], activos[1], D[0, 1])
        registro.append({"tipo": "union_final_2", "nodos": activos, "rama": float(D[0, 1])})
        return adj, registro

    while len(activos) > 3:
        n = len(activos)
        Q, r = matriz_Q(D)
        (i, j), empatados = elegir_par(Q, tol)
        contador += 1
        u = f"U{contador}"
        # Longitudes de las dos ramas nuevas
        li = 0.5 * D[i, j] + (r[i] - r[j]) / (2 * (n - 2))
        lj = D[i, j] - li
        # Distancias del nuevo nodo u al resto
        otros = [k for k in range(n) if k not in (i, j)]
        du = {activos[k]: 0.5 * (D[i, k] + D[j, k] - D[i, j]) for k in otros}

        registro.append({
            "tipo": "iteracion",
            "iteracion": contador,
            "n": n,
            "nodos": list(activos),
            "D": D.tolist(),
            "r": r.tolist(),
            "Q": np.where(np.isinf(Q), None, Q).tolist(),
            "par": [activos[i], activos[j]],
            "Q_min": float(Q[i, j]),
            "empates": [[activos[a], activos[b]] for a, b in empatados],
            "nuevo_nodo": u,
            "ramas": {activos[i]: float(li), activos[j]: float(lj)},
            "distancias_nuevas": {k: float(v) for k, v in du.items()},
        })

        arboles.anadir_rama(adj, u, activos[i], li)
        arboles.anadir_rama(adj, u, activos[j], lj)

        # Nueva matriz: se eliminan i y j y se añade u al final
        nuevos = [activos[k] for k in otros] + [u]
        D2 = np.zeros((n - 1, n - 1))
        D2[:-1, :-1] = D[np.ix_(otros, otros)]
        D2[-1, :-1] = D2[:-1, -1] = [du[activos[k]] for k in otros]
        D, activos = D2, nuevos

    # Unión final: tres nodos unidos a un nodo central c.
    # L(a) = (d(a,b) + d(a,c) − d(b,c)) / 2, y análogamente para b y c.
    a, b, c = 0, 1, 2
    centro = f"U{contador + 1}"
    L = {
        activos[a]: 0.5 * (D[a, b] + D[a, c] - D[b, c]),
        activos[b]: 0.5 * (D[a, b] + D[b, c] - D[a, c]),
        activos[c]: 0.5 * (D[a, c] + D[b, c] - D[a, b]),
    }
    for nodo, l in L.items():
        arboles.anadir_rama(adj, centro, nodo, l)
    registro.append({
        "tipo": "union_final",
        "nodos": list(activos),
        "D": D.tolist(),
        "nodo_central": centro,
        "ramas": {k: float(v) for k, v in L.items()},
    })
    return adj, registro


# ------------------------------------------------------------- informes/salida
def _fmt_matriz(etiquetas, M, ancho=10, dec=5):
    cab = " " * 18 + "".join(f"{e[:ancho]:>{ancho + 1}}" for e in etiquetas)
    filas = [cab]
    for e, fila in zip(etiquetas, M):
        celdas = "".join(f"{'—':>{ancho + 1}}" if v is None else f"{v:>{ancho + 1}.{dec}f}" for v in fila)
        filas.append(f"{e[:17]:<18}{celdas}")
    return "\n".join(filas)


def registro_a_texto(registro):
    lineas = []
    for paso in registro:
        if paso["tipo"] == "iteracion":
            lineas.append(f"=== Iteración {paso['iteracion']} (n = {paso['n']}) ===")
            lineas.append("Matriz D:")
            lineas.append(_fmt_matriz(paso["nodos"], paso["D"]))
            lineas.append("Sumas r(i): " + ", ".join(f"{a}={v:.5f}" for a, v in zip(paso["nodos"], paso["r"])))
            lineas.append(f"Matriz Q = (n-2)·d(i,j) − r(i) − r(j), con n-2 = {paso['n'] - 2}:")
            lineas.append(_fmt_matriz(paso["nodos"], paso["Q"]))
            a, b = paso["par"]
            lineas.append(f"Par seleccionado: {a} + {b}  (Q mínimo = {paso['Q_min']:.6f})")
            if len(paso["empates"]) > 1:
                lineas.append("  Empate con: " + "; ".join(" + ".join(p) for p in paso["empates"][1:]))
            lineas.append(f"Nuevo nodo {paso['nuevo_nodo']}: rama a {a} = {paso['ramas'][a]:.6f}, "
                          f"rama a {b} = {paso['ramas'][b]:.6f}")
            lineas.append("Distancias al nuevo nodo: " +
                          ", ".join(f"d({paso['nuevo_nodo']},{k})={v:.6f}" for k, v in paso["distancias_nuevas"].items()))
            lineas.append("")
        elif paso["tipo"] == "union_final":
            lineas.append(f"=== Unión final de {', '.join(paso['nodos'])} en {paso['nodo_central']} ===")
            lineas.append(_fmt_matriz(paso["nodos"], paso["D"]))
            lineas.append("Ramas: " + ", ".join(f"{k} = {v:.6f}" for k, v in paso["ramas"].items()))
        else:
            lineas.append(f"Unión de dos nodos: {paso['nodos']} con rama {paso['rama']:.6f}")
    return "\n".join(lineas)


def guardar_resultados(adj, registro, nombres, salida, grupo_externo=None, etiquetas=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    newick = arboles.a_newick(adj)
    (salida / "arbol-nj.nwk").write_text(newick + "\n", encoding="utf-8")
    (salida / "iteraciones-nj.json").write_text(json.dumps(
        {"nombres": nombres, "registro": registro, "newick": newick}, indent=2, ensure_ascii=False), encoding="utf-8")
    (salida / "iteraciones-nj.txt").write_text(registro_a_texto(registro) + "\n\nNewick: " + newick + "\n", encoding="utf-8")
    with open(salida / "iteraciones-nj.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["iteracion", "n", "nodo_A", "nodo_B", "Q_min", "nuevo_nodo", "rama_A", "rama_B", "distancias_nuevas"])
        for p in registro:
            if p["tipo"] == "iteracion":
                a, b = p["par"]
                w.writerow([p["iteracion"], p["n"], a, b, f"{p['Q_min']:.9f}", p["nuevo_nodo"],
                            f"{p['ramas'][a]:.9f}", f"{p['ramas'][b]:.9f}",
                            "; ".join(f"{k}={v:.9f}" for k, v in p["distancias_nuevas"].items())])
            elif p["tipo"] == "union_final":
                w.writerow(["final", 3, "", "", "", p["nodo_central"], "", "",
                            "; ".join(f"{k}={v:.9f}" for k, v in p["ramas"].items())])

    et = (lambda x: etiquetas.get(x, x)) if etiquetas else (lambda x: x.replace("_", " "))
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    arboles.dibujar_no_enraizado(adj, ejes[0], etiqueta=et, titulo="NJ: árbol no enraizado")
    if grupo_externo and grupo_externo in adj:
        adj_dibujo, raiz = arboles.enraizar_en_rama(adj, grupo_externo)
        titulo = f"NJ enraizado a posteriori con {et(grupo_externo)} como grupo externo"
    else:
        adj_dibujo = adj
        raiz = [n for n in arboles.nodos_internos(adj) if len(adj[n]) >= 3][-1]
        titulo = "NJ dibujado desde el nodo central (sin raíz biológica)"
    arboles.dibujar_filograma(adj_dibujo, raiz, ejes[1], etiqueta=et, titulo=titulo, orden=nombres)
    fig.tight_layout()
    fig.savefig(salida / "arbol-nj.png", dpi=200)
    fig.savefig(salida / "arbol-nj.pdf")
    plt.close(fig)
    return newick


def main(argv=None):
    p = argparse.ArgumentParser(description="Neighbor-Joining propio a partir de una matriz de distancias")
    p.add_argument("matriz", help="CSV con la matriz de distancias (p. ej. proporcionado/distancias.csv)")
    p.add_argument("--salida", default="resultados", help="carpeta de resultados")
    p.add_argument("--grupo-externo", default="Hylobates_lar",
                   help="taxón usado solo para dibujar una versión enraizada (no afecta al algoritmo)")
    a = p.parse_args(argv)
    nombres, D = leer_matriz(a.matriz)
    adj, registro = neighbor_joining(nombres, D)
    print(registro_a_texto(registro))
    newick = guardar_resultados(adj, registro, nombres, a.salida, a.grupo_externo)
    print("\nNewick:", newick)
    print(f"Resultados guardados en {a.salida}/")


if __name__ == "__main__":
    main()
