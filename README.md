# Práctica A · Reconstrucción filogenética: Neighbor-Joining frente a UPGMA

Bioinformática (Grado en Biotecnología, ULPGC). Gen mitocondrial COX1 de cinco primates
(*Homo sapiens*, *Pan troglodytes*, *Gorilla gorilla*, *Pongo pygmaeus*, *Hylobates lar*).

Implementación **propia** del método Neighbor-Joining (NJ) a partir de la matriz de
distancias p calculada por el código proporcionado, verificación y comparación con UPGMA.

## Estructura

| Ruta | Autoría | Contenido |
|---|---|---|
| `proporcionado/` | Facilitado por el profesorado | `procesar_datos.py`, `generar_animacion.py`, `genbank/` y los resultados que generan (`distancias.csv`, `arbol-upgma.nwk`, ...) |
| `src/nj.py` | Propio | Lectura y validación de la matriz, algoritmo NJ, registro de iteraciones, Newick y figura |
| `src/arboles.py` | Propio | Representación de árboles, Newick (escritura y lectura), biparticiones, Robinson-Foulds y dibujo |
| `src/pruebas_nj.py` | Propio | Pruebas de validación |
| `src/comparar_upgma.py` | Propio | Comparación UPGMA–NJ y ejemplo sin reloj molecular |
| `src/comparar_biopython.py` | Propio | Contraste con `Bio.Phylo.TreeConstruction.DistanceTreeConstructor.nj` |
| `resultados/` | Generado | Árbol NJ, registro de iteraciones, figuras y comparaciones |
| `informe/` | Propio | Informe en LaTeX (`informe.tex`) y PDF |

El algoritmo NJ **no usa ninguna función de biblioteca que lo implemente**: solo usa
numpy (matrices) y matplotlib (figuras). Biopython solo aparece en el código proporcionado y
en `src/comparar_biopython.py`, como referencia externa.

## Requisitos

Python 3.9 o superior.

```bash
pip install -r requirements.txt
```

## Reproducir

Desde la raíz del repositorio:

```bash
# 1. Código proporcionado (opcional: distancias.csv ya está incluido)
cd proporcionado
python procesar_datos.py
python generar_animacion.py
cd ..

# 2. Neighbor-Joining propio
python src/nj.py proporcionado/distancias.csv --salida resultados

# 3. Verificación
python src/pruebas_nj.py
python src/comparar_biopython.py     # requiere biopython

# 4. Comparación con UPGMA
python src/comparar_upgma.py

# 5. Informe
cd informe && pdflatex informe.tex && pdflatex informe.tex
```

`src/nj.py` acepta cualquier matriz CSV con el mismo formato (primera fila y primera
columna con los nombres). La opción `--grupo-externo` solo afecta a la figura enraizada,
no al algoritmo.

## Resultados principales

* Árbol NJ (no enraizado):
  `(Gorilla_gorilla:0.052285992,(Pongo_pygmaeus:0.074902724,Hylobates_lar:0.078145266):0.019049935,(Homo_sapiens:0.044990272,Pan_troglodytes:0.041909858):0.008998054);`
* Misma topología no enraizada que UPGMA (Robinson-Foulds = 0). Enraizado con el gibón
  como grupo externo: (((Humano, Chimpancé), Gorila), Orangután), Gibón.
* NJ da longitudes de rama no ultramétricas. Por ejemplo, humano 0.04499 frente a
  chimpancé 0.04191, mientras que UPGMA asigna 0.04345 a ambos.
* Detalle de cada iteración (matrices D y Q, par elegido, ramas y distancias nuevas):
  `resultados/iteraciones-nj.txt`.
