"""Configuración común de los tests: añade la raíz del proyecto y `src/` a `sys.path`, igual
que al ejecutar `python src/main.py`, y fuerza un backend de matplotlib sin ventana."""

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
