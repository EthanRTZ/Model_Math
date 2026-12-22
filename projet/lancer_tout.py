"""Lance les sept études en parallèle et enregistre leurs sorties dans resultats/."""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RACINE = Path(__file__).resolve().parent
ENVIRONNEMENT = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONUTF8": "1"}


def lancer(script):
    debut = time.perf_counter()
    sortie = subprocess.run([sys.executable, str(script)], capture_output=True, encoding="utf-8", env=ENVIRONNEMENT)
    (RACINE / "resultats" / f"{script.stem}.txt").write_text(sortie.stdout, encoding="utf-8")
    return script.stem, sortie, time.perf_counter() - debut


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    (RACINE / "resultats").mkdir(exist_ok=True)
    echecs = 0
    with ThreadPoolExecutor(max_workers=min(7, os.cpu_count() or 1)) as executeur:
        for nom, sortie, duree in executeur.map(lancer, sorted((RACINE / "etudes").glob("etude*.py"))):
            print(f"\n{'#' * 20} {nom} ({duree:.0f} s)\n{sortie.stdout}")
            if sortie.returncode:
                echecs += 1
                print(f"ÉCHEC de {nom} :\n{sortie.stderr}")
    sys.exit(echecs)
