"""Lance les sept études en même temps et enregistre leurs sorties dans resultats/."""

import os
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
RESULTATS = RACINE / "resultats"

sys.stdout.reconfigure(encoding="utf-8")
RESULTATS.mkdir(exist_ok=True)

# Un seul fil de calcul par étude : sinon les sept se disputent le processeur.
environnement = dict(os.environ, OPENBLAS_NUM_THREADS="1")

en_cours = []
for script in sorted((RACINE / "etudes").glob("etude*.py")):
    chemin = RESULTATS / f"{script.stem}.txt"
    with open(chemin, "w", encoding="utf-8") as fichier:
        processus = subprocess.Popen([sys.executable, str(script)], stdout=fichier, env=environnement)
    en_cours.append((script.stem, chemin, processus))

echecs = 0
for nom, chemin, processus in en_cours:
    code = processus.wait()
    print(f"\n######## {nom}")
    print(chemin.read_text(encoding="utf-8"))
    if code != 0:
        echecs += 1
        print(f"ÉCHEC de {nom} : le message d'erreur est affiché plus haut")
sys.exit(echecs)
