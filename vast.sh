#!/bin/bash
# Entraîner Jaris sur une carte louée : Vast.ai, ou toute machine Linux avec une carte NVIDIA et PyTorch.
#
# Dans le modèle de lancement de Vast.ai, la case « On-start Script » tient en une ligne :
#   curl -fsSL https://raw.githubusercontent.com/Leo6432/jaris-WorldModel/claude/quirky-noether-c8h8af/vast.sh | bash
# Le jeton Hugging Face se range dans les variables d'environnement du compte Vast.ai, sous le nom HF_TOKEN.
#
# Le script fait d'abord l'essai de réglage, s'il y en a un de demandé en ligne (jaris/reglage.py). Puis il
# reprend la sauvegarde gardée en ligne (le relais, jaris/relais.py), entraîne par tours et renvoie la sauvegarde en
# ligne après chaque tour. Relancé après une coupure, il reprend là où il en était, et il ne lance jamais deux entraînements.
# Si une autre machine entraîne déjà, il attend qu'elle s'arrête au lieu de laisser la carte louée tourner à vide.
set -u
WORK="${JARIS_TRAVAIL:-/workspace}"
BRANCH="${JARIS_BRANCHE:-claude/quirky-noether-c8h8af}"
SOURCE="${JARIS_DEPOT:-https://github.com/Leo6432/jaris-WorldModel.git}"
PAUSE="${JARIS_PAUSE:-300}"                       # secondes d'attente avant de réessayer
LOG="$WORK/journal.log"
mkdir -p "$WORK" && cd "$WORK" || exit 1
say() { echo "[jaris] $*" | tee -a "$LOG"; }
# Le Python de la machine qui connaît PyTorch. Sur les images de Vast.ai, il vit dans /venv/main, et un script de démarrage ne le
# trouve pas tout seul : on essaie donc plusieurs endroits, et on prend le premier où PyTorch s'importe.
pick() {
  for candidate in "${JARIS_PYTHON:-}" ${JARIS_PYTHONS:-/venv/main/bin/python python3 python /opt/conda/bin/python /usr/local/bin/python3}; do
    [ -n "$candidate" ] && command -v "$candidate" > /dev/null 2>&1 && "$candidate" -c "import torch" 2> /dev/null && { command -v "$candidate"; return 0; }
  done
  return 1
}
PY="$(pick)" || { say "Je ne trouve pas de Python avec PyTorch sur cette machine : choisis un modèle de lancement « PyTorch »."; exit 3; }

if [ "${1:-}" = "--tours" ]; then                 # la boucle qui tient l'entraînement en route (lancée plus bas, en arrière-plan)
  cd "$WORK/jaris-WorldModel" || exit 1
  # Un essai de réglage demandé en ligne (jaris/reglage.py) se fait avant de reprendre. Sans demande, cette ligne ne fait rien ;
  # et si l'essai échoue, l'entraînement reprend quand même.
  "$PY" -m jaris.reglage --depot --local "$JARIS_MODELE" || say "L'essai de réglage s'est arrêté sur un problème (code $?) : l'entraînement reprend sans lui."
  failures=0
  while true; do
    "$PY" -m jaris.colab --depot --local "$JARIS_MODELE" --tour "${JARIS_TOUR:-2}"
    code=$?
    if [ "$code" -eq 0 ]; then
      say "L'entraînement s'est arrêté proprement. La machine louée continue de coûter tant qu'elle n'est pas mise en pause sur Vast.ai."
      exit 0
    elif [ "$code" -eq 3 ]; then
      say "Une autre machine entraîne en ce moment : je réessaie dans $((PAUSE / 60)) minutes. Arrête l'entraînement là-bas pour que celui-ci démarre."
    else
      failures=$((failures + 1))
      if [ "$failures" -ge 5 ]; then
        say "L'entraînement a échoué $failures fois de suite (code $code) : j'arrête d'essayer. Lis les lignes au-dessus."
        exit "$code"
      fi
      say "L'entraînement s'est arrêté sur un problème (code $code) : je réessaie dans $((PAUSE / 60)) minutes."
    fi
    sleep "$PAUSE"
  done
fi

if [ -z "${HF_TOKEN:-}" ]; then
  say "Il manque le jeton Hugging Face : ajoute HF_TOKEN dans les variables d'environnement de ton compte Vast.ai, puis relance la machine."
  exit 2
fi
if pgrep -f "vast.sh --tours|jaris\.colab" > /dev/null; then
  say "L'entraînement tourne déjà sur cette machine : je ne lance rien de plus."
  exit 0
fi
if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2> /dev/null; then
  say "PyTorch ($PY) ne voit pas de carte graphique ici : choisis une offre avec une carte NVIDIA."
  exit 3
fi
if [ -d jaris-WorldModel/.git ]; then
  git -C jaris-WorldModel pull -q --ff-only || say "Mise à jour du programme impossible : je garde la version déjà là."
else
  git clone -q --depth 1 -b "$BRANCH" "$SOURCE" jaris-WorldModel || { say "Téléchargement du programme impossible."; exit 4; }
fi
cd jaris-WorldModel || exit 4
"$PY" -m pip install -q -r requirements.txt 2>> "$LOG" || "$PY" -m pip install -q --break-system-packages -r requirements.txt 2>> "$LOG" \
  || { say "Installation des outils impossible : lis $LOG."; exit 5; }
export JARIS_MODELE="${JARIS_MODELE:-$WORK/JarisModele}" JARIS_MACHINE="${JARIS_MACHINE:-Vast.ai}" JARIS_PYTHON="$PY" HF_TOKEN
say "Version du programme : $(git log -1 --format=%s)"
say "Carte : $("$PY" -c 'import torch; print(torch.cuda.get_device_name(0))' 2> /dev/null) ; Python : $PY"
nohup bash "$WORK/jaris-WorldModel/vast.sh" --tours >> "$LOG" 2>&1 &
say "Entraînement lancé. Son journal est dans $LOG ; le tableau de bord du PC le montre quelques minutes plus tard."
