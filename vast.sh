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
#
# Sur une machine payée à l'heure que personne ne regarde (Amazon, Google…), deux réglages protègent le porte-monnaie :
#   JARIS_ETEINDRE=1   la machine s'éteint dès qu'elle n'a plus rien à faire : rien n'a pu démarrer, l'entraînement s'est
#                      arrêté, ou une autre machine entraîne toujours au bout d'une demi-heure
#   JARIS_HEURES=100   l'entraînement s'arrête proprement après 100 heures, sa sauvegarde envoyée en ligne
# Une telle machine n'a souvent ni clé ni terminal : son seul endroit lisible est sa console (chez Amazon, « Obtenir le journal
# système »). Les messages de la boucle d'entraînement y sont donc répétés, avec la fin du journal à chaque échec.
#   JARIS_ECRAN=…      où les répéter (vide : nulle part). Par défaut : la console, dès que JARIS_ETEINDRE est mis.
set -u
WORK="${JARIS_TRAVAIL:-/workspace}"
BRANCH="${JARIS_BRANCHE:-claude/quirky-noether-c8h8af}"
SOURCE="${JARIS_DEPOT:-https://github.com/Leo6432/jaris-WorldModel.git}"
PAUSE="${JARIS_PAUSE:-300}"                       # secondes d'attente avant de réessayer
LOG="$WORK/journal.log"
mkdir -p "$WORK" && cd "$WORK" || exit 1
say() { echo "[jaris] $*" | tee -a "$LOG"; }
SCREEN="${JARIS_ECRAN-${JARIS_ETEINDRE:+/dev/console}}"
# Répète ce qu'on lui donne à lire là où quelqu'un peut le voir. Elle lit toujours tout : sinon, celui qui écrit serait coupé net.
show() { { [ -n "$SCREEN" ] && cat >> "$SCREEN"; } 2> /dev/null || cat > /dev/null; }
OFF="${JARIS_EXTINCTION:-shutdown -h +1}"         # ce qui éteint la machine, une minute plus tard pour que le journal soit écrit
off() {                                           # ne fait rien sans JARIS_ETEINDRE : sur Vast.ai, c'est la mise en pause qui arrête les frais
  [ -n "${JARIS_ETEINDRE:-}" ] || return 0
  say "J'éteins la machine pour qu'elle ne coûte pas pour rien."
  $OFF >> "$LOG" 2>&1 || say "Je n'ai pas réussi à éteindre la machine : éteins-la à la main."
}
# Le Python de la machine qui connaît PyTorch. Sur les images de Vast.ai, il vit dans /venv/main, et un script de démarrage ne le
# trouve pas tout seul : on essaie donc plusieurs endroits, et on prend le premier où PyTorch s'importe.
pick() {
  for candidate in "${JARIS_PYTHON:-}" ${JARIS_PYTHONS:-/venv/main/bin/python /opt/pytorch/bin/python python3 python /opt/conda/bin/python \
                                                       /opt/conda/envs/pytorch/bin/python /usr/local/bin/python3}; do
    [ -n "$candidate" ] && command -v "$candidate" > /dev/null 2>&1 && "$candidate" -c "import torch" 2> /dev/null && { command -v "$candidate"; return 0; }
  done
  return 1
}
PY="$(pick)" || { say "Je ne trouve pas de Python avec PyTorch sur cette machine : choisis un modèle de lancement « PyTorch »."; off; exit 3; }

if [ "${1:-}" = "--tours" ]; then                 # la boucle qui tient l'entraînement en route (lancée plus bas, en arrière-plan)
  cd "$WORK/jaris-WorldModel" || exit 1
  say() { echo "[jaris] $*" | tee -a "$LOG" | show; }      # ici, tout ce qui sort va déjà dans le journal : la copie part vers la console
  # Un essai de réglage demandé en ligne (jaris/reglage.py) se fait avant de reprendre. Sans demande, cette ligne ne fait rien ;
  # et si l'essai échoue, l'entraînement reprend quand même.
  "$PY" -m jaris.reglage --depot --local "$JARIS_MODELE" || say "L'essai de réglage s'est arrêté sur un problème (code $?) : l'entraînement reprend sans lui."
  failures=0 waits=0 end=0
  # La durée demandée se compte une fois pour toutes, depuis ce lancement : une panne suivie d'une reprise ne la rallonge pas.
  [ -n "${JARIS_HEURES:-}" ] && end=$(awk -v h="$JARIS_HEURES" -v now="$(date +%s)" 'BEGIN { printf "%d", now + h * 3600 }')
  while true; do
    limit=()
    if [ "$end" -gt 0 ]; then
      left=$(( (end - $(date +%s)) / 60 ))          # minutes qui restent
      if [ "$left" -le 0 ]; then
        say "La durée demandée (${JARIS_HEURES} h) est écoulée : l'entraînement s'arrête là."
        off
        exit 0
      fi
      limit=(--heures "$(awk -v m="$left" 'BEGIN { printf "%.2f", m / 60 }')")
    fi
    "$PY" -m jaris.colab --depot --local "$JARIS_MODELE" --tour "${JARIS_TOUR:-2}" ${limit[@]+"${limit[@]}"}
    code=$?
    if [ "$code" -eq 0 ]; then
      say "L'entraînement s'est arrêté proprement. La machine louée continue de coûter tant qu'elle n'est pas mise en pause ou éteinte."
      off
      exit 0
    elif [ "$code" -eq 3 ]; then
      waits=$((waits + 1))
      if [ -n "${JARIS_ETEINDRE:-}" ] && [ "$waits" -ge 6 ]; then
        say "Une autre machine entraîne toujours, après $waits essais : celle-ci ne sert à rien pour l'instant."
        off
        exit 3
      fi
      say "Une autre machine entraîne en ce moment : je réessaie dans $((PAUSE / 60)) minutes. Arrête l'entraînement là-bas pour que celui-ci démarre."
    else
      failures=$((failures + 1))
      tail -n 15 "$LOG" | sed 's/^/[jaris] journal : /' | show       # la raison de l'échec, là où on peut la lire
      if [ "$failures" -ge 5 ]; then
        say "L'entraînement a échoué $failures fois de suite (code $code) : j'arrête d'essayer. Lis les lignes au-dessus."
        off
        exit "$code"
      fi
      say "L'entraînement s'est arrêté sur un problème (code $code) : je réessaie dans $((PAUSE / 60)) minutes."
      # Une machine difficile à obtenir ne doit pas être perdue pour une erreur du programme : s'il a été corrigé entre-temps, le
      # prochain essai se fait avec la correction, sans relancer la machine.
      before="$(git rev-parse HEAD 2> /dev/null)"
      git pull -q --ff-only >> "$LOG" 2>&1
      [ "$(git rev-parse HEAD 2> /dev/null)" = "$before" ] || say "Le programme a été corrigé entre-temps : le prochain essai se fait avec la nouvelle version."
    fi
    sleep "$PAUSE"
  done
fi

if [ -z "${HF_TOKEN:-}" ]; then
  say "Il manque le jeton Hugging Face : ajoute HF_TOKEN dans les variables d'environnement de ton compte Vast.ai, puis relance la machine."
  off
  exit 2
fi
if pgrep -f "vast.sh --tours|jaris\.colab" > /dev/null; then
  say "L'entraînement tourne déjà sur cette machine : je ne lance rien de plus."
  exit 0
fi
if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2> /dev/null; then
  say "PyTorch ($PY) ne voit pas de carte graphique ici : choisis une offre avec une carte NVIDIA."
  off
  exit 3
fi
if [ -d jaris-WorldModel/.git ]; then
  git -C jaris-WorldModel pull -q --ff-only || say "Mise à jour du programme impossible : je garde la version déjà là."
else
  git clone -q --depth 1 -b "$BRANCH" "$SOURCE" jaris-WorldModel || { say "Téléchargement du programme impossible."; off; exit 4; }
fi
cd jaris-WorldModel || exit 4
"$PY" -m pip install -q -r requirements.txt 2>> "$LOG" || "$PY" -m pip install -q --break-system-packages -r requirements.txt 2>> "$LOG" \
  || { say "Installation des outils impossible : lis $LOG."; off; exit 5; }
export JARIS_MODELE="${JARIS_MODELE:-$WORK/JarisModele}" JARIS_MACHINE="${JARIS_MACHINE:-Vast.ai}" JARIS_PYTHON="$PY" HF_TOKEN
say "Version du programme : $(git log -1 --format=%s)"
# Le jeton est-il accepté, et que voit-il de la sauvegarde en ligne ? Mieux vaut le lire tout de suite, ici, qu'après cinq essais de
# l'entraînement dans un journal que personne n'ouvre. Trois essais : une coupure passagère du réseau ne doit pas éteindre la machine.
for try in 1 2 3; do
  told="$("$PY" -m jaris.relais --verifier 2>> "$LOG")" && break
  [ "$try" -lt 3 ] && { sleep "$((PAUSE / 30))"; continue; }
  while IFS= read -r line; do say "$line"; done <<< "$told"
  off
  exit 2
done
while IFS= read -r line; do say "$line"; done <<< "$told"
say "Carte : $("$PY" -c 'import torch; print(torch.cuda.get_device_name(0))' 2> /dev/null) ; Python : $PY"
nohup bash "$WORK/jaris-WorldModel/vast.sh" --tours >> "$LOG" 2>&1 &
say "Entraînement lancé. Son journal est dans $LOG ; le tableau de bord du PC le montre quelques minutes plus tard."
