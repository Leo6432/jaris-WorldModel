#!/bin/bash
# Installe le serveur commun de Jaris (jaris/centre.py) sur une machine Ubuntu, par exemple la machine gratuite d'Oracle Cloud.
#
# À lancer une fois, en administrateur. Le plus simple : coller ces deux lignes dans la case « cloud-init » à la création
# de la machine, elle s'installe alors toute seule (compter 10 minutes) :
#
#   #!/bin/bash
#   curl -fsSL https://raw.githubusercontent.com/Leo6432/jaris-WorldModel/claude/quirky-noether-c8h8af/espace/oracle.sh | bash
#
# Ce que fait ce programme : il télécharge le programme du serveur depuis ce dépôt, installe Python et PyTorch (version
# processeur), ouvre le port du serveur, et l'enregistre comme service : il démarre avec la machine et redémarre s'il tombe.
# Le modèle commun est gardé dans /var/lib/jaris-centre, sur le disque de la machine.
#
# Réglages (variables à donner avant de lancer, toutes facultatives) :
#   JARIS_PORT (8080)   JARIS_TAILLE (milliard)   JARIS_MINUTES (45)   JARIS_BRANCHE (la branche de ce dépôt à installer)
#   JARIS_PREFIXE : pour un essai sans droits d'administrateur — tout est mis dans ce dossier, rien n'est enregistré comme service.
set -euo pipefail

BRANCHE="${JARIS_BRANCHE:-claude/quirky-noether-c8h8af}"
PORT="${JARIS_PORT:-8080}"
TAILLE="${JARIS_TAILLE:-milliard}"
MINUTES="${JARIS_MINUTES:-45}"
PREFIXE="${JARIS_PREFIXE:-}"
APP="${PREFIXE}/opt/jaris-centre"
DONNEES="${PREFIXE}/var/lib/jaris-centre"

dire() { echo "[jaris] $*"; }

if [ -z "$PREFIXE" ]; then
  dire "installation de Python"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq python3-venv python3-pip curl ca-certificates >/dev/null
  id jaris >/dev/null 2>&1 || useradd --system --create-home --shell /usr/sbin/nologin jaris
fi

dire "téléchargement du programme (branche ${BRANCHE})"
mkdir -p "$APP" "$DONNEES"
TMP="$(mktemp -d)"
curl -fsSL "https://codeload.github.com/Leo6432/jaris-WorldModel/tar.gz/refs/heads/${BRANCHE}" | tar xz -C "$TMP" --strip-components=1
rm -rf "$APP/jaris"
cp -r "$TMP/jaris" "$APP/jaris"
cp "$TMP/espace/demarre.py" "$APP/demarre.py"
rm -rf "$TMP"

dire "installation de PyTorch (plusieurs minutes)"
[ -x "$APP/venv/bin/python" ] || python3 -m venv "$APP/venv"
"$APP/venv/bin/pip" install --quiet --upgrade pip
if [ "$(uname -m)" = "x86_64" ]; then          # sur un processeur Intel ou AMD : la version sans carte graphique, bien plus légère
  "$APP/venv/bin/pip" install --quiet torch --index-url https://download.pytorch.org/whl/cpu
else
  "$APP/venv/bin/pip" install --quiet torch
fi
"$APP/venv/bin/pip" install --quiet numpy pyarrow huggingface_hub
"$APP/venv/bin/python" -c "import torch, pyarrow, numpy; print('[jaris] PyTorch', torch.__version__, 'prêt')"

if [ -n "$PREFIXE" ]; then
  dire "essai : rien n'est enregistré comme service. Pour lancer le serveur :"
  dire "  cd $APP && JARIS_DOSSIER=$DONNEES PORT=$PORT JARIS_TAILLE=$TAILLE JARIS_MINUTES=$MINUTES venv/bin/python demarre.py"
  exit 0
fi

dire "ouverture du port ${PORT}"
chown -R jaris:jaris "$APP" "$DONNEES"
# Les images Ubuntu d'Oracle bloquent tout sauf la connexion à distance : la règle est ajoutée, puis gardée pour les redémarrages.
iptables -C INPUT -p tcp --dport "$PORT" -j ACCEPT 2>/dev/null || iptables -I INPUT -p tcp --dport "$PORT" -j ACCEPT
if command -v netfilter-persistent >/dev/null 2>&1; then netfilter-persistent save >/dev/null 2>&1 || true; fi
if command -v ufw >/dev/null 2>&1; then ufw allow "${PORT}/tcp" >/dev/null 2>&1 || true; fi

dire "enregistrement du service"
cat > /etc/systemd/system/jaris-centre.service <<UNIT
[Unit]
Description=Serveur commun de l'entrainement de Jaris
After=network-online.target
Wants=network-online.target

[Service]
User=jaris
WorkingDirectory=${APP}
Environment=JARIS_DOSSIER=${DONNEES} PORT=${PORT} JARIS_TAILLE=${TAILLE} JARIS_MINUTES=${MINUTES} HF_HOME=${DONNEES}/hf PYTHONUNBUFFERED=1 PYTHONUTF8=1
ExecStart=${APP}/venv/bin/python ${APP}/demarre.py
Restart=always
RestartSec=20
TimeoutStopSec=600

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now jaris-centre.service

ADRESSE="$(curl -fsS -m 10 https://api.ipify.org 2>/dev/null || hostname -I | awk '{print $1}')"
dire "terminé. Le serveur démarre (un à deux minutes pour créer le modèle)."
dire "Son adresse, à donner à l'application : http://${ADRESSE}:${PORT}"
dire "Pour voir ce qu'il fait : journalctl -u jaris-centre -f"
