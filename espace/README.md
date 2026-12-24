---
title: Jaris — entraînement commun
emoji: 🧠
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

Le serveur commun de l'entraînement de Jaris : il garde le modèle que les PC entraînent ensemble, reçoit le travail de
chaque PC, et ne le garde que s'il ne fait pas reculer le modèle. Il n'envoie et ne reçoit que des nombres et de
petites fiches, jamais de programme. Code : dépôt `jaris-WorldModel`, fichiers `jaris/centre.py` et `espace/`.
