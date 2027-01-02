# Jaris

Un petit **world model créé de zéro** : au départ, ses poids sont tirés au hasard. Il ne contient
aucun modèle fait par quelqu'un d'autre.

Son monde, c'est un mini-Python. Jaris :

1. **parle** un peu français ;
2. **écrit** de petits programmes quand on lui en demande ;
3. **imagine**, ligne par ligne, ce qu'un programme va faire et afficher.

Ensuite le vrai Python lance le programme, et la page montre si Jaris avait bien imaginé, et à
quelle ligne il s'est trompé.

**Soutenir le projet.** Le grand modèle, d'un milliard de paramètres, s'entraîne sur des cartes graphiques louées.
L'objectif est de 120 $ : environ 80 $ pour finir l'entraînement, le reste pour la finition qui suit et les imprévus.
Pour y contribuer : [ko-fi.com/jaris1b](https://ko-fi.com/jaris1b). Tout va à la location des cartes, et les résultats
sont publiés au fil de l'entraînement.

Tout tourne sur ton ordinateur, sans internet.

## L'essayer

```bash
pip install -r requirements.txt
```

```bash
python chat.py
```

Sans rien installer, la version 1 se teste aussi dans la page des versions (`versions/index.html`).

## Entraîner la version 2 sur ton PC

La version 2 apprend de vraies conversations en français. Il lui faut une carte graphique NVIDIA.

1. Installe [Python](https://www.python.org/downloads/) (3.10 ou plus), puis PyTorch **pour carte
   graphique** en suivant <https://pytorch.org/get-started/locally/>.

2. Installe le reste, depuis le dossier du projet :

```bash
pip install -r requirements.txt
```

3. Lance le poste de pilotage :

```bash
python studio.py
```

Une page s'ouvre dans ton navigateur. Elle montre ta carte graphique, télécharge le corpus, puis
démarre l'entraînement pour la durée que tu choisis. Pendant qu'il tourne, elle affiche le temps
restant, la courbe d'erreur, et ce que Jaris répond à « Bonjour ! Comment vas-tu ? ».

- **Arrêter et sauvegarder** met l'entraînement en pause ; **Reprendre** le continue plus tard.
- Laisse la fenêtre du terminal ouverte : si tu la fermes, l'entraînement s'arrête (il aura
  sauvegardé il y a moins de 15 minutes).
- À la fin, **Discuter avec Jaris** ouvre la discussion.

### Sans la page

Les mêmes étapes, en commandes :

```bash
python -m jaris.pc
```

```bash
python -m jaris.corpus --taille moyen
```

```bash
python -m jaris.train --donnees data/corpus --heures 12
```

```bash
python -m jaris.train --reprendre models/v2.pt
```

```bash
python chat.py
```

### Ce qui change dans la version 2

- **Un world model à deux têtes.** La première devine le jeton suivant, comme avant. La deuxième doit
  deviner l'état interne du modèle 8 jetons plus tard : il apprend à anticiper la suite, pas seulement
  le prochain mot. C'est une idée inspirée des architectures JEPA ; son effet reste à mesurer.
- **Notre propre tokenizer.** Des morceaux de mots (BPE) appris sur notre corpus, à la place d'un
  jeton par caractère. Il est écrit dans `jaris/tokenizer.py`, sans bibliothèque externe.
- **De vraies données.** Des conversations en français (`angeluriot/french_instruct`, licence MIT),
  Wikipédia en français, et le mini-Python de la version 1. Environ 70 % des réponses des
  conversations ont été écrites par des chatbots comme ChatGPT ; `python -m jaris.corpus --humain`
  garde seulement celles écrites par des humains.
- **Une mémoire de la conversation.** Jaris relit les messages précédents.

| `--taille` | Paramètres | Carte graphique |
|---|---|---|
| `petit` | 21 millions | 4 Go |
| `moyen` | 47 millions | 6 à 8 Go |
| `grand` | 98 millions | 10 à 12 Go |
| `tres_grand` | 219 millions | 16 à 24 Go |

La partie « carte graphique » du code n'a pas pu être essayée ici, faute de carte graphique : seule
la chaîne complète en petit, sur processeur, est testée.

## Sans carte graphique

Sur un processeur, on peut seulement entraîner un petit modèle sur le mini-Python, comme la
version 1. Chaque entraînement crée la version suivante (`models/v2.pt`, puis `v3.pt`, …).

```bash
python -m jaris.train --minutes 50
```

## Le grand modèle : 1 milliard de paramètres sur une carte de 8 Go

```bash
python studio.py --grand
```

Le modèle, ses textes et ses réglages sont rangés dans un dossier fixe du PC, `JarisModele` dans le
dossier personnel (ou celui que donne la variable `JARIS_MODELE`), et non dans le dossier du
programme : télécharger une nouvelle version du programme ne les perd pas.

La page est le tableau de bord du grand Jaris (990 millions de paramètres), dans le navigateur :

- **l'avancement** en pour cent, les jetons lus, le temps qui reste et la date de fin à ce rythme ;
- **la machine** en direct : vitesse (jetons par seconde), température de la carte et sa limite,
  utilisation, watts, ventilateur, mémoire de la carte, mémoire du PC, processeur
  (`jaris/machine.py`, relevés toutes les 5 secondes, courbe de la dernière heure) ;
- **le modèle** : la courbe de son erreur avec un tableau de repères (« entre 4 et 5 : des débuts de
  phrases »…), sa note à l'examen et ses quatre niveaux, ce qu'il lit ;
- **sa note et son erreur plus tard** (`jaris/prevision.py`) : dans 10 minutes, 1 heure, 6 heures,
  24 heures, 7 jours, et aux prochaines étapes du plan. Recalculé en continu d'après ses vraies mesures et
  sa vitesse du moment, entre deux scénarios (il garde son rythme, ou il ralentit comme tous les modèles),
  avec une marge. La prévision se rejoue sur son propre passé pour dire de combien elle s'est trompée à
  chaque distance. Une estimation, pas une promesse ; rien n'est affiché tant qu'il n'y a pas 6 mesures ;
- **une question à lui poser pendant qu'il s'entraîne**, et le journal du programme ;
- les boutons : durée de la séance (2 h, 6 h, 12 h, 24 h, ou « Libre » : il tourne jusqu'à ce qu'on
  l'arrête), puissance de la carte, démarrer, arrêter et sauvegarder.

Il avance par séances : on choisit une durée, on arrête et on reprend quand on veut, et le plan
complet se compte en jetons lus (environ 20 milliards, soit des mois de calcul sur un seul PC).
La page ne charge rien depuis Internet et ne parle qu'à ce programme. Sans la page :

```bash
python -m jaris.grand --heures 12
```

- **Sa sauvegarde peut vivre en ligne** (`jaris/relais.py`, `python studio.py --grand --relais`) : à chaque arrêt, elle
  part en un seul paquet dans un dépôt privé Hugging Face. Elle ne peut plus se perdre avec le PC, et une autre machine
  peut reprendre de là toute seule. Une seule machine entraîne à la fois : chacune lit l'annonce publique pour savoir si
  l'autre entraîne, et le tableau de bord montre alors ses chiffres en direct au lieu de proposer de démarrer.
  `python -m jaris.relais` envoie tout de suite la sauvegarde de la machine, `--recevoir` la récupère.
- **Il peut aussi s'entraîner sur une carte prêtée** (Google Colab), puis revenir sur le PC. `python studio.py --colab`
  y ouvre le même tableau de bord ; l'entraînement tourne par tours de 2 heures (`jaris/colab.py`), et chaque
  sauvegarde est recopiée dans Google Drive : une machine coupée ne fait perdre que le tour en cours. Une grosse carte
  garde l'optimiseur sur elle (façons « classique » ou « econome ») ; le PC le garde dans sa RAM (« deporte »). C'est
  le même calcul : en changeant de machine, la mémoire de l'optimiseur est seulement rangée autrement, et
  l'entraînement continue (vérifié : mêmes poids au bout). `python -m jaris.vitesse --methode auto` mesure la carte.
  Mesuré sur une L4 de 24 Go : 4 156 jetons par seconde, façon « econome ».
- **Il tient dans 8 Go** parce que son optimiseur vit dans la mémoire du PC (`jaris/deporte.py`) :
  la carte ne garde que le modèle en demi-précision. Il faut environ 15 Go de RAM libres.
- **Ses textes arrivent d'Internet pendant l'entraînement** (`jaris/flux.py`), par morceaux de
  quelques Mo : pages web triées (63 %), Wikipédia (15 %), code Python sous licence
  permissive (10 %), conversations (10 %) et mini-Python (2 %). Il faut donc rester connecté.
- **Ses pages web sont les mieux notées du web français** : elles viennent de `epfml/FineWeb2-HQ`,
  le dixième de FineWeb-2 qu'un classifieur juge le plus riche en connaissances, et Jaris n'en lit
  que les 60 % les mieux notés, retriés par `jaris/flux.py`. Ses auteurs ont montré, sur des modèles
  d'un milliard de paramètres, le même résultat avec environ 6 fois moins de texte. Le plan ne
  pouvant lire qu'une partie des pages, autant lire les meilleures : il y en a pour un passage
  entier, et les premières seront relues à la fin.
- **Ses conversations viennent de cinq jeux lus à tour de rôle**, environ 360 millions de jetons :
  `angeluriot/french_instruct`, `legmlai/openhermes-fr`, la partie WildChat de
  `openeurollm/Dolci-Instruct-SFT-translated-decontaminated`, et deux petits jeux de CATIE-AQ, dont
  des conversations de tous les jours qui commencent par « Bonjour » ou « Salut ». Au début il n'y
  avait que le premier, relu en boucle, et 7 % de mini-Python : après 880 millions de jetons, le
  modèle répondait souvent « Voici un programme qui… » à « Bonjour ». Une conversation n'est pas lue
  si elle nomme une autre IA (« Je suis ChatGPT »), si elle contient une question de l'examen, ou si
  sa réponse est un refus tout fait.
- **Ses textes ont été vérifiés sur un échantillon** (`models/audit_textes.json`) : 9 000 pages web,
  1 900 fichiers Python, toutes les conversations. Le tri de `jaris/flux.py` écarte les contenus pour
  adultes et les jeux d'argent, les boutiques, les annuaires, les textes en anglais ou mal encodés,
  le code qui n'est pas du Python 3 correct, les refus tout faits. Ce n'est pas parfait : des
  publicités bien rédigées passent encore, la plupart des conversations sont traduites de
  l'anglais par une machine, et presque toutes leurs réponses ont été écrites par des chatbots.
- **Son tokenizer est fixé** dans `jaris/vocabulaire.json` (32 768 jetons, appris sur 132 millions de
  caractères de ce mélange, après le tri). Il sera le même sur tous les PC. Son découpage garde
  ensemble « l' », « qu' », « -il », l'espace et le chiffre qui le suit, les noms du code : un jeton
  porte 4,13 caractères en moyenne au lieu de 3,92, soit 5 % de texte en plus pour le même calcul
  (`models/essais_jetons.json`). Un petit entraînement de comparaison montre qu'il n'apprend pas
  moins bien ; il ne montre pas de gain direct sur la qualité.
- **Il dit au public où il en est** (`jaris/annonce.py`) : pendant l'entraînement, un petit fichier de nombres (avancement,
  notes à l'examen) est renvoyé tout seul sur Hugging Face, au plus toutes les 10 minutes. La page « Futur Jaris » de
  l'application le relit. Une fois, sur le PC qui entraîne : `python -m jaris.annonce` pour enregistrer le jeton.
- **Le serveur commun se met en ligne sur Hugging Face** avec `python espace/publier.py` (dossier `espace/` : la machine
  gratuite qui fait tourner `jaris/centre.py`, et `jaris/depot.py` qui garde le modèle commun à l'abri). Mesuré avec
  991 millions de paramètres sur 2 processeurs : 10,5 Go de mémoire, 5 minutes par fusion (`models/essais_commun.json`).
- **Il ne garde jamais un travail qui le fait reculer.** À chaque sauvegarde, son erreur est mesurée sur les mêmes
  textes jamais lus. Si elle a nettement monté (plus de 0,2), ce travail n'est pas sauvegardé : l'entraînement
  revient à la dernière bonne sauvegarde et continue avec d'autres textes. Après trois retours de suite, il s'arrête.
  Ces textes sont les mêmes sur toutes les machines : 128 passages pris à intervalles réguliers dans le contrôle. Avant
  le 29 décembre 2026, ils étaient tirés selon le réglage de la machine, et pour le même modèle l'erreur allait de 2,70
  à 2,97 (mesuré sur la sauvegarde à 9,6 %). Le tableau de bord ne montre que les points mesurés de la même façon.
- **Chaque texte n'est lu qu'une fois.** Les textes téléchargés sont découpés en passages qui ne se chevauchent pas,
  gardés en réserve et donnés une seule fois, dans le désordre (`jaris/flux.py`, `Pool`). Avant le 29 décembre 2026,
  les passages étaient tirés au hasard dans la réserve : un tiers de ce que le modèle lisait, il l'avait déjà lu
  quelques minutes plus tôt, et un tiers des textes téléchargés n'était jamais lu. Si Internet est coupé assez
  longtemps pour vider la réserve, l'entraînement attend au lieu de relire.
- **On peut lui parler pendant qu'il s'entraîne.** Une question déposée à côté du modèle (`commun.question.json`)
  reçoit sa réponse entre deux corrections (`commun.reponse.json`). Hors entraînement, `python -m jaris.parle` garde
  le modèle sauvegardé chargé et répond morceau par morceau. C'est ce qu'utilise la page « Entraînement » de
  l'application Jaris, et le tableau de bord du PC : quand rien ne s'entraîne sur ce PC, sa case « Il répond » fait
  répondre la dernière sauvegarde, chargée à la première question et relâchée dès que la carte doit servir à un
  entraînement ou à un examen.
- **Ses courbes se zooment.** En haut des courbes du tableau de bord, « 1 h, 2 h, 6 h, 24 h, Tout » ne montre que les
  dernières heures d'entraînement : l'erreur, la note à l'examen du jour, la température (dont la page ne garde
  qu'une heure).
- **La courbe d'une machine louée se voit depuis le PC.** Le suivi de l'entraînement voyage avec la sauvegarde gardée
  en ligne : le tableau de bord du PC le relit à chaque nouvelle sauvegarde et trace la courbe de l'erreur jusqu'à
  ce point, avec ses contrôles sur des textes jamais lus.
- **On peut le comparer en direct à un autre modèle.** En bas du tableau de bord, la case « Parler aux IA » pose la
  même question à Jaris et à LFM2-700M, côte à côte (`python -m jaris.parle --reference LFM2-700M`, téléchargé de
  Hugging Face la première fois, environ 1,5 Go). C'est seulement pour comparer : Jaris n'apprend rien de lui.
- **Son examen** (`jaris/examen.py`) est passé pendant l'entraînement, sans y consacrer plus de 3 %
  du temps : pour 1 milliard de paramètres sur un seul PC, cela fait environ un examen par heure.
- **Son réglage le plus rapide se mesure** avec `python -m jaris.vitesse` : quelques minutes pour essayer
  plusieurs nombres de textes par calcul et plusieurs parts de couches gardées en mémoire. Le meilleur
  est écrit dans `models/vitesse.json` et l'entraînement le reprend tout seul. Ce qu'il apprend ne
  change pas, seulement la vitesse.
- **Le chevauchement est écrit mais éteint** (`--chevauche`) : la carte peut continuer de lire pendant
  que la RAM corrige les poids, ce qui ferait gagner environ 10 % de vitesse. Mais sur un petit
  modèle, il fallait alors 4 à 6 % de corrections en plus pour le même résultat
  (`models/essais_commun.json`) : le gain réel est presque nul.
- **Il ménage la carte graphique** : la page propose une puissance de 100, 75 ou 50 % (`--puissance`),
  et l'entraînement fait une pause quand la carte dépasse 83 °C (`--chaleur`). À 50 %, elle chauffe
  bien moins et l'entraînement va deux fois moins vite.

Ce qui a été vérifié, et ce qui ne l'a pas été :

| Vérifié | Comment |
|---|---|
| 990 millions tiennent dans 8 Go | mesuré sur une RTX 3070 : 4,3 Go, 1 762 jetons par seconde |
| la demi-précision apprend aussi bien | petit modèle, 2 000 étapes : erreur 4,41 contre 4,42 en précision normale |
| arrêt, reprise, textes au fil de l'eau | petit modèle sur processeur, avec les vrais textes |
| la vitesse sur une RTX 3070 | 3 217 jetons par seconde avec le réglage le plus rapide (5,9 Go), 2 974 avec le réglage retenu (4,6 Go) |
| la chaleur sur cette carte | 47 °C avant le test de vitesse, 50 °C après cinq minutes |
| **pas encore vérifié** | un vrai entraînement de 990 millions mené plus de vingt minutes : le premier s'est arrêté sur une erreur de mémoire de la carte |

## L'entraînement à plusieurs (en construction)

Le but : que n'importe quel utilisateur de l'application Jaris puisse cliquer sur « Entraînement » et
aider à entraîner le même modèle. Ce qui existe aujourd'hui tourne sur une seule machine, pour essai :
rien n'est encore en ligne, et l'application n'est pas encore modifiée.

```bash
python -m jaris.centre --modele models/commun.pt        # le serveur qui garde le modèle commun
python -m jaris.poste --centre http://localhost:7860     # un PC qui aide
```

- `jaris/centre.py` : le centre donne le modèle commun, distribue les morceaux de textes pour que
  deux PC ne lisent pas les mêmes, et reçoit le travail de chacun. Il fait la moyenne des travaux et
  ne la garde que si le modèle ne recule pas sur des textes jamais lus (`jaris/commun.py`). Un envoi
  abîmé, trop gros ou malveillant est écarté. Rien de ce qui voyage n'est un programme : seulement
  des nombres et de petites fiches.
- `jaris/poste.py` : tour après tour, le PC télécharge le modèle commun, l'entraîne un moment
  (même moteur que `jaris/grand.py`), renvoie ce qui a changé et attend le verdict. Il fait aussi
  passer l'examen au modèle commun et envoie la note.
- `jaris/examen.py` : l'examen à 4 niveaux (français, compréhension, savoir et raisonner, code),
  une note sur 100 calculée en quelques secondes, avec des questions de FrenchBench, ARC,
  Global MMLU, CRUXEval et de notre mini-Python.

Vérifié ici : un centre et deux postes lancés comme de vrais programmes séparés, avec de vrais
textes, sur un modèle de 9 millions de paramètres. Pas encore vérifié : par Internet, avec de vrais
PC, ni avec le modèle de 990 millions (dont chaque envoi pèse environ 2 Go).

Ce que les essais ont montré, sur un modèle de 2 millions de paramètres déjà un peu entraîné
(détail dans `models/essais_commun.json`) :

| Qui entraîne | Erreur après 16 tours (plus bas = mieux) |
|---|---|
| 1 PC seul, au mieux de trois réglages | 4,03 |
| 4 PC, chacun entraîne tout le modèle | 3,93 |
| 8 PC, chacun entraîne tout le modèle | 3,88 |
| 4 PC, chacun entraîne une tranche du modèle | 4,04 |
| 8 PC, chacun entraîne une tranche du modèle | 4,04 |

- 4 PC atteignent en 7 tours environ le niveau qu'un PC seul atteint en 16, et 8 PC en 6 tours.
  Plus de PC aide donc, mais de moins en moins : 8 PC ne vont pas 8 fois plus vite.
- Tout au début d'un entraînement, plusieurs PC ne vont pas plus vite qu'un seul : ils apprennent
  tous la même chose. Le modèle commun doit donc partir d'une base déjà entraînée.
- Entraîner seulement une tranche du modèle par PC économise la mémoire et les envois, mais dans
  ces essais ça n'allait pas plus vite qu'un PC seul.
- Chaque PC doit garder l'élan de son optimiseur d'un tour à l'autre. Sans ça, presque tout son
  travail était perdu.
- Ce sont de faux PC, un modèle minuscule et un seul tirage par essai : une tendance, pas une garantie.

### Quelle taille ta carte peut-elle entraîner ?

```bash
python -m jaris.mesure
```

Ce test de quelques minutes essaie des modèles de 110 millions à 1 milliard de paramètres, avec
quatre façons d'entraîner, et s'arrête dès que la carte (ou la mémoire du PC) est pleine.

| Façon | Ce qu'elle change |
|---|---|
| classique | comme la version 2 |
| econome | refait les calculs intermédiaires au lieu de les garder en mémoire (un peu plus lent) |
| leger | économe, avec en plus l'optimiseur Adafactor, qui prend deux fois moins de place |
| deporte | économe, avec l'optimiseur dans la mémoire du PC (RAM) et le modèle en demi-précision sur la carte (`jaris/deporte.py`) |

Première mesure, sur une GeForce RTX 3070 de 8 Go sous Windows (environ 6 Go libres), avant
l'ajout de la façon « deporte » et du calcul des scores par morceaux :

| Façon | Plus gros modèle qui tient | Mémoire | Vitesse |
|---|---|---|---|
| classique | 237 millions | 5,9 Go | 9 238 jetons par seconde |
| econome | 237 millions | 4,7 Go | 10 290 jetons par seconde |
| leger | 438 millions | 5,0 Go | 5 095 jetons par seconde |

La façon « deporte » n'a encore jamais tourné sur une vraie carte graphique.

## Les fichiers

| Fichier | Rôle |
|---|---|
| `jaris/world.py` | le mini-Python : exécute un programme pas à pas, invente des programmes |
| `jaris/data.py` | les exemples du mini-Python : exécutions, demandes de programmes, phrases |
| `jaris/corpus.py` | le corpus de la version 2 : conversations, Wikipédia, mini-Python |
| `jaris/tokenizer.py` | transforme le texte en jetons (caractères en v1, morceaux de mots ensuite) |
| `jaris/model.py` | le réseau de neurones (un transformer à deux têtes) |
| `jaris/train.py`, `jaris/pc.py` | l'entraînement, et le diagnostic de ton PC |
| `jaris/evaluate.py`, `jaris/controle.json` | la note, sur 600 exemples jamais vus |
| `jaris/official.py` | l'examen officiel (lm-evaluation-harness) |
| `jaris/bareme.py` | ce qu'est l'examen officiel : ses tests, ses poids, les modèles de comparaison |
| `jaris/lecons.py` | le correcteur des leçons écrites par un modèle professeur (`python -m jaris.lecons cahier.jsonl`) |
| `jaris/reglage.py` | l'essai de plusieurs réglages d'apprentissage sur la vraie sauvegarde, avant de continuer |
| `jaris/atelier.py` | l'atelier : fait écrire ces leçons par un modèle professeur, des milliers de fois |
| `jaris/boucle.py` | un essai à part : un Jaris « en boucle » contre un Jaris ordinaire, à calcul égal |
| `jaris/commun.py`, `jaris/centre.py`, `jaris/poste.py` | l'entraînement à plusieurs : la fusion vérifiée, le serveur commun, le PC qui aide |
| `jaris/examen.py` | l'examen à 4 niveaux |
| `jaris/mesure.py`, `jaris/deporte.py` | mesure le plus gros modèle que ta carte graphique peut entraîner ; l'optimiseur qui vit dans la RAM |
| `jaris/grand.py`, `jaris/flux.py`, `jaris/vocabulaire.json` | l'entraînement du grand modèle, ses textes au fil de l'eau, son tokenizer |
| `jaris/vitesse.py` | cherche le réglage le plus rapide du grand modèle sur ta carte |
| `jaris/versions.py`, `versions/` | le carnet des versions, avec Jaris qui tourne dans la page (`versions/jaris.js`) |
| `models/` | les versions entraînées et leurs notes |
| `chat.py`, `web/` | la page de discussion |
| `studio.py`, `web/studio.html` | le poste de pilotage de l'entraînement |
| `tests/` | `python -m pytest -q` |

## Les leçons d'un professeur

Jaris part de zéro, mais un autre modèle peut l'aider en lui écrivant des leçons : des questions suivies de leur
réponse, visées sur ce qu'il rate à l'examen officiel (dire bonjour, suivre une consigne à la lettre, répondre avec
les mots exacts d'un texte, dire quand il ne peut pas répondre).

- **L'atelier** (`jaris/atelier.py`) demande ces leçons à un modèle « professeur », des milliers de fois, en changeant
  à chaque envoi de sorte de leçon, de thème, d'angle, de lettres, de prénoms ou de nombres. Le professeur est
  n'importe quel modèle qui répond à une adresse au format « chat completions » : un modèle libre servi par vLLM sur
  une carte prêtée, ou un service payant. S'il faut une clé, l'atelier la demande au clavier sans l'afficher (ou la
  lit dans la variable d'environnement `JARIS_CLE_PROFESSEUR`) ; elle ne s'écrit jamais dans la commande.
  `--reglage nom=valeur` ajoute un réglage propre au service, `--prix` son tarif pour chiffrer le coût.
  L'atelier rappelle un service débordé, s'arrête net sur un refus (clé, crédit, nom du modèle) et s'arrête de
  lui-même quand le professeur se répète trop. Le cahier s'écrit dans le dossier `JarisModele`, hors du programme.
- **Le correcteur** (`jaris/lecons.py`) contrôle chaque leçon : il compte les mots et les phrases d'une consigne,
  vérifie qu'une réponse tirée d'un texte y figure mot pour mot, et jette les doublons, les questions de l'examen et
  les leçons qui nomment une autre IA. Ce qu'un programme ne sait pas juger est noté « à relire ».

```bash
python -m jaris.atelier --adresse http://localhost:8000/v1 --modele NOM --essai 5
```

```bash
python -m jaris.lecons cahier.txt --envoyer
```

- **Donner les leçons à lire à Jaris** : `--envoyer` range les leçons gardées dans `lecons.jsonl`, à côté du grand
  modèle, et les garde en ligne dans le dépôt privé du relais. L'entraînement, sur le PC ou sur une carte prêtée, va
  chercher les dernières avant chaque tour et les lit comme une sixième source (`jaris/flux.py`).
- **Leur part dans la lecture** dépend de la taille du cahier, relu 33 fois en tout sur le plan, sans jamais dépasser
  5 % de la lecture. Jaris lit d'abord le cahier dix fois de suite, en 2,5 % du plan (0,45 % de sa lecture pour un
  cahier de 0,2 million de jetons), puis le reste des relectures s'étale jusqu'à la fin. Étalées dès le début, ces
  leçons n'auraient fait que 0,04 % de la lecture, sans effet visible avant des semaines. Leur place est prise sur
  les pages web. Ces nombres sont un choix prudent, pas une mesure. Le contrôle sur des textes jamais lus ne
  contient pas de leçons : son erreur reste comparable.
- **Ce qui attend** : un « impossible de répondre » n'est lu qu'une fois relu par quelqu'un, parce qu'un sur dix
  environ est faux. Relue, la leçon porte le champ `verifie` : vrai, elle rejoint les autres ; faux, elle est jetée.
  Les faits simples sont lus tels quels.
- **Le tableau de bord** dit combien de jetons de leçons contient le cahier, et combien Jaris en a déjà lu.

Où ça en est : sur les 5 339 premières leçons écrites à la main avec un professeur, 4 728 sont données à lire à
Jaris (222 000 jetons) et 611 sont jetées : des doublons, des consignes de nombre de mots
ratées, des réponses qui ne sont pas mot pour mot dans le texte, et 31 leçons « texte » qui ne posaient aucune
question. Les 483 « impossible de répondre » ont été relus un par un : 56 étaient faux (la réponse était dans le
texte) et 30 douteux. L'atelier, lui, n'a pas encore tourné avec un vrai professeur. L'effet des leçons sur la note
de Jaris n'est pas encore mesuré.

## Le réglage de l'apprentissage

À 9,6 % de l'entraînement du grand modèle, Jaris n'apprenait presque plus. Son erreur sur des textes jamais lus était
de 3,03 à 5,5 % et de 2,97 à 9,6 % (12 heures de carte louée), et sa note à l'examen officiel restait vers 9 sur 65.
Sa lecture était saine : des textes nouveaux, à la bonne vitesse.

La piste : chaque correction des poids se fait sur 32 textes, avec une vitesse d'apprentissage prévue pour des
corrections bien plus grosses. Les recettes connues, pour un modèle de cette taille, lisent 250 à 500 textes avant
chaque correction. Avec de petites corrections, le modèle avance vite au début, puis piétine.

`jaris/reglage.py` le vérifie sur la vraie sauvegarde, avant de continuer :

- quatre réglages : l'actuel, des corrections 4 fois plus grosses, 8 fois plus grosses, et une vitesse d'apprentissage
  divisée par 3 ;
- chacun repart de la même sauvegarde et lit les mêmes textes jamais lus, dans le même ordre (40 millions de jetons,
  une demi-heure sur une A100) ;
- l'erreur est mesurée avant, pendant et après, sur les textes du contrôle et sur des textes frais des sources de
  l'entraînement ;
- rien n'est gardé des essais : l'entraînement reprend ensuite de la sauvegarde.

Tout passe par le relais (`jaris/relais.py`), sans toucher à la machine :

| Fichier gardé en ligne | Ce qu'il contient |
|---|---|
| `essais/demande.json` | la demande d'essai : un nom (`id`), et si besoin d'autres réglages à essayer |
| `essais/reglage.json` | le résultat, complété après chaque réglage |
| `reglage.json` | le réglage retenu : `grossir` (des corrections N fois plus grosses) et `lr` (la vitesse d'apprentissage) |

Sur une carte louée, `vast.sh` fait l'essai demandé avant de lancer l'entraînement ; une coupure ne fait perdre que
le réglage en cours. Le réglage retenu est relu à chaque tour (`jaris/colab.py`), puis il reste dans la sauvegarde :
le PC le reprend tout seul. À la main : `python -m jaris.grand --grossir 8`.

**L'essai du 30 décembre 2026**, sur une A100 de 40 Go, depuis la sauvegarde à 9,59 % (`models/essai_reglage.json`).
Chaque réglage a lu les mêmes 40 millions de jetons, en 36 minutes :

| Réglage | Textes par correction | Erreur sur le contrôle, avant puis après | Sur des textes frais |
|---|---|---|---|
| l'actuel | 32 | 2,888 puis 2,780 | 2,611 puis 2,534 |
| corrections 4 fois plus grosses | 128 | 2,888 puis 2,688 | 2,611 puis 2,431 |
| corrections 8 fois plus grosses | 256 | 2,888 puis 2,681 | 2,611 puis 2,420 |
| vitesse d'apprentissage divisée par 3 | 32 | 2,888 puis 2,691 | 2,611 puis 2,427 |

Deux choses s'y lisent. Même avec le réglage de départ, l'erreur baisse de 0,11 en 36 minutes, alors qu'il avait fallu
12 heures pour en gagner 0,06 : la cause principale du piétinement était la relecture des mêmes textes (corrigée,
voir « Chaque texte n'est lu qu'une fois »). Et les trois autres réglages font presque deux fois mieux, en arrivant
presque au même point : les corrections étaient bien trop bruitées pour le pas qu'elles faisaient.

Réglage retenu, avec l'accord de Léo : **des corrections 8 fois plus grosses** (256 textes), le meilleur de peu sur
toutes les mesures et le plus proche des recettes connues. Il est rangé en ligne (`reglage.json`). Ce que l'essai ne
dit pas : 36 minutes montrent le gain immédiat, pas la vitesse sur plusieurs jours. C'est la courbe du contrôle qui le
dira.

## Sur une carte louée (Vast.ai)

Une carte louée à l'heure peut coûter bien moins cher qu'une carte prêtée par Colab. `vast.sh` y lance l'entraînement
comme le fait la case Colab : il reprend la sauvegarde gardée en ligne, entraîne par tours de 2 heures, renvoie la
sauvegarde après chaque tour, et attend son tour si une autre machine entraîne déjà. Si un essai de réglage est demandé
en ligne (voir plus haut), il le fait d'abord.

Dans le modèle de lancement de Vast.ai (une image avec PyTorch), la case « On-start Script » tient en une ligne :

```bash
curl -fsSL https://raw.githubusercontent.com/Leo6432/jaris-WorldModel/claude/quirky-noether-c8h8af/vast.sh | bash
```

Le jeton Hugging Face se range dans les variables d'environnement du compte Vast.ai, sous le nom `HF_TOKEN`. Il faut
une carte de 32 Go ou plus pour la façon d'entraîner la plus rapide, et 60 Go de disque. Le tableau de bord du PC
(`python studio.py --grand --relais`) montre l'avancement de la machine louée. Quand l'entraînement s'arrête, la machine
continue de coûter tant qu'elle n'est pas mise en pause sur Vast.ai.

**Sur une machine payée à l'heure que personne ne met en pause** (Amazon, Google…), le même script se lance depuis le
texte de démarrage de la machine, avec deux protections :

```bash
#!/bin/bash
export HOME=/root HF_TOKEN="le jeton Hugging Face" JARIS_MACHINE="Amazon" JARIS_TRAVAIL=/opt/jaris
export JARIS_ETEINDRE=1 JARIS_HEURES=100 JARIS_TOUR=6
curl -fsSL https://raw.githubusercontent.com/Leo6432/jaris-WorldModel/claude/quirky-noether-c8h8af/vast.sh | bash
```

`JARIS_ETEINDRE=1` éteint la machine dès qu'elle n'a plus rien à faire : rien n'a pu démarrer, l'entraînement s'est
arrêté, ou une autre machine entraîne toujours au bout d'une demi-heure. `JARIS_HEURES=100` arrête l'entraînement
proprement après 100 heures, sa sauvegarde envoyée en ligne. `JARIS_TOUR=6` espace les sauvegardes en ligne, parce que
ces hébergeurs font payer l'envoi vers Internet. Le script trouve PyTorch dans les images « Deep Learning » d'Amazon
(`/opt/pytorch`) et de Google (`/opt/conda`). Pas encore essayé sur une vraie machine d'Amazon ou de Google.

Une telle machine n'a souvent ni clé ni terminal. Ce qu'elle a à dire se lit donc sur sa console (chez Amazon : « Actions »,
« Surveillance et dépannage », « Obtenir le journal système ») : le compte et le type du jeton, ce qu'il voit de la sauvegarde en
ligne, puis, à chaque échec de l'entraînement, les dernières lignes de son journal. Un jeton refusé est dit dès le démarrage, et la
machine s'éteint sans attendre. Pour essayer un jeton avant de louer : `python -m jaris.relais --verifier --jeton` (il se colle
sans s'afficher).

**Sur un Mac ?** L'entraînement est écrit pour les cartes NVIDIA. Pour savoir ce que donnerait un Mac à puce Apple sans rien
changer, un essai rapide fabrique le grand modèle avec des poids tirés au hasard, lui fait faire quelques calculs et dit ses
jetons par seconde : `python3 -m jaris.mac` (il ne demande que PyTorch, ne télécharge rien et n'écrit rien). C'est un ordre de
grandeur, un peu optimiste. Mesuré sur un MacBook Pro à puce M5 Pro : 1 277 jetons par seconde avec un texte à la fois
(deux textes ne tiennent pas en mémoire), soit la moitié du PC à RTX 3070 et quinze fois moins qu'une A100.

**Sur Kaggle**, une carte graphique prêtée gratuitement (une trentaine d'heures par semaine, par séances de 12 heures au
plus). Dans un notebook, avec « Accelerator » réglé sur une carte graphique, « Internet » allumé et le jeton Hugging Face
rangé dans « Add-ons », « Secrets » sous le nom `HF_TOKEN`, une seule cellule :

```python
import urllib.request
exec(urllib.request.urlopen("https://raw.githubusercontent.com/Leo6432/jaris-WorldModel/claude/quirky-noether-c8h8af/kaggle.py").read())
```

Puis « Save Version », « Save & Run All » : la séance tourne toute seule, navigateur fermé, et s'arrête proprement avant
la limite des 12 heures, sa sauvegarde envoyée en ligne (`kaggle.py`). Pas encore essayé sur une vraie séance Kaggle.

Où ça en est : le script a entraîné le grand modèle sur une vraie machine louée (une A100 de 40 Go, de 5,5 % à 10 %),
à 18 900 jetons par seconde. Sur une offre aux enchères, la machine est mise en pause dès qu'une offre plus haute
arrive : elle reprend toute seule quand son offre redevient la plus haute.

## Un essai : Jaris « en boucle »

Dory 2.0 (NVIDIA, décembre 2026) relit plusieurs fois ses couches du milieu sur chaque jeton, avec les mêmes poids : il
réfléchit plus longtemps sans avoir plus de paramètres, mais chaque tour coûte du calcul. Or ce qui limite
l'entraînement de Jaris, c'est le calcul. `jaris/boucle.py` pose donc la question à petite échelle, sans toucher au
grand modèle : à calcul égal, qui apprend le mieux ?

```bash
python -m jaris.boucle
```

Quatre petits modèles de même largeur lisent les mêmes textes dans le même ordre : un normal, son témoin (parti d'autres
poids, pour savoir ce qui n'est que du hasard), un « en boucle » avec autant de paramètres (il calcule plus par jeton,
donc il lit moins de jetons), et un « en boucle léger » avec autant de calcul et moins de couches. On compare leur
erreur sur des textes jamais lus et leur note à l'examen du jour.

Où ça en est : l'essai tourne de bout en bout (vérifié sur de tout petits modèles, trop petits pour conclure). Le vrai
essai, sur une carte graphique, n'est pas encore fait. La boucle est une version simple de celle de Dory 2.0, et un
petit modèle ne dit pas tout d'un modèle d'un milliard de paramètres : c'est un premier tri, pas une preuve.

## Les limites de la version 1

- Son Python est minuscule : nombres entiers jusqu'à 999, textes, listes, `for`, `while`, `if`,
  `print`, `len`, `append`. Pas de fonctions, pas de `import`.
- Elle connaît une trentaine de sortes de demandes. Hors de ça, elle répond qu'elle ne sait pas, ou
  elle se trompe.
- Elle répond à un message à la fois, sans mémoire de la discussion.

## Noter une version

Deux mesures, toujours les mêmes d'une version à l'autre.

**L'examen officiel** fait passer les vrais tests de
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), sur 100 points :
parler français (15), comprendre les consignes (15), coder (20), raisonner (15), puis chercher sur
Internet (15) et utiliser des outils (20). Les 35 derniers points demandent un agent complet et ne
sont pas encore testés. Le protocole est décrit en haut de `jaris/official.py`.

```bash
pip install -r tests/requirements.txt
```

Il existe en deux versions. Elles font passer les mêmes 18 tests et calculent la note de la même façon :

| | Rapide | Complet |
|---|---|---|
| Questions | 100 par test, tirées au sort une fois pour toutes : 1 771 | toutes : 21 389 |
| Sert à | suivre les progrès aux grandes étapes | donner la note finale |
| Résultat | `.rapide.json`, à côté du modèle | `.officiel.json`, à côté du modèle |

```bash
python -m jaris.official --rapide
```

```bash
python -m jaris.official
```

**Depuis le tableau de bord** (`python studio.py --grand`), le bloc « Examen officiel » fait tout ça avec des boutons.
Il a deux cases, une pour l'examen rapide et une pour l'examen complet. Dans chacune : lancer l'examen de Jaris,
mesurer les modèles de comparaison, voir le temps qu'il reste, arrêter, et comparer les résultats sur un graphique.
L'entraînement doit être arrêté : la carte ne peut pas faire les deux.

**Ce qui a basculé d'un examen rapide à l'autre.** L'examen rapide pose toujours les mêmes questions, et garde la note de
chacune. Deux examens qui ont presque la même note peuvent ne pas réussir les mêmes questions : cinq de plus sur cent,
c'est peut-être cinq gagnées, ou vingt gagnées et quinze perdues. Cette commande le dit, test par test, entre les deux
derniers examens rapides, puis depuis le tout premier examen gardé :

```bash
python -m jaris.official --grand --bascules
```

Les examens passés avant cet ajout n'ont gardé que leur total.

**Ce que Jaris a vraiment répondu.** L'examen rapide garde aussi, pour chaque question, la fin de la question, la réponse
de Jaris et la réponse attendue (`commun.rapide.reponses.json`, à côté du modèle, puis une copie par examen rangée sous
le nombre de jetons lus). Une réponse peut être bonne et comptée fausse, parce que le test attend une forme précise :
avec ce fichier, ça se voit. Pour lire les premières questions ratées d'un test :

```bash
python -m jaris.official --grand --reponses french_bench_trivia
```

**Un repère plus haut : Mistral-7B**, le premier modèle de Mistral AI (`mistralai/Mistral-7B-Instruct-v0.1`, septembre 2023). Il
est sept fois plus gros que Jaris : ce n'est pas un rival à battre, c'est une marche au-dessus. Il pèse 13,5 Go ; sur une carte
trop petite pour lui, il est chargé allégé en 4 bits (`pip install bitsandbytes`), ce qui le fait répondre un peu moins bien que
l'original, et son résultat le dit. Pas encore mesuré, et le chargement allégé n'a pas encore tourné sur une vraie carte.

**Deux autres modèles pour comparer** : LFM2-700M et Qwen3.5-0.8B passent le même examen, dans les
mêmes conditions que Jaris (la question posée comme un message, 256 jetons au plus par réponse). Jaris ne s'en sert
jamais. Chacun se mesure une seule fois à l'examen rapide et une seule fois à l'examen complet, puis son résultat
est gardé dans `models/references/` : le bouton « Mesurer les modèles de comparaison » du tableau de bord, ou

```bash
python -m jaris.official --rapide --reference toutes
```

- Pendant l'examen, le programme dit le temps qu'il reste. Avant d'en savoir assez, il donne un ordre de grandeur :
  10 minutes en rapide et 1 heure en complet sur une carte graphique, 2 heures et une demi-journée sans carte.
  Ces ordres de grandeur ne sont pas mesurés sur une carte ; après un premier examen, il se sert de sa vraie durée.
- Un examen arrêté reprend où il s'était arrêté. Si le modèle a appris entre-temps, il recommence au début.
- Jaris peut repasser l'examen, rapide ou complet, quand on veut, même avec la même sauvegarde. Un modèle de
  comparaison, lui, ne passe chaque examen qu'une fois : ensuite son bouton disparaît, et `--refaire` ne le
  concerne pas.
- Chaque examen terminé de Jaris ajoute un point à une courbe du tableau de bord : sa note au fil de son
  entraînement, avec en pointillés le meilleur des modèles de comparaison.
- `--grand` note le grand modèle de ce PC. Arrête d'abord l'entraînement : la carte ne peut pas faire les deux.
- Avec le relais, les résultats de l'examen sont gardés en ligne, à côté de la sauvegarde (dossier `examens` du dépôt
  privé) : passés sur une carte prêtée, ils se retrouvent sur le PC, et un modèle déjà mesuré ne l'est pas deux fois.
- Avec le relais, l'examen va d'abord chercher la sauvegarde en ligne si elle est plus avancée que celle de la
  machine (`--depot`, ce que fait le bouton du tableau de bord). De même, le tableau de bord montre l'avancement de
  la sauvegarde en ligne quand la machine n'en a qu'une copie plus ancienne.
- Deux tests passent en plus, hors note : MGSM (des problèmes de maths en français) et, à l'examen complet
  seulement, CRUXEval (deviner ce que renvoie une fonction). CRUXEval demande 10 réponses par question : il est
  trop long pour l'examen rapide. Ce que Jaris devine d'un programme est déjà suivi, pendant l'entraînement, par
  la note « Code » de son examen de tous les jours.
- S'il y a une carte graphique, l'examen s'en sert, et le modèle répond à plusieurs questions à la fois. Il écrit
  alors exactement les mêmes réponses qu'une par une : les tests le vérifient, et c'est vérifié aussi sur le grand
  modèle. Cette partie n'a pas encore tourné sur une vraie carte.
- Les tests de code lancent ce que le modèle écrit. Sous Linux, c'est la vérification de Hugging Face qui le fait. Sous
  Windows, elle refuse de tourner : `jaris/official.py` la remplace par la sienne (un processus à part, un temps limité,
  les fonctions qui effacent ou lancent des programmes neutralisées). Sur huit programmes d'essai, les deux donnent les
  mêmes résultats ; la version Windows n'a pas encore tourné sur un vrai PC Windows.

**Le contrôle maison** (`python -m jaris.evaluate`) mesure ce que la version a appris dans son
mini-Python.

Les résultats s'enregistrent test par test : on peut faire passer l'examen en plusieurs fois avec `--tests`, ou
noter une sauvegarde précise avec `--modele CHEMIN/commun.pt --sortie FICHIER.json`.

Premier examen rapide du grand modèle, à 4,6 % de son entraînement (911 millions de jetons lus), passé sur une
carte graphique et relevé sur le tableau de bord (`models/grand.examens.json`) :

| Examen rapide | Grand modèle à 4,6 % | Version 1 | Au hasard |
|---|---|---|---|
| Parler français | 4,3 sur 15 | 2,9 | 3,1 |
| Comprendre les consignes | 0,9 sur 15 | 1,1 | – |
| Coder | 0 sur 20 | 0 | – |
| Raisonner | 3,2 sur 15 | 2,9 | 3,8 |
| **Modèle seul** | **8,4 sur 65** | **6,9** | **6,8** |

Il dépasse à peine le hasard : il lit le français, mais il ne sait pas encore répondre par écrit ni coder.

Les deux modèles de comparaison, au même examen rapide, mesurés une fois sur une A100 (`models/references/`) :

| Examen rapide | Jaris à 4,6 % | LFM2-700M | Qwen3.5-0.8B | Au hasard |
|---|---|---|---|---|
| Parler français, sur 15 | 4,3 | 5,7 | 5,5 | 3,1 |
| Comprendre les consignes, sur 15 | 0,9 | 6,5 | 7,2 | – |
| Coder, sur 20 | 0 | 2,0 | 1,1 | – |
| Raisonner, sur 15 | 3,2 | 6,0 | 4,2 | 3,8 |
| **Modèle seul, sur 65** | **8,4** | **20,2** | **18,0** | **6,8** |

En grammaire, les trois font la même note (64 %). L'écart vient de ce que Jaris ne sait pas encore faire : suivre
une consigne, répondre à une question sur un texte, écrire du code.

Les premiers tests officiels, eux, avaient été passés sans carte graphique sur la même sauvegarde. Ces six tests
sont passés en complet (`models/grand.officiel.json`) puis en rapide (`models/grand.rapide.json`), pour comparer :

| Test officiel | Complet | Rapide | Version 1 (complet) | Au hasard |
|---|---|---|---|---|
| Grammaire | 67,2 % | 64 % | 17,6 % | 25 % |
| Vocabulaire | 61,3 % | 62 % | 16,0 % | 25 % |
| Lecture (71 questions, les mêmes) | 39,4 % | 39,4 % | 22,5 % | 25 % |
| Questions oui-non | 49,4 % | 57 % | 50,0 % | 50 % |
| Culture générale, MMLU | 24,3 % | 24 % | 23,8 % | 25 % |
| Sciences, ARC | 19,3 % | 19 % | 18,5 % | 25 % |

Un test seul peut s'écarter de plusieurs points en rapide : le tirage des questions oui-non contient 56 fois
l'une des deux réponses et 44 fois l'autre, et un modèle qui répond toujours pareil y gagne 6 points. La note
totale bouge moins : la version 1 obtient 6,9 points sur 65 en rapide (`models/v1.rapide.json`) et 7,6 en complet.

Il a appris la langue, pas encore les connaissances. Les autres tests ne sont pas encore passés.

## Version 1

Entraînée 50 minutes sur un processeur, à partir de poids tirés au hasard (100 676 exemples).

| Examen officiel | Points | Au hasard |
|---|---|---|
| Parler français | 2,9 sur 15 | 3,1 |
| Comprendre les consignes | 1,6 sur 15 | – |
| Coder | 0 sur 20 | – |
| Raisonner | 3,2 sur 15 | 3,8 |
| **Modèle seul** | **7,6 sur 65** | **6,8** |

C'est le niveau du hasard : la version 1 ne connaît qu'un mini-Python.

| Contrôle maison | Réponses exactes |
|---|---|
| Imagine le bon résultat (200 programmes lancés pour de vrai) | 52 % |
| Imagine chaque ligne sans une seule erreur (431 programmes) | 50 % |
| Écrit exactement le programme demandé (120 demandes) | 97,5 % |
| Répond la bonne phrase en français (22 messages) | 68 % |
| Dit « je ne sais pas » quand il faut (27 questions) | 100 % |

Le détail, les pistes pour la suite et une zone pour essayer Jaris sont dans `versions/index.html`.
