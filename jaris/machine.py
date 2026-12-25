"""Ce que fait la machine pendant l'entraînement : cartes graphiques, mémoire, processeur. Pour la page de pilotage (studio.py).

Rien à installer : l'outil du pilote NVIDIA (nvidia-smi) pour les cartes, le système pour le reste. Ce qui ne peut pas
être lu vaut None : la page affiche « — » au lieu d'un nombre inventé.
"""
import ctypes
import subprocess
import sys
import threading
import time
from collections import deque

FIELDS = ("temperature.gpu", "utilization.gpu", "memory.used", "memory.total", "power.draw", "fan.speed", "name")
NAMES = ("temperature", "utilisation", "memoire_prise", "memoire", "watts", "ventilateur", "nom")
GB = 2 ** 30


def number(text):
    try:
        return float(text)
    except ValueError:                                      # « [N/A] », « [Not Supported] »
        return None


def cards(run=subprocess.run):
    """Les cartes graphiques NVIDIA, une par ligne : température (°C), utilisation (%), mémoire (Go), puissance (W), ventilateur (%)."""
    try:
        out = run(["nvidia-smi", f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in out.stdout.strip().splitlines():
        cells = [c.strip() for c in line.split(",", len(FIELDS) - 1)]
        if len(cells) != len(FIELDS):
            continue
        card = dict(zip(NAMES[:-1], map(number, cells[:-1])), nom=cells[-1])
        for key in ("memoire_prise", "memoire"):            # nvidia-smi compte en Mio
            if card[key] is not None:
                card[key] = round(card[key] / 1024, 2)
        found.append(card)
    return found


def ram():
    """La mémoire vive du PC, en Go : celle qui est prise, et le total. None si on ne peut pas la lire."""
    try:
        if sys.platform == "win32":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(name, ctypes.c_ulonglong) for name in
                                                                                    ("total", "free", "a", "b", "c", "d", "e")]
            status = Status()
            status.length = ctypes.sizeof(Status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            total, free = status.total, status.free
        else:
            with open("/proc/meminfo") as f:
                rows = dict(line.split(":", 1) for line in f)
            total, free = (int(rows[key].split()[0]) * 1024 for key in ("MemTotal", "MemAvailable"))
    except (OSError, KeyError, ValueError, AttributeError):
        return None
    return dict(prise=round((total - free) / GB, 1), total=round(total / GB, 1))


def ticks():
    """Le temps de repos et le temps total du processeur depuis le démarrage du PC (dans l'unité du système)."""
    if sys.platform == "win32":
        idle, kernel, user = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            raise OSError("GetSystemTimes")
        return idle.value, kernel.value + user.value         # le temps « noyau » de Windows contient déjà le repos
    with open("/proc/stat") as f:
        cells = [int(x) for x in f.readline().split()[1:]]
    return cells[3] + cells[4], sum(cells)


class Watch:
    """Relève la machine toutes les `every` secondes et garde la dernière heure, pour les courbes de la page."""

    def __init__(self, every=5, keep=720, pace=lambda: None, read_cards=cards, read_ram=ram, read_ticks=ticks, clock=time.time):
        self.every, self.pace, self.read_cards, self.read_ram, self.read_ticks, self.clock = every, pace, read_cards, read_ram, read_ticks, clock
        self.now, self.past, self.before, self.thread = dict(cartes=[], ram=None, processeur=None), deque(maxlen=keep), None, None

    def busy(self):
        """Part du temps où le processeur a travaillé depuis le relevé précédent, en %."""
        try:
            idle, total = self.read_ticks()
        except (OSError, ValueError, IndexError, AttributeError):
            return None
        before, self.before = self.before, (idle, total)
        if not before or total <= before[1]:
            return None
        return round(100 * (1 - (idle - before[0]) / (total - before[1])), 1)

    def look(self):
        """Un relevé. La ligne gardée : heure, température la plus haute, utilisation moyenne des cartes, mémoire des cartes, RAM, processeur, vitesse."""
        found, memory, cpu = self.read_cards(), self.read_ram(), self.busy()
        self.now = dict(cartes=found, ram=memory, processeur=cpu)

        def over(key, how):
            values = [c[key] for c in found if c.get(key) is not None]
            return round(how(values), 1) if values else None

        self.past.append([round(self.clock()), over("temperature", max), over("utilisation", lambda v: sum(v) / len(v)), over("memoire_prise", sum),
                          memory["prise"] if memory else None, cpu, self.pace()])
        return self.now

    def start(self):
        def loop():
            while True:
                try:
                    self.look()
                except Exception:                           # un relevé raté ne doit jamais arrêter les suivants
                    pass
                time.sleep(self.every)

        if self.thread is None:
            self.thread = threading.Thread(target=loop, daemon=True)
            self.thread.start()
