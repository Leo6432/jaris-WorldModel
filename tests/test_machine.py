"""Les relevés de la machine (jaris/machine.py) pour le tableau de bord : jamais un nombre inventé, jamais un plantage."""
import subprocess
import types

from jaris import machine


def smi(text):
    return lambda *a, **k: types.SimpleNamespace(stdout=text)


def test_graphics_cards_are_read_from_the_nvidia_tool():
    one = machine.cards(smi("71, 97, 4710, 8192, 212.40, 68, NVIDIA GeForce RTX 3070\n"))
    assert one == [dict(temperature=71.0, utilisation=97.0, memoire_prise=4.6, memoire=8.0, watts=212.4, ventilateur=68.0, nom="NVIDIA GeForce RTX 3070")]
    eight = machine.cards(smi("".join(f"{60 + i}, 100, 150000, 183359, [N/A], [N/A], NVIDIA B200\n" for i in range(8))))
    assert len(eight) == 8 and eight[7]["temperature"] == 67 and eight[0]["watts"] is None and eight[0]["memoire"] == 179.06     # serveur : pas de ventilateur lisible
    assert machine.cards(smi("")) == [] and machine.cards(smi("ligne inattendue\n")) == []

    def absent(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    def slow(*a, **k):
        raise subprocess.TimeoutExpired("nvidia-smi", 5)
    assert machine.cards(absent) == [] and machine.cards(slow) == []                   # pas de pilote, ou pilote bloqué : rien, sans erreur


def test_memory_and_processor_of_this_computer_can_be_read():
    seen = machine.ram()
    assert seen and 0 < seen["prise"] <= seen["total"]
    idle, total = machine.ticks()
    assert 0 <= idle <= total


def test_each_reading_keeps_one_line_for_the_curves():
    clock, pace = iter(range(1000, 2000, 5)), iter([2974, None, 2950])
    beats = iter([(100, 1000), (150, 1100), (150, 1100), (160, 1200)])                 # repos, total
    heat = iter([[dict(temperature=70.0, utilisation=90.0, memoire_prise=4.6)], [dict(temperature=72.0, utilisation=100.0, memoire_prise=4.6),
                                                                                  dict(temperature=81.0, utilisation=50.0, memoire_prise=2.0)], []])
    w = machine.Watch(keep=2, pace=lambda: next(pace), read_cards=lambda: next(heat), read_ram=lambda: dict(prise=12.4, total=63.9),
                      read_ticks=lambda: next(beats), clock=lambda: next(clock))
    assert w.look() == dict(cartes=[dict(temperature=70.0, utilisation=90.0, memoire_prise=4.6)], ram=dict(prise=12.4, total=63.9), processeur=None)
    assert list(w.past) == [[1000, 70.0, 90.0, 4.6, 12.4, None, 2974]]                 # premier relevé : pas encore de mesure du processeur
    w.look()                                                                           # deux cartes : la plus chaude, l'utilisation moyenne, la mémoire en tout
    assert w.past[-1] == [1005, 81.0, 75.0, 6.6, 12.4, 50.0, None] and w.now["processeur"] == 50.0
    w.look()                                                                           # plus de carte lisible, horloge du processeur figée : des vides, pas des zéros
    assert w.past[-1] == [1010, None, None, None, 12.4, None, 2950] and len(w.past) == 2

    def broken():
        raise OSError("illisible")
    blind = machine.Watch(read_cards=lambda: [], read_ram=lambda: None, read_ticks=broken, clock=lambda: 5)
    assert blind.look() == dict(cartes=[], ram=None, processeur=None) and list(blind.past) == [[5, None, None, None, None, None, None]]
