"""L'essai rapide de vitesse (jaris/mac.py) : il tourne sur n'importe quelle machine, sans rien télécharger ni rien changer."""
import torch

from jaris import mac


def test_the_quick_speed_trial_runs_anywhere_and_touches_nothing(tmp_path, monkeypatch):
    """Léo : « un test rapide juste pour voir les jetons par seconde, pas complètement changer »."""
    monkeypatch.chdir(tmp_path)
    said = []
    seen = mac.main(["--taille", "mini", "--textes", "1,2", "--tours", "1", "--contexte", "32"], said.append)
    assert seen["puce"] == mac.place() and set(seen["vitesses"]) == {1, 2} and seen["vitesse"] == max(seen["vitesses"].values()) > 0
    assert any("jetons par seconde, soit" in line for line in said) and any("une A100 louée (19 200 jetons par seconde)" in line for line in said)
    assert list(tmp_path.iterdir()) == []                                          # rien n'est écrit : ni sauvegarde ni réglage


def test_the_trial_counts_every_token_and_not_the_warm_up(monkeypatch):
    ticks, steps = iter([10., 14.]), []
    monkeypatch.setattr(mac, "step", lambda model, seqs, context, vocab, device, half: steps.append(seqs))
    assert mac.measure(None, 2, 100, 50, "cpu", False, 3, clock=lambda: next(ticks)) == 2 * 100 * 3 / 4      # 600 jetons en 4 secondes
    assert steps == [2, 2, 2, 2]                                                   # un calcul de mise en route, hors chronomètre, puis les trois comptés


def test_one_step_really_corrects_the_weights():
    model = mac.Jaris(64, 32, 2, 2, 16).train()
    before = [p.detach().clone() for p in model.parameters()]
    loss = mac.step(model, 2, 16, 64, "cpu", False)
    assert loss > 0 and all(p.grad is None for p in model.parameters())             # l'erreur est mesurée, les corrections appliquées puis oubliées
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_a_machine_too_small_says_so(monkeypatch):
    def full(*args, **kwargs):
        raise RuntimeError("MPS backend out of memory")
    monkeypatch.setattr(mac, "measure", full)
    said = []
    assert mac.main(["--taille", "mini", "--contexte", "16"], said.append) is None and "trop petite pour ce modèle" in said[-1]
