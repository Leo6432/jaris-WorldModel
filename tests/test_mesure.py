"""Le mode économe du modèle et le test de mémoire (jaris/mesure.py)."""
import torch
import torch.nn.functional as F

from jaris import mesure
from jaris.model import Jaris


def loss_and_grads(thrifty):
    torch.manual_seed(0)
    model = Jaris(50, 32, 3, 2, 24, horizon=4)
    model.thrifty = thrifty
    for b in model.blocks:                                   # sinon chaque couche ne change rien au départ
        torch.nn.init.normal_(b.mix.weight, std=.05)
        torch.nn.init.normal_(b.down.weight, std=.05)
    x = torch.randint(0, 50, (4, 17), generator=torch.Generator().manual_seed(1))
    scores, _, state = model(x[:, :-1], state=True)
    loss = F.cross_entropy(scores.flatten(0, 1), x[:, 1:].flatten()) + .2 * model.foresight(state)
    loss.backward()
    return loss.item(), {n: p.grad.clone() for n, p in model.named_parameters()}


def test_thrifty_mode_computes_exactly_the_same_corrections():
    loss, grads = loss_and_grads(False)
    loss2, grads2 = loss_and_grads(True)
    assert abs(loss - loss2) < 1e-6 and set(grads) == set(grads2)
    assert all(torch.allclose(grads[n], grads2[n], atol=1e-6) for n in grads)
    assert any(g.abs().max() > 1e-4 for n, g in grads.items() if n.startswith("blocks.0."))


def test_thrifty_mode_does_not_change_writing():
    torch.manual_seed(0)
    model = Jaris(50, 32, 2, 2, 24).eval()
    x = torch.randint(0, 50, (1, 10))
    plain = model(x)[0]
    model.thrifty = True
    assert torch.equal(model(x)[0], plain) and len(model(x)[1]) == 2


def test_each_method_trains_a_small_model():
    for method in mesure.METHODS:
        r = mesure.attempt(32, 2, 2, method, "cpu", seqs=2, length=16, vocab=64)
        assert r["tient"] and r["vitesse"] > 0 and r["parametres"] > 0, r


def test_the_light_optimizer_learns():
    torch.manual_seed(0)
    model = Jaris(40, 32, 2, 2, 24)
    model.thrifty = True
    opt = torch.optim.Adafactor(model.parameters(), lr=1e-2, foreach=False)
    errors = []
    for i in range(60):
        x = (torch.randint(0, 40, (8, 1)) + torch.arange(25)) % 40          # chaque jeton = le précédent plus un
        loss = F.cross_entropy(model(x[:, :-1])[0].flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        errors.append(loss.item())
    assert errors[-1] < errors[0] - .5


def test_measure_stops_at_the_first_size_that_fails():
    said = []
    found = mesure.measure("cpu", [(32, 2, 2), (30, 2, 4), (48, 2, 2)], say=said.append, seqs=2, length=16, vocab=64)
    for rows in found.values():                              # 30 de large avec 4 têtes : impossible, donc on s'arrête là
        assert [r["tient"] for r in rows] == [True, False] and rows[1]["pourquoi"]
    assert set(mesure.best(found).values()) == {round(mesure.count(32, 2, 64) / 1e6)}
    assert any("non" in line for line in said)


def test_planned_sizes_are_valid_and_grow():
    sizes = [mesure.count(d, l) for d, l, h in mesure.SHAPES]
    assert sizes == sorted(sizes) and 100e6 < sizes[0] < 130e6 and 950e6 < sizes[-1] < 1050e6
    assert all(d % h == 0 and (d // h) % 2 == 0 for d, l, h in mesure.SHAPES)
