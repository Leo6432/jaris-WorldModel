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


def step_loss(model, x):
    state = model.read(x[:, :-1])
    return model.words(state, x[:, 1:]) + .2 * model.foresight(state)


def test_reading_then_scoring_in_pieces_gives_the_same_corrections():
    from jaris.model import Jaris
    x = torch.randint(0, 50, (4, 17), generator=torch.Generator().manual_seed(1))
    results = []
    for thrifty, pieced in ((False, False), (False, True), (True, True)):
        torch.manual_seed(0)
        model = Jaris(50, 32, 3, 2, 24, horizon=4)
        for b in model.blocks:
            torch.nn.init.normal_(b.mix.weight, std=.05)
            torch.nn.init.normal_(b.down.weight, std=.05)
        model.thrifty = thrifty
        if pieced:
            loss = step_loss(model, x)
        else:
            scores, _, state = model(x[:, :-1], state=True)
            loss = F.cross_entropy(scores.flatten(0, 1), x[:, 1:].flatten()) + .2 * model.foresight(state)
        loss.backward()
        results.append((loss.item(), {n: p.grad.clone() for n, p in model.named_parameters()}))
    for loss, grads in results[1:]:
        assert abs(loss - results[0][0]) < 1e-5
        assert all(torch.allclose(grads[n], g, atol=1e-6) for n, g in results[0][1].items())


def test_deported_optimizer_computes_the_same_as_adamw():
    from jaris.deporte import Deported
    from jaris.model import Jaris
    models = []
    for _ in range(2):
        torch.manual_seed(0)
        model = Jaris(50, 32, 2, 2, 24, horizon=4)
        for b in model.blocks:                               # sans ça, certaines corrections valent exactement zéro au départ,
            torch.nn.init.normal_(b.mix.weight, std=.05)     # et le moindre arrondi y change tout
            torch.nn.init.normal_(b.down.weight, std=.05)
        models.append(model)
    usual, mine = models
    reference = torch.optim.AdamW([dict(params=[p for p in usual.parameters() if p.ndim > 1], weight_decay=.1),
                                   dict(params=[p for p in usual.parameters() if p.ndim <= 1], weight_decay=0)], lr=3e-3, betas=(.9, .95))
    deported = Deported(mine, 3e-3)
    gen = torch.Generator().manual_seed(2)
    for i in range(6):
        x = torch.randint(0, 50, (4, 17), generator=gen)
        reference.zero_grad()
        step_loss(usual, x).backward()
        torch.nn.utils.clip_grad_norm_(usual.parameters(), 1.)
        reference.step()
        step_loss(mine, x).backward()
        deported.step()
    for (n, a), b in zip(usual.named_parameters(), mine.parameters()):
        assert torch.allclose(a, b, atol=2e-6), n
    assert all(p.grad is None for p in mine.parameters())


def test_half_precision_model_trains_with_the_deported_optimizer():
    import pytest
    from jaris.deporte import Deported, half
    from jaris.model import Jaris
    torch.manual_seed(0)
    model = half(Jaris(40, 32, 2, 2, 24, horizon=4), "cpu")
    model.thrifty = True
    assert model.embed.weight.dtype == torch.bfloat16 and model.turn.dtype == torch.float32
    opt = Deported(model, 1e-2)
    assert opt.exact[0].dtype == torch.float32
    errors = []
    try:
        for i in range(40):
            x = (torch.randint(0, 40, (8, 1)) + torch.arange(25)) % 40
            loss = step_loss(model, x)
            loss.backward()
            opt.step()
            errors.append(loss.item())
    except RuntimeError as e:
        if "not implemented" in str(e).lower() or "bfloat16" in str(e).lower():
            pytest.skip(f"ce processeur ne calcule pas en bfloat16 : {e}")
        raise
    assert errors[-1] == errors[-1] and errors[-1] < errors[0] - .3


def test_deported_optimizer_does_not_copy_the_weights():
    from jaris.deporte import Deported, half
    from jaris.model import Jaris
    model = Jaris(40, 32, 2, 2, 24, horizon=4)
    opt = Deported(model, 1e-2)
    assert all(e.data_ptr() == p.data_ptr() for e, p in zip(opt.exact, model.parameters()))      # les mêmes nombres, pas une copie
    before = [e.clone() for e in opt.exact]
    half(model, "cpu")                                       # le modèle part en demi-précision : les poids exacts ne bougent pas
    assert all(torch.equal(e, b) and e.dtype == torch.float32 for e, b in zip(opt.exact, before))
    assert all(p.dtype == torch.bfloat16 and p.data_ptr() != e.data_ptr() for e, p in zip(opt.exact, model.parameters()))
    again = Deported(model, 1e-2, memory=(opt.slow, opt.wide, 7))
    assert again.steps == 7 and again.slow is opt.slow


def test_deported_method_checks_the_pc_memory_first():
    r = mesure.attempt(1664, 28, 26, "deporte", "cpu", room=4 * mesure.GB)
    assert not r["tient"] and "RAM" in r["pourquoi"]
    memory = mesure.ram()
    assert memory is None or 0 < memory[1] <= memory[0]


def test_keeping_some_layers_in_memory_changes_nothing_to_the_corrections():
    def run(kept):
        torch.manual_seed(0)
        model = Jaris(50, 32, 4, 2, 24, horizon=4)
        for b in model.blocks:
            torch.nn.init.normal_(b.mix.weight, std=.05)
            torch.nn.init.normal_(b.down.weight, std=.05)
        model.thrifty, model.kept = True, kept
        x = torch.randint(0, 50, (4, 17), generator=torch.Generator().manual_seed(1))
        loss = step_loss(model, x)
        loss.backward()
        return loss.item(), [p.grad.clone() for p in model.parameters()]

    loss, grads = run(0)
    for kept in (1, 3, 4, 9):
        other, others = run(kept)
        assert abs(loss - other) < 1e-6 and all(torch.allclose(a, b, atol=1e-6) for a, b in zip(grads, others))


def test_speed_test_finds_and_ranks_settings(tmp_path):
    from jaris import grand, vitesse
    from jaris.model import Jaris
    torch.manual_seed(0)
    engine = grand.Engine(Jaris(64, 32, 4, 2, 32, horizon=4), "deporte", 1e-3, "cpu")
    before = [e.clone() for e in engine.opt.exact]
    said = []
    found = vitesse.search(engine, "cpu", seqs_to_try=(1, 2), rounds=2, say=said.append)
    assert [(r["sequences"], r["libres"], r["jetons"]) for r in found] == [(1, 4, 32), (2, 4, 64)] and len(said) == 2
    assert all(r["calcul"] > 0 and r["correction"] >= 0 for r in found)
    assert all(torch.equal(a, b) for a, b in zip(before, engine.opt.exact))                    # le test n'apprend rien au modèle
    assert vitesse.speed(2048, 1., 2.) == (16, 16 * 2048 / 18) and vitesse.speed(4096, 2., 2.)[0] == 8 and vitesse.spaced(1762) == "1 762"
    path = tmp_path / "vitesse.json"
    path.write_text('{"parametres": 990, "meilleur": {"sequences": 3, "groupe": 11, "libres": 7, "epingle": true}}', encoding="utf-8")
    assert grand.quick(path, 990) == dict(sequences=3, groupe=11, libres=7, epingle=True)
    assert grand.quick(path, 47) == {} and grand.quick(tmp_path / "absent.json", 990) == {}     # mesuré pour un autre modèle, ou jamais mesuré
    path.write_text("abîmé", encoding="utf-8")
    assert grand.quick(path, 990) == {}


def test_the_reserved_memory_zone_is_only_used_on_a_graphics_card():
    from jaris.deporte import Deported
    from jaris.model import Jaris
    opt = Deported(Jaris(40, 32, 2, 2, 24), 1e-3, pinned=True)
    assert opt.pinned and all(opt.staged(p) is None for p in opt.params)


def test_overlapped_corrections_compute_the_same_as_adamw_once_landed():
    from jaris.deporte import Deported
    from jaris.model import Jaris
    models = []
    for _ in range(2):
        torch.manual_seed(0)
        model = Jaris(50, 32, 2, 2, 24, horizon=4)
        for b in model.blocks:
            torch.nn.init.normal_(b.mix.weight, std=.05)
            torch.nn.init.normal_(b.down.weight, std=.05)
        models.append(model)
    usual, mine = models
    reference = torch.optim.AdamW([dict(params=[p for p in usual.parameters() if p.ndim > 1], weight_decay=.1),
                                   dict(params=[p for p in usual.parameters() if p.ndim <= 1], weight_decay=0)], lr=3e-3, betas=(.9, .95))
    overlapped = Deported(mine, 3e-3, overlap=True)
    gen = torch.Generator().manual_seed(2)
    for i in range(6):
        x = torch.randint(0, 50, (4, 17), generator=gen)
        reference.zero_grad()
        step_loss(usual, x).backward()
        torch.nn.utils.clip_grad_norm_(usual.parameters(), 1.)
        reference.step()
        step_loss(mine, x).backward()
        overlapped.step()
        assert all(p.grad is None for p in mine.parameters())            # la carte peut repartir tout de suite
        overlapped.land()                                               # ici on attend : aucun retard, donc le même calcul
    for (n, a), b, e in zip(usual.named_parameters(), mine.parameters(), overlapped.exact):
        assert torch.allclose(a, b, atol=2e-6) and torch.allclose(a, e, atol=2e-6), n
        assert e.data_ptr() != b.data_ptr()                              # les poids exacts ne sont plus ceux que le modèle lit


def test_overlapped_corrections_arrive_between_two_readings():
    from jaris import grand
    from jaris.model import Jaris
    torch.manual_seed(0)
    engine = grand.Engine(Jaris(40, 32, 2, 2, 24, horizon=4), "deporte", 1e-2, "cpu", overlap=True)
    engine.opt.hold = 99                                                 # le pire cas : les poids n'arrivent qu'à la correction suivante
    start = [p.detach().clone() for p in engine.model.parameters()]

    def batch():
        x = (torch.randint(0, 40, (8, 1)) + torch.arange(25)) % 40
        return x[:, :-1], x[:, 1:]

    first = engine.step(batch, 2, 1e-2)
    assert engine.opt.job is not None and all(torch.equal(a, p) for a, p in zip(start, engine.model.parameters()))     # pas encore arrivés
    errors = [first[0][0]] + [engine.step(batch, 2, 1e-2)[-1][0] for _ in range(40)]
    assert errors[-1] < errors[0] - .5                                   # même avec ce retard, il apprend
    weights = engine.weights()                                           # demander les poids attend la correction en cours
    assert engine.opt.job is None and all(torch.equal(weights[n], p) for n, p in engine.model.named_parameters())
    engine.opt.hold = 0
    engine.step(batch, 2, 1e-2)
    engine.opt.job.join()
    before = [p.detach().clone() for p in engine.model.parameters()]
    engine.step(batch, 1, 1e-2)                                          # dès la lecture suivante, les nouveaux poids sont là
    assert any(not torch.equal(a, p) for a, p in zip(before, engine.model.parameters()))
    engine.settle()
    engine.opt.hold, seen = 2, []                                        # un retard choisi : deux lectures avec les anciens poids
    engine.step(batch, 1, 1e-2)
    old = [p.detach().clone() for p in engine.model.parameters()]

    def watch():
        seen.append(all(torch.equal(a, p) for a, p in zip(old, engine.model.parameters())))
        return batch()

    engine.step(watch, 4, 1e-2)
    assert seen == [True, True, False, False]


def test_a_failure_in_the_background_correction_is_not_lost():
    import pytest
    from jaris.deporte import Deported
    from jaris.model import Jaris
    model = Jaris(40, 32, 2, 2, 24)
    opt = Deported(model, 1e-2, overlap=True)
    x = torch.randint(0, 40, (2, 9))
    F.cross_entropy(model(x[:, :-1])[0].flatten(0, 1), x[:, 1:].flatten()).backward()
    opt.correct = lambda *a: (_ for _ in ()).throw(MemoryError("plus de RAM"))
    opt.step()
    with pytest.raises(MemoryError):
        opt.land()
    assert opt.job is None and opt.fault is None
