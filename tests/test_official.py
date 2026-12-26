"""L'examen officiel (jaris/official.py) : comment il répartit le travail selon la taille du modèle."""
import pytest

pytest.importorskip("lm_eval")
from jaris import official                                    # noqa: E402

GO = 1e9


def test_a_small_model_uses_every_core_and_a_big_one_only_what_fits_in_memory():
    """Le grand modèle pèse 4 Go : quatre copies ne tiennent pas dans 15 Go de mémoire, et l'examen plantait avant de commencer."""
    assert official.crew(10e6, 4, 15 * GO) == (4, 1) and official.crew(10e6, 16, 60 * GO) == (4, 4)     # la version 1 : comme avant
    assert official.crew(3.96 * GO, 4, 15 * GO) == (1, 4)                                                # le grand modèle ici : une copie, tous les cœurs
    assert official.crew(3.96 * GO, 16, 60 * GO) == (4, 4) and official.crew(3.96 * GO, 12, 25 * GO) == (2, 6)
    assert official.crew(3.96 * GO, 8, 2 * GO) == (1, 8)                                                  # trop peu de mémoire : on essaie quand même, avec une seule
    assert official.crew(10e6, 2, None) == (2, 1) and official.crew(3.96 * GO, 8, None) == (1, 8)         # mémoire inconnue : prudent pour un gros modèle
    assert official.crew(10e6, None, None) == (1, 1)
    free = official.free_memory()
    assert free is None or free > 0
