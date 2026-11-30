import numpy as np

from lib.tuning import best_value, split_images, sweep


def test_split_images_is_disjoint_and_repeatable():
    images = list(range(10))
    tuning_a, test_a = split_images(images, 0.6, seed=7)
    tuning_b, test_b = split_images(images, 0.6, seed=7)
    assert tuning_a == tuning_b
    assert test_a == test_b
    assert set(tuning_a).isdisjoint(test_a)
    assert set(tuning_a) | set(test_a) == set(images)


def test_sweep_and_best_value():
    reference = np.ones((4, 4), dtype=np.float32)
    table = sweep(
        [reference],
        lambda image, strength: image * strength,
        "strength",
        [0.5, 1.0],
        lambda image: image,
    )
    assert best_value(table, "strength", "mse") == 1.0