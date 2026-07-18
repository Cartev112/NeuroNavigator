from neurostate.reproducibility import configuration_hash


def test_configuration_hash_is_order_independent() -> None:
    assert configuration_hash({"b": 2, "a": 1}) == configuration_hash({"a": 1, "b": 2})


def test_configuration_hash_changes_with_content() -> None:
    assert configuration_hash({"seed": 42}) != configuration_hash({"seed": 7})

