import numpy as np
from study import load, margin, normalize

def test_text_normalization_and_margin():
    assert normalize(" Card\tDECLINED  ") == "card declined"
    np.testing.assert_array_equal(margin(np.array([[1, 9, 4], [2, 3, 9]])), [5, 6])

def test_official_test_has_no_duplicate_intent_text_from_train():
    train, test = load()
    assert train.key.is_unique and test.key.is_unique
    assert not set(train.key) & set(test.key)
    assert len(set(train.category)) == 77
