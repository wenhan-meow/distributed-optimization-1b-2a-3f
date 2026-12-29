import numpy as np

from sgd_distributed.data import parse_libsvm


def test_libsvm_parser_maps_labels_and_dense_columns(tmp_path):
    path = tmp_path / "toy.libsvm"
    path.write_text(
        "-1 1:0.5 3:2\n"
        "1 2:1.0\n"
        "-1 1:-1 2:0.25 3:0\n",
        encoding="utf-8",
    )
    X, y, n_features = parse_libsvm(path)
    assert X.shape == (3, 3)
    assert n_features == 3
    assert np.array_equal(y, np.array([0.0, 1.0, 0.0]))
    assert np.allclose(X[0], [0.5, 0.0, 2.0])
    assert np.allclose(X[1], [0.0, 1.0, 0.0])
    assert np.allclose(X[2], [-1.0, 0.25, 0.0])
