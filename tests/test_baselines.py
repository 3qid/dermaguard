import numpy as np

from dermaguard.baselines import compute_metrics, histogram_from_labels, quantize_histograms


class FakeKMeans:
    def predict(self, descriptors):
        return np.arange(len(descriptors)) % 5


def test_histogram_shape_and_l1_normalization():
    histogram = histogram_from_labels([0, 0, 2, 3], 5)
    assert histogram.shape == (5,)
    assert np.isclose(histogram.sum(), 1.0)
    assert np.isclose(histogram[0], 0.5)
    assert np.isclose(histogram[2], 0.25)


def test_zero_keypoints_returns_zero_vector():
    histogram = histogram_from_labels([], 5)
    assert histogram.shape == (5,)
    assert np.count_nonzero(histogram) == 0


def test_quantize_histograms_handles_empty_descriptors():
    descriptors = [np.ones((3, 128), dtype=np.float32), np.zeros((0, 128), dtype=np.float32)]
    matrix = quantize_histograms(descriptors, FakeKMeans(), 5)
    assert matrix.shape == (2, 5)
    assert np.isclose(matrix[0].sum(), 1.0)
    assert np.isclose(matrix[1].sum(), 0.0)


def test_majority_metrics_expose_imbalance():
    labels = ["MEL", "NV", "BCC"]
    truth = np.array(["NV"] * 8 + ["MEL"] + ["BCC"])
    prediction = np.array(["NV"] * 10)
    metrics = compute_metrics(truth, prediction, labels)
    assert np.isclose(metrics["accuracy"], 0.8)
    assert np.isclose(metrics["balanced_accuracy"], 1 / 3)
    assert np.isclose(metrics["melanoma_recall"], 0.0)
