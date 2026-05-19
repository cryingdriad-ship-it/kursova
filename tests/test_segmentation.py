import numpy as np

from segmentation import (
    auto_pick_clothing_labels,
    build_binary_mask,
    build_class_presence,
    normalize_id2label,
    overlay_mask,
)


def test_normalize_id2label_filters_invalid_and_sorts_keys():
    raw = {"2": "pants", 0: "background", "bad": "ignored", 1: " shirt "}
    normalized = normalize_id2label(raw)
    assert normalized == {0: "background", 1: "shirt", 2: "pants"}


def test_auto_pick_clothing_labels_uses_keywords_and_excludes_background():
    id2label = {
        0: "background",
        1: "face",
        2: "shirt",
        3: "pants",
        4: "hair",
    }
    selected = auto_pick_clothing_labels(id2label)
    assert selected == [2, 3]


def test_auto_pick_clothing_labels_fallback_without_keywords():
    id2label = {0: "background", 1: "class_a", 2: "class_b"}
    selected = auto_pick_clothing_labels(id2label)
    assert selected == [1, 2]


def test_build_binary_mask_marks_selected_classes():
    segmentation = np.array([[0, 1, 2], [2, 3, 0]], dtype=np.int32)
    mask = build_binary_mask(segmentation, [2, 3])
    expected = np.array([[0, 0, 255], [255, 255, 0]], dtype=np.uint8)
    assert mask.dtype == np.uint8
    np.testing.assert_array_equal(mask, expected)


def test_overlay_mask_blends_only_masked_pixels():
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    mask = np.array([[255, 0], [0, 0]], dtype=np.uint8)
    overlaid = overlay_mask(image, mask, color=(200, 100, 50), alpha=0.5)

    # Masked pixel should be blended, others unchanged.
    np.testing.assert_array_equal(overlaid[1, 1], np.array([0, 0, 0], dtype=np.uint8))
    np.testing.assert_array_equal(overlaid[0, 0], np.array([100, 50, 25], dtype=np.uint8))


def test_build_class_presence_counts_pixels_and_labels():
    segmentation = np.array([[0, 1, 1], [2, 2, 2]], dtype=np.int32)
    id2label = {0: "background", 1: "shirt", 2: "pants"}
    presence = build_class_presence(segmentation, id2label)

    assert presence[0]["label"] == "background"
    assert presence[1]["pixels"] == 2
    assert presence[2]["pixels"] == 3
