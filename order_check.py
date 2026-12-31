"""Can a matcher recover a known permutation of the input rows?"""

import argparse
import json
from collections import Counter
from itertools import permutations

import numpy as np
import supervision as sv

p = argparse.ArgumentParser()
p.add_argument("--candidate", action="store_true")
candidate = p.parse_args().candidate
rows, cols = np.indices((9, 9))
masks = np.stack(
    [
        rows == cols,
        rows + cols == 8,
        (rows == 4) | (cols == 4),
        (rows == 0) | (rows == 8) | (cols == 0) | (cols == 8),
    ]
)
boxes = []
for mask in masks:
    y, x = np.nonzero(mask)
    boxes.append([min(x), min(y), max(x), max(y)])
boxes = np.array(boxes, dtype=np.float32)
np.testing.assert_array_equal(boxes, np.tile([0, 0, 8, 8], (4, 1)))
for i, j in permutations(range(4), 2):
    a, b = map(lambda k: set(zip(*np.nonzero(masks[k]))), (i, j))
    assert len(a & b) / len(a | b) < 0.5


def evaluate(separate=False, both=True, shared=False):
    xyxy = boxes.copy()
    if separate:
        xyxy[:, [0, 2]] += 10 * np.arange(4)[:, None]
    categories = np.zeros(4, dtype=np.int32)
    first = sv.Detections(
        xyxy=xyxy, class_id=categories, mask=None if separate else masks
    )
    hist = Counter()
    for order in permutations(range(4)):
        idx = list(order)
        second = sv.Detections(
            xyxy=xyxy[idx],
            class_id=categories[idx],
            mask=masks[idx] if both and not separate else None,
        )
        kwargs = {"use_shared_geometry": True} if shared else {}
        pairs, unused_a, unused_b = sv.match_detections(
            first, second, iou_threshold=0.5, **kwargs
        )
        assert pairs.shape == (4, 2) and not len(unused_a) and not len(unused_b)
        assert all(sorted(axis.tolist()) == list(range(4)) for axis in pairs.T)
        # The oracle is the known row permutation. It does not use overlap.
        hits = sum(int(i) == order[int(j)] for i, j in pairs)
        if separate or shared and both:
            assert hits == 4
        else:
            assert hits == sum(i == j for i, j in enumerate(order))
        hist[hits] += 1
    return dict(
        correct=sum(n * freq for n, freq in hist.items()),
        total=96,
        perfect=hist[4],
        permutations=sum(hist.values()),
        histogram=dict(hist),
    )


result = dict(default=evaluate(), separated=evaluate(separate=True))
assert result["default"]["histogram"] == {0: 9, 1: 8, 2: 6, 4: 1}
if candidate:
    result["shared"] = evaluate(shared=True)
    result["one_side"] = evaluate(both=False, shared=True)
    assert result["shared"] == result["separated"]
    assert result["one_side"] == result["default"]
print("PERMUTATIONS", json.dumps(result, sort_keys=True))
