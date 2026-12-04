import unittest

import torch

from dfq.vendor.ultralytics.utils.ops import non_max_suppression as ultralytics_nms
from dfq.vendor.yolov5.ops import non_max_suppression as yolov5_nms


class MultiLabelTest(unittest.TestCase):
    """One box scoring 0.6 for class 0 and 0.3 for class 2, with a 0.1 threshold."""

    def test_ultralytics_keeps_every_class_above_the_threshold(self) -> None:
        prediction = torch.zeros(1, 4 + 3, 1)  # [B, 4 + nc, anchors], centre boxes
        prediction[0, :4, 0] = torch.tensor([50.0, 50.0, 20.0, 20.0])
        prediction[0, 4:, 0] = torch.tensor([0.6, 0.0, 0.3])
        single = ultralytics_nms(prediction, 0.1, 0.7)[0]
        multi = ultralytics_nms(prediction, 0.1, 0.7, multi_label=True)[0]
        self.assertEqual(single[:, 5].tolist(), [0.0])
        self.assertEqual(multi[:, 5].tolist(), [0.0, 2.0])
        self.assertTrue(torch.allclose(multi[:, 4], torch.tensor([0.6, 0.3])))

    def test_yolov5_keeps_every_class_above_the_threshold(self) -> None:
        prediction = torch.zeros(1, 1, 5 + 3)  # [B, anchors, 5 + nc], objectness at 4
        prediction[0, 0, :5] = torch.tensor([50.0, 50.0, 20.0, 20.0, 1.0])
        prediction[0, 0, 5:] = torch.tensor([0.6, 0.0, 0.3])
        single = yolov5_nms(prediction, 0.1, 0.6)[0]
        multi = yolov5_nms(prediction, 0.1, 0.6, multi_label=True)[0]
        self.assertEqual(single[:, 5].tolist(), [0.0])
        self.assertEqual(multi[:, 5].tolist(), [0.0, 2.0])
        self.assertTrue(torch.allclose(multi[:, 4], torch.tensor([0.6, 0.3])))


if __name__ == "__main__":
    unittest.main()
