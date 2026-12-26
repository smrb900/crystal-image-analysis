import random
import unittest
from vision import synthesize, segment, iou, describe, SIZE
class TestVision(unittest.TestCase):
    def test_mask(self):
        pixels,mask=synthesize('circle',random.Random(3))
        self.assertEqual(len(pixels), SIZE**2)
        self.assertGreater(iou(mask,segment(pixels)),.8)
    def test_perfect_iou(self):
        self.assertEqual(iou([True,False],[True,False]),1)
    def test_empty_foreground(self):
        self.assertEqual(describe([0]*(SIZE**2),[False]*(SIZE**2)),(0,0,0,0))
