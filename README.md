# Crystal-inspired image classification and segmentation

An independent, self-contained computer-vision benchmark inspired by previous crystal-image analysis work. It generates synthetic grayscale images containing circular, elongated, rectangular, or diffuse features and tests a simple classification and segmentation baseline.

## Pipeline

1. Generate reproducible noisy images and pixel-level foreground masks.
2. Segment foreground by thresholding intensity and retaining the largest connected component.
3. Estimate shape statistics (area, bounding-box fill, aspect ratio and intensity).
4. Learn one nearest-centroid classifier per shape class on a separate training set.
5. Evaluate accuracy and intersection over union (IoU) on unseen generated images.

```bash
python vision.py
python -m unittest discover -s tests
```

A fixed seed ensures reproducibility. Python 3.10+; standard library only.

## Local test run

The fixed-seed synthetic test set contained 160 images. Nearest-centroid classification achieved 100% accuracy and threshold-plus-connected-component segmentation achieved mean IoU of 0.997 on these simple generated shapes. The high values reflect the deliberately separable synthetic classes and cannot establish performance on real crystal imagery.

## Interpretation

The synthetic images are **not** real microscope images. This demo illustrates the mechanics of classification and semantic segmentation without redistributing third-party microscopy datasets, group-project material, or instructor code. A CNN and U-Net are natural subsequent extensions; neither is claimed to be trained or evaluated in this repository.

The reported metrics are measured on generated data and should not be compared directly to real-world microscopy performance.

Author: Samir Bayramzada.
