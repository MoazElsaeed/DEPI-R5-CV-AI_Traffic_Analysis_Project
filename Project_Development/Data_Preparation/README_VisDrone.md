
# Dataset Preparation - VisDrone2019

## Dataset Source

Official VisDrone Dataset:
https://github.com/VisDrone/VisDrone-Dataset

## Detection Dataset

- DET Training
- DET Validation

Original annotations contain:
- Bounding Box coordinates
- Confidence/ignore flag
- Object category
- Truncation
- Occlusion

## YOLO Conversion

Official VisDrone classes 1-10
are mapped to YOLO classes 0-9.

Ignored Regions and Others are excluded
from the standard 10-class training setup.

Rows with score = 0 are excluded.

Bounding Boxes are normalized
using image width and height.

## Tracking Dataset

MOT Training and Validation
are preserved in their original format.

Track IDs and frame information
must not be discarded.

## Output

- YOLO images
- YOLO labels
- data.yaml
- Dataset validation reports
- Visualized samples

## Important

Original datasets are never modified.
Training and Validation remain separate.
