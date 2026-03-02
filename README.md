# YOLO-with-SAM2

Real-time YOLO detection with SAM2 tracking and optional preprocessing.

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the pipeline:

```bash
python src/main.py \
  --video input.mp4 \
  --output output.mp4 \
  --yolo-weights yolov8n.pt \
  --sam2-weights sam2.1_hiera_large.pt \
  --sam2-config configs/sam2.1/sam2.1_hiera_l.yaml \
  --refresh-interval 10
```

Debug outputs:

```bash
python src/main.py \
  --video input.mp4 \
  --output output.mp4 \
  --yolo-weights yolov8n.pt \
  --sam2-weights sam2.1_hiera_large.pt \
  --sam2-config configs/sam2.1/sam2.1_hiera_l.yaml \
  --debug-annotated-preprocessed \
  --debug-raw-preprocessed
```

This creates:

- `output.mp4` (annotated original frames)
- `output_debug_annotated.mp4` (annotated preprocessed frames)
- `output_debug_raw.mp4` (raw preprocessed frames)
