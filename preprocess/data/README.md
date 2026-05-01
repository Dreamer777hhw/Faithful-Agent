# Data Processing Scripts

## Setup

```bash
conda create -n process_data python=3.11
conda activate process_data
pip install tensorflow android-env pillow tqdm
```

## Android Control

1. Download Android Control dataset and extract to `/INPUT_DIR`

2. Process the data:
```bash
python process_ac.py \
    --input_dir /INPUT_DIR \
    --output_dir /OUTPUT_DIR \
    --splits_file /SPLITS_FILE
```

## AITZ

1. Download AITZ dataset and extract to `/INPUT_DIR`

2. Process the data:
```bash
python process_aitz.py \
    --input_dir /INPUT_DIR \
    --output_dir /OUTPUT_DIR \
    --image_key image_path
```
