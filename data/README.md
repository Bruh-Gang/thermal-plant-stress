# Data Directory

This directory holds all raw thermal images, metadata CSVs, and derived feature tables used by the pipeline.

---

## Directory Layout

```
data/
├── images/
│   ├── salicylic_acid/
│   │   ├── salicylic_acid_20240601_090000_rep1.jpg
│   │   ├── salicylic_acid_20240601_093000_rep1.jpg
│   │   └── ...
│   ├── abscisic_acid/
│   │   ├── abscisic_acid_20240601_090000_rep1.jpg
│   │   └── ...
│   ├── drought/
│   │   ├── drought_20240601_090000_rep1.jpg
│   │   └── ...
│   └── water/
│       ├── water_20240601_090000_rep1.jpg
│       └── ...
├── metadata.csv
└── features.csv
```

---

## Filename Convention

All thermal images follow a strict naming pattern:

```
{treatment}_{YYYYMMDD}_{HHMMSS}_{replicate}.{ext}
```

| Field        | Description                                                    | Example              |
|--------------|----------------------------------------------------------------|----------------------|
| `treatment`  | One of: `salicylic_acid`, `abscisic_acid`, `drought`, `water` | `drought`            |
| `YYYYMMDD`   | Acquisition date (ISO 8601, no separator)                      | `20240601`           |
| `HHMMSS`     | Acquisition time (24 h, no separator)                          | `143000`             |
| `replicate`  | Biological replicate identifier                                | `rep1`, `rep2`, etc. |
| `ext`        | Image format: `.jpg`, `.png`, or `.tif`                        | `.jpg`               |

Example: `abscisic_acid_20240601_143000_rep2.jpg`

---

## metadata.csv

The `metadata.csv` file provides per-image experimental metadata:

| Column         | Type    | Description                                         |
|----------------|---------|-----------------------------------------------------|
| `filename`     | string  | Image filename (basename only)                      |
| `treatment`    | string  | Treatment group label                               |
| `timestamp`    | datetime| ISO 8601 datetime of acquisition                    |
| `replicate`    | integer | Biological replicate number (1–5)                   |
| `hours_post`   | float   | Hours elapsed since treatment application           |
| `temp_ambient` | float   | Ambient temperature at time of imaging (°C)         |
| `humidity`     | float   | Relative humidity at imaging (%)                    |
| `camera_id`    | string  | Camera serial number used for acquisition           |

---

## features.csv

The `features.csv` file is the output of `src/preprocess.py` and contains one row per image with extracted numerical features:

| Column           | Description                                        |
|------------------|----------------------------------------------------|
| `filename`       | Source image filename                              |
| `treatment`      | Treatment group label (target class)               |
| `timestamp`      | Parsed datetime from filename                      |
| `mean_temp`      | Mean pixel intensity (proxy for temperature)       |
| `max_temp`       | Maximum pixel intensity                            |
| `min_temp`       | Minimum pixel intensity                            |
| `std_temp`       | Standard deviation of pixel intensities            |
| `grad_magnitude` | Mean Sobel gradient magnitude across image         |
| `hist_bin_0` … `hist_bin_7` | 8-bin normalized intensity histogram  |

---

## Acquisition Protocol

Thermal images were acquired with a FLIR thermal infrared camera at 30-minute intervals over a 6-hour post-treatment window. Plants were maintained in a controlled-environment growth chamber (22°C, 60% RH, 16 h photoperiod) for 48 h prior to treatment. All images were captured from a fixed overhead position (30 cm above the canopy) using a standardized mounting bracket to eliminate spatial registration artifacts between time points.

Raw 16-bit TIFF images (capturing absolute temperature in milli-Kelvin) were exported from the camera firmware and converted to 8-bit grayscale JPEG for pipeline ingestion. If you have access to raw TIFFs, use the `--raw` flag in `preprocess.py` to process them directly without bit-depth conversion loss.

---

## Data Access

The full image dataset (~2.3 GB) is not distributed with this repository due to size constraints. To obtain the dataset:

1. Contact the repository maintainers via GitHub Issues.
2. Alternatively, generate synthetic data for development using the helper script:

```bash
python src/generate_synthetic_data.py --n_images 200 --output_dir data/images/
```

This script creates pseudo-thermal images with realistic intensity distributions for each treatment class, sufficient for end-to-end pipeline testing.
