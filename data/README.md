# Dataset Directory Layout

ConfRad4D operates strictly without LiDAR input or LiDAR depth supervision on two public 4D imaging radar–camera datasets: **View-of-Delft (VoD)** and **K-Radar** (slim 4D radar point clouds + front camera).

Keep large raw datasets on fast local storage outside Git and symlink them into `data/`:

```bash
ln -s /path/to/vod data/vod
ln -s /path/to/kradar_slim data/kradar_slim
```

---

## 1. View-of-Delft (VoD)

- Official access and blinded test server: https://intelligent-vehicles.org/datasets/view-of-delft/
- Expected directory structure (`data/vod/`):

```text
data/vod/
└── radar_5frames/
    ├── ImageSets/
    │   ├── train.txt                  # 5,139 frames (sequence-disjoint)
    │   ├── val.txt                    # 1,296 frames (sequence-disjoint)
    │   └── test.txt                   # 2,247 frames (hidden labels)
    ├── training/
    │   ├── calib/                     # KITTI-format radar-camera calibration
    │   ├── image_2/                   # Front RGB frames (1936 x 1216)
    │   ├── label_2/                   # Car / Pedestrian / Cyclist 3D annotations
    │   └── velodyne/                  # 5-scan 4D radar point clouds (.bin: x, y, z, RCS, v_r, v_r_comp, time)
    └── testing/
        ├── calib/
        ├── image_2/
        └── velodyne/
```

Verify layout integrity:

```bash
python scripts/02_verify_vod_layout.py --root data/vod
```

---

## 2. K-Radar (Slim 4D Radar PC + Front Camera)

- Official repository and download guide: https://github.com/kaist-avelab/K-Radar/blob/main/docs/dataset.md
- Only the preprocessed 4D radar point clouds, front camera frames, calibration metadata, and revised v2.0 labels are required (skip raw 4D radar tensors and LiDAR folders):

```text
data/kradar_slim/
├── resources/
│   └── split/
│       ├── train.txt                  # Official split train list (17,458 frames)
│       └── test.txt                   # Official split test list (17,536 frames)
├── kradar_revised_label_v2_0/         # Revised v2.0 3D labels (Sedan, Bus or Truck)
│   └── <seq_id>/...
└── sequences/                         # 58 driving sequences (1..58)
    └── <seq_id>/
        ├── description.txt            # Weather (Normal/Overcast/Fog/Rain/Sleet/Lightsnow/Heavysnow), time-of-day
        ├── info_calib/                # Radar-camera calibration files
        ├── cam-front/                 # Front-view RGB images
        └── radar_pc/                  # Preprocessed 4D radar point clouds
```

Verify layout integrity and build the metadata index:

```bash
python scripts/01_verify_kradar_slim.py --root data/kradar_slim
python scripts/03_build_kradar_index.py --root data/kradar_slim
```
