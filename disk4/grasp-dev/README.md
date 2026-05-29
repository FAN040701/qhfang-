# Grasp

## Asset Preprocess

### Scale and convert to USD

```bash
python obj2usd.py
```

### Problem

The scale of objects in DexGraspNet is not the same as in IsaacLab (if we use the same scale, the object would be too big in IsaacLab), so it is necessary to adjust the scale a bit smaller.

### Precalculate SDF using igl

```bash
python isosurface.py
```

### Generate training samples for LPI

```bash
python generate_training_data.py
```

### Train the LPI model

The original dataset normalizes all objects to `[-1, 1]`. To make trained LPI applicable to hand some distance away from the object, I introduced lpi_scale (defined by const min_bound and max_bound in LPI_torch.py)

## Demo visualization and interpolation

Dataset filtering is done in IsaacGym. The code is modified from `validate_grasps.py` by DexGraspNet

### Extract demo from the dataset

```bash
python extract_demo.py --all
```

### Run simulation examples

`env/portable_sim.py` is a standalone simulation allows for checking the quality of interpolation. The code of interpolation is in `utils/math_utils.py`

## Environment setup

### Problems

1. The D6 joint at the base of the hand is stacked by 3 translation joints and 3 revolution joints, so global rotation Wx, Wy and Wz need to be converted to local angles. The function is `global_to_local_euler`

2. In function `_check_success`, hand tries to lift the object but it is easy for the object to slip out of the hand.
