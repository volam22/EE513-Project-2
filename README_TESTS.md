# Standalone core-function tests — EE 513 Project 2

I wrote these tests to check the same core functions that my `reproduce.py` imports after integration. I use small synthetic arrays with known expected results, so the tests can run without Jupyter or the original RAW files.

## Integrate once (local working folder)

Put `isp_core.py`, `test_isp_core.py`, and `integrate_core.py` in the **same folder** as the existing `reproduce.py`.

In Anaconda Prompt:

```bat
conda activate ee513_test
cd /d C:\EE513\Project2\Test
python integrate_core.py
```

This updates my `reproduce.py` to import four functions from `isp_core.py` and saves my original script as `reproduce.before_core_backup.py`. **Do not upload the backup** to GitHub.

## Run tests

```bat
python -m pytest -v test_isp_core.py
```

If pytest is missing, install it with `python -m pip install pytest` and retry. I expect all three tests to pass.

## Confirm the reproduction script still works

```bat
python reproduce.py --train-steps 0
```

I expect my normal files in `reproduction_outputs/` and the final PASS message. I run this check on my Windows computer using the RAW samples and models from my existing project folder.

## What I verify in each test

1. `test_bggr_pack_unpack_round_trip`: I check that packing and unpacking recover the original synthetic 16-bit Bayer samples and data type.
2. `test_normalized_mosaic_black_white_and_clipping`: I check that 528 DN maps to zero, 3582 DN maps to one, the midpoint maps to 0.5, and out-of-range values are clipped.
3. `test_mhc_preserves_measured_bggr_sensor_samples`: I check that MHC preserves the measured R, G, and B sites and returns finite RGB values.

## Files to commit

- `isp_core.py`
- `test_isp_core.py`
- `reproduce.py` (modified to import core functions)
- `README.md` (add a short Testing section pointing here)
- `README_TESTS.md` (optional full explanation)

Do not commit `integrate_core.py` or `reproduce.before_core_backup.py` unless you specifically want to document the one-time refactoring procedure. Do not change `results2.json`, the notebook, or your measured results for this request.
