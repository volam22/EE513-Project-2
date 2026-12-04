# EE 513 Project 2: An Image Signal Processor From Raw

**Portland State University | EE 513: Image Processing**  
**Camera:** iPhone 14 Pro, 6.86 mm f/1.78 main camera  
**GitHub repository:** https://github.com/volam22/EE513-Project-2

## Overview

For this project, I used RAW photos from my iPhone 14 Pro to build a classical image signal processor (ISP) in Python. I also trained a convolutional neural network (CNN) to reduce noise in RAW images, exported the trained model to ONNX, and compared object detection results on my processed images and photos from the iPhone Camera app.

My measured results are in [`results2.json`](results2.json). I included my experimental notebook, saved models, calibration files, and a compact set of sample data so someone else can run a representative part of the project. I also separated core functions into [`isp_core.py`](isp_core.py) and added three standalone tests in [`test_isp_core.py`](test_isp_core.py), which can run without opening the notebook.

**Important:** The standalone reproduction example does not regenerate every measurement in the report. I describe the differences in [Scope and limitations](#scope-and-limitations).

## Acquisition protocol

I used **RawCam** to capture genuine Bayer RAW photos in DNG format. For Capture 3, I took a RAW photo in RawCam, switched to the regular iPhone Camera app, and took a processed HEIC photo of the same scene. I tried to keep the phone in the same position when switching apps. The RAW and HEIC files are separate exposures, not two files from the same capture.

| Capture | Data | Purpose |
|---|---|---|
| **1. Static RAW bursts** | Three groups of 16 DNG frames at ISO 160, using shutter speeds of 1/50 s, 1/200 s, and 1/803 s | Measure noise, align and average RAW frames, and evaluate RAW denoising |
| **2. Fine detail** | `IMG_5580.DNG`, showing textbook spines and small lettering, at ISO 64 and 1/60 s | Visually inspect bilinear and MHC demosaicing on fine details |
| **3. Matched scenes** | 13 RawCam DNG and iPhone HEIC image pairs | Compare ISP rendering and YOLO11n object detection |

*Table 1. Summary of the three capture sets I used in Project 2.*

The RAW sensor dimensions are **4032 × 3024**, and the Bayer pattern is **BGGR**. I used a black level of **528 DN** and a measured saturation level of **3582 DN**. The DNG metadata lists a white level of 4095 DN, but I used my measured saturation value for processing. The exact EXIF `LensModel` is `iPhone 14 Pro back camera 6.86mm f/1.78`.

### Data and repository size

I kept the complete capture sets on my computer instead of uploading every RAW file to GitHub. The repository contains one full-resolution DNG, a separately captured iPhone HEIC, and a `.npy` file holding **16 original 512 × 512 Bayer RAW crops** from one burst. These files are enough to demonstrate alignment, averaging, CNN inference, the classical ISP, and one object-detection comparison.

The complete three-exposure burst collection and all 13 scene pairs are **not** included in the repository. I kept the sample smaller so someone can clone and run it without downloading all my original captures.

## Part A: Classical ISP

I built my ISP using black-level subtraction, lens-shading correction, defective-pixel correction, white balance, and normalization. I then applied **Malvar–He–Cutler (MHC)** demosaicing, bilateral denoising, a color correction matrix (CCM), exposure adjustment, and luminance-based Reinhard tone mapping to produce an RGB image. I tested sharpening but disabled it in the final configuration.

For my demosaicing evaluation, I averaged 16 aligned RAW frames at each of the three shutter speeds. I created a quarter-resolution RGB reference from each averaged Bayer image, re-mosaicked it, and then compared bilinear and MHC. The average PSNR was **55.20 dB for MHC** and **54.10 dB for bilinear**, an improvement of approximately **1.10 dB**. All three burst references came from the same model-car scene at different exposures, rather than three independent scenes.

I also removed lens-shading correction, bilateral denoising, and the CCM one at a time. The measured PSNR costs relative to the output of my selected ISP were approximately **16.94 dB**, **3.20 dB**, and **14.72 dB**, respectively. Because my reference was the selected ISP rendering, these differences measure departure from that rendering, not independently measured color accuracy.

## Part B: Learned RAW denoising

I trained a six-layer residual CNN with **39,332 trainable parameters** using four-channel packed BGGR RAW data. I generated synthetic noisy training inputs with a Poisson–Gaussian model estimated from my ISO 160 RAW bursts. I trained for **800 steps** with a batch size of 8, used a RAW scaling factor of 32, and selected my checkpoint at step 680 based on validation PSNR. The 6,400 training-patch presentations were repeated synthetic patches, **not** 6,400 different photographs.

I compared Gaussian filtering with my trained CNN on eight independent synthetic-noise realizations of a held-out image region. Gaussian filtering achieved a higher mean PSNR (**64.80 dB**) than the CNN (**64.21 dB**), while the CNN achieved a lower GMSD score. On one actual RAW frame compared with an approximate 15-frame leave-one-out reference, Gaussian filtering achieved **63.30 dB** and the CNN **62.04 dB**. These results do not establish performance on unrelated scenes or other ISO settings.

## Part C: ONNX deployment and object detection

I exported my trained CNN from PyTorch to **ONNX** and checked that its numerical output closely matched the PyTorch version. I also evaluated INT8 quantization. INT8 reduced model size, but it reduced PSNR and increased inference time on my CPU, so I kept the FP32 model.

I measured latency on an **AMD Ryzen 3 3100 4-Core Processor** using ONNX Runtime's `CPUExecutionProvider`. I did not benchmark a GPU.

| Measurement | Mean ± sample SD |
|---|---:|
| Learned ONNX RAW denoiser, 1512 × 2016 × 4 packed input | **1059.94 ± 71.89 ms** |
| Full classical ISP, 4032 × 3024 Bayer RAW | **2032.68 ± 151.06 ms** |

*Table 2. Separate CPU inference and classical ISP processing measurements.*

The full classical ISP timing does **not** include CNN inference. MHC demosaicing was the slowest classical ISP stage, contributing approximately **33.79%** of its processing time.

For object detection, I used the same pretrained **YOLO11n ONNX** model on 13 scene pairs, with a confidence threshold of **0.25**. The RAW-minimal pipeline produced **44** detections, my full ISP **41**, and the iPhone Camera images **50**. Compared with detections in the iPhone images, mean class-aware spatial F1 was **0.716** for RAW-minimal and **0.695** for my full ISP. These are agreement measurements against iPhone detections, **not ground-truth detection accuracy**.

## Reproduction and independent tests

I provide two ways to check this project without running the full Jupyter Notebook:

1. **Standalone unit tests:** Verify selected core algorithms on small, controlled arrays.
2. **Reproduction script:** Run a compact RAW-processing example using the sample captures and saved models in this repository.

I tested both on Windows using **Python 3.10.22** in my `ee513_test` Conda environment. The three standalone tests passed, and the full reproduction command completed successfully after I extracted the shared functions.

### Set up on Windows (PowerShell)

I recommend a 64-bit Python 3.10 environment. From the cloned repository folder, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`pytest` is included in `requirements.txt` so the standalone tests can be run after installing the project dependencies.

### Run the three standalone unit tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v test_isp_core.py
```

The tests are located in [`test_isp_core.py`](test_isp_core.py). They import the actual functions from [`isp_core.py`](isp_core.py) rather than reimplementing them in the test file.

| Test | What I verify |
|---|---|
| `test_bggr_pack_unpack_round_trip` | Packing a Bayer mosaic into four BGGR channels and unpacking it preserves the original pixel values |
| `test_normalized_mosaic_black_white_and_clipping` | Black level maps to zero, measured saturation maps to one, and values outside that range are clipped |
| `test_mhc_preserves_measured_bggr_sensor_samples` | MHC demosaicing leaves the R, G, and B sensor samples measured at their Bayer sites unchanged |

On my Windows 10 computer, I ran:

```text
python -m pytest -v test_isp_core.py
3 passed in 0.87s
```

These are focused unit tests of specific properties. They do not replace all the numerical evaluations and visual checks in the notebook and report.

### Run the included reproduction example

```powershell
.\.venv\Scripts\python.exe reproduce.py --train-steps 0
```

I use `--train-steps 0` to load my saved CNN ONNX model instead of retraining it. The command reads the included files in `models/` and `repro_data/` and writes the following files to `reproduction_outputs/`:

- `capture1_averaged_interior.npy`: aligned average of the common 448 × 448 Bayer region from 16 original cropped RAW frames
- `capture1_averaged_preview.png`: displayable preview of the averaged RAW mosaic
- `capture1_cnn_mosaic_preview.png`: CNN-denoised RAW mosaic preview
- `capture3_isp.png`: full-resolution RGB output of my classical ISP
- `reproduction_summary.json`: alignment measurements, demonstration PSNR values, and YOLO11n detections for the included scene pair

The script should finish with `PASS: Wrote reproduction files to ...`. I exclude `reproduction_outputs/` from Git because the outputs can be generated again.

After extracting the core functions into `isp_core.py`, I ran `python reproduce.py --train-steps 0` again and verified that it still completed successfully. It aligned the included 16-frame burst with a minimum NCC of **0.998691**, corrected **8** known defect pixels in the classical ISP, and reported **3** YOLO11n detections for my ISP image and **4** for the separately captured iPhone image in the sample pair.

### Optional demonstration training

To train a *new* small demonstration CNN on the included crop, run:

```powershell
.\.venv\Scripts\python.exe reproduce.py --train-steps 20
```

The optional `--train-steps 800` setting trains a new demonstration model on the included crop. It does **not** regenerate the original step-680 checkpoint, its training/validation split, or all reported training statistics.

### Main repository files

| File or directory | What I included |
|---|---|
| [`EE513_Project2_Notebook.ipynb`](EE513_Project2_Notebook.ipynb) | Main notebook with experiments, figures, and original verification; some cells depend on the full local dataset |
| [`results2.json`](results2.json) | Project measurements and uncertainty values from the complete experiments |
| [`isp_core.py`](isp_core.py) | Reusable Bayer, normalization, and demosaicing functions extracted from my reproduction script |
| [`test_isp_core.py`](test_isp_core.py) | Three standalone unit tests for the extracted functions |
| [`reproduce.py`](reproduce.py) | One-command reproduction of a sample burst and RAW/HEIC pair |
| [`README_TESTS.md`](README_TESTS.md) | Additional instructions for running the independent tests |
| [`requirements.txt`](requirements.txt) | Python dependencies, including `pytest` |
| `models/` | CNN checkpoint, FP32 and INT8 ONNX models, YOLO11n model, and selected ISP settings |
| `repro_data/` | Sample RAW burst, DNG/HEIC pair, and camera calibration data |

I keep the final technical report and decisions/verification statement in the PDF submitted through Canvas; the report is not required to run the GitHub sample.

### Scope and limitations

The reproduction script checks that a representative RAW burst and one RAW/HEIC pair can be processed with the included models and calibration files. It does **not** regenerate the three-exposure demosaicing aggregate, eight synthetic-noise evaluations, complete CNN training experiment, full latency distributions, or 13-scene object-detection results recorded in `results2.json`. The complete input datasets for those experiments are not in the repository.

The demonstration's CNN PSNR uses a 16-frame average that contains the evaluated frame, so it is **not a held-out reference** and must not be confused with the real RAW PSNR reported in my technical report.

My tests verify important algorithm invariants, but passing them does not prove that every image-processing result is correct or that the system generalizes to other cameras and scenes.

## Problems and lessons learned

I encountered several problems during development. My first CNN training runs did not improve much over the noisy input, so I investigated the input scaling and used a factor of 32. I also found that a CCM from an earlier calibration did not transfer well to every scene. INT8 quantization reduced the model size but made both PSNR and CPU latency worse in my tests.

During burst alignment, phase correlation reported some large shifts that did not match the captured scene. I checked the results with a local correlation search; most frames were already aligned, while the first frame in the 1/50 s burst needed an 8-pixel horizontal correction. I then used even-pixel shifts to preserve the BGGR Bayer pattern.

After Professor McNames pointed out that my verification was mainly inside the notebook, I moved selected core functions into a separate module and added independently runnable tests. I verified the module using synthetic inputs and then reran the full reproduction script to check that the refactoring had not broken the pipeline.

I discuss the experiments, failure cases, and measurement limitations in more detail in my final report.

## Related project

[EE 513 Project 1: Characterize Your Camera](https://github.com/volam22/EE513-Project-1)
