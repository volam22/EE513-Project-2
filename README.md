# EE 513 Project 2: An Image Signal Processor From Raw

**Portland State University | EE 513: Image Processing**  
**Camera:** iPhone 14 Pro, 6.86 mm f/1.78 main camera

## Overview

For this project, I used RAW photos from my iPhone 14 Pro to build an image signal processor (ISP) in Python. I also trained a small convolutional neural network (CNN) to reduce noise in RAW images and exported the model to ONNX. In the last part, I ran object detection on my processed images and compared the results with photos from the iPhone Camera app.

My measured results are in [`results2.json`](results2.json). I included the cleaned notebook, saved models, calibration files, and a compact RAW dataset for reproducing representative parts of the project. The reproduction script does not regenerate every result in the full report.

## Acquisition protocol

I used **RawCam** to take genuine Bayer RAW photos in DNG format. For Capture 3, I took a RAW photo in RawCam, switched to the regular iPhone Camera app, and took a processed HEIC photo of the same scene. I tried to keep the phone in the same position while switching apps. These are two separate photos, not RAW and HEIC outputs from the same exposure.

| Capture | Data | Purpose |
|---|---|---|
| **1. Static RAW bursts** | Three groups of 16 DNG frames at ISO 160, with shutter speeds of 1/50 s, 1/200 s, and 1/803 s | Measure noise, average RAW frames, and train and test the denoiser |
| **2. Fine detail** | A BGGR RAW photo of textbook spines and small lettering at ISO 64, 1/50 s shutter speed | Compare bilinear and Malvar-He-Cutler demosaicing on fine details |
| **3. Matched scenes** | 13 RawCam DNG and iPhone HEIC pairs | Compare image processing and YOLO11n object detection |

*Table 1. Summary of the three Project 2 capture sets.*

The DNG images have a sensor resolution of **4032 x 3024** and use the **BGGR** Bayer pattern. I used a black level of **528 DN** and a measured saturation level of **3582 DN**. The DNG metadata lists a white level of 4095 DN, but I used the measured value for processing. The exact EXIF `LensModel` is `iPhone 14 Pro back camera 6.86mm f/1.78`.

### Data and repository size

I am keeping the complete capture sets on my computer instead of uploading every RAW frame to GitHub. Git saves the history of large files, so deleting them later would not make the repository small again. I included one full-resolution DNG, one separately captured iPhone HEIC, and a `.npy` file containing **16 original 512 x 512 RAW crops** from one burst. These let someone demonstrate alignment, averaging, denoising, and one object-detection comparison without downloading every capture. The full three-exposure burst collection and all 13 scene pairs are not included.

## Part A: Classical ISP

I built an ISP that starts with black-level subtraction and lens-shading correction, then handles defective pixels, white balance, and normalization. After that, I used **Malvar-He-Cutler (MHC)** demosaicing, bilateral denoising, a color correction matrix (CCM), and luminance-based Reinhard tone mapping to produce an RGB image. I tested sharpening but left it off in the final settings.

For the demosaicing comparison, I averaged 16 RAW frames at each of three shutter speeds. I converted each averaged Bayer image into a quarter-resolution RGB reference and re-mosaicked it before comparing bilinear and MHC. The average PSNR was **55.20 dB for MHC** and **54.10 dB for bilinear**. All three references came from the same car scene, so this test shows how the methods behaved at different exposures, not on three different scenes.

I also removed lens-shading correction, denoising, and the CCM one at a time to see how much each stage changed the result. For these tests, I compared against the image made by my selected ISP. The PSNR differences therefore show how much the output changed from that version, not how accurate its colors are compared with a measured color reference.

## Part B: Learned RAW denoising

I trained a six-layer residual CNN with **39,332 parameters** using four-channel packed BGGR RAW data. I generated noisy training patches with a Poisson-Gaussian model fitted from my ISO 160 captures. The selected model came from **800 training steps**, with batch size 8 and RAW scaling by 32. The **6,400 training-pair presentations** are repeated synthetic patches, not 6,400 different photographs.

I compared the CNN with Gaussian filtering on eight new noise realizations of the held-out test region. Gaussian filtering had a higher average PSNR (**64.80 dB**) than the CNN (**64.21 dB**). However, the CNN had the lower GMSD score, which indicates less gradient distortion by that measure. I also tested both methods on a real RAW frame using an approximate 15-frame reference. These tests do not prove that the model will perform the same way on different scenes or ISO settings.

## Part C: ONNX and object detection

I exported my trained CNN to **ONNX** and checked that its outputs matched PyTorch. I also tested 8-bit quantization. The quantized model was smaller, but its PSNR dropped, and it ran slower than the original model on my CPU.

All the timing tests were performed on an **AMD Ryzen 3 3100 4-Core Processor** using ONNX Runtime's `CPUExecutionProvider`. I did not run a GPU benchmark.

| Measurement | Mean +/- sample SD |
|---|---:|
| Learned ONNX RAW denoiser, packed input of 1512 x 2016 x 4 | **1059.94 +/- 71.89 ms** |
| Full classical ISP on 4032 x 3024 RAW | **2032.68 +/- 151.06 ms** |

*Table 2. CPU inference time for the learned denoiser and processing time for the classical ISP.*

These are **separate timing tests**. The full classical ISP measurement does not include the CNN. In the classical pipeline, MHC demosaicing was the slowest stage and took about **33.79%** of the total processing time.

For object detection, I used the same pretrained **YOLO11n ONNX** model with a confidence threshold of **0.25** on all 13 scene pairs. I compared three image versions: a RAW-minimal pipeline, my full ISP, and the iPhone HEIC images. The detector found **44**, **41**, and **50** objects in total, respectively. Compared with the iPhone detections, the average class-aware spatial F1 was **0.716** for RAW-minimal and **0.695** for my full ISP. These scores measure agreement with the iPhone results, not actual detection accuracy, because I did not manually label ground-truth objects.

## Reproduction and files

This repository has a **compact, one-command example** that works from the checked-out project folder. It uses one included 16-frame RAW crop burst and one included Capture 3 RAW/HEIC pair. The full experimental notebook is included for review, but some original notebook cells use absolute paths to my local capture folders; it is not intended as the one-command entry point.

### Set up (Windows PowerShell)

Use a 64-bit Python installation and create a clean environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Run the included reproduction example

```powershell
.\.venv\Scripts\python.exe reproduce.py --train-steps 0
```

The command reads only the included `models/` and `repro_data/` files and writes these files to `reproduction_outputs/`:

- `capture1_averaged_interior.npy`: registered 16-frame average of the common 448 x 448 Bayer crop
- `capture1_averaged_preview.png`: viewable RAW-mosaic preview
- `capture1_cnn_mosaic_preview.png`: saved FP32 CNN applied to a RAW mosaic crop
- `capture3_isp.png`: full-resolution RGB image from the classical ISP
- `reproduction_summary.json`: burst shifts, NCC checks, demo PSNR values, and YOLO11n detections for one pair

The script should end with `PASS: Wrote reproduction files to ...`. The output directory is excluded from Git so the files can be regenerated.

For a short *new* CPU training demonstration, run:

```powershell
.\.venv\Scripts\python.exe reproduce.py --train-steps 20
```

The optional `--train-steps 800` setting trains a new demonstration CNN on the included crop; it **does not reproduce the original selected step-680 model, training/validation split, or the full experimental statistics**.

### Main files

| File or directory | Contents |
|---|---|
| [`EE513_Project2_Notebook.ipynb`](EE513_Project2_Notebook.ipynb) | Detailed experimental notebook with original analyses and figures; some cells need the full local capture data |
| [`results2.json`](results2.json) | Required results template populated from the complete experiments, with uncertainty values |
| [`reproduce.py`](reproduce.py) | Portable reproduction entry point for a sample burst and one scene pair |
| [`requirements.txt`](requirements.txt) | Python dependencies |
| `models/` | CNN PyTorch checkpoint, FP32 and INT8 ONNX denoisers, YOLO11n ONNX, and ISP settings |
| `repro_data/` | Camera calibration, one sample burst, one RawCam DNG, and one iPhone HEIC |

The final technical report and decisions/verification statement are submitted as the Canvas PDF, not included as a required file in this repository.

### Scope and limitations

The included reproduction command confirms that the saved models and calibration files can process a representative real RAW scene and one burst. It **does not regenerate** the three-exposure demosaicing aggregate, eight synthetic-noise trials, full training experiment, full latency distribution, or 13-scene object-detection summary in `results2.json`. The original inputs for those complete experiments are not all included. The displayed demo PSNR compares a burst frame with an average containing that frame, so it is **not** the held-out real RAW PSNR reported in the technical report.

## Problems and lessons learned

A few parts of this project needed extra troubleshooting. My first CNN training runs did not improve much over the noisy input, so I tested the data and changed the RAW scaling. I also found that a CCM from an earlier calibration did not transfer well to every scene. Quantization reduced the model size but hurt both image quality and CPU speed in my tests.

During burst alignment, phase correlation reported some very large shifts that did not match what I saw in the photos. I checked those frames again using a local correlation search. Most were already aligned, while the first frame of the 1/50 s burst needed an 8-pixel horizontal correction. I then averaged the frames using even-pixel shifts to keep the Bayer pattern in place.

I discuss these issues and the limits of each measurement in the final report.

## Related project

[EE 513 Project 1: Characterize Your Camera](https://github.com/volam22/EE513-Project-1)
