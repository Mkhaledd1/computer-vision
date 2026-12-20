# Build-Your-Own ISP (Image Signal Processor)

A small interactive web app that shows how a camera turns raw sensor data into a photo.
Pick a RAW sample (or upload your own Bayer PNG) and move a slider to watch each stage:
black-level removal, demosaicing, white balance and gamma. The result is shown next to the
camera's own JPEG of the same scene, and different demosaicing and white-balance methods
can be switched live.

![demo](demo.gif)

## Result
Demosaicing alone: 29.8 dB PSNR (my bilinear) vs 30.2 dB (OpenCV edge-aware) · full pipeline: 23.0 dB with white-patch vs 19.2 dB with gray-world white balance

## How to run
```bash
git clone https://github.com/Mkhaledd1/computer-vision
cd computer-vision/isp-demo
pip install -r requirements.txt
python app.py
```
Then open http://127.0.0.1:7860. To print the PSNR table and save stage strips to `output/`:
`python main.py`. To rebuild the RAW samples: `python make_raw.py`.

## The pipeline
| Stage | What happens | Code |
|---|---|---|
| RAW | 10-bit Bayer RGGB mosaic: one color per pixel, values 64–1023 | `samples/*_raw.png` |
| Black level | Subtract the sensor offset (64) and scale to 0–1 | `subtract_black` |
| Demosaic | Estimate the 2 missing colors per pixel; bilinear (convolution with the Bayer masks) or OpenCV's edge-aware method | `demosaic_bilinear`, `demosaic_opencv` |
| White balance | Remove the light's color cast: gray-world (average is gray) or white-patch (brightest is white) | `white_balance` |
| Gamma | Linear light to sRGB, the curve screens expect | `gamma_srgb` |

Stages 2 and 3 are shown in linear light, which is why they look dark until gamma is applied.

## Samples
Real RAW files are large and camera-specific, so `make_raw.py` simulates them from three
public-domain photos from scikit-image (coffee, rocket, chelsea the cat): it undoes the
sRGB curve, adds a strong color cast (tungsten, daylight-blue, warm), keeps one color per
pixel in RGGB order and adds a black level, read noise and shot noise. The original photo is
kept as the "camera JPEG" reference.

What the numbers show: both demosaicing methods are close here (bilinear is only 0.4 dB
behind), but the choice of white-balance method changes the result by almost 4 dB.
Gray-world fails on the coffee photo (14.7 dB) because the scene really is mostly brown.

| File | What it does |
|---|---|
| `isp.py` | All pipeline stages and PSNR |
| `app.py` | Gradio interface with stage slider and method switches |
| `main.py` | Runs every sample with every method and prints PSNR |
| `make_raw.py` | Builds the simulated RAW samples |

## What I learned
<!-- Write two sentences in your own words about what you learned building this. -->

## Built with
Python · OpenCV · NumPy · Gradio, CSE381 Computer Vision, MSA University
